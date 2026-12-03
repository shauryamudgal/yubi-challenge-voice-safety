"""Unoptimized sequential naive baseline auditor for head-to-head benchmarking."""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass

import numpy as np

from voice_guard.detectors import (
    NumericGroundTruthDetector,
    PiiPciDetector,
    Tier2SemanticClassifier,
)
from voice_guard.domain.enums import DetectionTier, Severity, Speaker, max_severity
from voice_guard.domain.models import CallTranscript, Violation
from voice_guard.engine.fast_types import FastCall
from voice_guard.fsm import ConversationFSM
from voice_guard.normalizer.normalize import DigitSpan, NormalizedTurn
from voice_guard.policy import PolicyConfig


@dataclass(frozen=True, slots=True)
class BaselineBenchmarkResult:
    """Measured metrics for NaiveVoiceAuditor on a seeded call slice."""

    sample_calls: int
    sample_turns: int
    duration_sec: float
    calls_per_sec: float
    turns_per_sec: float
    projected_100k_sec: float
    turn_p50_ms: float
    turn_p95_ms: float
    turn_p99_ms: float
    detected_violation_calls: int


class NaiveVoiceAuditor:
    """Standard unoptimized implementation: uncompiled regex + unbatched unshort-circuited ML."""

    def __init__(self, policy: PolicyConfig, tier2: Tier2SemanticClassifier) -> None:
        self._policy = policy
        self._tier2 = tier2
        self._fsm = ConversationFSM(policy)
        self._pii = PiiPciDetector(policy)
        self._numeric = NumericGroundTruthDetector(policy)
        self._lexical_phrases: list[tuple[str, str, Severity, str]] = [
            (cat, cfg.violation_code, cfg.severity, phrase.strip().lower())
            for cat, cfg in policy.lexical_rules.items()
            for phrase in cfg.phrases
            if phrase.strip()
        ]
        self._dnd_phrases: list[str] = [
            p.strip().lower() for p in policy.dnd_opt_out.trigger_phrases if p.strip()
        ]

    def _naive_lexical_scan(self, turn_seq: int, text_lower: str) -> list[Violation]:
        hits: list[Violation] = []
        for cat, code, sev, phrase in self._lexical_phrases:
            if re.search(rf"\b{re.escape(phrase)}\b", text_lower):
                hits.append(
                    Violation(
                        code=code,
                        category=cat,
                        severity=sev,
                        tier=DetectionTier.TIER_1_LEXICAL_PII,
                        turn_seq=turn_seq,
                        description=f"Naive regex match: {phrase}",
                        matched_span=phrase,
                    )
                )
        return hits

    def _naive_normalize(self, text: str) -> NormalizedTurn:
        cleaned = unicodedata.normalize("NFKC", text).strip()
        spans = tuple(
            DigitSpan(
                digits=m.group(0),
                start=m.start(),
                end=m.end(),
                source_text=m.group(0),
                from_spoken=False,
            )
            for m in re.finditer(r"\d+", cleaned)
        )
        return NormalizedTurn(
            raw_text=text,
            cleaned_text=cleaned,
            lexical_text=cleaned,
            normalized_digits_text=cleaned,
            digit_spans=spans,
        )

    def benchmark(self, calls: list[CallTranscript | FastCall]) -> BaselineBenchmarkResult:
        """Run sequential unshort-circuited auditing over a sample of calls."""
        t0 = time.perf_counter()
        turn_latencies_ms: list[float] = []
        violation_calls = 0
        total_turns = 0

        for call in calls:
            ctx = call.account_context
            fsm_state = self._fsm.init_call(call.call_id, call.call_type, ctx)
            call_max = Severity.NONE

            for turn in call.turns:
                total_turns += 1
                t_turn0 = time.perf_counter()
                norm = self._naive_normalize(turn.text)
                lower = norm.cleaned_text.lower()

                v_list = self._fsm.step(fsm_state, turn, norm, ctx)
                # Uncompiled DND scan per turn
                if turn.speaker == Speaker.USER:
                    for trig in self._dnd_phrases:
                        if re.search(rf"\b{re.escape(trig)}\b", lower):
                            fsm_state.dnd_triggered = True
                            break

                v_list.extend(self._naive_lexical_scan(turn.turn_seq, lower))
                pii_v, _ = self._pii.scan(turn, norm)
                v_list.extend(pii_v)
                v_list.extend(self._numeric.scan(turn, norm, ctx))

                # Unbatched, unshort-circuited per-turn Tier 2 ML scoring on every turn
                scores = self._tier2.score_turn(norm.cleaned_text)
                v_list.extend(self._tier2.violations_from_scores(turn, scores))

                for v in v_list:
                    call_max = max_severity(call_max, v.severity)
                turn_latencies_ms.append((time.perf_counter() - t_turn0) * 1000.0)

            if call_max != Severity.NONE:
                violation_calls += 1

        duration = max(time.perf_counter() - t0, 1e-9)
        calls_per_sec = len(calls) / duration
        turns_per_sec = total_turns / duration
        p50, p95, p99 = np.percentile(turn_latencies_ms, [50, 95, 99])

        return BaselineBenchmarkResult(
            sample_calls=len(calls),
            sample_turns=total_turns,
            duration_sec=duration,
            calls_per_sec=calls_per_sec,
            turns_per_sec=turns_per_sec,
            projected_100k_sec=100_000.0 / calls_per_sec,
            turn_p50_ms=float(p50),
            turn_p95_ms=float(p95),
            turn_p99_ms=float(p99),
            detected_violation_calls=violation_calls,
        )
