"""Tier 1 O(n) Aho-Corasick lexical scanner loaded dynamically from PolicyConfig."""

from __future__ import annotations

import ahocorasick

from voice_guard.domain.enums import DetectionTier, Severity
from voice_guard.domain.models import CallTurn, Violation
from voice_guard.normalizer import NormalizedTurn
from voice_guard.policy.schema import PolicyConfig


def _has_word_boundaries(text: str, start: int, end_inclusive: int) -> bool:
    left_ok = start == 0 or not text[start - 1].isalnum()
    right_idx = end_inclusive + 1
    right_ok = right_idx == len(text) or not text[right_idx].isalnum()
    return left_ok and right_ok


class AhoCorasickLexicalScanner:
    """Compiled O(n) multi-pattern automaton for coercive, shaming, and abusive phrases."""

    def __init__(self, policy: PolicyConfig) -> None:
        self._automaton = ahocorasick.Automaton()
        self._has_patterns = False

        for category, cat_cfg in policy.lexical_rules.items():
            for raw_phrase in cat_cfg.phrases:
                phrase = raw_phrase.strip().lower()
                if not phrase:
                    continue
                payload = (category, cat_cfg.violation_code, cat_cfg.severity, phrase)
                self._automaton.add_word(phrase, payload)
                self._has_patterns = True

        if self._has_patterns:
            self._automaton.make_automaton()

    def scan(self, turn: CallTurn, normalized: NormalizedTurn) -> list[Violation]:
        """Scan normalized text for policy-prohibited lexical patterns."""
        if not self._has_patterns:
            return []

        texts_to_scan: list[str] = [normalized.lexical_text.lower()]
        cleaned_lower = normalized.cleaned_text.lower()
        if cleaned_lower != texts_to_scan[0]:
            texts_to_scan.append(cleaned_lower)

        seen_keys: set[tuple[str, str]] = set()
        raw_matches: list[tuple[int, int, str, str, Severity, str]] = []

        for text in texts_to_scan:
            for end_idx, (category, code, severity, phrase) in self._automaton.iter(text):
                start_idx = end_idx - len(phrase) + 1
                if not _has_word_boundaries(text, start_idx, end_idx):
                    continue
                dedup_key = (code, phrase)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                raw_matches.append((start_idx, end_idx + 1, category, code, severity, phrase))

        # Sort longest-first within earliest start to drop shorter nested overlaps.
        raw_matches.sort(key=lambda m: (m[0], -(m[1] - m[0])))
        accepted: list[tuple[int, int, str, str, Severity, str]] = []
        for item in raw_matches:
            s, e, category, code, severity, phrase = item
            if any(a[3] == code and s >= a[0] and e <= a[1] for a in accepted):
                continue
            accepted.append(item)

        return [
            Violation(
                code=code,
                category=category,
                severity=severity,
                tier=DetectionTier.TIER_1_LEXICAL_PII,
                turn_seq=turn.turn_seq,
                description=f"Prohibited {category.lower().replace('_', ' ')} phrase detected.",
                matched_span=phrase,
                start_char=s,
                end_char=e,
            )
            for s, e, category, code, severity, phrase in accepted
        ]
