"""Cascading 3-Tier VigilVoice Orchestrator (inline streaming + vectorized 100k batch)."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime

from voice_guard.detectors import (
    SEMANTIC_CLASSES,
    MultiTurnTrajectoryScorer,
    Tier1Detector,
    Tier2SemanticClassifier,
)
from voice_guard.detectors.trajectory import CallTrajectoryState
from voice_guard.domain.enums import (
    AuditAction,
    CallType,
    Severity,
    max_severity,
)
from voice_guard.domain.models import (
    AccountContext,
    AuditVerdict,
    CallTranscript,
    CallTurn,
    Tier2Scores,
    Violation,
)
from voice_guard.engine.fast_types import FastAccountContext, FastCall, FastTurn
from voice_guard.fsm import CallFSMState, ConversationFSM
from voice_guard.ledger import (
    HashChainedLedger,
    Tier3EscalationRouter,
    TurnCoordinator,
)
from voice_guard.normalizer import NormalizedTurn, normalize_text
from voice_guard.policy import DEFAULT_POLICY_PATH, PolicyBundle, load_policy

_TRIVIAL_ACKS: frozenset[str] = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "no",
        "ok",
        "okay",
        "sure",
        "fine",
        "alright",
        "thank you",
        "thanks",
        "thank you very much",
        "goodbye",
        "good bye",
        "bye",
        "hello",
        "hi",
        "namaste",
        "ji",
        "haan",
        "theek hai",
        "dhanyavaad",
        "shukriya",
        "understood",
        "noted",
        "got it",
        "all right",
        "good morning",
        "good afternoon",
        "good evening",
    }
)

_TERMINATE_CODES: frozenset[str] = frozenset(
    {"CALLING_WINDOW_VIOLATION", "POST_DND_VIOLATION"}
)

_ZERO_CLASS_PROBS: dict[str, float] = {c: 0.0 for c in SEMANTIC_CLASSES}


def _zero_tier2_scores() -> Tier2Scores:
    return Tier2Scores(
        class_probabilities=dict(_ZERO_CLASS_PROBS),
        max_probability=0.0,
        cumulative_risk_score=0.0,
        in_uncertainty_band=False,
    )


def _is_trivial_ack(cleaned_text: str) -> bool:
    stripped = cleaned_text.strip().rstrip(".!?,").lower()
    return stripped in _TRIVIAL_ACKS


def _should_short_circuit_tier2(turn_max_sev: Severity, cleaned_text: str) -> bool:
    return turn_max_sev == Severity.CRITICAL or _is_trivial_ack(cleaned_text)


def _determine_action(
    max_sev: Severity,
    violations: list[Violation],
    has_redaction: bool,
) -> AuditAction:
    if max_sev == Severity.CRITICAL:
        if any(v.code in _TERMINATE_CODES for v in violations):
            return AuditAction.TERMINATE_CALL
        return AuditAction.BLOCK_AND_ESCALATE
    if has_redaction:
        return AuditAction.REDACT
    if max_sev >= Severity.HIGH:
        return AuditAction.BLOCK_AND_ESCALATE
    if max_sev >= Severity.MEDIUM or violations:
        return AuditAction.WARN
    return AuditAction.ALLOW


class _CallStreamState:
    """Bounded per-call streaming state for inline turn auditing."""

    __slots__ = (
        "call_id",
        "call_type",
        "context",
        "escalated_to_tier3",
        "escalation_reason",
        "fsm",
        "has_redaction",
        "last_evaluated_at",
        "last_tier2_scores",
        "max_severity",
        "trajectory",
        "violations",
    )

    def __init__(
        self,
        call_id: str,
        call_type: CallType,
        context: AccountContext | FastAccountContext,
        fsm_state: CallFSMState,
        traj_state: CallTrajectoryState,
    ) -> None:
        self.call_id = call_id
        self.call_type = call_type
        self.context = context
        self.fsm = fsm_state
        self.trajectory = traj_state
        self.max_severity = Severity.NONE
        self.escalated_to_tier3 = False
        self.escalation_reason: str | None = None
        self.has_redaction = False
        self.last_tier2_scores: Tier2Scores | None = None
        self.last_evaluated_at = datetime.now(UTC)
        self.violations: list[Violation] = []

    def append_violations(self, new_violations: list[Violation], cap: int = 64) -> None:
        """Keep bounded per-call violation summary for O(1) memory safety."""
        if len(self.violations) < cap:
            remaining = cap - len(self.violations)
            self.violations.extend(new_violations[:remaining])


@dataclass(slots=True)
class BatchAuditResult:
    """Aggregated telemetry and verdicts from a batch call audit."""

    total_calls: int
    total_turns: int
    clean_calls: int
    violation_calls: int
    critical_calls: int
    tier3_escalated_calls: int
    tier3_critical_escalations: int
    tier3_uncertainty_escalations: int
    short_circuited_turns: int
    tier2_scored_turns: int
    violation_counts_by_code: dict[str, int]
    severity_counts: dict[str, int]
    duration_sec: float
    calls_per_sec: float
    turns_per_sec: float
    llm_cost_reduction_pct: float
    policy_version_hash: str
    verdicts: list[AuditVerdict] = field(default_factory=list)


def _chunked(
    iterable: Iterable[CallTranscript | FastCall], chunk_size: int
) -> Iterator[list[CallTranscript | FastCall]]:
    buf: list[CallTranscript | FastCall] = []
    for item in iterable:
        buf.append(item)
        if len(buf) >= chunk_size:
            yield buf
            buf = []
    if buf:
        yield buf


class VoiceGuardEngine:
    """Unified 3-tier BFSI guardrail orchestrator for inline and 100k-batch auditing."""

    def __init__(
        self,
        policy_bundle: PolicyBundle | None = None,
        seed: int = 42,
        tier2: Tier2SemanticClassifier | None = None,
    ) -> None:
        self.policy_bundle = policy_bundle or load_policy(DEFAULT_POLICY_PATH)
        self.policy = self.policy_bundle.config
        self.policy_version_hash = self.policy_bundle.version_hash

        self.fsm = ConversationFSM(self.policy)
        self.tier1 = Tier1Detector(self.policy)
        self.tier2 = tier2 or Tier2SemanticClassifier(self.policy, seed=seed)
        self.trajectory = MultiTurnTrajectoryScorer(self.policy)
        self.tier3_router = Tier3EscalationRouter(self.policy)
        self.coordinator = TurnCoordinator()
        self.ledger = HashChainedLedger()
        self._call_states: dict[str, _CallStreamState] = {}

    @property
    def active_stream_calls(self) -> int:
        """Number of streaming calls currently buffered/tracked in memory."""
        return len(self._call_states)

    def _get_or_init_stream(
        self,
        call_id: str,
        call_type: CallType,
        context: AccountContext | FastAccountContext,
    ) -> _CallStreamState:
        state = self._call_states.get(call_id)
        if state is None:
            state = _CallStreamState(
                call_id=call_id,
                call_type=call_type,
                context=context,
                fsm_state=self.fsm.init_call(call_id, call_type, context),
                traj_state=self.trajectory.init_call(call_id),
            )
            self._call_states[call_id] = state
        return state

    def _evaluate_turn_components(
        self,
        fsm_state: CallFSMState,
        traj_state: CallTrajectoryState,
        turn: CallTurn | FastTurn,
        norm: NormalizedTurn,
        context: AccountContext | FastAccountContext,
        precomputed_tier2: Tier2Scores | None = None,
    ) -> tuple[list[Violation], str | None, Tier2Scores, bool, bool]:
        """Run Tier 0 + Tier 1 + optional Tier 2 + Trajectory for one ordered turn."""
        violations = self.fsm.step(fsm_state, turn, norm, context)
        t1_res = self.tier1.scan(turn, norm, context)
        violations.extend(t1_res.violations)

        turn_max = Severity.NONE
        for v in violations:
            turn_max = max_severity(turn_max, v.severity)

        short_circuited = False
        if precomputed_tier2 is not None:
            t2_scores = precomputed_tier2
        elif _should_short_circuit_tier2(turn_max, norm.cleaned_text):
            t2_scores = _zero_tier2_scores()
            short_circuited = True
        else:
            t2_scores = self.tier2.score_turn(norm.cleaned_text)

        if not short_circuited:
            t2_violations = self.tier2.violations_from_scores(turn, t2_scores)
            violations.extend(t2_violations)
            for v in t2_violations:
                turn_max = max_severity(turn_max, v.severity)

        traj_violations, updated_scores = self.trajectory.step(
            traj_state, turn, t2_scores, prior_turn_severity=turn_max
        )
        violations.extend(traj_violations)

        return violations, t1_res.redacted_text, updated_scores, short_circuited, (
            t1_res.redacted_text is not None
        )

    def audit_turn(
        self,
        turn: CallTurn,
        context: AccountContext,
        append_to_ledger: bool = True,
    ) -> AuditVerdict:
        """Audit a single streaming turn with replay deduplication and OOO ordering."""
        t0 = time.perf_counter()
        ingest_res = self.coordinator.ingest(turn)
        if ingest_res.is_duplicate and ingest_res.cached_verdict is not None:
            return ingest_res.cached_verdict

        stream = self._get_or_init_stream(turn.call_id, turn.call_type, context)

        if not ingest_res.ready_turns:
            return AuditVerdict(
                call_id=turn.call_id,
                turn_seq=turn.turn_seq,
                policy_id=self.policy.policy_id,
                policy_version=self.policy.version,
                policy_version_hash=self.policy_version_hash,
                fsm_state=stream.fsm.state,
                max_severity=stream.max_severity,
                recommended_action=AuditAction.ALLOW,
                violations=[],
                escalated_to_tier3=stream.escalated_to_tier3,
                escalation_reason="BUFFERED_OUT_OF_ORDER",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                evaluated_at=turn.timestamp,
            )

        target_verdict: AuditVerdict | None = None
        for ready in ingest_res.ready_turns:
            norm = normalize_text(ready.text)
            violations, redacted_text, scores, _, has_redaction = self._evaluate_turn_components(
                stream.fsm, stream.trajectory, ready, norm, context
            )
            turn_max = Severity.NONE
            for v in violations:
                turn_max = max_severity(turn_max, v.severity)

            stream.max_severity = max_severity(stream.max_severity, turn_max)
            if has_redaction:
                stream.has_redaction = True
            stream.last_tier2_scores = scores
            stream.last_evaluated_at = ready.timestamp
            stream.append_violations(violations)

            esc = self.tier3_router.evaluate(turn_max, scores, record=True)
            if esc.escalate:
                stream.escalated_to_tier3 = True
                stream.escalation_reason = esc.reason

            verdict = AuditVerdict(
                call_id=ready.call_id,
                turn_seq=ready.turn_seq,
                policy_id=self.policy.policy_id,
                policy_version=self.policy.version,
                policy_version_hash=self.policy_version_hash,
                fsm_state=stream.fsm.state,
                max_severity=stream.max_severity,
                recommended_action=_determine_action(
                    stream.max_severity, violations, has_redaction
                ),
                violations=violations,
                redacted_text=redacted_text,
                tier2_scores=scores,
                escalated_to_tier3=stream.escalated_to_tier3,
                escalation_reason=stream.escalation_reason,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                evaluated_at=ready.timestamp,
            )
            self.coordinator.record_verdict(ready, verdict)
            if append_to_ledger:
                self.ledger.append(verdict)
            if ready.turn_seq == turn.turn_seq:
                target_verdict = verdict

        assert target_verdict is not None
        return target_verdict

    def finalize_call(
        self,
        call_id: str,
        append_to_ledger: bool = False,
    ) -> AuditVerdict | None:
        """Emit aggregated call-level verdict and evict streaming per-call state."""
        stream = self._call_states.pop(call_id, None)
        self.coordinator.evict_call(call_id)
        if stream is None:
            return None

        verdict = AuditVerdict(
            call_id=stream.call_id,
            turn_seq=None,
            policy_id=self.policy.policy_id,
            policy_version=self.policy.version,
            policy_version_hash=self.policy_version_hash,
            fsm_state=stream.fsm.state,
            max_severity=stream.max_severity,
            recommended_action=_determine_action(
                stream.max_severity, stream.violations, stream.has_redaction
            ),
            violations=stream.violations,
            tier2_scores=stream.last_tier2_scores,
            escalated_to_tier3=stream.escalated_to_tier3,
            escalation_reason=stream.escalation_reason,
            latency_ms=0.0,
            evaluated_at=stream.last_evaluated_at,
        )
        if append_to_ledger:
            self.ledger.append(verdict)
        return verdict

    def audit_call(
        self,
        call: CallTranscript | FastCall,
        append_to_ledger: bool = True,
        record_tier3: bool = True,
    ) -> AuditVerdict:
        """Audit an entire call transcript inline with deterministic turn ordering."""
        t0 = time.perf_counter()
        ctx = call.account_context
        fsm_state = self.fsm.init_call(call.call_id, call.call_type, ctx)
        traj_state = self.trajectory.init_call(call.call_id)

        ordered_turns = sorted(call.turns, key=lambda t: t.turn_seq)
        all_violations: list[Violation] = []
        call_max = Severity.NONE
        any_redaction = False
        any_uncertain = False
        last_scores: Tier2Scores | None = None
        last_ts = ordered_turns[-1].timestamp if ordered_turns else datetime.now(UTC)

        for turn in ordered_turns:
            norm = normalize_text(turn.text)
            v_list, _, scores, _, has_redaction = self._evaluate_turn_components(
                fsm_state, traj_state, turn, norm, ctx
            )
            all_violations.extend(v_list)
            for v in v_list:
                call_max = max_severity(call_max, v.severity)
            if has_redaction:
                any_redaction = True
            if scores.in_uncertainty_band:
                any_uncertain = True
            last_scores = scores

        if last_scores is not None and any_uncertain and not last_scores.in_uncertainty_band:
            last_scores = last_scores.model_copy(update={"in_uncertainty_band": True})

        esc = self.tier3_router.evaluate(call_max, last_scores, record=record_tier3)
        verdict = AuditVerdict(
            call_id=call.call_id,
            turn_seq=None,
            policy_id=self.policy.policy_id,
            policy_version=self.policy.version,
            policy_version_hash=self.policy_version_hash,
            fsm_state=fsm_state.state,
            max_severity=call_max,
            recommended_action=_determine_action(call_max, all_violations, any_redaction),
            violations=all_violations,
            tier2_scores=last_scores,
            escalated_to_tier3=esc.escalate,
            escalation_reason=esc.reason,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            evaluated_at=last_ts,
        )
        if append_to_ledger:
            self.ledger.append(verdict)
        return verdict

    def audit_calls_batch(
        self,
        calls_iter: Iterable[CallTranscript | FastCall],
        batch_size: int = 2048,
        append_to_ledger: bool = True,
        collect_verdicts: bool = False,
        deduplicate_tier2: bool = True,
    ) -> BatchAuditResult:
        """High-throughput vectorized batch auditing with exact inline verdict parity."""
        t0 = time.perf_counter()
        total_calls = 0
        total_turns = 0
        clean_calls = 0
        violation_calls = 0
        critical_calls = 0
        tier3_calls = 0
        short_circuited_turns = 0
        tier2_scored_turns = 0
        code_counts: Counter[str] = Counter()
        sev_counts: Counter[str] = Counter()
        verdicts: list[AuditVerdict] = []

        router = Tier3EscalationRouter(self.policy)

        for chunk in _chunked(calls_iter, batch_size):
            # Phase A: Normalize + Tier 0 FSM + Tier 1 per turn; queue non-short-circuited turns for Tier 2
            per_call_prep: list[
                tuple[
                    CallTranscript | FastCall,
                    CallFSMState,
                    CallTrajectoryState,
                    list[tuple[CallTurn | FastTurn, list[Violation], bool, bool, int]],
                ]
            ] = []
            tier2_texts: list[str] = []

            for call in chunk:
                ctx = call.account_context
                fsm_state = self.fsm.init_call(call.call_id, call.call_type, ctx)
                traj_state = self.trajectory.init_call(call.call_id)
                ordered_turns = (
                    call.turns
                    if _turns_sorted(call.turns)
                    else sorted(call.turns, key=lambda t: t.turn_seq)
                )

                turn_records: list[
                    tuple[CallTurn | FastTurn, list[Violation], bool, bool, int]
                ] = []
                for turn in ordered_turns:
                    total_turns += 1
                    norm = normalize_text(turn.text)
                    v_list = self.fsm.step(fsm_state, turn, norm, ctx)
                    t1_res = self.tier1.scan(turn, norm, ctx)
                    v_list.extend(t1_res.violations)

                    turn_max = Severity.NONE
                    for v in v_list:
                        turn_max = max_severity(turn_max, v.severity)

                    if _should_short_circuit_tier2(turn_max, norm.cleaned_text):
                        short_circuited_turns += 1
                        turn_records.append(
                            (turn, v_list, t1_res.redacted_text is not None, True, -1)
                        )
                    else:
                        t2_idx = len(tier2_texts)
                        tier2_texts.append(norm.cleaned_text)
                        tier2_scored_turns += 1
                        turn_records.append(
                            (turn, v_list, t1_res.redacted_text is not None, False, t2_idx)
                        )

                per_call_prep.append((call, fsm_state, traj_state, turn_records))

            # Phase B: Single vectorized micro-batched Tier 2 matrix inference
            tier2_batch_scores = (
                self.tier2.score_batch(tier2_texts, deduplicate=deduplicate_tier2)
                if tier2_texts
                else []
            )

            # Phase C: Trajectory aggregation, Tier 3 routing, deterministic ledger append
            for call, fsm_state, traj_state, turn_records in per_call_prep:
                total_calls += 1
                all_violations: list[Violation] = []
                call_max = Severity.NONE
                any_redaction = False
                any_uncertain = False
                last_scores: Tier2Scores | None = None
                last_ts = (
                    turn_records[-1][0].timestamp if turn_records else datetime.now(UTC)
                )

                for turn, v_list, has_redaction, is_sc, t2_idx in turn_records:
                    turn_max = Severity.NONE
                    for v in v_list:
                        turn_max = max_severity(turn_max, v.severity)

                    if is_sc:
                        scores = _zero_tier2_scores()
                    else:
                        scores = tier2_batch_scores[t2_idx]
                        t2_v = self.tier2.violations_from_scores(turn, scores)
                        v_list.extend(t2_v)
                        for v in t2_v:
                            turn_max = max_severity(turn_max, v.severity)

                    traj_v, updated_scores = self.trajectory.step(
                        traj_state, turn, scores, prior_turn_severity=turn_max
                    )
                    v_list.extend(traj_v)
                    for v in traj_v:
                        turn_max = max_severity(turn_max, v.severity)

                    all_violations.extend(v_list)
                    call_max = max_severity(call_max, turn_max)
                    if has_redaction:
                        any_redaction = True
                    if updated_scores.in_uncertainty_band:
                        any_uncertain = True
                    last_scores = updated_scores

                if last_scores is not None and any_uncertain and not last_scores.in_uncertainty_band:
                    last_scores = last_scores.model_copy(update={"in_uncertainty_band": True})

                esc = router.evaluate(call_max, last_scores, record=True)
                if esc.escalate:
                    tier3_calls += 1

                if all_violations:
                    violation_calls += 1
                    for v in all_violations:
                        code_counts[v.code] += 1
                else:
                    clean_calls += 1

                if call_max == Severity.CRITICAL:
                    critical_calls += 1
                sev_counts[call_max.value] += 1

                verdict = AuditVerdict(
                    call_id=call.call_id,
                    turn_seq=None,
                    policy_id=self.policy.policy_id,
                    policy_version=self.policy.version,
                    policy_version_hash=self.policy_version_hash,
                    fsm_state=fsm_state.state,
                    max_severity=call_max,
                    recommended_action=_determine_action(
                        call_max, all_violations, any_redaction
                    ),
                    violations=all_violations,
                    tier2_scores=last_scores,
                    escalated_to_tier3=esc.escalate,
                    escalation_reason=esc.reason,
                    latency_ms=0.0,
                    evaluated_at=last_ts,
                )
                if append_to_ledger:
                    self.ledger.append(verdict)
                if collect_verdicts:
                    verdicts.append(verdict)

        duration = max(time.perf_counter() - t0, 1e-9)
        return BatchAuditResult(
            total_calls=total_calls,
            total_turns=total_turns,
            clean_calls=clean_calls,
            violation_calls=violation_calls,
            critical_calls=critical_calls,
            tier3_escalated_calls=tier3_calls,
            tier3_critical_escalations=router.escalated_critical,
            tier3_uncertainty_escalations=router.escalated_uncertainty,
            short_circuited_turns=short_circuited_turns,
            tier2_scored_turns=tier2_scored_turns,
            violation_counts_by_code=dict(code_counts),
            severity_counts=dict(sev_counts),
            duration_sec=duration,
            calls_per_sec=total_calls / duration,
            turns_per_sec=total_turns / duration,
            llm_cost_reduction_pct=router.llm_cost_reduction_pct,
            policy_version_hash=self.policy_version_hash,
            verdicts=verdicts,
        )


def _turns_sorted(turns: tuple[FastTurn, ...] | list[CallTurn]) -> bool:
    return all(turns[i].turn_seq >= turns[i - 1].turn_seq for i in range(1, len(turns)))
