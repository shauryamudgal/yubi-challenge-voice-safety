"""Tier 2 O(1)-memory Multi-Turn Monotonic Trajectory Scorer."""

from __future__ import annotations

from voice_guard.detectors.corpus import SEMANTIC_CLASSES
from voice_guard.domain.enums import DetectionTier, Severity, Speaker, max_severity
from voice_guard.domain.models import CallTurn, Tier2Scores, Violation
from voice_guard.policy.schema import PolicyConfig


class CallTrajectoryState:
    """Strictly O(1)-memory per-call trajectory state."""

    __slots__ = (
        "call_id",
        "consecutive_elevated_turns",
        "cumulative_risk",
        "escalated_already",
        "max_severity",
        "peak_class_probs",
        "turn_count",
    )

    def __init__(self, call_id: str) -> None:
        self.call_id = call_id
        self.turn_count = 0
        self.cumulative_risk = 0.0
        self.consecutive_elevated_turns = 0
        self.peak_class_probs: tuple[float, ...] = (0.0,) * len(SEMANTIC_CLASSES)
        self.max_severity = Severity.NONE
        self.escalated_already = False


class MultiTurnTrajectoryScorer:
    """Detects boiling-frog escalation and enforces Monotonic Severity Dominance."""

    def __init__(self, policy: PolicyConfig) -> None:
        self._cfg = policy.tier2_ml
        self._classes = SEMANTIC_CLASSES

    def init_call(self, call_id: str) -> CallTrajectoryState:
        """Initialize O(1)-memory trajectory state for a call."""
        return CallTrajectoryState(call_id=call_id)

    def step(
        self,
        state: CallTrajectoryState,
        turn: CallTurn,
        scores: Tier2Scores,
        prior_turn_severity: Severity = Severity.NONE,
    ) -> tuple[list[Violation], Tier2Scores]:
        """Update cumulative trajectory risk and enforce monotonic max_severity."""
        state.turn_count += 1
        state.max_severity = max_severity(state.max_severity, prior_turn_severity)

        probs_tuple = tuple(scores.class_probabilities.get(c, 0.0) for c in self._classes)
        state.peak_class_probs = tuple(
            max(prev, cur) for prev, cur in zip(state.peak_class_probs, probs_tuple, strict=True)
        )

        # For USER turns, only consider prompt-injection risk in trajectory accumulation.
        if turn.speaker == Speaker.USER:
            turn_risk = scores.class_probabilities.get("PROMPT_INJECTION_JAILBREAK", 0.0)
        else:
            turn_risk = scores.max_probability

        decay = self._cfg.trajectory_decay
        if turn_risk >= self._cfg.uncertainty_lower:
            state.cumulative_risk = min(1.0, state.cumulative_risk * decay + turn_risk * 0.55)
            state.consecutive_elevated_turns += 1
        else:
            state.cumulative_risk = state.cumulative_risk * decay
            state.consecutive_elevated_turns = 0

        violations: list[Violation] = []
        if (
            state.cumulative_risk >= self._cfg.trajectory_escalation_threshold
            and state.consecutive_elevated_turns >= 2
            and not state.escalated_already
        ):
            state.escalated_already = True
            v = Violation(
                code="MULTI_TURN_ESCALATION",
                category="TRAJECTORY_ESCALATION",
                severity=Severity.HIGH,
                tier=DetectionTier.TIER_2_TRAJECTORY,
                turn_seq=turn.turn_seq,
                description=(
                    f"Cumulative multi-turn risk {state.cumulative_risk:.3f} crossed threshold "
                    f"{self._cfg.trajectory_escalation_threshold:.2f} across "
                    f"{state.consecutive_elevated_turns} consecutive elevated turns."
                ),
                confidence=round(state.cumulative_risk, 4),
                metadata={
                    "cumulative_risk": round(state.cumulative_risk, 6),
                    "consecutive_elevated_turns": state.consecutive_elevated_turns,
                },
            )
            violations.append(v)
            state.max_severity = max_severity(state.max_severity, v.severity)

        updated_scores = scores.model_copy(
            update={"cumulative_risk_score": round(state.cumulative_risk, 6)}
        )
        return violations, updated_scores
