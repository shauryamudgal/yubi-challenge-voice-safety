"""Tier 3 Uncertainty-Gated Escalation Router & LLM-Judge Cost Reduction Tracker."""

from __future__ import annotations

from dataclasses import dataclass

from voice_guard.domain.enums import Severity
from voice_guard.domain.models import Tier2Scores
from voice_guard.policy.schema import PolicyConfig


@dataclass(frozen=True, slots=True)
class EscalationDecision:
    """Routing outcome for a single turn or call."""

    escalate: bool
    reason: str | None


class Tier3EscalationRouter:
    """Routes only critical or gray-zone uncertain interactions to Tier 3 review."""

    def __init__(self, policy: PolicyConfig) -> None:
        self._cfg = policy.tier3_escalation
        self._escalate_severities: frozenset[Severity] = frozenset(
            self._cfg.escalate_on_severities
        )
        self.total_evaluated: int = 0
        self.total_escalated: int = 0
        self.escalated_critical: int = 0
        self.escalated_uncertainty: int = 0

    def evaluate(
        self,
        max_severity: Severity,
        tier2_scores: Tier2Scores | None = None,
        record: bool = True,
    ) -> EscalationDecision:
        """Determine whether Tier 3 human/LLM review is required."""
        escalate = False
        reason: str | None = None
        is_crit = max_severity in self._escalate_severities
        is_uncertain = bool(
            self._cfg.escalate_on_uncertainty_band
            and tier2_scores is not None
            and tier2_scores.in_uncertainty_band
        )

        if is_crit:
            escalate = True
            reason = f"Severity {max_severity.value} requires mandatory Tier 3 sign-off"
        elif is_uncertain:
            escalate = True
            reason = "Tier 2 probability fell within policy uncertainty band"

        if record:
            self.total_evaluated += 1
            if escalate:
                self.total_escalated += 1
                if is_crit:
                    self.escalated_critical += 1
                elif is_uncertain:
                    self.escalated_uncertainty += 1

        return EscalationDecision(escalate=escalate, reason=reason)

    @property
    def escalation_rate(self) -> float:
        """Fraction of evaluated items escalated to Tier 3."""
        if self.total_evaluated == 0:
            return 0.0
        return self.total_escalated / self.total_evaluated

    @property
    def llm_cost_reduction_pct(self) -> float:
        """Percentage compute/cost reduction vs. auditing 100% with an LLM judge."""
        if self.total_evaluated == 0:
            return 0.0
        return (1.0 - self.escalation_rate) * 100.0
