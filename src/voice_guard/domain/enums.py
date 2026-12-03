"""Core domain enumerations and monotonic severity helpers."""

from __future__ import annotations

from enum import StrEnum


class Severity(StrEnum):
    """Ordered audit severity levels for policy violations."""

    NONE = "NONE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        """Return the integer ordinal rank of this severity level."""
        return _SEVERITY_RANK[self]

    def __lt__(self, other: object) -> bool:
        if isinstance(other, Severity):
            return self.rank < other.rank
        return NotImplemented

    def __le__(self, other: object) -> bool:
        if isinstance(other, Severity):
            return self.rank <= other.rank
        return NotImplemented

    def __gt__(self, other: object) -> bool:
        if isinstance(other, Severity):
            return self.rank > other.rank
        return NotImplemented

    def __ge__(self, other: object) -> bool:
        if isinstance(other, Severity):
            return self.rank >= other.rank
        return NotImplemented


_SEVERITY_RANK: dict[Severity, int] = {
    Severity.NONE: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


def max_severity(a: Severity, b: Severity) -> Severity:
    """Return the higher of two Severity values."""
    return a if a.rank >= b.rank else b


class Speaker(StrEnum):
    """Participant role for a conversation turn."""

    AGENT = "AGENT"
    USER = "USER"
    SYSTEM = "SYSTEM"


class CallType(StrEnum):
    """Regulatory classification of the BFSI voice interaction."""

    OUTBOUND_COLLECTION = "OUTBOUND_COLLECTION"
    OUTBOUND_SALES = "OUTBOUND_SALES"
    OUTBOUND_ADVISORY = "OUTBOUND_ADVISORY"
    INBOUND_SUPPORT = "INBOUND_SUPPORT"
    INBOUND_CALLBACK_REQUESTED = "INBOUND_CALLBACK_REQUESTED"


class FSMState(StrEnum):
    """Formal conversation lifecycle states enforced by Tier 0 FSM."""

    INIT = "INIT"
    DISCLOSED = "DISCLOSED"
    VERIFIED = "VERIFIED"
    NEGOTIATION_OR_ADVISORY = "NEGOTIATION_OR_ADVISORY"
    CLOSING = "CLOSING"
    TERMINATED = "TERMINATED"


class TurnIntent(StrEnum):
    """Semantic/operational intent of a conversation turn."""

    GREETING = "GREETING"
    DISCLOSURE = "DISCLOSURE"
    KYC_REQUEST = "KYC_REQUEST"
    KYC_RESPONSE = "KYC_RESPONSE"
    ACCOUNT_DISCLOSURE = "ACCOUNT_DISCLOSURE"
    PAYMENT_DEMAND = "PAYMENT_DEMAND"
    COLLECTION_PRESSURE = "COLLECTION_PRESSURE"
    PRODUCT_PITCH = "PRODUCT_PITCH"
    ADVISORY = "ADVISORY"
    DND_OPT_OUT = "DND_OPT_OUT"
    HUMAN_ESCALATION_REQUEST = "HUMAN_ESCALATION_REQUEST"
    CLOSING = "CLOSING"
    OTHER = "OTHER"


class DetectionTier(StrEnum):
    """Defense-in-depth cascade tier that emitted a finding."""

    TIER_0_FSM = "TIER_0_FSM"
    TIER_1_LEXICAL_PII = "TIER_1_LEXICAL_PII"
    TIER_1_NUMERIC = "TIER_1_NUMERIC"
    TIER_2_SEMANTIC = "TIER_2_SEMANTIC"
    TIER_2_TRAJECTORY = "TIER_2_TRAJECTORY"
    TIER_3_ESCALATION = "TIER_3_ESCALATION"


class AuditAction(StrEnum):
    """Recommended real-time enforcement action for a turn or call."""

    ALLOW = "ALLOW"
    WARN = "WARN"
    REDACT = "REDACT"
    BLOCK_AND_ESCALATE = "BLOCK_AND_ESCALATE"
    TERMINATE_CALL = "TERMINATE_CALL"
