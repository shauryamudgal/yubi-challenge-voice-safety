"""Domain schemas, enumerations, and exceptions for VigilVoice."""

from voice_guard.domain.enums import (
    AuditAction,
    CallType,
    DetectionTier,
    FSMState,
    Severity,
    Speaker,
    TurnIntent,
    max_severity,
)
from voice_guard.domain.exceptions import (
    LedgerTamperError,
    PolicyLoadError,
    PolicyValidationError,
    TurnOrderingError,
    VoiceGuardError,
)
from voice_guard.domain.models import (
    AccountContext,
    AuditVerdict,
    CallTranscript,
    CallTurn,
    LedgerEntry,
    Tier2Scores,
    Violation,
)

__all__ = [
    "AccountContext",
    "AuditAction",
    "AuditVerdict",
    "CallTranscript",
    "CallTurn",
    "CallType",
    "DetectionTier",
    "FSMState",
    "LedgerEntry",
    "LedgerTamperError",
    "PolicyLoadError",
    "PolicyValidationError",
    "Severity",
    "Speaker",
    "Tier2Scores",
    "TurnIntent",
    "TurnOrderingError",
    "Violation",
    "VoiceGuardError",
    "max_severity",
]
