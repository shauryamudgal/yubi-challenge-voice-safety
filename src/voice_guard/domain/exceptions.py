"""Custom domain exceptions for VigilVoice."""

from __future__ import annotations


class VoiceGuardError(Exception):
    """Base exception for all VigilVoice framework errors."""


class PolicyLoadError(VoiceGuardError):
    """Raised when a policy YAML file cannot be read or parsed."""


class PolicyValidationError(VoiceGuardError):
    """Raised when a policy configuration fails schema or invariant validation."""


class LedgerTamperError(VoiceGuardError):
    """Raised when SHA-256 audit ledger verification detects tampering or corruption."""

    def __init__(self, message: str, corrupted_index: int | None = None) -> None:
        super().__init__(message)
        self.corrupted_index = corrupted_index


class TurnOrderingError(VoiceGuardError):
    """Raised when turn sequence numbers violate strict stream constraints."""
