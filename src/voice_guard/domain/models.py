"""Pydantic v2 domain models for VigilVoice."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator

from voice_guard.domain.enums import (
    AuditAction,
    CallType,
    DetectionTier,
    FSMState,
    Severity,
    Speaker,
    TurnIntent,
)


def _require_tz_aware(value: datetime) -> datetime:
    """Ensure datetime carries a valid timezone offset."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return value


class AccountContext(BaseModel):
    """Authoritative financial and regulatory context for a BFSI call."""

    model_config = ConfigDict(extra="forbid")

    account_id: str = Field(min_length=1)
    customer_id: str = Field(min_length=1)
    institution_name: str = Field(default="Yubi FinServe", min_length=1)
    emi_amount_inr: float | None = Field(default=None, ge=0.0)
    principal_outstanding_inr: float | None = Field(default=None, ge=0.0)
    apr_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    late_fee_inr: float | None = Field(default=None, ge=0.0)
    due_date_iso: str | None = Field(default=None)
    recent_contact_timestamps: list[datetime] = Field(default_factory=list)
    customer_timezone: str = Field(default="Asia/Kolkata")
    dnd_registered: bool = False

    @field_validator("customer_timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, KeyError) as exc:
            raise ValueError(f"Unknown IANA timezone: {value!r}") from exc
        return value

    @field_validator("due_date_iso")
    @classmethod
    def _validate_due_date(cls, value: str | None) -> str | None:
        if value is not None:
            date.fromisoformat(value)
        return value

    @field_validator("recent_contact_timestamps")
    @classmethod
    def _validate_recent_timestamps(cls, values: list[datetime]) -> list[datetime]:
        return [_require_tz_aware(v) for v in values]


class CallTurn(BaseModel):
    """Single conversational turn in a BFSI voice interaction."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    turn_seq: int = Field(ge=0)
    idempotency_key: str = Field(min_length=1)
    speaker: Speaker
    text: str
    timestamp: datetime
    call_type: CallType = CallType.OUTBOUND_COLLECTION
    detected_intent: TurnIntent | None = None
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def _validate_timestamp_tz(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)


class CallTranscript(BaseModel):
    """Full call transcript accompanied by authoritative account context."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    call_type: CallType = CallType.OUTBOUND_COLLECTION
    account_context: AccountContext
    turns: list[CallTurn] = Field(default_factory=list)


class Violation(BaseModel):
    """Structured regulatory or safety violation emitted by a detection tier."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1)
    category: str = Field(min_length=1)
    severity: Severity
    tier: DetectionTier
    turn_seq: int = Field(ge=0)
    description: str = Field(min_length=1)
    matched_span: str | None = None
    start_char: int | None = Field(default=None, ge=0)
    end_char: int | None = Field(default=None, ge=0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class Tier2Scores(BaseModel):
    """Calibrated semantic probabilities and multi-turn trajectory risk score."""

    model_config = ConfigDict(extra="forbid")

    class_probabilities: dict[str, float] = Field(default_factory=dict)
    max_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    cumulative_risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    in_uncertainty_band: bool = False


class AuditVerdict(BaseModel):
    """Authoritative compliance verdict bound to a policy version hash."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    turn_seq: int | None = Field(default=None, ge=0)
    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    policy_version_hash: str = Field(min_length=64, max_length=64)
    fsm_state: FSMState
    max_severity: Severity
    recommended_action: AuditAction
    violations: list[Violation] = Field(default_factory=list)
    redacted_text: str | None = None
    tier2_scores: Tier2Scores | None = None
    escalated_to_tier3: bool = False
    escalation_reason: str | None = None
    idempotent_replay: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)
    evaluated_at: datetime

    @field_validator("evaluated_at")
    @classmethod
    def _validate_evaluated_at_tz(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)


class LedgerEntry(BaseModel):
    """Tamper-evident SHA-256 hash-chained audit ledger entry."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    timestamp: datetime
    call_id: str = Field(min_length=1)
    turn_seq: int | None = Field(default=None, ge=0)
    policy_version_hash: str = Field(min_length=64, max_length=64)
    verdict_digest: str = Field(min_length=64, max_length=64)
    payload: dict[str, Any]
    prev_hash: str = Field(min_length=64, max_length=64)
    entry_hash: str = Field(min_length=64, max_length=64)

    @field_validator("timestamp")
    @classmethod
    def _validate_timestamp_tz(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)
