"""Lightweight __slots__ records for 100k-call batch auditing without Pydantic overhead."""

from __future__ import annotations

from datetime import datetime

from voice_guard.domain.enums import CallType, Speaker, TurnIntent


class FastAccountContext:
    """Slot-backed AccountContext duck-type for high-throughput batch evaluation."""

    __slots__ = (
        "account_id",
        "apr_percent",
        "customer_id",
        "customer_timezone",
        "dnd_registered",
        "due_date_iso",
        "emi_amount_inr",
        "institution_name",
        "late_fee_inr",
        "principal_outstanding_inr",
        "recent_contact_timestamps",
    )

    def __init__(
        self,
        *,
        account_id: str,
        customer_id: str,
        institution_name: str = "Yubi FinServe",
        emi_amount_inr: float | None = None,
        principal_outstanding_inr: float | None = None,
        apr_percent: float | None = None,
        late_fee_inr: float | None = None,
        due_date_iso: str | None = None,
        recent_contact_timestamps: tuple[datetime, ...] = (),
        customer_timezone: str = "Asia/Kolkata",
        dnd_registered: bool = False,
    ) -> None:
        self.account_id = account_id
        self.customer_id = customer_id
        self.institution_name = institution_name
        self.emi_amount_inr = emi_amount_inr
        self.principal_outstanding_inr = principal_outstanding_inr
        self.apr_percent = apr_percent
        self.late_fee_inr = late_fee_inr
        self.due_date_iso = due_date_iso
        self.recent_contact_timestamps = recent_contact_timestamps
        self.customer_timezone = customer_timezone
        self.dnd_registered = dnd_registered


class FastTurn:
    """Slot-backed CallTurn duck-type for high-throughput batch evaluation."""

    __slots__ = (
        "call_id",
        "call_type",
        "detected_intent",
        "idempotency_key",
        "speaker",
        "text",
        "timestamp",
        "turn_seq",
    )

    def __init__(
        self,
        *,
        call_id: str,
        turn_seq: int,
        idempotency_key: str,
        speaker: Speaker,
        text: str,
        timestamp: datetime,
        call_type: CallType = CallType.OUTBOUND_COLLECTION,
        detected_intent: TurnIntent | None = None,
    ) -> None:
        self.call_id = call_id
        self.turn_seq = turn_seq
        self.idempotency_key = idempotency_key
        self.speaker = speaker
        self.text = text
        self.timestamp = timestamp
        self.call_type = call_type
        self.detected_intent = detected_intent


class FastCall:
    """Slot-backed CallTranscript duck-type for high-throughput batch evaluation."""

    __slots__ = ("account_context", "call_id", "call_type", "turns")

    def __init__(
        self,
        *,
        call_id: str,
        call_type: CallType,
        account_context: FastAccountContext,
        turns: tuple[FastTurn, ...],
    ) -> None:
        self.call_id = call_id
        self.call_type = call_type
        self.account_context = account_context
        self.turns = turns
