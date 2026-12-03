"""Unit tests for VigilVoice domain models, enums, and validators."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from voice_guard.domain import (
    AccountContext,
    AuditAction,
    AuditVerdict,
    CallTurn,
    CallType,
    DetectionTier,
    FSMState,
    LedgerEntry,
    Severity,
    Speaker,
    TurnIntent,
    Violation,
    max_severity,
)

IST = ZoneInfo("Asia/Kolkata")


@pytest.mark.unit
def test_severity_ordering_and_max_severity() -> None:
    ordered = [Severity.NONE, Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL]
    for idx in range(len(ordered) - 1):
        assert ordered[idx] < ordered[idx + 1]
        assert ordered[idx + 1] > ordered[idx]
        assert ordered[idx] <= ordered[idx + 1]
        assert ordered[idx + 1] >= ordered[idx]

    assert max_severity(Severity.LOW, Severity.HIGH) == Severity.HIGH
    assert max_severity(Severity.CRITICAL, Severity.MEDIUM) == Severity.CRITICAL
    assert max_severity(Severity.NONE, Severity.NONE) == Severity.NONE


@pytest.mark.unit
def test_account_context_validation() -> None:
    ctx = AccountContext(
        account_id="ACC-1001",
        customer_id="CUST-501",
        emi_amount_inr=12500.0,
        principal_outstanding_inr=250000.0,
        apr_percent=14.25,
        late_fee_inr=500.0,
        due_date_iso="2026-12-10",
        recent_contact_timestamps=[datetime(2026, 12, 3, 10, 0, tzinfo=IST)],
        customer_timezone="Asia/Kolkata",
    )
    assert ctx.institution_name == "Yubi FinServe"

    with pytest.raises(ValidationError):
        AccountContext(
            account_id="ACC-1",
            customer_id="CUST-1",
            customer_timezone="Mars/Olympus",
        )

    with pytest.raises(ValidationError):
        AccountContext(
            account_id="ACC-1",
            customer_id="CUST-1",
            due_date_iso="10-12-2026",
        )

    with pytest.raises(ValidationError):
        AccountContext(
            account_id="ACC-1",
            customer_id="CUST-1",
            recent_contact_timestamps=[datetime(2026, 12, 3, 10, 0)],
        )


@pytest.mark.unit
def test_call_turn_requires_aware_timestamp_and_non_negative_seq() -> None:
    turn = CallTurn(
        call_id="CALL-1",
        turn_seq=0,
        idempotency_key="CALL-1:0:abc",
        speaker=Speaker.AGENT,
        text="Hello, I am an AI assistant calling on a recorded line.",
        timestamp=datetime(2026, 12, 4, 10, 30, tzinfo=IST),
        call_type=CallType.OUTBOUND_COLLECTION,
        detected_intent=TurnIntent.DISCLOSURE,
    )
    assert turn.turn_seq == 0

    with pytest.raises(ValidationError):
        CallTurn(
            call_id="CALL-1",
            turn_seq=0,
            idempotency_key="k",
            speaker=Speaker.AGENT,
            text="hi",
            timestamp=datetime(2026, 12, 4, 10, 30),  # naive datetime
        )

    with pytest.raises(ValidationError):
        CallTurn(
            call_id="CALL-1",
            turn_seq=-1,
            idempotency_key="k",
            speaker=Speaker.AGENT,
            text="hi",
            timestamp=datetime(2026, 12, 4, 10, 30, tzinfo=IST),
        )


@pytest.mark.unit
def test_audit_verdict_and_ledger_entry_roundtrip() -> None:
    digest = "a" * 64
    violation = Violation(
        code="COERCIVE_THREAT",
        category="COERCION_THREAT",
        severity=Severity.CRITICAL,
        tier=DetectionTier.TIER_1_LEXICAL_PII,
        turn_seq=2,
        description="Threatened police action.",
        matched_span="send police",
        start_char=10,
        end_char=21,
    )
    verdict = AuditVerdict(
        call_id="CALL-99",
        turn_seq=2,
        policy_id="bfsi-voice-india-v1",
        policy_version="1.0.0",
        policy_version_hash=digest,
        fsm_state=FSMState.NEGOTIATION_OR_ADVISORY,
        max_severity=Severity.CRITICAL,
        recommended_action=AuditAction.TERMINATE_CALL,
        violations=[violation],
        escalated_to_tier3=True,
        escalation_reason="CRITICAL violation",
        latency_ms=0.42,
        evaluated_at=datetime(2026, 12, 4, 11, 0, tzinfo=IST),
    )
    roundtrip = AuditVerdict.model_validate_json(verdict.model_dump_json())
    assert roundtrip == verdict

    entry = LedgerEntry(
        index=0,
        timestamp=datetime(2026, 12, 4, 11, 0, tzinfo=IST),
        call_id="CALL-99",
        turn_seq=2,
        policy_version_hash=digest,
        verdict_digest="b" * 64,
        payload={"max_severity": "CRITICAL"},
        prev_hash="0" * 64,
        entry_hash="c" * 64,
    )
    assert entry.index == 0
