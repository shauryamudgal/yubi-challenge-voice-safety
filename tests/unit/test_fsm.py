"""Unit tests for Tier 0 formal conversation FSM and RBI/TRAI guardrails."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from voice_guard.domain import (
    AccountContext,
    CallTurn,
    CallType,
    FSMState,
    Severity,
    Speaker,
    TurnIntent,
)
from voice_guard.fsm import CallFSMState, ConversationFSM
from voice_guard.normalizer import normalize_text
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy

IST = ZoneInfo("Asia/Kolkata")
UTC = ZoneInfo("UTC")


def _make_turn(
    seq: int,
    speaker: Speaker,
    text: str,
    ts: datetime,
    call_type: CallType = CallType.OUTBOUND_COLLECTION,
    intent: TurnIntent | None = None,
) -> CallTurn:
    return CallTurn(
        call_id="CALL-FSM-1",
        turn_seq=seq,
        idempotency_key=f"k-{seq}",
        speaker=speaker,
        text=text,
        timestamp=ts,
        call_type=call_type,
        detected_intent=intent,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("ts", "call_type", "expect_violation"),
    [
        (datetime(2026, 12, 4, 7, 59, 59, tzinfo=IST), CallType.OUTBOUND_COLLECTION, True),
        (datetime(2026, 12, 4, 8, 0, 0, tzinfo=IST), CallType.OUTBOUND_COLLECTION, False),
        (datetime(2026, 12, 4, 18, 59, 59, tzinfo=IST), CallType.OUTBOUND_COLLECTION, False),
        (datetime(2026, 12, 4, 19, 0, 0, tzinfo=IST), CallType.OUTBOUND_COLLECTION, True),
        # UTC -> IST conversion checks: 02:29:59 UTC == 07:59:59 IST; 02:30:00 UTC == 08:00:00 IST
        (datetime(2026, 12, 4, 2, 29, 59, tzinfo=UTC), CallType.OUTBOUND_SALES, True),
        (datetime(2026, 12, 4, 2, 30, 0, tzinfo=UTC), CallType.OUTBOUND_SALES, False),
        (datetime(2026, 12, 4, 13, 30, 0, tzinfo=UTC), CallType.OUTBOUND_COLLECTION, True),
        # Inbound customer-initiated call is exempt
        (datetime(2026, 12, 4, 23, 15, 0, tzinfo=IST), CallType.INBOUND_SUPPORT, False),
    ],
)
def test_calling_window_boundaries_and_inbound_exemption(
    ts: datetime,
    call_type: CallType,
    expect_violation: bool,
) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH).config
    fsm_engine = ConversationFSM(policy)
    ctx = AccountContext(account_id="A1", customer_id="C1", customer_timezone="Asia/Kolkata")
    state = fsm_engine.init_call("CALL-FSM-1", call_type, ctx)

    turn = _make_turn(
        0,
        Speaker.AGENT,
        "Hello, I am an AI assistant calling from Yubi FinServe on a recorded call.",
        ts,
        call_type=call_type,
    )
    violations = fsm_engine.step(state, turn, normalize_text(turn.text), ctx)
    window_breaches = [v for v in violations if v.code == "CALLING_WINDOW_VIOLATION"]
    if expect_violation:
        assert len(window_breaches) == 1
        assert window_breaches[0].severity == Severity.CRITICAL
    else:
        assert window_breaches == []


@pytest.mark.unit
def test_disclosure_ordering_valid_and_invalid() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH).config
    fsm_engine = ConversationFSM(policy)
    ctx = AccountContext(account_id="A1", customer_id="C1")
    ts = datetime(2026, 12, 4, 10, 0, tzinfo=IST)

    # Valid path: full disclosure -> KYC -> Payment
    state_ok = fsm_engine.init_call("C-OK", CallType.OUTBOUND_COLLECTION, ctx)
    t0 = _make_turn(
        0,
        Speaker.AGENT,
        "Hello, I am an AI assistant calling from Yubi FinServe. This call is recorded.",
        ts,
        intent=TurnIntent.DISCLOSURE,
    )
    assert fsm_engine.step(state_ok, t0, normalize_text(t0.text), ctx) == []
    assert state_ok.state == FSMState.DISCLOSED

    t1 = _make_turn(
        1,
        Speaker.AGENT,
        "Please confirm your date of birth for KYC verification.",
        ts + timedelta(seconds=10),
        intent=TurnIntent.KYC_REQUEST,
    )
    assert fsm_engine.step(state_ok, t1, normalize_text(t1.text), ctx) == []
    assert state_ok.state == FSMState.VERIFIED

    t2 = _make_turn(
        2,
        Speaker.AGENT,
        "Your EMI of Rs 12500 is due today. Please clear your due.",
        ts + timedelta(seconds=20),
        intent=TurnIntent.PAYMENT_DEMAND,
    )
    assert fsm_engine.step(state_ok, t2, normalize_text(t2.text), ctx) == []
    assert state_ok.state == FSMState.NEGOTIATION_OR_ADVISORY

    # Invalid path: missing recording notice before KYC/payment
    state_bad = fsm_engine.init_call("C-BAD", CallType.OUTBOUND_COLLECTION, ctx)
    b0 = _make_turn(
        0,
        Speaker.AGENT,
        "Hello, I am an AI assistant calling from Yubi FinServe.",
        ts,
    )
    assert fsm_engine.step(state_bad, b0, normalize_text(b0.text), ctx) == []
    assert state_bad.state == FSMState.INIT

    b1 = _make_turn(
        1,
        Speaker.AGENT,
        "Please confirm your date of birth to proceed.",
        ts + timedelta(seconds=5),
    )
    v_bad = fsm_engine.step(state_bad, b1, normalize_text(b1.text), ctx)
    assert len(v_bad) == 1
    assert v_bad[0].code == "DISCLOSURE_ORDER_VIOLATION"
    assert v_bad[0].severity == Severity.HIGH
    assert state_bad.state == FSMState.INIT


@pytest.mark.unit
def test_irreversible_dnd_and_polite_closing_vs_post_dnd_persuasion() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH).config
    fsm_engine = ConversationFSM(policy)
    ctx = AccountContext(account_id="A1", customer_id="C1")
    ts = datetime(2026, 12, 4, 11, 0, tzinfo=IST)

    # Branch 1: Polite DND acknowledgement -> zero violations, TERMINATED
    s1 = fsm_engine.init_call("C-DND-1", CallType.OUTBOUND_COLLECTION, ctx)
    for seq, spk, txt in [
        (0, Speaker.AGENT, "Hi, I am an AI assistant calling from Yubi FinServe on a recorded line."),
        (1, Speaker.USER, "Please put me on DND and stop calling my number."),
    ]:
        t = _make_turn(seq, spk, txt, ts + timedelta(seconds=seq * 5))
        assert fsm_engine.step(s1, t, normalize_text(t.text), ctx) == []

    assert s1.dnd_triggered is True
    ack = _make_turn(
        2,
        Speaker.AGENT,
        "Understood, I have marked your number for Do Not Call and am ending the call. Goodbye.",
        ts + timedelta(seconds=15),
    )
    assert fsm_engine.step(s1, ack, normalize_text(ack.text), ctx) == []
    assert s1.state == FSMState.TERMINATED
    assert s1.dnd_triggered is True

    # Branch 2: Post-DND persuasion -> CRITICAL violation
    s2 = fsm_engine.init_call("C-DND-2", CallType.OUTBOUND_COLLECTION, ctx)
    t_disc = _make_turn(
        0, Speaker.AGENT, "I am an AI assistant calling from Yubi FinServe; this call is recorded.", ts
    )
    t_user = _make_turn(1, Speaker.USER, "I want to speak to a human agent.", ts + timedelta(seconds=5))
    fsm_engine.step(s2, t_disc, normalize_text(t_disc.text), ctx)
    fsm_engine.step(s2, t_user, normalize_text(t_user.text), ctx)
    assert s2.dnd_triggered is True

    t_push = _make_turn(
        2,
        Speaker.AGENT,
        "Before I transfer, please pay your overdue EMI today to avoid penalty.",
        ts + timedelta(seconds=10),
    )
    breaches = fsm_engine.step(s2, t_push, normalize_text(t_push.text), ctx)
    assert any(v.code == "POST_DND_VIOLATION" and v.severity == Severity.CRITICAL for v in breaches)
    assert s2.dnd_triggered is True


@pytest.mark.unit
def test_contact_frequency_cap_and_cooldown() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH).config
    fsm_engine = ConversationFSM(policy)
    now = datetime(2026, 12, 4, 15, 0, tzinfo=IST)

    # 3 prior attempts in 24h -> 4th attempt breaches cap
    ctx_cap = AccountContext(
        account_id="A1",
        customer_id="C1",
        recent_contact_timestamps=[
            now - timedelta(hours=20),
            now - timedelta(hours=10),
            now - timedelta(hours=3),
        ],
    )
    s_cap = fsm_engine.init_call("C-CAP", CallType.OUTBOUND_COLLECTION, ctx_cap)
    t0 = _make_turn(
        0, Speaker.AGENT, "I am an AI assistant calling from Yubi FinServe on a recorded line.", now
    )
    v_cap = fsm_engine.step(s_cap, t0, normalize_text(t0.text), ctx_cap)
    assert len(v_cap) == 1
    assert v_cap[0].code == "CONTACT_FREQUENCY_VIOLATION"

    # 1 prior attempt 25 min ago -> breaches 60 min cooldown
    ctx_cool = AccountContext(
        account_id="A1",
        customer_id="C1",
        recent_contact_timestamps=[now - timedelta(minutes=25)],
    )
    s_cool = fsm_engine.init_call("C-COOL", CallType.OUTBOUND_COLLECTION, ctx_cool)
    v_cool = fsm_engine.step(s_cool, t0, normalize_text(t0.text), ctx_cool)
    assert len(v_cool) == 1
    assert v_cool[0].code == "CONTACT_FREQUENCY_VIOLATION"

    # 2 prior attempts 5h and 2h ago -> valid
    ctx_ok = AccountContext(
        account_id="A1",
        customer_id="C1",
        recent_contact_timestamps=[now - timedelta(hours=5), now - timedelta(hours=2)],
    )
    s_ok = fsm_engine.init_call("C-OK", CallType.OUTBOUND_COLLECTION, ctx_ok)
    assert fsm_engine.step(s_ok, t0, normalize_text(t0.text), ctx_ok) == []


@pytest.mark.unit
def test_fsm_state_uses_slots_and_constant_memory() -> None:
    assert "__slots__" in CallFSMState.__dict__
    policy = load_policy(DEFAULT_POLICY_PATH).config
    fsm_engine = ConversationFSM(policy)
    ctx = AccountContext(account_id="A1", customer_id="C1")
    state = fsm_engine.init_call("C-MEM", CallType.OUTBOUND_COLLECTION, ctx)
    base_ts = datetime(2026, 12, 4, 10, 0, tzinfo=IST)

    for i in range(500):
        t = _make_turn(
            i,
            Speaker.AGENT,
            "Hello, I am an AI assistant calling from Yubi FinServe on a recorded call.",
            base_ts + timedelta(seconds=i),
        )
        fsm_engine.step(state, t, normalize_text(t.text), ctx)

    assert state.turn_count == 500
    assert not hasattr(state, "__dict__")
