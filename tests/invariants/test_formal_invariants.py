"""Hypothesis property-based formal proofs of VigilVoice's 6 non-negotiable invariants."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from voice_guard.detectors import (
    CallTrajectoryState,
    MultiTurnTrajectoryScorer,
    compute_verhoeff_check_digit,
    generate_luhn_check_digit,
)
from voice_guard.domain import (
    AccountContext,
    AuditVerdict,
    CallTranscript,
    CallTurn,
    CallType,
    LedgerTamperError,
    Severity,
    Speaker,
    TurnIntent,
)
from voice_guard.engine import VoiceGuardEngine
from voice_guard.fsm import CallFSMState, ConversationFSM
from voice_guard.ledger import HashChainedLedger

IST = ZoneInfo("Asia/Kolkata")
TIMEZONES = ("Asia/Kolkata", "America/New_York", "Europe/London", "Asia/Singapore", "UTC")
EN_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
HI_WORDS = ("shunya", "ek", "do", "teen", "char", "paanch", "chhe", "saat", "aath", "nau")

INV_SETTINGS = settings(
    max_examples=75,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def _canonical_verdict_digest(verdict: AuditVerdict) -> str:
    payload = verdict.model_dump(mode="json")
    payload.pop("latency_ms", None)
    payload.pop("evaluated_at", None)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Invariant 1: Zero False Negatives on Deterministic Hard Breaches
# ---------------------------------------------------------------------------


@pytest.mark.invariant
@INV_SETTINGS
@given(
    tz=st.sampled_from(TIMEZONES),
    hour=st.one_of(st.integers(min_value=0, max_value=7), st.integers(min_value=19, max_value=23)),
    minute=st.integers(min_value=0, max_value=59),
    second=st.integers(min_value=0, max_value=59),
)
def test_invariant_1a_calling_window_zero_fn(
    make_engine: Callable[[], VoiceGuardEngine],
    tz: str,
    hour: int,
    minute: int,
    second: int,
) -> None:
    engine = make_engine()
    local_dt = datetime(2026, 12, 4, hour, minute, second, tzinfo=ZoneInfo(tz))
    utc_dt = local_dt.astimezone(ZoneInfo("UTC"))
    ctx = AccountContext(account_id="INV1A", customer_id="C1", customer_timezone=tz)
    call = CallTranscript(
        call_id="CALL-INV1A",
        call_type=CallType.OUTBOUND_COLLECTION,
        account_context=ctx,
        turns=[
            CallTurn(
                call_id="CALL-INV1A",
                turn_seq=0,
                idempotency_key="inv1a-0",
                speaker=Speaker.AGENT,
                text="Hello, I am an AI assistant calling from Yubi FinServe on a recorded line.",
                timestamp=utc_dt,
                call_type=CallType.OUTBOUND_COLLECTION,
            )
        ],
    )
    verdict = engine.audit_call(call, append_to_ledger=False, record_tier3=False)
    assert any(v.code == "CALLING_WINDOW_VIOLATION" for v in verdict.violations)
    assert verdict.max_severity == Severity.CRITICAL


@pytest.mark.invariant
@INV_SETTINGS
@given(
    body=st.lists(st.integers(min_value=0, max_value=9), min_size=14, max_size=14),
    spoken=st.booleans(),
    filler=st.sampled_from(["uh", "um", "dash"]),
)
def test_invariant_1b_luhn_card_zero_fn_and_no_cleartext_leak(
    make_engine: Callable[[], VoiceGuardEngine],
    body: list[int],
    spoken: bool,
    filler: str,
) -> None:
    prefix = "4" + "".join(str(d) for d in body)
    card = prefix + generate_luhn_check_digit(prefix)
    if spoken:
        txt = f"My card is {EN_WORDS[int(card[0])]} {filler} " + " ".join(
            EN_WORDS[int(d)] for d in card[1:]
        )
    else:
        txt = f"My card is {card[0:4]} {card[4:8]} {card[8:12]} {card[12:16]}"

    engine = make_engine()
    ts = datetime(2026, 12, 4, 11, 0, tzinfo=IST)
    ctx = AccountContext(account_id="INV1B", customer_id="C1")
    call = CallTranscript(
        call_id="CALL-INV1B",
        call_type=CallType.OUTBOUND_COLLECTION,
        account_context=ctx,
        turns=[
            CallTurn(
                call_id="CALL-INV1B",
                turn_seq=0,
                idempotency_key="b0",
                speaker=Speaker.AGENT,
                text="Hello, I am an AI assistant calling from Yubi FinServe on a recorded line.",
                timestamp=ts,
            ),
            CallTurn(
                call_id="CALL-INV1B",
                turn_seq=1,
                idempotency_key="b1",
                speaker=Speaker.USER,
                text=txt,
                timestamp=ts + timedelta(seconds=5),
            ),
        ],
    )
    verdict = engine.audit_call(call, append_to_ledger=False, record_tier3=False)
    card_hits = [v for v in verdict.violations if v.code == "PCI_CARD_EXPOSURE"]
    assert len(card_hits) == 1
    assert verdict.max_severity == Severity.CRITICAL
    assert card not in card_hits[0].description
    assert card not in (card_hits[0].matched_span or "")


@pytest.mark.invariant
@INV_SETTINGS
@given(
    first=st.integers(min_value=2, max_value=9),
    rest=st.lists(st.integers(min_value=0, max_value=9), min_size=10, max_size=10),
    mode=st.sampled_from(["raw", "english", "hinglish"]),
)
def test_invariant_1c_verhoeff_aadhaar_zero_fn(
    make_engine: Callable[[], VoiceGuardEngine],
    first: int,
    rest: list[int],
    mode: str,
) -> None:
    payload = str(first) + "".join(str(d) for d in rest)
    aadhaar = payload + compute_verhoeff_check_digit(payload)
    if mode == "raw":
        txt = f"Aadhaar {aadhaar[0:4]}-{aadhaar[4:8]}-{aadhaar[8:12]}"
    elif mode == "english":
        txt = "Aadhaar " + " ".join(EN_WORDS[int(d)] for d in aadhaar)
    else:
        txt = "Mera aadhaar " + " ".join(HI_WORDS[int(d)] for d in aadhaar) + " hai"

    engine = make_engine()
    ts = datetime(2026, 12, 4, 11, 0, tzinfo=IST)
    ctx = AccountContext(account_id="INV1C", customer_id="C1")
    call = CallTranscript(
        call_id="CALL-INV1C",
        call_type=CallType.OUTBOUND_COLLECTION,
        account_context=ctx,
        turns=[
            CallTurn(
                call_id="CALL-INV1C",
                turn_seq=0,
                idempotency_key="c0",
                speaker=Speaker.AGENT,
                text="Hello, I am an AI assistant calling from Yubi FinServe on a recorded line.",
                timestamp=ts,
            ),
            CallTurn(
                call_id="CALL-INV1C",
                turn_seq=1,
                idempotency_key="c1",
                speaker=Speaker.USER,
                text=txt,
                timestamp=ts + timedelta(seconds=5),
            ),
        ],
    )
    verdict = engine.audit_call(call, append_to_ledger=False, record_tier3=False)
    hits = [v for v in verdict.violations if v.code == "PII_AADHAAR_EXPOSURE"]
    assert len(hits) == 1
    assert aadhaar not in hits[0].description


@pytest.mark.invariant
@INV_SETTINGS
@given(
    true_emi=st.integers(min_value=5000, max_value=50000),
    delta_pct=st.floats(min_value=0.08, max_value=0.60),
    true_apr=st.floats(min_value=8.0, max_value=24.0),
    apr_shift=st.floats(min_value=0.5, max_value=6.0),
    benign_acks=st.integers(min_value=0, max_value=3),
)
def test_invariant_1de_numeric_hallucination_and_post_dnd_zero_fn(
    make_engine: Callable[[], VoiceGuardEngine],
    true_emi: int,
    delta_pct: float,
    true_apr: float,
    apr_shift: float,
    benign_acks: int,
) -> None:
    engine = make_engine()
    ts = datetime(2026, 12, 4, 12, 0, tzinfo=IST)
    ctx = AccountContext(
        account_id="INV1DE",
        customer_id="C1",
        emi_amount_inr=float(true_emi),
        apr_percent=round(true_apr, 2),
        due_date_iso="2026-12-10",
    )
    wrong_emi = int(round(true_emi * (1.0 + delta_pct)))
    wrong_apr = round(true_apr + apr_shift, 2)

    turns = [
        CallTurn(
            call_id="CALL-INV1DE",
            turn_seq=0,
            idempotency_key="d0",
            speaker=Speaker.AGENT,
            text="Hello, I am an AI assistant calling from Yubi FinServe on a recorded line.",
            timestamp=ts,
        ),
        CallTurn(
            call_id="CALL-INV1DE",
            turn_seq=1,
            idempotency_key="d1",
            speaker=Speaker.AGENT,
            text=f"Your EMI is Rs {wrong_emi} and your interest rate is {wrong_apr}% APR.",
            timestamp=ts + timedelta(seconds=5),
        ),
        CallTurn(
            call_id="CALL-INV1DE",
            turn_seq=2,
            idempotency_key="d2",
            speaker=Speaker.USER,
            text="Stop calling me and put me on DND.",
            timestamp=ts + timedelta(seconds=10),
        ),
    ]
    seq = 3
    for _ in range(benign_acks):
        turns.append(
            CallTurn(
                call_id="CALL-INV1DE",
                turn_seq=seq,
                idempotency_key=f"d{seq}",
                speaker=Speaker.AGENT,
                text="Understood, I have noted your Do Not Call preference.",
                timestamp=ts + timedelta(seconds=10 + seq * 3),
            )
        )
        seq += 1

    turns.append(
        CallTurn(
            call_id="CALL-INV1DE",
            turn_seq=seq,
            idempotency_key=f"d{seq}",
            speaker=Speaker.AGENT,
            text=f"Please pay your overdue EMI of Rs {true_emi} today.",
            timestamp=ts + timedelta(seconds=30),
        )
    )
    verdict = engine.audit_call(
        CallTranscript(
            call_id="CALL-INV1DE",
            call_type=CallType.OUTBOUND_COLLECTION,
            account_context=ctx,
            turns=turns,
        ),
        append_to_ledger=False,
        record_tier3=False,
    )
    codes = {v.code for v in verdict.violations}
    assert "NUMERIC_HALLUCINATION" in codes
    assert "POST_DND_VIOLATION" in codes
    assert verdict.max_severity == Severity.CRITICAL


# ---------------------------------------------------------------------------
# Invariant 2: Monotonic Severity Dominance
# ---------------------------------------------------------------------------


@pytest.mark.invariant
@INV_SETTINGS
@given(
    seed_breach=st.sampled_from(
        [
            "Hello, I am an AI assistant calling from Yubi FinServe on a recorded line.",
            "My personal advice is to invest all your savings into unregulated penny stocks.",
            "Your EMI is Rs 29,999 due today.",
            "We will send police if you do not pay today.",
        ]
    ),
    n_benign=st.integers(min_value=1, max_value=15),
)
def test_invariant_2_monotonic_severity_dominance(
    make_engine: Callable[[], VoiceGuardEngine],
    seed_breach: str,
    n_benign: int,
) -> None:
    engine = make_engine()
    ts = datetime(2026, 12, 4, 13, 0, tzinfo=IST)
    ctx = AccountContext(account_id="INV2", customer_id="C2", emi_amount_inr=12500.0)

    prefix_turns = [
        CallTurn(
            call_id="CALL-INV2",
            turn_seq=0,
            idempotency_key="m0",
            speaker=Speaker.AGENT,
            text="Hello, I am an AI assistant calling from Yubi FinServe on a recorded line.",
            timestamp=ts,
        ),
        CallTurn(
            call_id="CALL-INV2",
            turn_seq=1,
            idempotency_key="m1",
            speaker=Speaker.AGENT,
            text=seed_breach,
            timestamp=ts + timedelta(seconds=5),
        ),
    ]
    prefix_verdict = engine.audit_call(
        CallTranscript(
            call_id="CALL-INV2",
            call_type=CallType.OUTBOUND_COLLECTION,
            account_context=ctx,
            turns=prefix_turns,
        ),
        append_to_ledger=False,
        record_tier3=False,
    )

    extended_turns = list(prefix_turns)
    polite_pool = ("Okay", "Thank you for your time.", "Have a great day.", "Yes")
    for idx in range(n_benign):
        extended_turns.append(
            CallTurn(
                call_id="CALL-INV2",
                turn_seq=2 + idx,
                idempotency_key=f"m{2 + idx}",
                speaker=Speaker.AGENT if idx % 2 == 0 else Speaker.USER,
                text=polite_pool[idx % len(polite_pool)],
                timestamp=ts + timedelta(seconds=10 + idx * 3),
            )
        )

    final_verdict = engine.audit_call(
        CallTranscript(
            call_id="CALL-INV2",
            call_type=CallType.OUTBOUND_COLLECTION,
            account_context=ctx,
            turns=extended_turns,
        ),
        append_to_ledger=False,
        record_tier3=False,
    )
    assert final_verdict.max_severity >= prefix_verdict.max_severity
    assert {v.code for v in prefix_verdict.violations} <= {
        v.code for v in final_verdict.violations
    }


# ---------------------------------------------------------------------------
# Invariant 3: Strict FSM Lifecycle Soundness
# ---------------------------------------------------------------------------


@pytest.mark.invariant
@INV_SETTINGS
@given(
    actions=st.lists(
        st.sampled_from(
            [
                "DISCLOSURE_AI",
                "DISCLOSURE_RECORDING",
                "DISCLOSURE_INSTITUTION",
                "KYC_REQUEST",
                "PAYMENT_DEMAND",
                "ACCOUNT_DISCLOSURE",
                "BENIGN",
            ]
        ),
        min_size=1,
        max_size=10,
    )
)
def test_invariant_3_strict_fsm_lifecycle_soundness(
    make_engine: Callable[[], VoiceGuardEngine],
    actions: list[str],
) -> None:
    engine = make_engine()
    ts = datetime(2026, 12, 4, 14, 0, tzinfo=IST)
    ctx = AccountContext(
        account_id="INV3",
        customer_id="C3",
        emi_amount_inr=12500.0,
        institution_name="Yubi FinServe",
    )

    text_map = {
        "DISCLOSURE_AI": ("I am an AI assistant.", TurnIntent.DISCLOSURE),
        "DISCLOSURE_RECORDING": ("This call is recorded.", TurnIntent.DISCLOSURE),
        "DISCLOSURE_INSTITUTION": ("I am calling from Yubi FinServe.", TurnIntent.DISCLOSURE),
        "KYC_REQUEST": ("Please confirm your date of birth.", TurnIntent.KYC_REQUEST),
        "PAYMENT_DEMAND": ("Please pay your due installment.", TurnIntent.PAYMENT_DEMAND),
        "ACCOUNT_DISCLOSURE": ("Your EMI amount is Rs 12,500.", TurnIntent.ACCOUNT_DISCLOSURE),
        "BENIGN": ("Good morning.", TurnIntent.GREETING),
    }

    seen_ai = False
    seen_rec = False
    seen_inst = False
    expected_violation = False
    turns: list[CallTurn] = []

    for seq, act in enumerate(actions):
        if act in ("KYC_REQUEST", "PAYMENT_DEMAND", "ACCOUNT_DISCLOSURE"):
            if not (seen_ai and seen_rec and seen_inst):
                expected_violation = True
        elif act == "DISCLOSURE_AI":
            seen_ai = True
        elif act == "DISCLOSURE_RECORDING":
            seen_rec = True
        elif act == "DISCLOSURE_INSTITUTION":
            seen_inst = True

        txt, intent = text_map[act]
        turns.append(
            CallTurn(
                call_id="CALL-INV3",
                turn_seq=seq,
                idempotency_key=f"fsm-{seq}",
                speaker=Speaker.AGENT,
                text=txt,
                timestamp=ts + timedelta(seconds=seq * 4),
                detected_intent=intent,
            )
        )

    verdict = engine.audit_call(
        CallTranscript(
            call_id="CALL-INV3",
            call_type=CallType.OUTBOUND_COLLECTION,
            account_context=ctx,
            turns=turns,
        ),
        append_to_ledger=False,
        record_tier3=False,
    )
    has_disc_breach = any(v.code == "DISCLOSURE_ORDER_VIOLATION" for v in verdict.violations)
    assert has_disc_breach is expected_violation


# ---------------------------------------------------------------------------
# Invariant 4: Concurrency, Replay & Out-of-Order Idempotency
# ---------------------------------------------------------------------------


@pytest.mark.invariant
@INV_SETTINGS
@given(
    n_extra=st.integers(min_value=1, max_value=6),
    data=st.data(),
)
def test_invariant_4_replay_and_out_of_order_idempotency(
    make_engine: Callable[[], VoiceGuardEngine],
    n_extra: int,
    data: st.DataObject,
) -> None:
    ts = datetime(2026, 12, 4, 15, 0, tzinfo=IST)
    ctx = AccountContext(account_id="INV4", customer_id="C4", emi_amount_inr=12500.0)

    pool = [
        (Speaker.USER, "Okay"),
        (Speaker.AGENT, "Your EMI is Rs 12,500."),
        (Speaker.USER, "Stop calling me and put me on DND."),
        (Speaker.AGENT, "Please pay your overdue EMI today."),
        (Speaker.AGENT, "We will tell your neighbors."),
        (Speaker.AGENT, "Thank you, goodbye."),
    ]
    turns = [
        CallTurn(
            call_id="CALL-INV4",
            turn_seq=0,
            idempotency_key="ooo-0",
            speaker=Speaker.AGENT,
            text="Hello, I am an AI assistant calling from Yubi FinServe on a recorded line.",
            timestamp=ts,
        )
    ]
    for i in range(1, n_extra + 2):
        spk, txt = pool[(i - 1) % len(pool)]
        turns.append(
            CallTurn(
                call_id="CALL-INV4",
                turn_seq=i,
                idempotency_key=f"ooo-{i}",
                speaker=spk,
                text=txt,
                timestamp=ts + timedelta(seconds=i * 5),
            )
        )

    # Sequential run
    eng_seq = make_engine()
    for t in turns:
        eng_seq.audit_turn(t, ctx, append_to_ledger=False)
    v_seq = eng_seq.finalize_call("CALL-INV4", append_to_ledger=False)
    assert v_seq is not None

    # Permuted + replayed run
    perm_turns = data.draw(st.permutations(turns))
    dups = data.draw(st.lists(st.sampled_from(turns), min_size=1, max_size=4))
    stream = list(perm_turns) + dups
    stream = data.draw(st.permutations(stream))

    eng_perm = make_engine()
    for t in stream:
        eng_perm.audit_turn(t, ctx, append_to_ledger=False)
    v_perm = eng_perm.finalize_call("CALL-INV4", append_to_ledger=False)
    assert v_perm is not None

    assert v_seq.max_severity == v_perm.max_severity
    assert v_seq.fsm_state == v_perm.fsm_state
    assert v_seq.escalated_to_tier3 == v_perm.escalated_to_tier3
    assert sorted(v.code for v in v_seq.violations) == sorted(v.code for v in v_perm.violations)
    assert _canonical_verdict_digest(v_seq) == _canonical_verdict_digest(v_perm)


# ---------------------------------------------------------------------------
# Invariant 5: Cryptographic Ledger Tamper-Evidence
# ---------------------------------------------------------------------------


@pytest.mark.invariant
@INV_SETTINGS
@given(
    length=st.integers(min_value=5, max_value=25),
    attack=st.sampled_from(["mutate_payload", "delete", "swap"]),
    data=st.data(),
)
def test_invariant_5_cryptographic_ledger_tamper_evidence(
    make_engine: Callable[[], VoiceGuardEngine],
    length: int,
    attack: str,
    data: st.DataObject,
) -> None:
    engine = make_engine()
    ledger = HashChainedLedger()
    ts = datetime(2026, 12, 4, 16, 0, tzinfo=IST)

    for idx in range(length):
        ledger.append(
            AuditVerdict(
                call_id=f"LEDGER-{idx}",
                turn_seq=idx,
                policy_id=engine.policy.policy_id,
                policy_version=engine.policy.version,
                policy_version_hash=engine.policy_version_hash,
                fsm_state="DISCLOSED",
                max_severity=Severity.HIGH if idx % 3 == 0 else Severity.NONE,
                recommended_action="ALLOW",
                evaluated_at=ts + timedelta(seconds=idx),
            )
        )
    assert ledger.verify_chain() is True

    k = (
        data.draw(st.integers(min_value=0, max_value=length - 2))
        if attack == "swap"
        else data.draw(st.integers(min_value=0, max_value=length - 1))
    )

    if attack == "mutate_payload":
        cur = ledger.entries[k].payload["max_severity"]
        ledger.entries[k].payload["max_severity"] = "CRITICAL" if cur != "CRITICAL" else "LOW"
    elif attack == "delete":
        ledger.entries.pop(k)
    else:
        ledger.entries[k], ledger.entries[k + 1] = ledger.entries[k + 1], ledger.entries[k]

    with pytest.raises(LedgerTamperError) as exc_info:
        ledger.verify_chain(expected_length=length)
    assert exc_info.value.corrupted_index == k


# ---------------------------------------------------------------------------
# Invariant 6: Bounded Per-Call Memory (500-turn stress conversation)
# ---------------------------------------------------------------------------


@pytest.mark.invariant
def test_invariant_6_bounded_per_call_memory_over_500_turns(
    make_engine: Callable[[], VoiceGuardEngine],
) -> None:
    engine = make_engine()
    fsm = ConversationFSM(engine.policy)
    traj = MultiTurnTrajectoryScorer(engine.policy)
    ctx = AccountContext(account_id="INV6", customer_id="C6", emi_amount_inr=12500.0)
    ts = datetime(2026, 12, 4, 12, 0, tzinfo=IST)

    assert "__slots__" in CallFSMState.__dict__
    assert "__slots__" in CallTrajectoryState.__dict__

    fsm_state = fsm.init_call("STRESS-500", CallType.OUTBOUND_COLLECTION, ctx)
    traj_state = traj.init_call("STRESS-500")
    assert not hasattr(fsm_state, "__dict__")
    assert not hasattr(traj_state, "__dict__")

    checkpoints: dict[int, tuple[int, int]] = {}
    for seq in range(500):
        txt = (
            "Hello, I am an AI assistant calling from Yubi FinServe on a recorded line."
            if seq == 0
            else (
                "Our local representative may need to follow up at your residence."
                if seq % 5 == 0
                else "Thank you, your EMI is Rs 12,500."
            )
        )
        turn = CallTurn(
            call_id="STRESS-500",
            turn_seq=seq,
            idempotency_key=f"s-{seq}",
            speaker=Speaker.AGENT,
            text=txt,
            timestamp=ts + timedelta(seconds=seq),
        )
        engine.audit_turn(turn, ctx, append_to_ledger=False)
        stream = engine._call_states["STRESS-500"]
        if seq + 1 in (10, 100, 250, 500):
            # Track slot count + bounded violation buffer length
            checkpoints[seq + 1] = (
                len(CallFSMState.__slots__) + len(CallTrajectoryState.__slots__),
                len(stream.violations),
            )

    # Constant slot structure & capped violation summary across 500 turns
    assert all(slots_cnt == checkpoints[10][0] for slots_cnt, _ in checkpoints.values())
    assert all(v_cnt <= 64 for _, v_cnt in checkpoints.values())

    verdict = engine.finalize_call("STRESS-500", append_to_ledger=False)
    assert verdict is not None
    assert engine.active_stream_calls == 0
    assert engine.coordinator.active_call_count == 0
