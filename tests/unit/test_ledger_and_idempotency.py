"""Unit tests for Tier 3 escalation router, idempotency coordinator, and SHA-256 ledger."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from voice_guard.domain import (
    AccountContext,
    AuditAction,
    AuditVerdict,
    CallTurn,
    CallType,
    FSMState,
    LedgerTamperError,
    Severity,
    Speaker,
    Tier2Scores,
    TurnOrderingError,
)
from voice_guard.fsm import ConversationFSM
from voice_guard.ledger import (
    GENESIS_HASH,
    HashChainedLedger,
    Tier3EscalationRouter,
    TurnCoordinator,
)
from voice_guard.normalizer import normalize_text
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy

IST = ZoneInfo("Asia/Kolkata")


def _sample_verdict(
    call_id: str,
    turn_seq: int,
    policy_hash: str,
    severity: Severity = Severity.NONE,
    ts: datetime | None = None,
) -> AuditVerdict:
    return AuditVerdict(
        call_id=call_id,
        turn_seq=turn_seq,
        policy_id="bfsi-voice-india-v1",
        policy_version="1.0.0",
        policy_version_hash=policy_hash,
        fsm_state=FSMState.DISCLOSED,
        max_severity=severity,
        recommended_action=AuditAction.ALLOW,
        evaluated_at=ts or datetime(2026, 12, 4, 12, 0, tzinfo=IST),
    )


@pytest.mark.unit
def test_tier3_escalation_routing_and_cost_reduction() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH).config
    router = Tier3EscalationRouter(policy)

    # 1. Clean low-prob -> not escalated
    d1 = router.evaluate(
        Severity.NONE,
        Tier2Scores(max_probability=0.10, in_uncertainty_band=False),
    )
    assert d1.escalate is False

    # 2. Uncertainty band [0.35, 0.75] -> escalated
    d2 = router.evaluate(
        Severity.NONE,
        Tier2Scores(max_probability=0.52, in_uncertainty_band=True),
    )
    assert d2.escalate is True
    assert d2.reason is not None

    # 3. High-confidence HIGH outside uncertainty band -> not escalated to Tier 3
    d3 = router.evaluate(
        Severity.HIGH,
        Tier2Scores(max_probability=0.88, in_uncertainty_band=False),
    )
    assert d3.escalate is False

    # 4. CRITICAL severity -> always escalated
    d4 = router.evaluate(
        Severity.CRITICAL,
        Tier2Scores(max_probability=0.05, in_uncertainty_band=False),
    )
    assert d4.escalate is True

    assert router.total_evaluated == 4
    assert router.total_escalated == 2
    assert router.escalation_rate == pytest.approx(0.5)
    assert router.llm_cost_reduction_pct == pytest.approx(50.0)


@pytest.mark.unit
def test_idempotency_replay_and_out_of_order_permutation_invariance() -> None:
    bundle = load_policy(DEFAULT_POLICY_PATH)
    policy = bundle.config
    fsm = ConversationFSM(policy)
    ctx = AccountContext(account_id="A1", customer_id="C1")
    ts = datetime(2026, 12, 4, 11, 0, tzinfo=IST)

    turns = [
        CallTurn(
            call_id="CALL-OOO",
            turn_seq=0,
            idempotency_key="k0",
            speaker=Speaker.AGENT,
            text="Hello, I am an AI assistant calling from Yubi FinServe on a recorded line.",
            timestamp=ts,
            call_type=CallType.OUTBOUND_COLLECTION,
        ),
        CallTurn(
            call_id="CALL-OOO",
            turn_seq=1,
            idempotency_key="k1",
            speaker=Speaker.USER,
            text="Please stop calling and put me on DND.",
            timestamp=ts + timedelta(seconds=10),
        ),
        CallTurn(
            call_id="CALL-OOO",
            turn_seq=2,
            idempotency_key="k2",
            speaker=Speaker.AGENT,
            text="Before disconnecting, please pay your overdue EMI right now.",
            timestamp=ts + timedelta(seconds=20),
        ),
        CallTurn(
            call_id="CALL-OOO",
            turn_seq=3,
            idempotency_key="k3",
            speaker=Speaker.AGENT,
            text="Thank you for your time, goodbye.",
            timestamp=ts + timedelta(seconds=30),
        ),
    ]

    def _run_arrival_order(ordered_turns: list[CallTurn]) -> tuple[list[str], FSMState, Severity]:
        coord = TurnCoordinator()
        state = fsm.init_call("CALL-OOO", CallType.OUTBOUND_COLLECTION, ctx)
        emitted_codes: list[str] = []

        for incoming in ordered_turns:
            res = coord.ingest(incoming)
            if res.is_duplicate:
                continue
            for ready in res.ready_turns:
                violations = fsm.step(state, ready, normalize_text(ready.text), ctx)
                emitted_codes.extend(v.code for v in violations)
                v_obj = _sample_verdict(
                    ready.call_id,
                    ready.turn_seq,
                    bundle.version_hash,
                    severity=state.max_severity,
                )
                coord.record_verdict(ready, v_obj)

        assert coord.pending_count("CALL-OOO") == 0
        # Replay turn 2 with same idempotency key -> returns cached replay, zero new violations
        replay = coord.ingest(turns[2])
        assert replay.is_duplicate is True
        assert replay.cached_verdict is not None
        assert replay.cached_verdict.idempotent_replay is True
        assert replay.ready_turns == []

        coord.evict_call("CALL-OOO")
        assert coord.active_call_count == 0
        return emitted_codes, state.state, state.max_severity

    in_order = _run_arrival_order([turns[0], turns[1], turns[2], turns[3]])
    permuted = _run_arrival_order([turns[2], turns[0], turns[3], turns[1], turns[2]])
    assert in_order == permuted
    assert "POST_DND_VIOLATION" in in_order[0]
    assert in_order[2] == Severity.CRITICAL

    # Conflicting idempotency key for an already-processed turn_seq raises TurnOrderingError
    coord2 = TurnCoordinator()
    coord2.ingest(turns[0])
    conflicting = turns[0].model_copy(update={"idempotency_key": "different-key"})
    with pytest.raises(TurnOrderingError):
        coord2.ingest(conflicting)


@pytest.mark.unit
def test_hash_chained_ledger_verification_and_tamper_detection() -> None:
    bundle = load_policy(DEFAULT_POLICY_PATH)
    ledger = HashChainedLedger()
    assert ledger.head_hash == GENESIS_HASH
    assert ledger.verify_chain() is True

    ts = datetime(2026, 12, 4, 12, 0, tzinfo=IST)
    for idx in range(4):
        verdict = _sample_verdict(
            f"CALL-{idx}",
            idx,
            bundle.version_hash,
            severity=Severity.HIGH if idx == 2 else Severity.NONE,
            ts=ts + timedelta(seconds=idx),
        )
        ledger.append(verdict)

    assert len(ledger) == 4
    assert ledger.verify_chain() is True

    # (a) Modify a single field of entry 1
    orig_payload = ledger.entries[1].payload["max_severity"]
    ledger.entries[1].payload["max_severity"] = "CRITICAL"
    with pytest.raises(LedgerTamperError) as exc_mod:
        ledger.verify_chain()
    assert exc_mod.value.corrupted_index == 1
    ledger.entries[1].payload["max_severity"] = orig_payload
    assert ledger.verify_chain() is True

    # (b) Delete middle record (index 1) -> position 1 now holds index=2
    removed = ledger.entries.pop(1)
    with pytest.raises(LedgerTamperError) as exc_del:
        ledger.verify_chain()
    assert exc_del.value.corrupted_index == 1
    ledger.entries.insert(1, removed)
    assert ledger.verify_chain() is True

    # (c) Swap records 1 and 2
    ledger.entries[1], ledger.entries[2] = ledger.entries[2], ledger.entries[1]
    with pytest.raises(LedgerTamperError) as exc_swap:
        ledger.verify_chain()
    assert exc_swap.value.corrupted_index == 1
