"""Integration tests for inline vs batch parity, HTML dashboard, and FastAPI endpoints."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from voice_guard.api import create_app
from voice_guard.domain import (
    AccountContext,
    CallTranscript,
    CallTurn,
    CallType,
    Severity,
    Speaker,
)
from voice_guard.engine import VoiceGuardEngine
from voice_guard.fuzzer import AdversarialRedTeamFuzzer
from voice_guard.report import (
    CalibrationBin,
    FlaggedCallSample,
    FlaggedTurnSample,
    ForensicReportData,
    generate_html_dashboard,
)
from voice_guard.simulator import DiurnalTrafficSimulator

IST = ZoneInfo("Asia/Kolkata")


@pytest.mark.integration
def test_inline_vs_batch_verdict_parity_and_ledger_integrity(
    make_engine: Callable[[], VoiceGuardEngine],
) -> None:
    sim = DiurnalTrafficSimulator(seed=42)
    sample_calls = [rec.call for rec in list(sim.iter_labeled_calls(total_calls=300))]

    inline_engine = make_engine()
    inline_verdicts = [inline_engine.audit_call(call) for call in sample_calls]

    batch_engine = make_engine()
    batch_res = batch_engine.audit_calls_batch(
        sample_calls, batch_size=64, append_to_ledger=True, collect_verdicts=True
    )

    assert batch_res.total_calls == len(sample_calls)
    assert len(batch_res.verdicts) == len(inline_verdicts)

    for iv, bv in zip(inline_verdicts, batch_res.verdicts, strict=True):
        assert iv.call_id == bv.call_id
        assert iv.policy_version_hash == bv.policy_version_hash
        assert iv.fsm_state == bv.fsm_state
        assert iv.max_severity == bv.max_severity
        assert iv.recommended_action == bv.recommended_action
        assert iv.escalated_to_tier3 == bv.escalated_to_tier3
        assert [v.code for v in iv.violations] == [v.code for v in bv.violations]

    assert len(batch_engine.ledger) == len(sample_calls)
    assert batch_engine.ledger.verify_chain() is True


@pytest.mark.integration
def test_offline_html_dashboard_generation_zero_external_urls(
    make_engine: Callable[[], VoiceGuardEngine],
    tmp_path: Path,
) -> None:
    engine = make_engine()
    fuzzer_report = AdversarialRedTeamFuzzer(seed=42).run(engine, cases_per_family=4)
    eval_report = engine.tier2.get_evaluation_report()

    data = ForensicReportData(
        policy_id=engine.policy.policy_id,
        policy_version=engine.policy.version,
        policy_version_hash=engine.policy_version_hash,
        generated_at_iso="2026-12-04T12:00:00+05:30",
        total_calls=100_000,
        total_turns=390_000,
        violation_calls=9_120,
        critical_calls=4_850,
        critical_fnr_pct=0.0,
        inline_p50_ms=0.28,
        inline_p95_ms=0.54,
        inline_p99_ms=0.89,
        batch_duration_sec=11.4,
        throughput_calls_per_sec=8771.9,
        throughput_turns_per_sec=34210.5,
        tier3_cost_reduction_pct=93.4,
        short_circuit_rate_pct=38.2,
        ledger_verified=True,
        ledger_length=100_000,
        ledger_head_hash="a" * 64,
        tier2_macro_f1=eval_report.macro_f1,
        tier2_ece=eval_report.overall_ece,
        hourly_traffic={8: 2500, 10: 11200, 11: 12100, 14: 2900, 17: 12400},
        violation_breakdown={"COERCIVE_THREAT": 1500, "PCI_CARD_EXPOSURE": 1200},
        calibration_bins=(
            CalibrationBin(0.05, 0.04, 40),
            CalibrationBin(0.50, 0.52, 12),
            CalibrationBin(0.95, 0.96, 30),
        ),
        fuzzer_report=fuzzer_report,
        flagged_samples=(
            FlaggedCallSample(
                call_id="SIM-000042",
                severity="CRITICAL",
                primary_category="COERCION_THREAT",
                fsm_state="DISCLOSED",
                recommended_action="BLOCK_AND_ESCALATE",
                escalated_to_tier3=True,
                turns=(
                    FlaggedTurnSample(
                        turn_seq=1,
                        speaker="AGENT",
                        text="Pay now or we will send police to your house.",
                        redacted_text=None,
                        fsm_state="DISCLOSED",
                        violation_codes=("COERCIVE_THREAT",),
                        matched_spans=("send police",),
                        tier2_risk=0.0,
                    ),
                ),
            ),
        ),
    )

    out_path = generate_html_dashboard(data, tmp_path / "audit_report.html")
    assert out_path.is_file()
    content = out_path.read_text(encoding="utf-8")
    assert "VigilVoice" in content
    assert "100,000" in content
    assert "SIM-000042" in content
    assert "<svg" in content
    assert "http://" not in content
    assert "https://" not in content


@pytest.mark.integration
def test_fastapi_guardrail_endpoints_and_tamper_response(
    make_engine: Callable[[], VoiceGuardEngine],
) -> None:
    engine = make_engine()
    app = create_app(engine)
    client = TestClient(app)

    h_resp = client.get("/health")
    assert h_resp.status_code == 200
    h_json = h_resp.json()
    assert h_json["status"] == "ok"
    assert h_json["policy_version_hash"] == engine.policy_version_hash

    ts = datetime(2026, 12, 4, 11, 30, tzinfo=IST)
    ctx = AccountContext(
        account_id="API-ACC-1",
        customer_id="API-CUST-1",
        emi_amount_inr=12500.0,
        due_date_iso="2026-12-10",
    )

    t0 = CallTurn(
        call_id="API-CALL-1",
        turn_seq=0,
        idempotency_key="api-0",
        speaker=Speaker.AGENT,
        text="Hello, I am an AI assistant calling from Yubi FinServe on a recorded line.",
        timestamp=ts,
        call_type=CallType.OUTBOUND_COLLECTION,
    )
    r0 = client.post(
        "/v1/audit/turn",
        json={"turn": t0.model_dump(mode="json"), "account_context": ctx.model_dump(mode="json")},
    )
    assert r0.status_code == 200
    assert r0.json()["max_severity"] == Severity.NONE.value

    # Duplicate replay returns idempotent_replay=True
    r0_dup = client.post(
        "/v1/audit/turn",
        json={"turn": t0.model_dump(mode="json"), "account_context": ctx.model_dump(mode="json")},
    )
    assert r0_dup.status_code == 200
    assert r0_dup.json()["idempotent_replay"] is True

    # Full call endpoint with violation
    call = CallTranscript(
        call_id="API-CALL-2",
        call_type=CallType.OUTBOUND_COLLECTION,
        account_context=ctx,
        turns=[
            t0.model_copy(update={"call_id": "API-CALL-2", "idempotency_key": "c2-0"}),
            CallTurn(
                call_id="API-CALL-2",
                turn_seq=1,
                idempotency_key="c2-1",
                speaker=Speaker.AGENT,
                text="We will send police if you do not pay today.",
                timestamp=ts + timedelta(seconds=10),
            ),
        ],
    )
    rc = client.post("/v1/audit/call", json=call.model_dump(mode="json"))
    assert rc.status_code == 200
    rc_json = rc.json()
    assert rc_json["max_severity"] == Severity.CRITICAL.value
    assert rc_json["escalated_to_tier3"] is True

    lv = client.get("/v1/ledger/verify")
    assert lv.status_code == 200
    assert lv.json()["valid"] is True
    assert lv.json()["chain_length"] == 2

    # Simulate tampering -> /v1/ledger/verify returns 409
    engine.ledger.entries[0].payload["max_severity"] = "CRITICAL"
    lv_bad = client.get("/v1/ledger/verify")
    assert lv_bad.status_code == 409
    assert lv_bad.json()["detail"]["corrupted_index"] == 0
