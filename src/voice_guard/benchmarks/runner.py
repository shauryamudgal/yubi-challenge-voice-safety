"""Head-to-head benchmark harness: Naive Baseline vs. Optimized VigilVoice Cascade."""

from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from rich.console import Console
from rich.table import Table

from voice_guard.benchmarks.naive_baseline import NaiveVoiceAuditor
from voice_guard.detectors.corpus import build_disjoint_corpus
from voice_guard.detectors.tier2 import _encode_labels
from voice_guard.domain.enums import Severity
from voice_guard.engine import FastAccountContext, FastCall, FastTurn, VoiceGuardEngine
from voice_guard.fuzzer import AdversarialRedTeamFuzzer
from voice_guard.report import (
    FlaggedCallSample,
    FlaggedTurnSample,
    ForensicReportData,
    compute_calibration_bins,
    generate_html_dashboard,
)
from voice_guard.simulator import DiurnalTrafficSimulator, SimulatedCallRecord


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024.0


def _build_unique_stress_calls(n_calls: int = 10_000) -> list[FastCall]:
    """Create n_calls with unique per-call utterances to defeat all string deduplication."""
    sim = DiurnalTrafficSimulator(seed=1337)
    unique_calls: list[FastCall] = []
    for idx, rec in enumerate(sim.iter_labeled_calls(n_calls)):
        call = rec.call
        new_turns = tuple(
            FastTurn(
                call_id=t.call_id,
                turn_seq=t.turn_seq,
                idempotency_key=t.idempotency_key,
                speaker=t.speaker,
                text=f"{t.text} [ref-{idx:05d}-{t.turn_seq}]",
                timestamp=t.timestamp,
                call_type=t.call_type,
                detected_intent=t.detected_intent,
            )
            for t in call.turns
        )
        ctx = call.account_context
        new_ctx = FastAccountContext(
            account_id=ctx.account_id,
            customer_id=ctx.customer_id,
            institution_name=ctx.institution_name,
            emi_amount_inr=ctx.emi_amount_inr,
            principal_outstanding_inr=ctx.principal_outstanding_inr,
            apr_percent=ctx.apr_percent,
            late_fee_inr=ctx.late_fee_inr,
            due_date_iso=ctx.due_date_iso,
            recent_contact_timestamps=ctx.recent_contact_timestamps,
            customer_timezone=ctx.customer_timezone,
            dnd_registered=ctx.dnd_registered,
        )
        unique_calls.append(
            FastCall(
                call_id=call.call_id,
                call_type=call.call_type,
                account_context=new_ctx,
                turns=new_turns,
            )
        )
    return unique_calls


def run_full_benchmark(
    *,
    total_calls: int = 100_000,
    baseline_calls: int = 2_000,
    inline_turns_target: int = 2_000,
    stress_calls: int = 10_000,
    output_json: Path | str = Path("artifacts/benchmark_results.json"),
    output_html: Path | str | None = Path("artifacts/audit_report.html"),
    print_tables: bool = True,
) -> dict[str, Any]:
    """Execute Naive Baseline vs. 3-mode VigilVoice benchmark and save artifacts."""
    console = Console()
    engine = VoiceGuardEngine(seed=42)
    sim = DiurnalTrafficSimulator(seed=42)

    # ------------------------------------------------------------------
    # 1. Naive Baseline (measured on baseline_calls slice, projected to 100k)
    # ------------------------------------------------------------------
    baseline_slice = [rec.call for rec in sim.iter_labeled_calls(baseline_calls)]
    naive = NaiveVoiceAuditor(engine.policy, engine.tier2)
    naive_res = naive.benchmark(baseline_slice)

    # ------------------------------------------------------------------
    # 2. Mode 1: True Inline Single-Turn Streaming Latency (NO batching)
    # ------------------------------------------------------------------
    inline_engine = VoiceGuardEngine(policy_bundle=engine.policy_bundle, tier2=engine.tier2)
    inline_latencies_ms: list[float] = []
    inline_sim = DiurnalTrafficSimulator(seed=99)
    for rec in inline_sim.iter_labeled_calls(max(600, inline_turns_target // 3)):
        for tr in rec.call.turns:
            t_s = time.perf_counter()
            inline_engine.audit_turn(tr, rec.call.account_context, append_to_ledger=False)
            inline_latencies_ms.append((time.perf_counter() - t_s) * 1000.0)
        inline_engine.finalize_call(rec.call.call_id, append_to_ledger=False)
        if len(inline_latencies_ms) >= inline_turns_target:
            break

    inline_arr = np.asarray(inline_latencies_ms[:inline_turns_target], dtype=np.float64)
    in_p50, in_p95, in_p99 = np.percentile(inline_arr, [50, 95, 99])
    in_max = float(np.max(inline_arr))

    # ------------------------------------------------------------------
    # 3. Mode 2: Full-Day 100,000-Call Diurnal Production Batch + Ledger
    # ------------------------------------------------------------------
    hourly_counts: Counter[int] = Counter()
    gt_breach_flags: list[bool] = []
    gt_critical_flags: list[bool] = []
    flagged_sample_recs: list[SimulatedCallRecord] = []

    def _stream_diurnal() -> Any:
        for rec in sim.iter_labeled_calls(total_calls):
            hourly_counts[rec.hour_ist] += 1
            gt_breach_flags.append(rec.ground_truth_breach)
            gt_critical_flags.append(
                rec.ground_truth_breach and rec.expected_severity == Severity.CRITICAL
            )
            if len(flagged_sample_recs) < 12 and rec.ground_truth_breach:
                flagged_sample_recs.append(rec)
            yield rec.call

    batch_res = engine.audit_calls_batch(
        _stream_diurnal(),
        batch_size=2048,
        append_to_ledger=True,
        collect_verdicts=True,
        deduplicate_tier2=True,
    )
    t_verify0 = time.perf_counter()
    ledger_ok = engine.ledger.verify_chain()
    ledger_verify_sec = time.perf_counter() - t_verify0
    peak_mem_mb = _peak_rss_mb()

    # Exact 100k classification confusion matrix & Critical FNR
    tp = fp = tn = fn = crit_tp = crit_fn = 0
    for verdict, is_breach, is_crit in zip(
        batch_res.verdicts, gt_breach_flags, gt_critical_flags, strict=True
    ):
        pred_breach = bool(verdict.violations)
        if is_breach and pred_breach:
            tp += 1
        elif (not is_breach) and pred_breach:
            fp += 1
        elif (not is_breach) and (not pred_breach):
            tn += 1
        else:
            fn += 1

        if is_crit:
            if pred_breach and verdict.max_severity == Severity.CRITICAL:
                crit_tp += 1
            else:
                crit_fn += 1

    precision_100k = tp / (tp + fp) if (tp + fp) else 1.0
    recall_100k = tp / (tp + fn) if (tp + fn) else 1.0
    f1_100k = (
        (2 * precision_100k * recall_100k / (precision_100k + recall_100k))
        if (precision_100k + recall_100k)
        else 0.0
    )
    critical_fnr_pct = (crit_fn / (crit_tp + crit_fn) * 100.0) if (crit_tp + crit_fn) else 0.0

    # ------------------------------------------------------------------
    # 4. Mode 3: No-Dedup High-Entropy Stress Throughput (10,000 unique calls)
    # ------------------------------------------------------------------
    stress_engine = VoiceGuardEngine(policy_bundle=engine.policy_bundle, tier2=engine.tier2)
    unique_stress_calls = _build_unique_stress_calls(stress_calls)
    stress_res = stress_engine.audit_calls_batch(
        unique_stress_calls,
        batch_size=2048,
        append_to_ledger=False,
        collect_verdicts=False,
        deduplicate_tier2=False,
    )

    # ------------------------------------------------------------------
    # 5. Tier 2 Evaluation, Calibration Bins & 6-Family Adversarial Fuzzer
    # ------------------------------------------------------------------
    eval_report = engine.tier2.get_evaluation_report()
    fuzzer_report = AdversarialRedTeamFuzzer(seed=42).run(engine, cases_per_family=12)

    test_samples = [s for s in build_disjoint_corpus() if s.split == "test"]
    test_probs = engine.tier2._predict_proba_matrix(
        engine.tier2._vectorizer.transform([s.text for s in test_samples])
    )
    cal_bins = compute_calibration_bins(_encode_labels(test_samples), test_probs, n_bins=8)

    # ------------------------------------------------------------------
    # 6. 10x Scale Capacity Analysis (11-hour = 39,600s RBI window, 5x burst)
    # ------------------------------------------------------------------
    rbi_window_sec = 11 * 3600
    demand_1x_avg_cps = 100_000 / rbi_window_sec
    demand_1x_peak_cps = demand_1x_avg_cps * 5.0
    demand_10x_avg_cps = 1_000_000 / rbi_window_sec
    demand_10x_peak_cps = demand_10x_avg_cps * 5.0

    speedup_vs_naive = naive_res.projected_100k_sec / batch_res.duration_sec
    short_circuit_pct = (
        batch_res.short_circuited_turns / batch_res.total_turns * 100.0
        if batch_res.total_turns
        else 0.0
    )

    results_payload: dict[str, Any] = {
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "policy_id": engine.policy.policy_id,
            "policy_version": engine.policy.version,
            "policy_version_hash": engine.policy_version_hash,
        },
        "naive_baseline": {
            "methodology": (
                f"Sequential uncompiled regex + unbatched unshort-circuited per-turn Tier 2 ML "
                f"measured on {naive_res.sample_calls:,} calls and linearly projected to 100,000 calls"
            ),
            "sample_calls": naive_res.sample_calls,
            "sample_turns": naive_res.sample_turns,
            "duration_sec": round(naive_res.duration_sec, 4),
            "calls_per_sec": round(naive_res.calls_per_sec, 2),
            "turns_per_sec": round(naive_res.turns_per_sec, 2),
            "projected_100k_sec": round(naive_res.projected_100k_sec, 2),
            "turn_p50_ms": round(naive_res.turn_p50_ms, 4),
            "turn_p95_ms": round(naive_res.turn_p95_ms, 4),
            "turn_p99_ms": round(naive_res.turn_p99_ms, 4),
        },
        "optimized_inline_streaming": {
            "turns_measured": int(len(inline_arr)),
            "p50_ms": round(float(in_p50), 4),
            "p95_ms": round(float(in_p95), 4),
            "p99_ms": round(float(in_p99), 4),
            "max_ms": round(in_max, 4),
        },
        "optimized_100k_batch": {
            "total_calls": batch_res.total_calls,
            "total_turns": batch_res.total_turns,
            "duration_sec": round(batch_res.duration_sec, 4),
            "calls_per_sec": round(batch_res.calls_per_sec, 2),
            "turns_per_sec": round(batch_res.turns_per_sec, 2),
            "speedup_vs_naive": round(speedup_vs_naive, 2),
            "short_circuited_turns": batch_res.short_circuited_turns,
            "short_circuit_rate_pct": round(short_circuit_pct, 2),
            "peak_rss_mb": round(peak_mem_mb, 2),
            "ledger_entries": len(engine.ledger),
            "ledger_verified": ledger_ok,
            "ledger_verify_sec": round(ledger_verify_sec, 4),
            "violation_calls": batch_res.violation_calls,
            "critical_calls": batch_res.critical_calls,
            "tier3_escalated_calls": batch_res.tier3_escalated_calls,
            "tier3_critical_escalations": batch_res.tier3_critical_escalations,
            "tier3_uncertainty_escalations": batch_res.tier3_uncertainty_escalations,
            "llm_cost_reduction_pct": round(batch_res.llm_cost_reduction_pct, 2),
            "precision": round(precision_100k, 4),
            "recall": round(recall_100k, 4),
            "f1": round(f1_100k, 4),
            "critical_fnr_pct": round(critical_fnr_pct, 4),
            "violation_counts_by_code": batch_res.violation_counts_by_code,
        },
        "optimized_nodedup_stress": {
            "total_calls": stress_res.total_calls,
            "total_turns": stress_res.total_turns,
            "duration_sec": round(stress_res.duration_sec, 4),
            "calls_per_sec": round(stress_res.calls_per_sec, 2),
            "turns_per_sec": round(stress_res.turns_per_sec, 2),
        },
        "scale_capacity_10x": {
            "rbi_window_hours": 11,
            "demand_1x_avg_cps": round(demand_1x_avg_cps, 2),
            "demand_1x_5x_burst_cps": round(demand_1x_peak_cps, 2),
            "demand_10x_avg_cps": round(demand_10x_avg_cps, 2),
            "demand_10x_5x_burst_cps": round(demand_10x_peak_cps, 2),
            "batch_headroom_vs_10x_burst": round(batch_res.calls_per_sec / demand_10x_peak_cps, 2),
            "nodedup_headroom_vs_10x_burst": round(
                stress_res.calls_per_sec / demand_10x_peak_cps, 2
            ),
        },
        "tier2_held_out_quality": {
            "disjoint_template_families": eval_report.disjoint_template_families,
            "train_time_ms": round(eval_report.train_time_ms, 2),
            "macro_f1": round(eval_report.macro_f1, 4),
            "overall_ece": round(eval_report.overall_ece, 4),
            "per_class": {k: asdict(v) for k, v in eval_report.per_class.items()},
        },
        "adversarial_fuzzer": {
            "total_cases": fuzzer_report.total_cases,
            "total_detected": fuzzer_report.total_detected,
            "overall_detection_rate": round(fuzzer_report.overall_detection_rate, 4),
            "overall_fnr": round(fuzzer_report.overall_fnr, 4),
            "families": [asdict(f) for f in fuzzer_report.families],
        },
    }

    out_json_path = Path(output_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    if output_html is not None:
        flagged_samples: list[FlaggedCallSample] = []
        for rec in flagged_sample_recs[:8]:
            v = inline_engine.audit_call(rec.call, append_to_ledger=False, record_tier3=False)
            flagged_samples.append(
                FlaggedCallSample(
                    call_id=rec.call.call_id,
                    severity=v.max_severity.value,
                    primary_category=v.violations[0].category if v.violations else "NONE",
                    fsm_state=v.fsm_state.value,
                    recommended_action=v.recommended_action.value,
                    escalated_to_tier3=v.escalated_to_tier3,
                    turns=tuple(
                        FlaggedTurnSample(
                            turn_seq=t.turn_seq,
                            speaker=t.speaker.value,
                            text=t.text,
                            redacted_text=None,
                            fsm_state=v.fsm_state.value,
                            violation_codes=tuple(
                                x.code for x in v.violations if x.turn_seq == t.turn_seq
                            ),
                            matched_spans=tuple(
                                x.matched_span
                                for x in v.violations
                                if x.turn_seq == t.turn_seq and x.matched_span
                            ),
                            tier2_risk=0.0,
                        )
                        for t in rec.call.turns
                    ),
                )
            )

        dashboard_data = ForensicReportData(
            policy_id=engine.policy.policy_id,
            policy_version=engine.policy.version,
            policy_version_hash=engine.policy_version_hash,
            generated_at_iso=datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
            total_calls=batch_res.total_calls,
            total_turns=batch_res.total_turns,
            violation_calls=batch_res.violation_calls,
            critical_calls=batch_res.critical_calls,
            critical_fnr_pct=critical_fnr_pct,
            inline_p50_ms=float(in_p50),
            inline_p95_ms=float(in_p95),
            inline_p99_ms=float(in_p99),
            batch_duration_sec=batch_res.duration_sec,
            throughput_calls_per_sec=batch_res.calls_per_sec,
            throughput_turns_per_sec=batch_res.turns_per_sec,
            tier3_cost_reduction_pct=batch_res.llm_cost_reduction_pct,
            short_circuit_rate_pct=short_circuit_pct,
            ledger_verified=ledger_ok,
            ledger_length=len(engine.ledger),
            ledger_head_hash=engine.ledger.head_hash,
            tier2_macro_f1=eval_report.macro_f1,
            tier2_ece=eval_report.overall_ece,
            hourly_traffic=dict(hourly_counts),
            violation_breakdown=batch_res.violation_counts_by_code,
            calibration_bins=cal_bins,
            fuzzer_report=fuzzer_report,
            flagged_samples=tuple(flagged_samples),
        )
        generate_html_dashboard(dashboard_data, output_html)

    if print_tables:
        _print_rich_summary(console, results_payload)

    return results_payload


def _print_rich_summary(console: Console, data: dict[str, Any]) -> None:
    nb = data["naive_baseline"]
    inl = data["optimized_inline_streaming"]
    b100 = data["optimized_100k_batch"]
    nd = data["optimized_nodedup_stress"]
    cap = data["scale_capacity_10x"]
    t2 = data["tier2_held_out_quality"]
    fz = data["adversarial_fuzzer"]

    t_perf = Table(title="VigilVoice Head-to-Head Performance & Honest Operating Modes")
    t_perf.add_column("System / Operating Mode", style="bold cyan")
    t_perf.add_column("Calls/sec", justify="right")
    t_perf.add_column("Turns/sec", justify="right")
    t_perf.add_column("p50 / p95 / p99 (ms)", justify="right")
    t_perf.add_column("100k Time / Notes", justify="right")

    t_perf.add_row(
        f"Naive Baseline (measured {nb['sample_calls']:,} calls)",
        f"{nb['calls_per_sec']:,.1f}",
        f"{nb['turns_per_sec']:,.1f}",
        f"{nb['turn_p50_ms']:.3f} / {nb['turn_p95_ms']:.3f} / {nb['turn_p99_ms']:.3f}",
        f"{nb['projected_100k_sec']:,.1f}s (projected)",
    )
    t_perf.add_row(
        f"Optimized Inline Streaming ({inl['turns_measured']:,} turns, unbatched)",
        "-",
        "-",
        f"{inl['p50_ms']:.3f} / {inl['p95_ms']:.3f} / {inl['p99_ms']:.3f}",
        f"max={inl['max_ms']:.3f} ms",
    )
    t_perf.add_row(
        f"Optimized 100k Production Batch (+Ledger, {b100['short_circuit_rate_pct']:.1f}% SC)",
        f"{b100['calls_per_sec']:,.1f}",
        f"{b100['turns_per_sec']:,.1f}",
        "-",
        f"{b100['duration_sec']:.2f}s ({b100['speedup_vs_naive']:.1f}x vs Naive)",
    )
    t_perf.add_row(
        f"Optimized No-Dedup Stress ({nd['total_calls']:,} unique calls)",
        f"{nd['calls_per_sec']:,.1f}",
        f"{nd['turns_per_sec']:,.1f}",
        "-",
        f"{nd['duration_sec']:.2f}s (0% dedup)",
    )
    console.print(t_perf)

    t_scale = Table(title="10x Diurnal Scale Capacity & Audit Quality Summary")
    t_scale.add_column("Metric", style="bold green")
    t_scale.add_column("Measured Value", justify="right")
    t_scale.add_row("1x Peak Burst Demand (100k/11h x 5)", f"{cap['demand_1x_5x_burst_cps']:.2f} calls/sec")
    t_scale.add_row("10x Peak Burst Demand (1M/11h x 5)", f"{cap['demand_10x_5x_burst_cps']:.2f} calls/sec")
    t_scale.add_row("Batch Headroom vs 10x Peak Burst", f"{cap['batch_headroom_vs_10x_burst']:.1f}x")
    t_scale.add_row("No-Dedup Headroom vs 10x Peak Burst", f"{cap['nodedup_headroom_vs_10x_burst']:.1f}x")
    t_scale.add_row("100k Precision / Recall / F1", f"{b100['precision']:.4f} / {b100['recall']:.4f} / {b100['f1']:.4f}")
    t_scale.add_row("100k Critical FNR", f"{b100['critical_fnr_pct']:.2f}%")
    t_scale.add_row("Tier-2 Held-Out Macro-F1 / Overall ECE", f"{t2['macro_f1']:.4f} / {t2['overall_ece']:.4f}")
    t_scale.add_row(
        "Tier-3 Escalations (Critical / Uncertainty Band)",
        f"{b100['tier3_critical_escalations']:,} / {b100['tier3_uncertainty_escalations']:,}",
    )
    t_scale.add_row("Tier-3 LLM-Judge Cost Reduction", f"{b100['llm_cost_reduction_pct']:.2f}%")
    t_scale.add_row(
        "SHA-256 Ledger Integrity",
        f"{b100['ledger_entries']:,} entries | verified={b100['ledger_verified']} ({b100['ledger_verify_sec']:.2f}s)",
    )
    t_scale.add_row("Peak Memory (RSS)", f"{b100['peak_rss_mb']:.2f} MB")
    t_scale.add_row(
        "Adversarial Fuzzer (6 Families)",
        f"{fz['total_detected']}/{fz['total_cases']} ({fz['overall_detection_rate']*100:.1f}% det, {fz['overall_fnr']*100:.1f}% FNR)",
    )
    console.print(t_scale)


if __name__ == "__main__":
    run_full_benchmark()
