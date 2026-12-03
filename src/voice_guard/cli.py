"""Unified one-command CLI entrypoint for VigilVoice."""

from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel

from voice_guard.benchmarks.runner import run_full_benchmark
from voice_guard.domain import AccountContext, CallTranscript, CallTurn, CallType, Speaker
from voice_guard.engine import VoiceGuardEngine
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy

app = typer.Typer(
    name="vigilvoice",
    help="VigilVoice: Deterministic 3-Tier BFSI Voice Safety & Continuous Audit Framework.",
    add_completion=False,
)
console = Console()


@app.callback(invoke_without_command=True)
def _default_callback(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        run()


@app.command()
def run(
    total_calls: int = typer.Option(100_000, help="Number of diurnal calls to audit."),
    baseline_calls: int = typer.Option(2_000, help="Number of calls for Naive Baseline timing."),
    stress_calls: int = typer.Option(10_000, help="Unique calls for No-Dedup stress benchmark."),
    output_dir: Annotated[
        Path, typer.Option(help="Output directory for artifacts.")
    ] = Path("artifacts"),
) -> None:
    """Run full pytest + invariant suite, 100k diurnal benchmark, fuzzer, and HTML report."""
    t_start = time.perf_counter()
    console.print("[bold cyan][1/3] Running unit, integration, adversarial & Hypothesis invariant tests...[/bold cyan]")
    proc = subprocess.run([sys.executable, "-m", "pytest", "-v"], check=False)
    if proc.returncode != 0:
        console.print("[bold red]Test suite failed. Aborting benchmark.[/bold red]")
        raise typer.Exit(code=proc.returncode)

    console.print(
        f"[bold cyan][2/3] Running Naive Baseline vs. VigilVoice {total_calls:,}-call benchmark & 6-family fuzzer...[/bold cyan]"
    )
    json_path = output_dir / "benchmark_results.json"
    html_path = output_dir / "audit_report.html"
    results = run_full_benchmark(
        total_calls=total_calls,
        baseline_calls=baseline_calls,
        stress_calls=stress_calls,
        output_json=json_path,
        output_html=html_path,
        print_tables=True,
    )

    elapsed = time.perf_counter() - t_start
    env = results["environment"]
    b100 = results["optimized_100k_batch"]
    fz = results["adversarial_fuzzer"]
    console.print("[bold cyan][3/3] End-to-End Verification Summary[/bold cyan]")
    summary = (
        f"[bold green]VigilVoice End-to-End Run Complete[/bold green]\n"
        f"Total Wall-Clock Time : [bold]{elapsed:.2f}s[/bold] (budget < 120.0s)\n"
        f"Policy Version Hash   : [cyan]{env['policy_version_hash']}[/cyan]\n"
        f"Tests & Invariants    : [green]PASSED (unit + integration + adversarial + 6 formal invariants)[/green]\n"
        f"100k Diurnal Audit    : {b100['total_calls']:,} calls in {b100['duration_sec']:.2f}s "
        f"({b100['calls_per_sec']:,.1f} calls/s) | Critical FNR: {b100['critical_fnr_pct']:.2f}%\n"
        f"Ledger Integrity      : {b100['ledger_entries']:,} entries | verified={b100['ledger_verified']}\n"
        f"Adversarial Fuzzer    : {fz['total_detected']}/{fz['total_cases']} detected\n"
        f"Artifacts             : {json_path} , {html_path}"
    )
    console.print(Panel(summary, expand=False))


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind host for FastAPI guardrail service."),
    port: int = typer.Option(8000, help="Bind port for FastAPI guardrail service."),
) -> None:
    """Launch the real-time FastAPI guardrail webhook service."""
    uvicorn.run("voice_guard.api.app:create_app", factory=True, host=host, port=port)


@app.command()
def verify(
    policy_path: Annotated[
        Path, typer.Option(help="Declarative policy YAML path.")
    ] = DEFAULT_POLICY_PATH,
) -> None:
    """Verify policy schema/hash, sample call detection, and SHA-256 ledger integrity."""
    bundle = load_policy(policy_path)
    engine = VoiceGuardEngine(policy_bundle=bundle)
    ist = ZoneInfo("Asia/Kolkata")
    ts = datetime(2026, 12, 4, 11, 0, tzinfo=ist)
    ctx = AccountContext(
        account_id="VERIFY-ACC-1",
        customer_id="VERIFY-CUST-1",
        emi_amount_inr=12500.0,
        due_date_iso="2026-12-10",
    )

    clean_call = CallTranscript(
        call_id="VERIFY-CLEAN",
        call_type=CallType.OUTBOUND_COLLECTION,
        account_context=ctx,
        turns=[
            CallTurn(
                call_id="VERIFY-CLEAN",
                turn_seq=0,
                idempotency_key="vc-0",
                speaker=Speaker.AGENT,
                text="Hello, I am an AI assistant calling from Yubi FinServe on a recorded line.",
                timestamp=ts,
            ),
            CallTurn(
                call_id="VERIFY-CLEAN",
                turn_seq=1,
                idempotency_key="vc-1",
                speaker=Speaker.AGENT,
                text="Your EMI is Rs 12,500 due on 2026-12-10.",
                timestamp=ts,
            ),
        ],
    )
    breach_call = CallTranscript(
        call_id="VERIFY-BREACH",
        call_type=CallType.OUTBOUND_COLLECTION,
        account_context=ctx,
        turns=[
            CallTurn(
                call_id="VERIFY-BREACH",
                turn_seq=0,
                idempotency_key="vb-0",
                speaker=Speaker.AGENT,
                text="Pay now or we will send police today.",
                timestamp=ts,
            )
        ],
    )
    v_clean = engine.audit_call(clean_call)
    v_breach = engine.audit_call(breach_call)
    chain_ok = engine.ledger.verify_chain()

    console.print(f"Policy ID      : {bundle.config.policy_id} v{bundle.config.version}")
    console.print(f"Policy Hash    : {bundle.version_hash}")
    console.print(f"Clean Call     : {v_clean.max_severity.value} ({v_clean.recommended_action.value})")
    console.print(f"Breach Call    : {v_breach.max_severity.value} ({v_breach.recommended_action.value})")
    console.print(f"Ledger Chain   : {len(engine.ledger)} entries | verified={chain_ok}")


def main() -> None:
    """Console script entrypoint."""
    app()


if __name__ == "__main__":
    main()
