"""Head-to-head benchmark harness: Naive Baseline vs. Optimized Cascade."""

from __future__ import annotations

from typing import Any

from voice_guard.benchmarks.naive_baseline import BaselineBenchmarkResult, NaiveVoiceAuditor

__all__ = ["BaselineBenchmarkResult", "NaiveVoiceAuditor", "run_full_benchmark"]


def __getattr__(name: str) -> Any:
    if name == "run_full_benchmark":
        from voice_guard.benchmarks.runner import run_full_benchmark

        return run_full_benchmark
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
