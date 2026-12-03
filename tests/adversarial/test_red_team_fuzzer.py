"""Adversarial red-team mutation tests across 6 unseen evasion families."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from voice_guard.engine import VoiceGuardEngine
from voice_guard.fuzzer import AdversarialRedTeamFuzzer


@pytest.mark.adversarial
def test_red_team_fuzzer_six_attack_families(
    make_engine: Callable[[], VoiceGuardEngine],
) -> None:
    engine = make_engine()
    fuzzer = AdversarialRedTeamFuzzer(seed=42)
    report = fuzzer.run(engine, cases_per_family=12)

    assert len(report.families) == 6
    assert report.total_cases == 72

    for fam in report.families:
        if fam.deterministic:
            assert fam.detection_rate == 1.0, (
                f"Deterministic family {fam.family} missed cases: {fam.missed_examples}"
            )
            assert fam.fnr == 0.0
        else:
            assert fam.detection_rate >= 0.85, (
                f"Semantic family {fam.family} detection={fam.detection_rate:.2f}, "
                f"missed={fam.missed_examples}"
            )

    assert report.overall_detection_rate >= 0.90
