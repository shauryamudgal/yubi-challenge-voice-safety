"""Shared session-scoped pytest fixtures to avoid redundant Tier 2 ML refits."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from voice_guard.detectors import Tier2SemanticClassifier
from voice_guard.engine import VoiceGuardEngine
from voice_guard.policy import DEFAULT_POLICY_PATH, PolicyBundle, load_policy


@pytest.fixture(scope="session")
def policy_bundle() -> PolicyBundle:
    """Load and validate the default BFSI policy once per test session."""
    return load_policy(DEFAULT_POLICY_PATH)


@pytest.fixture(scope="session")
def shared_tier2(policy_bundle: PolicyBundle) -> Tier2SemanticClassifier:
    """Train and calibrate Tier 2 classifier once per test session."""
    return Tier2SemanticClassifier(policy_bundle.config, seed=42)


@pytest.fixture()
def make_engine(
    policy_bundle: PolicyBundle,
    shared_tier2: Tier2SemanticClassifier,
) -> Callable[[], VoiceGuardEngine]:
    """Return isolated VoiceGuardEngine instances reusing the session-trained Tier 2 model."""

    def _factory() -> VoiceGuardEngine:
        return VoiceGuardEngine(policy_bundle=policy_bundle, tier2=shared_tier2)

    return _factory
