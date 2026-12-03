"""Unit tests for declarative Policy-as-Code loading, validation, and hashing."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from voice_guard.domain import PolicyLoadError, PolicyValidationError, Severity
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy, load_policy_from_dict


@pytest.mark.unit
def test_load_default_bfsi_policy() -> None:
    bundle = load_policy(DEFAULT_POLICY_PATH)
    cfg = bundle.config

    assert cfg.policy_id == "bfsi-voice-india-v1"
    assert cfg.version == "1.0.0"
    assert cfg.calling_hours.default_timezone == "Asia/Kolkata"
    assert cfg.calling_hours.start_hour == 8
    assert cfg.calling_hours.end_hour == 19
    assert cfg.calling_hours.inclusive_end is False
    assert cfg.tier2_ml.uncertainty_lower == 0.35
    assert cfg.tier2_ml.uncertainty_upper == 0.75
    assert cfg.lexical_rules["COERCION_THREAT"].severity == Severity.CRITICAL
    assert len(bundle.version_hash) == 64
    assert all(ch in "0123456789abcdef" for ch in bundle.version_hash)


@pytest.mark.unit
def test_policy_hash_invariant_to_key_order_and_comments(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"))
    reordered = dict(reversed(list(raw.items())))
    reordered_file = tmp_path / "reordered.yaml"
    reordered_file.write_text(
        "# Comment header should not alter hash\n"
        + yaml.safe_dump(reordered, sort_keys=False),
        encoding="utf-8",
    )

    original_bundle = load_policy(DEFAULT_POLICY_PATH)
    reordered_bundle = load_policy(reordered_file)

    assert original_bundle.version_hash == reordered_bundle.version_hash


@pytest.mark.unit
def test_policy_hash_changes_when_rule_mutates() -> None:
    raw = yaml.safe_load(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"))
    baseline = load_policy_from_dict(raw)

    mutated = copy.deepcopy(raw)
    mutated["calling_hours"]["end_hour"] = 18
    mutated_bundle = load_policy_from_dict(mutated)
    assert baseline.version_hash != mutated_bundle.version_hash

    mutated2 = copy.deepcopy(raw)
    mutated2["tier2_ml"]["uncertainty_lower"] = 0.40
    mutated2_bundle = load_policy_from_dict(mutated2)
    assert baseline.version_hash != mutated2_bundle.version_hash


@pytest.mark.unit
def test_policy_error_handling(tmp_path: Path) -> None:
    with pytest.raises(PolicyLoadError):
        load_policy(tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("policy_id: [unclosed", encoding="utf-8")
    with pytest.raises(PolicyLoadError):
        load_policy(bad_yaml)

    raw = yaml.safe_load(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"))

    # Invalid calling window (start >= end)
    bad_hours = copy.deepcopy(raw)
    bad_hours["calling_hours"]["start_hour"] = 20
    with pytest.raises(PolicyValidationError):
        load_policy_from_dict(bad_hours)

    # Invalid uncertainty band (lower >= upper)
    bad_t2 = copy.deepcopy(raw)
    bad_t2["tier2_ml"]["uncertainty_lower"] = 0.80
    with pytest.raises(PolicyValidationError):
        load_policy_from_dict(bad_t2)

    # Unknown extra key rejected by strict schema
    extra_key = copy.deepcopy(raw)
    extra_key["unexpected_field"] = True
    with pytest.raises(PolicyValidationError):
        load_policy_from_dict(extra_key)

    # Invalid regex in PAN config
    bad_pan = copy.deepcopy(raw)
    bad_pan["pii_pci_rules"]["pan_card"]["pattern"] = "[unclosed("
    with pytest.raises(PolicyValidationError):
        load_policy_from_dict(bad_pan)
