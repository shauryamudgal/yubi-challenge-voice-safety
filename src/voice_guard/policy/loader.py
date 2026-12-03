"""Declarative YAML policy loader and cryptographic SHA-256 version hasher."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from voice_guard.domain.exceptions import PolicyLoadError, PolicyValidationError
from voice_guard.policy.schema import PolicyConfig

DEFAULT_POLICY_PATH = (
    Path(__file__).resolve().parents[3] / "policies" / "bfsi_voice_v1.yaml"
)


@dataclass(frozen=True, slots=True)
class PolicyBundle:
    """Validated policy configuration bound to its cryptographic SHA-256 hash."""

    config: PolicyConfig
    version_hash: str
    source_path: Path | None = None


def canonicalize_policy(config: PolicyConfig) -> str:
    """Serialize a validated PolicyConfig into deterministic canonical JSON."""
    payload = config.model_dump(mode="json")
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_policy_hash(config: PolicyConfig) -> str:
    """Compute the SHA-256 hex digest of the canonicalized PolicyConfig."""
    canonical = canonicalize_policy(config)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_policy_from_dict(
    raw_data: dict[str, Any],
    source_path: Path | None = None,
) -> PolicyBundle:
    """Validate an in-memory policy dictionary and compute its version hash."""
    if not isinstance(raw_data, dict):
        raise PolicyLoadError("Policy root must be a YAML mapping/dictionary")
    try:
        config = PolicyConfig.model_validate(raw_data)
    except ValidationError as exc:
        raise PolicyValidationError(f"Policy schema validation failed: {exc}") from exc
    return PolicyBundle(
        config=config,
        version_hash=compute_policy_hash(config),
        source_path=source_path,
    )


def load_policy(path: Path | str = DEFAULT_POLICY_PATH) -> PolicyBundle:
    """Load, validate, and hash a declarative Policy-as-Code YAML file."""
    policy_path = Path(path)
    if not policy_path.is_file():
        raise PolicyLoadError(f"Policy file does not exist: {policy_path}")
    try:
        raw_text = policy_path.read_text(encoding="utf-8")
        raw_data = yaml.safe_load(raw_text)
    except (OSError, yaml.YAMLError) as exc:
        raise PolicyLoadError(f"Failed to parse policy YAML {policy_path}: {exc}") from exc

    return load_policy_from_dict(raw_data, source_path=policy_path)
