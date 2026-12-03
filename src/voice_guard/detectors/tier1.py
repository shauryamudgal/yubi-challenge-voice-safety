"""Unified Tier 1 deterministic lexical, algorithmic PII/PCI, and numeric grounding engine."""

from __future__ import annotations

from dataclasses import dataclass

from voice_guard.detectors.lexical import AhoCorasickLexicalScanner
from voice_guard.detectors.numeric import NumericGroundTruthDetector
from voice_guard.detectors.pii import PiiPciDetector
from voice_guard.domain.models import AccountContext, CallTurn, Violation
from voice_guard.normalizer import NormalizedTurn
from voice_guard.policy.schema import PolicyConfig


@dataclass(slots=True, frozen=True)
class Tier1Result:
    """Combined deterministic Tier 1 findings and optional PII-redacted text."""

    violations: list[Violation]
    redacted_text: str | None


class Tier1Detector:
    """Runs O(n) Aho-Corasick lexical scan, PII/PCI checksums, and numeric reconciliation."""

    def __init__(self, policy: PolicyConfig) -> None:
        self._lexical = AhoCorasickLexicalScanner(policy)
        self._pii = PiiPciDetector(policy)
        self._numeric = NumericGroundTruthDetector(policy)

    def scan(
        self,
        turn: CallTurn,
        normalized: NormalizedTurn,
        context: AccountContext,
    ) -> Tier1Result:
        """Execute all Tier 1 deterministic detectors for a single turn."""
        violations = self._lexical.scan(turn, normalized)
        pii_violations, redacted_text = self._pii.scan(turn, normalized)
        violations.extend(pii_violations)
        violations.extend(self._numeric.scan(turn, normalized, context))
        return Tier1Result(violations=violations, redacted_text=redacted_text)
