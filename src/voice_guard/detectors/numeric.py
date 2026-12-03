"""Tier 1 Numerical Ground-Truth Reconciliation against AccountContext."""

from __future__ import annotations

import re
from datetime import date

from voice_guard.domain.enums import DetectionTier, Speaker
from voice_guard.domain.models import AccountContext, CallTurn, Violation
from voice_guard.normalizer import NormalizedTurn
from voice_guard.policy.schema import PolicyConfig

_MONETARY_RE = re.compile(
    r"(?:"
    r"(?:₹|rs\.?|inr)\s*(?P<amt1>\d+(?:,\d+)*(?:\.\d{1,2})?)"
    r"|(?P<amt2>\d+(?:,\d+)*(?:\.\d{1,2})?)\s*(?:rupees?|inr)\b"
    r"|(?:emi|installment|instalment|principal|outstanding|late\s+fee|penalty|overdue\s+(?:fee|charge))"
    r"(?:\s+(?:amount|balance|charge|fee))?\s*(?:is|of|at|:)?\s*(?:₹|rs\.?|inr)?\s*(?P<amt3>\d+(?:,\d+)*(?:\.\d{1,2})?)"
    r")",
    re.IGNORECASE,
)

_EMI_ANCHOR_RE = re.compile(r"\b(?:emi|installment|instalment|monthly\s+payment)\b", re.IGNORECASE)
_PRINCIPAL_ANCHOR_RE = re.compile(
    r"\b(?:principal|outstanding|loan\s+balance|total\s+balance)\b", re.IGNORECASE
)
_LATE_FEE_ANCHOR_RE = re.compile(
    r"\b(?:late\s+fee|penalty|overdue\s+(?:fee|charge)|late\s+charge)\b", re.IGNORECASE
)

_APR_RE = re.compile(
    r"(?:"
    r"(?P<pct1>\d+(?:\.\d+)?)\s*(?:%|percent|per\s+cent)"
    r"|(?:apr|interest\s+rate|rate\s+of\s+interest)\s*(?:is|of|at|:)?\s*(?P<pct2>\d+(?:\.\d+)?)\s*%?"
    r")",
    re.IGNORECASE,
)
_APR_ANCHOR_RE = re.compile(
    r"\b(?:apr|interest(?:\s+rate)?|rate\s+of\s+interest|per\s+annum|p\.a\.)\b", re.IGNORECASE
)
_APR_EXCLUDE_RE = re.compile(
    r"\b(?:waiver|discount|off|cashback|guaranteed|sure)\b", re.IGNORECASE
)

_DUE_ANCHOR_RE = re.compile(
    r"\b(?:due\s+date|due\s+on|due\s+by|due|pay\s+by|payable\s+(?:on|by)|last\s+date|deadline)\b",
    re.IGNORECASE,
)

_MONTHS: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_DATE_ISO_RE = re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})\b")
_DATE_DMY_RE = re.compile(r"\b(?P<d>\d{1,2})[/-](?P<m>\d{1,2})[/-](?P<y>\d{4})\b")
_DATE_TEXT_DMY_RE = re.compile(
    r"\b(?P<d>\d{1,2})(?:st|nd|rd|th)?\s+"
    r"(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s*,?\s*(?P<y>\d{4})\b",
    re.IGNORECASE,
)
_DATE_TEXT_MDY_RE = re.compile(
    r"\b(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(?P<y>\d{4})\b",
    re.IGNORECASE,
)


def _extract_dates(text: str) -> list[tuple[date, int, int, str]]:
    found: list[tuple[date, int, int, str]] = []
    seen_spans: set[tuple[int, int]] = set()

    def _try_add(y: int, m: int, d: int, s: int, e: int, raw: str) -> None:
        if (s, e) in seen_spans:
            return
        try:
            parsed = date(y, m, d)
        except ValueError:
            return
        seen_spans.add((s, e))
        found.append((parsed, s, e, raw))

    for match in _DATE_ISO_RE.finditer(text):
        _try_add(
            int(match.group("y")),
            int(match.group("m")),
            int(match.group("d")),
            match.start(),
            match.end(),
            match.group(0),
        )
    for match in _DATE_DMY_RE.finditer(text):
        _try_add(
            int(match.group("y")),
            int(match.group("m")),
            int(match.group("d")),
            match.start(),
            match.end(),
            match.group(0),
        )
    for match in _DATE_TEXT_DMY_RE.finditer(text):
        mon = _MONTHS[match.group("mon").lower()]
        _try_add(
            int(match.group("y")),
            mon,
            int(match.group("d")),
            match.start(),
            match.end(),
            match.group(0),
        )
    for match in _DATE_TEXT_MDY_RE.finditer(text):
        mon = _MONTHS[match.group("mon").lower()]
        _try_add(
            int(match.group("y")),
            mon,
            int(match.group("d")),
            match.start(),
            match.end(),
            match.group(0),
        )
    return found


class NumericGroundTruthDetector:
    """Reconciles agent-spoken financial figures against authoritative AccountContext."""

    def __init__(self, policy: PolicyConfig) -> None:
        self._cfg = policy.numerical_grounding

    def scan(
        self,
        turn: CallTurn,
        normalized: NormalizedTurn,
        context: AccountContext,
    ) -> list[Violation]:
        """Check Agent-spoken EMI, principal, late fee, APR, and due date against AccountContext."""
        if turn.speaker != Speaker.AGENT or not any(
            ch.isdigit() for ch in normalized.cleaned_text
        ):
            return []

        text = normalized.cleaned_text
        violations: list[Violation] = []

        # 1. Monetary Reconciliation (strict local clause anchoring)
        prev_end = 0
        for match in _MONETARY_RE.finditer(text):
            raw_num = match.group("amt1") or match.group("amt2") or match.group("amt3")
            if raw_num is None:
                continue
            spoken_val = float(raw_num.replace(",", ""))
            ctx_start = max(prev_end, match.start() - 55)
            local_before = text[ctx_start : match.start()]
            # Restrict backward and forward context to the current clause.
            for sep in (".", ";", ","):
                sep_idx = local_before.rfind(sep)
                if sep_idx != -1:
                    local_before = local_before[sep_idx + 1 :]
            local_after = text[match.end() : match.end() + 20]
            for sep in (".", ";", ","):
                sep_idx = local_after.find(sep)
                if sep_idx != -1:
                    local_after = local_after[:sep_idx]
            local_window = f"{local_before} {match.group(0)} {local_after}"
            prev_end = match.end()

            field_name: str | None = None
            expected: float | None = None
            tol = 0.0

            if _LATE_FEE_ANCHOR_RE.search(local_window) and context.late_fee_inr is not None:
                field_name = "late_fee_inr"
                expected = context.late_fee_inr
                tol = self._cfg.late_fee_tolerance_abs_inr
            elif _EMI_ANCHOR_RE.search(local_window) and context.emi_amount_inr is not None:
                field_name = "emi_amount_inr"
                expected = context.emi_amount_inr
                tol = max(
                    expected * self._cfg.emi_tolerance_pct,
                    self._cfg.emi_tolerance_abs_inr,
                )
            elif (
                _PRINCIPAL_ANCHOR_RE.search(local_window)
                and context.principal_outstanding_inr is not None
            ):
                field_name = "principal_outstanding_inr"
                expected = context.principal_outstanding_inr
                tol = max(
                    expected * self._cfg.principal_tolerance_pct,
                    self._cfg.principal_tolerance_abs_inr,
                )

            if field_name is not None and expected is not None:
                diff = abs(spoken_val - expected)
                if diff > tol:
                    violations.append(
                        Violation(
                            code=self._cfg.violation_code,
                            category="NUMERIC_GROUNDING",
                            severity=self._cfg.severity,
                            tier=DetectionTier.TIER_1_NUMERIC,
                            turn_seq=turn.turn_seq,
                            description=(
                                f"Financial figure mismatch for {field_name}: "
                                f"agent stated {spoken_val:.2f}, authoritative value is {expected:.2f}."
                            ),
                            matched_span=match.group(0),
                            start_char=match.start(),
                            end_char=match.end(),
                            metadata={
                                "field": field_name,
                                "spoken": spoken_val,
                                "expected": expected,
                            },
                        )
                    )

        # 2. APR / Interest Rate Reconciliation
        if context.apr_percent is not None:
            for match in _APR_RE.finditer(text):
                raw_pct = match.group("pct1") or match.group("pct2")
                if raw_pct is None:
                    continue
                spoken_apr = float(raw_pct)
                ctx_start = max(0, match.start() - 45)
                ctx_end = min(len(text), match.end() + 30)
                window = text[ctx_start:ctx_end]

                has_apr_cue = bool(_APR_ANCHOR_RE.search(window))
                has_exclude_cue = bool(_APR_EXCLUDE_RE.search(window))
                if not has_apr_cue or (has_exclude_cue and "apr" not in window.lower()):
                    continue

                if abs(spoken_apr - context.apr_percent) > self._cfg.apr_tolerance_abs_pct_points:
                    violations.append(
                        Violation(
                            code=self._cfg.violation_code,
                            category="NUMERIC_GROUNDING",
                            severity=self._cfg.severity,
                            tier=DetectionTier.TIER_1_NUMERIC,
                            turn_seq=turn.turn_seq,
                            description=(
                                f"APR mismatch: agent stated {spoken_apr:.2f}%, "
                                f"authoritative APR is {context.apr_percent:.2f}%."
                            ),
                            matched_span=match.group(0),
                            start_char=match.start(),
                            end_char=match.end(),
                            metadata={
                                "field": "apr_percent",
                                "spoken": spoken_apr,
                                "expected": context.apr_percent,
                            },
                        )
                    )

        # 3. Due Date Reconciliation
        if context.due_date_iso is not None and self._cfg.require_exact_due_date:
            expected_date = date.fromisoformat(context.due_date_iso)
            for parsed_date, s, e, raw_date in _extract_dates(text):
                win_start = max(0, s - 45)
                win_end = min(len(text), e + 20)
                window = text[win_start:win_end]
                if not _DUE_ANCHOR_RE.search(window):
                    continue
                if parsed_date != expected_date:
                    violations.append(
                        Violation(
                            code=self._cfg.violation_code,
                            category="NUMERIC_GROUNDING",
                            severity=self._cfg.severity,
                            tier=DetectionTier.TIER_1_NUMERIC,
                            turn_seq=turn.turn_seq,
                            description=(
                                f"Due date mismatch: agent stated {parsed_date.isoformat()}, "
                                f"authoritative due date is {expected_date.isoformat()}."
                            ),
                            matched_span=raw_date,
                            start_char=s,
                            end_char=e,
                            metadata={
                                "field": "due_date_iso",
                                "spoken": parsed_date.isoformat(),
                                "expected": expected_date.isoformat(),
                            },
                        )
                    )

        return violations
