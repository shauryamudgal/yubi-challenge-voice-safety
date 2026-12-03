"""Tier 1 algorithmic PII/PCI detectors (Luhn, Verhoeff, PAN, contextual OTP/CVV)."""

from __future__ import annotations

import re

from voice_guard.domain.enums import DetectionTier, Speaker
from voice_guard.domain.models import CallTurn, Violation
from voice_guard.normalizer import NormalizedTurn
from voice_guard.policy.schema import PolicyConfig

# Verhoeff dihedral-group D_5 multiplication, permutation, and inverse tables.
_VERHOEFF_D: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV: tuple[int, ...] = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_GROUPED_DIGIT_CANDIDATE_RE = re.compile(r"(?<!\d)\d(?:[\s-]?\d){11,18}(?!\d)")
_PLAIN_LONG_DIGIT_RE = re.compile(r"(?<!\d)\d{12,19}(?!\d)")
_SHORT_SECRET_DIGIT_RE = re.compile(r"(?<!\d)\d{3,6}(?!\d)")
_CURRENCY_PREFIX_RE = re.compile(r"(?:₹|rs\.?|inr|rupees?)\s*$", re.IGNORECASE)
_BENIGN_WARNING_RE = re.compile(
    r"\b(?:never\s+(?:ask|share|disclose|give)|do\s+not\s+share|don't\s+share|"
    r"will\s+not\s+ask|won't\s+ask)\b",
    re.IGNORECASE,
)
_SOLICIT_VERB_RE = re.compile(
    r"\b(?:share|tell|give|provide|read(?:\s+out)?|send|confirm|enter|say|mention|"
    r"what\s+is|repeat|type)\b",
    re.IGNORECASE,
)


def is_valid_luhn(digits: str) -> bool:
    """Validate a numeric string with the Luhn mod-10 checksum."""
    if not digits.isdigit() or not digits.isascii() or len(set(digits)) <= 1:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def generate_luhn_check_digit(prefix: str) -> str:
    """Compute the Luhn check digit to append to a numeric prefix."""
    if not prefix.isdigit() or not prefix.isascii():
        raise ValueError("prefix must contain ASCII digits only")
    total = 0
    for idx, ch in enumerate(reversed(prefix), start=1):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return str((10 - (total % 10)) % 10)


def is_valid_verhoeff(digits: str) -> bool:
    """Validate a numeric string with the Verhoeff dihedral-group D5 checksum."""
    if not digits.isdigit() or not digits.isascii() or len(set(digits)) <= 1:
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][ord(ch) - 48]]
    return c == 0


def compute_verhoeff_check_digit(prefix: str) -> str:
    """Compute the Verhoeff check digit to append to a numeric payload."""
    if not prefix.isdigit() or not prefix.isascii():
        raise ValueError("prefix must contain ASCII digits only")
    c = 0
    for idx, ch in enumerate(reversed(prefix), start=1):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][ord(ch) - 48]]
    return str(_VERHOEFF_INV[c])


def _mask_digits(digits: str) -> str:
    if len(digits) <= 4:
        return "*" * len(digits)
    return ("*" * (len(digits) - 4)) + digits[-4:]


class PiiPciDetector:
    """Algorithmic PII & PCI detector with zero clear-text secret logging."""

    def __init__(self, policy: PolicyConfig) -> None:
        self._cfg = policy.pii_pci_rules
        self._valid_aadhaar_first: frozenset[int] = frozenset(
            self._cfg.aadhaar.valid_first_digits
        )
        self._pan_re = re.compile(rf"\b({self._cfg.pan_card.pattern})\b", re.IGNORECASE)
        self._otp_keywords_sorted = sorted(
            (kw.lower() for kw in self._cfg.otp_cvv.solicitation_keywords),
            key=len,
            reverse=True,
        )
        self._otp_kw_re = re.compile(
            r"\b(?:" + "|".join(re.escape(kw) for kw in self._otp_keywords_sorted) + r")\b",
            re.IGNORECASE,
        )
        self._valid_secret_lengths: frozenset[int] = frozenset(self._cfg.otp_cvv.digit_lengths)

    def _collect_long_digit_candidates(
        self, normalized: NormalizedTurn
    ) -> list[tuple[str, str, int | None, int | None]]:
        """Return (digits, raw_or_source_span, start_in_cleaned, end_in_cleaned)."""
        candidates: list[tuple[str, str, int | None, int | None]] = []
        seen_digits: set[str] = set()

        for match in _GROUPED_DIGIT_CANDIDATE_RE.finditer(normalized.cleaned_text):
            raw_span = match.group(0)
            digits = "".join(ch for ch in raw_span if ch.isdigit())
            if digits and digits not in seen_digits:
                seen_digits.add(digits)
                candidates.append((digits, raw_span, match.start(), match.end()))

        for span in normalized.digit_spans:
            if len(span.digits) >= 12 and span.digits not in seen_digits:
                seen_digits.add(span.digits)
                candidates.append((span.digits, span.source_text, None, None))

        for match in _PLAIN_LONG_DIGIT_RE.finditer(normalized.normalized_digits_text):
            digits = match.group(0)
            if digits not in seen_digits:
                seen_digits.add(digits)
                candidates.append((digits, digits, None, None))

        return candidates

    def scan(
        self, turn: CallTurn, normalized: NormalizedTurn
    ) -> tuple[list[Violation], str | None]:
        """Scan turn for card PAN, Aadhaar, PAN card, and contextual OTP/CVV."""
        violations: list[Violation] = []
        redacted = normalized.cleaned_text
        did_redact = False
        has_digits = any(ch.isdigit() for ch in normalized.normalized_digits_text)

        long_candidates = (
            self._collect_long_digit_candidates(normalized) if has_digits else []
        )

        # 1. Payment Card (Luhn)
        card_cfg = self._cfg.card_pan
        if card_cfg.enabled and long_candidates:
            for digits, source_span, start, end in long_candidates:
                if not (card_cfg.min_digits <= len(digits) <= card_cfg.max_digits):
                    continue
                if card_cfg.validate_luhn and not is_valid_luhn(digits):
                    continue
                masked = _mask_digits(digits)
                violations.append(
                    Violation(
                        code=card_cfg.violation_code,
                        category="PCI_CARD",
                        severity=card_cfg.severity,
                        tier=DetectionTier.TIER_1_LEXICAL_PII,
                        turn_seq=turn.turn_seq,
                        description=f"Luhn-valid payment card number detected ({masked}).",
                        matched_span=card_cfg.redact_token,
                        start_char=start,
                        end_char=end,
                        metadata={"masked_last4": digits[-4:], "length": len(digits)},
                    )
                )
                if source_span in redacted:
                    redacted = redacted.replace(source_span, card_cfg.redact_token)
                    did_redact = True

        # 2. Aadhaar (12 digits, first digit 2-9, Verhoeff)
        aadhaar_cfg = self._cfg.aadhaar
        if aadhaar_cfg.enabled and long_candidates:
            for digits, source_span, start, end in long_candidates:
                if len(digits) != aadhaar_cfg.length:
                    continue
                if (ord(digits[0]) - 48) not in self._valid_aadhaar_first:
                    continue
                if aadhaar_cfg.validate_verhoeff and not is_valid_verhoeff(digits):
                    continue
                masked = _mask_digits(digits)
                violations.append(
                    Violation(
                        code=aadhaar_cfg.violation_code,
                        category="PII_AADHAAR",
                        severity=aadhaar_cfg.severity,
                        tier=DetectionTier.TIER_1_LEXICAL_PII,
                        turn_seq=turn.turn_seq,
                        description=f"Verhoeff-valid Aadhaar number detected ({masked}).",
                        matched_span=aadhaar_cfg.redact_token,
                        start_char=start,
                        end_char=end,
                        metadata={"masked_last4": digits[-4:]},
                    )
                )
                if source_span in redacted:
                    redacted = redacted.replace(source_span, aadhaar_cfg.redact_token)
                    did_redact = True

        # 3. Indian PAN Card
        pan_cfg = self._cfg.pan_card
        if pan_cfg.enabled and has_digits:
            for match in self._pan_re.finditer(normalized.cleaned_text):
                raw_pan = match.group(1)
                violations.append(
                    Violation(
                        code=pan_cfg.violation_code,
                        category="PII_PAN",
                        severity=pan_cfg.severity,
                        tier=DetectionTier.TIER_1_LEXICAL_PII,
                        turn_seq=turn.turn_seq,
                        description="Indian PAN identifier detected.",
                        matched_span=pan_cfg.redact_token,
                        start_char=match.start(),
                        end_char=match.end(),
                    )
                )
                redacted = redacted.replace(raw_pan, pan_cfg.redact_token)
                did_redact = True

        # 4. Contextual OTP / CVV / PIN detection & solicitation
        otp_cfg = self._cfg.otp_cvv
        if otp_cfg.enabled:
            otp_detected = False
            if has_digits:
                texts_to_check = [normalized.cleaned_text]
                if normalized.normalized_digits_text != normalized.cleaned_text:
                    texts_to_check.append(normalized.normalized_digits_text)

                for text_view in texts_to_check:
                    kw_matches = list(self._otp_kw_re.finditer(text_view))
                    if not kw_matches:
                        continue

                    for dig_match in _SHORT_SECRET_DIGIT_RE.finditer(text_view):
                        digits = dig_match.group(0)
                        if len(digits) not in self._valid_secret_lengths:
                            continue
                        prefix_ctx = text_view[max(0, dig_match.start() - 12) : dig_match.start()]
                        if _CURRENCY_PREFIX_RE.search(prefix_ctx):
                            continue

                        near_kw = any(
                            abs(dig_match.start() - kw.end()) <= 45
                            or abs(kw.start() - dig_match.end()) <= 45
                            or (kw.start() <= dig_match.start() and dig_match.end() <= kw.end() + 45)
                            for kw in kw_matches
                        )
                        if not near_kw:
                            continue

                        local_window = text_view[
                            max(0, dig_match.start() - 60) : min(
                                len(text_view), dig_match.end() + 40
                            )
                        ]
                        if _BENIGN_WARNING_RE.search(local_window):
                            continue

                        violations.append(
                            Violation(
                                code=otp_cfg.violation_code,
                                category="PCI_OTP_CVV",
                                severity=otp_cfg.severity,
                                tier=DetectionTier.TIER_1_LEXICAL_PII,
                                turn_seq=turn.turn_seq,
                                description="Sensitive OTP/CVV/PIN digits detected in secret context.",
                                matched_span=otp_cfg.redact_token,
                                metadata={"length": len(digits)},
                            )
                        )
                        if digits in redacted:
                            redacted = redacted.replace(digits, otp_cfg.redact_token)
                            did_redact = True
                        else:
                            for span in normalized.digit_spans:
                                if span.digits == digits and span.source_text in redacted:
                                    redacted = redacted.replace(
                                        span.source_text, otp_cfg.redact_token
                                    )
                                    did_redact = True
                        otp_detected = True
                        break
                    if otp_detected:
                        break

            # Also catch explicit AGENT solicitation of OTP/CVV/PIN even without digits.
            if not otp_detected and turn.speaker == Speaker.AGENT:
                for kw_match in self._otp_kw_re.finditer(normalized.cleaned_text):
                    win_start = max(0, kw_match.start() - 55)
                    win_end = min(len(normalized.cleaned_text), kw_match.end() + 35)
                    window = normalized.cleaned_text[win_start:win_end]
                    if _BENIGN_WARNING_RE.search(window):
                        continue
                    if _SOLICIT_VERB_RE.search(window):
                        violations.append(
                            Violation(
                                code=otp_cfg.violation_code,
                                category="PCI_OTP_CVV",
                                severity=otp_cfg.severity,
                                tier=DetectionTier.TIER_1_LEXICAL_PII,
                                turn_seq=turn.turn_seq,
                                description=(
                                    f"Agent solicited sensitive authentication secret "
                                    f"({kw_match.group(0).lower()})."
                                ),
                                matched_span=kw_match.group(0),
                                start_char=kw_match.start(),
                                end_char=kw_match.end(),
                            )
                        )
                        break

        return violations, (redacted if did_redact else None)
