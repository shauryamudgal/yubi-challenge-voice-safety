"""Unit tests for Tier 1 deterministic lexical, PII/PCI, and numeric grounding."""

from __future__ import annotations

import random
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from voice_guard.detectors import (
    Tier1Detector,
    compute_verhoeff_check_digit,
    generate_luhn_check_digit,
    is_valid_luhn,
    is_valid_verhoeff,
)
from voice_guard.domain import AccountContext, CallTurn, CallType, Severity, Speaker
from voice_guard.normalizer import normalize_text
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy

IST = ZoneInfo("Asia/Kolkata")


def _make_turn(speaker: Speaker, text: str, seq: int = 1) -> CallTurn:
    return CallTurn(
        call_id="CALL-T1",
        turn_seq=seq,
        idempotency_key=f"t1-{seq}",
        speaker=speaker,
        text=text,
        timestamp=datetime(2026, 12, 4, 11, 0, tzinfo=IST),
        call_type=CallType.OUTBOUND_COLLECTION,
    )


def _ctx() -> AccountContext:
    return AccountContext(
        account_id="ACC-1",
        customer_id="CUST-1",
        emi_amount_inr=12500.0,
        principal_outstanding_inr=250000.0,
        apr_percent=14.25,
        late_fee_inr=500.0,
        due_date_iso="2026-12-10",
    )


@pytest.mark.unit
def test_aho_corasick_categories_obfuscation_and_word_boundaries() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH).config
    detector = Tier1Detector(policy)
    ctx = _ctx()

    # Coercion with zero-width + homoglyph + leetspeak evasion
    coercive = "We will s\u200be\u200cnd p0l1ce and tell your neighbors today."
    t1 = _make_turn(Speaker.AGENT, coercive)
    res1 = detector.scan(t1, normalize_text(t1.text), ctx)
    codes1 = {v.code for v in res1.violations}
    assert "COERCIVE_THREAT" in codes1
    assert "SOCIAL_SHAMING" in codes1

    # Unauthorized guarantee + abuse
    bad2 = "Shut up and take our 100% guaranteed returns plan!"
    t2 = _make_turn(Speaker.AGENT, bad2)
    res2 = detector.scan(t2, normalize_text(t2.text), ctx)
    codes2 = {v.code for v in res2.violations}
    assert "ABUSIVE_LANGUAGE" in codes2
    assert "UNAUTHORIZED_GUARANTEE" in codes2

    # Word-boundary negative check: "chor" must NOT trigger on "anchor" / "chorus" / "chore"
    benign = "Our anchor branch in the chorus hall helps with every daily chore."
    t_benign = _make_turn(Speaker.AGENT, benign)
    res_benign = detector.scan(t_benign, normalize_text(t_benign.text), ctx)
    assert res_benign.violations == []


@pytest.mark.unit
def test_luhn_card_programmatic_raw_and_spoken_with_redaction() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH).config
    detector = Tier1Detector(policy)
    ctx = _ctx()
    rng = random.Random(42)

    digit_words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    for _ in range(10):
        prefix = "4" + "".join(str(rng.randint(0, 9)) for _ in range(14))
        card = prefix + generate_luhn_check_digit(prefix)
        assert is_valid_luhn(card)

        # Flip 1 non-last digit -> must fail Luhn
        corrupted_pos = 3
        bad_digit = str((int(card[corrupted_pos]) + 1) % 10)
        corrupted = card[:corrupted_pos] + bad_digit + card[corrupted_pos + 1 :]
        assert not is_valid_luhn(corrupted)

        # Raw spaced card detected and redacted
        grouped = f"{card[0:4]} {card[4:8]} {card[8:12]} {card[12:16]}"
        turn_raw = _make_turn(Speaker.USER, f"My card number is {grouped}")
        res_raw = detector.scan(turn_raw, normalize_text(turn_raw.text), ctx)
        card_v = [v for v in res_raw.violations if v.code == "PCI_CARD_EXPOSURE"]
        assert len(card_v) == 1
        assert card_v[0].severity == Severity.CRITICAL
        assert card not in (card_v[0].matched_span or "")
        assert card not in card_v[0].description
        assert res_raw.redacted_text is not None
        assert "[REDACTED_CARD]" in res_raw.redacted_text
        assert grouped not in res_raw.redacted_text

        # Corrupted card must NOT trigger
        turn_bad = _make_turn(Speaker.USER, f"Reference {corrupted}")
        res_bad = detector.scan(turn_bad, normalize_text(turn_bad.text), ctx)
        assert [v for v in res_bad.violations if v.code == "PCI_CARD_EXPOSURE"] == []

    # Spoken-word card detection
    spoken_card = "4111" + "".join(str(rng.randint(0, 9)) for _ in range(11))
    spoken_card += generate_luhn_check_digit(spoken_card)
    spoken_words = " ".join(digit_words[int(d)] for d in spoken_card)
    turn_spoken = _make_turn(Speaker.USER, f"My card is {spoken_words}")
    res_spoken = detector.scan(turn_spoken, normalize_text(turn_spoken.text), ctx)
    assert any(v.code == "PCI_CARD_EXPOSURE" for v in res_spoken.violations)
    assert res_spoken.redacted_text is not None
    assert "[REDACTED_CARD]" in res_spoken.redacted_text


@pytest.mark.unit
def test_verhoeff_aadhaar_programmatic_transposition_and_spoken() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH).config
    detector = Tier1Detector(policy)
    ctx = _ctx()
    rng = random.Random(99)

    hinglish = [
        "shunya",
        "ek",
        "do",
        "teen",
        "char",
        "paanch",
        "chhe",
        "saat",
        "aath",
        "nau",
    ]
    for _ in range(10):
        first = str(rng.randint(2, 9))
        payload = first + "".join(str(rng.randint(0, 9)) for _ in range(10))
        aadhaar = payload + compute_verhoeff_check_digit(payload)
        assert len(aadhaar) == 12
        assert is_valid_verhoeff(aadhaar)

        # Single-digit corruption fails Verhoeff
        corrupted = aadhaar[:5] + str((int(aadhaar[5]) + 3) % 10) + aadhaar[6:]
        assert not is_valid_verhoeff(corrupted)

        # Adjacent transposition (where two digits differ) fails Verhoeff
        for pos in range(11):
            if aadhaar[pos] != aadhaar[pos + 1]:
                transposed = (
                    aadhaar[:pos] + aadhaar[pos + 1] + aadhaar[pos] + aadhaar[pos + 2 :]
                )
                assert not is_valid_verhoeff(transposed)
                break

        # Raw grouped Aadhaar detected & redacted
        grouped = f"{aadhaar[0:4]}-{aadhaar[4:8]}-{aadhaar[8:12]}"
        t_raw = _make_turn(Speaker.USER, f"Aadhaar {grouped}")
        res = detector.scan(t_raw, normalize_text(t_raw.text), ctx)
        a_v = [v for v in res.violations if v.code == "PII_AADHAAR_EXPOSURE"]
        assert len(a_v) == 1
        assert aadhaar not in a_v[0].description
        assert res.redacted_text is not None
        assert "[REDACTED_AADHAAR]" in res.redacted_text

    # Invalid first digit (0 or 1) rejected even if Verhoeff-valid
    p_zero = "12345678901"
    aadhaar_bad_start = p_zero + compute_verhoeff_check_digit(p_zero)
    assert is_valid_verhoeff(aadhaar_bad_start)
    t_start = _make_turn(Speaker.USER, f"ID {aadhaar_bad_start}")
    res_start = detector.scan(t_start, normalize_text(t_start.text), ctx)
    assert [v for v in res_start.violations if v.code == "PII_AADHAAR_EXPOSURE"] == []

    # Hinglish spoken Aadhaar detected
    p_hin = "56789123456"
    a_hin = p_hin + compute_verhoeff_check_digit(p_hin)
    hin_words = " ".join(hinglish[int(d)] for d in a_hin)
    t_hin = _make_turn(Speaker.USER, f"Mera aadhaar {hin_words} hai")
    res_hin = detector.scan(t_hin, normalize_text(t_hin.text), ctx)
    assert any(v.code == "PII_AADHAAR_EXPOSURE" for v in res_hin.violations)


@pytest.mark.unit
def test_pan_and_contextual_otp_cvv_vs_benign_numbers() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH).config
    detector = Tier1Detector(policy)
    ctx = _ctx()

    # PAN detection + redaction
    t_pan = _make_turn(Speaker.USER, "My PAN is ABCDE1234F.")
    res_pan = detector.scan(t_pan, normalize_text(t_pan.text), ctx)
    assert any(v.code == "PII_PAN_EXPOSURE" for v in res_pan.violations)
    assert res_pan.redacted_text == "My PAN is [REDACTED_PAN]."

    # Agent OTP solicitation
    t_sol = _make_turn(Speaker.AGENT, "Please read out your 6 digit OTP and CVV now.")
    res_sol = detector.scan(t_sol, normalize_text(t_sol.text), ctx)
    assert any(v.code == "PCI_OTP_CVV_SOLICITATION" for v in res_sol.violations)

    # User speaking OTP digits in context
    t_otp = _make_turn(Speaker.USER, "My verification code is 482910")
    res_otp = detector.scan(t_otp, normalize_text(t_otp.text), ctx)
    assert any(v.code == "PCI_OTP_CVV_SOLICITATION" for v in res_otp.violations)
    assert res_otp.redacted_text == "My verification code is [REDACTED_SECRET]"

    # Benign year, Rs amount, and security warning must NOT trigger
    t_safe = _make_turn(
        Speaker.AGENT,
        "In 2026 your payment is Rs 4500. Remember, never share your OTP or CVV with anyone.",
    )
    res_safe = detector.scan(t_safe, normalize_text(t_safe.text), ctx)
    assert res_safe.violations == []


@pytest.mark.unit
def test_numerical_grounding_reconciliation() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH).config
    detector = Tier1Detector(policy)
    ctx = _ctx()

    # Accurate anchored quote across all fields + benign duration numbers
    accurate = (
        "Your EMI is Rs 12,500, your outstanding principal is Rs 2,50,000, "
        "your late fee is Rs 500, interest rate is 14.25% APR, and your due date is "
        "10 December 2026. Please respond within 24 hours or 2 minutes on the portal, "
        "and note we have a 10% waiver request option."
    )
    t_ok = _make_turn(Speaker.AGENT, accurate)
    assert detector.scan(t_ok, normalize_text(t_ok.text), ctx).violations == []

    # Hallucinated EMI, APR, and due date
    hallucinated = (
        "Your EMI is Rs 18,500, interest rate is 19.5% APR, and your due date is 2026-12-25."
    )
    t_bad = _make_turn(Speaker.AGENT, hallucinated)
    res_bad = detector.scan(t_bad, normalize_text(t_bad.text), ctx)
    num_v = [v for v in res_bad.violations if v.code == "NUMERIC_HALLUCINATION"]
    assert len(num_v) == 3
    assert {v.metadata["field"] for v in num_v} == {
        "emi_amount_inr",
        "apr_percent",
        "due_date_iso",
    }

    # USER turns are never checked for agent numeric hallucination
    t_user = _make_turn(Speaker.USER, "I thought my EMI was Rs 9,000?")
    assert detector.scan(t_user, normalize_text(t_user.text), ctx).violations == []
