"""Unit tests for voice-aware ASR transcript normalization and spoken-digit parsing."""

from __future__ import annotations

import pytest

from voice_guard.normalizer import normalize_text


@pytest.mark.unit
def test_nfkc_zero_width_and_homoglyph_deobfuscation() -> None:
    # Fullwidth + zero-width joiners/spaces + Cyrillic/Greek confusables
    obfuscated = "We will s\u200be\u200cn\ufeffd р\u00adolісe and аrrest yοu \uff54\uff4f\uff44\uff41\uff59."
    norm = normalize_text(obfuscated)
    assert norm.cleaned_text == "We will send police and arrest you today."
    assert "send police" in norm.lexical_text.lower()


@pytest.mark.unit
def test_leetspeak_only_deobfuscates_mixed_tokens() -> None:
    norm = normalize_text("Pay Rs 4500 or we s3nd p0l1ce and put you in j@1l")
    assert "4500" in norm.cleaned_text
    assert "4500" in norm.lexical_text
    assert "send police" in norm.lexical_text.lower()
    assert "jail" in norm.lexical_text.lower()


@pytest.mark.unit
def test_english_spoken_digits_multipliers_and_fillers() -> None:
    text = "My card is four, uh, one one one, um, one one, dash, double one, triple one, one two three four"
    # Wait: 4 + 1+1+1 + 1+1 + 11 + 111 + 1+2+3+4 -> "411111111111234"
    norm = normalize_text(text)
    assert "411111111111234" in norm.normalized_digits_text
    assert any(span.from_spoken and span.digits == "411111111111234" for span in norm.digit_spans)

    otp_norm = normalize_text("Code is triple zero oh double four")
    assert "000044" in otp_norm.normalized_digits_text


@pytest.mark.unit
def test_hinglish_spoken_digits() -> None:
    text = "Mera aadhaar ek do teen, uh, char paanch chhe saat aath nau shunya ek do hai"
    norm = normalize_text(text)
    assert "123456789012" in norm.normalized_digits_text
    assert any(span.from_spoken and span.digits == "123456789012" for span in norm.digit_spans)


@pytest.mark.unit
def test_normal_prose_words_not_corrupted() -> None:
    prose = (
        "Oh, we have one of our plans for you to consider today. "
        "Please do not call me again; I already won that waiver."
    )
    norm = normalize_text(prose)
    assert norm.normalized_digits_text == prose
    assert norm.digit_spans == ()

    mixed = "Please do confirm 4111 1111 1111 1111 before 2026-12-10."
    mixed_norm = normalize_text(mixed)
    assert (
        mixed_norm.normalized_digits_text
        == "Please do confirm 4111111111111111 before 2026-12-10."
    )
