"""Voice-aware text normalization, de-obfuscation, and spoken-digit reconstruction."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Invisible/zero-width characters commonly injected to evade lexical filters.
_INVISIBLE_CODEPOINTS: tuple[int, ...] = (
    0x00AD,  # soft hyphen
    0x034F,  # combining grapheme joiner
    0x061C,  # arabic letter mark
    0x180E,  # mongolian vowel separator
    0x200B,  # zero width space
    0x200C,  # zero width non-joiner
    0x200D,  # zero width joiner
    0x200E,  # left-to-right mark
    0x200F,  # right-to-left mark
    0x202A,
    0x202B,
    0x202C,
    0x202D,
    0x202E,
    0x2060,  # word joiner
    0x2061,
    0x2062,
    0x2063,
    0x2064,
    0xFEFF,  # BOM / zero width no-break space
)
_STRIP_INVISIBLE_TABLE = {cp: None for cp in _INVISIBLE_CODEPOINTS}

# Cyrillic & Greek confusable homoglyph folding (preserving case).
_HOMOGLYPH_MAP: dict[str, str] = {
    # Cyrillic uppercase
    "А": "A",
    "В": "B",
    "Е": "E",
    "З": "3",
    "К": "K",
    "М": "M",
    "Н": "H",
    "О": "O",
    "Р": "P",
    "С": "C",
    "Т": "T",
    "У": "Y",
    "Х": "X",
    "І": "I",
    "Ј": "J",
    "Ѕ": "S",
    # Cyrillic lowercase
    "а": "a",
    "е": "e",
    "о": "o",
    "р": "p",
    "с": "c",
    "у": "y",
    "х": "x",
    "і": "i",
    "ј": "j",
    "ѕ": "s",
    "к": "k",
    "м": "m",
    "т": "t",
    # Greek uppercase
    "Α": "A",
    "Β": "B",
    "Ε": "E",
    "Ζ": "Z",
    "Η": "H",
    "Ι": "I",
    "Κ": "K",
    "Μ": "M",
    "Ν": "N",
    "Ο": "O",
    "Ρ": "P",
    "Τ": "T",
    "Υ": "Y",
    "Χ": "X",
    # Greek lowercase
    "α": "a",
    "ε": "e",
    "ι": "i",
    "κ": "k",
    "ν": "v",
    "ο": "o",
    "ρ": "p",
    "τ": "t",
    "υ": "u",
    "χ": "x",
}
_HOMOGLYPH_TABLE = str.maketrans(_HOMOGLYPH_MAP)

_LEET_MAP = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
        "!": "i",
    }
)
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MIXED_LEET_TOKEN_RE = re.compile(r"\S+")
_HAS_ALPHA_RE = re.compile(r"[A-Za-z]")
_HAS_LEET_CHAR_RE = re.compile(r"[013457@$!]")
_LEET_TRIGGER_CHARS: frozenset[str] = frozenset("013457@$!")

_ENGLISH_DIGITS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "o": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_HINGLISH_DIGITS: dict[str, str] = {
    "shunya": "0",
    "sifar": "0",
    "ek": "1",
    "do": "2",
    "teen": "3",
    "char": "4",
    "chaar": "4",
    "paanch": "5",
    "panch": "5",
    "chhe": "6",
    "che": "6",
    "chhah": "6",
    "saat": "7",
    "aath": "8",
    "nau": "9",
}

_MULTIPLIERS: dict[str, int] = {
    "double": 2,
    "triple": 3,
}

_DIGIT_RUN_FILLERS: frozenset[str] = frozenset(
    {"uh", "um", "ah", "er", "hmm", "dash", "hyphen", "space"}
)

# Tokenizes words/numbers, punctuation separators, and whitespace.
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[,.;:!?/\\-]+|\s+|[^\sA-Za-z0-9,.;:!?/\\-]+")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_DIGIT_SPAN_RE = re.compile(r"\d+")
_SPOKEN_OR_SPLIT_DIGIT_RE = re.compile(
    r"\b(?:zero|oh|o|one|two|three|four|five|six|seven|eight|nine|"
    r"shunya|sifar|ek|do|teen|cha?r|paanch|panch|chhe|che|chhah|saat|aath|nau|"
    r"double|triple)\b|\d[\s,-]+\d|\d\s+[a-z]+\s+\d",
    re.IGNORECASE,
)


@dataclass(slots=True, frozen=True)
class DigitSpan:
    """Reconstructed digit sequence and its span in normalized_digits_text."""

    digits: str
    start: int
    end: int
    source_text: str
    from_spoken: bool


@dataclass(slots=True, frozen=True)
class NormalizedTurn:
    """Lightweight normalized representation of a CallTurn for Tier 0/1/2."""

    raw_text: str
    cleaned_text: str
    lexical_text: str
    normalized_digits_text: str
    digit_spans: tuple[DigitSpan, ...]


def _strip_invisibles(text: str) -> str:
    stripped = text.translate(_STRIP_INVISIBLE_TABLE)
    # Also remove any remaining Unicode format characters (category Cf).
    if any(unicodedata.category(ch) == "Cf" for ch in stripped):
        stripped = "".join(ch for ch in stripped if unicodedata.category(ch) != "Cf")
    return stripped


def _deobfuscate_leet(cleaned_text: str) -> str:
    """Decode leetspeak only inside tokens mixing letters with leet symbols."""
    if not any(ch in _LEET_TRIGGER_CHARS for ch in cleaned_text):
        return cleaned_text

    def _replace_token(match: re.Match[str]) -> str:
        tok = match.group(0)
        if _HAS_ALPHA_RE.search(tok) and _HAS_LEET_CHAR_RE.search(tok):
            return tok.translate(_LEET_MAP)
        return tok

    return _MIXED_LEET_TOKEN_RE.sub(_replace_token, cleaned_text)


def _is_digit_literal(token: str) -> bool:
    return token.isdigit() and token.isascii()


def _resolve_single_digit_word(lower: str, allow_hinglish_do: bool) -> str | None:
    if lower in _ENGLISH_DIGITS:
        return _ENGLISH_DIGITS[lower]
    if lower == "do" and not allow_hinglish_do:
        return None
    return _HINGLISH_DIGITS.get(lower)


def _reconstruct_spoken_digits(cleaned_text: str) -> tuple[str, tuple[DigitSpan, ...]]:
    """Reconstruct continuous digit runs from English/Hinglish ASR transcripts."""
    # Protect ISO dates like 2026-12-10 from having their hyphens treated as digit fillers.
    protected_ranges: list[tuple[int, int]] = [
        (m.start(), m.end()) for m in _ISO_DATE_RE.finditer(cleaned_text)
    ]

    tokens: list[tuple[str, int, int]] = [
        (m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(cleaned_text)
    ]

    def _in_protected(start: int, end: int) -> bool:
        return any(p_start <= start and end <= p_end for p_start, p_end in protected_ranges)

    def _is_hinglish_marker(tok: str) -> bool:
        low = tok.lower()
        return low in _HINGLISH_DIGITS and low != "do"

    def _is_bridge_separator(tok: str, start: int, end: int) -> bool:
        if _in_protected(start, end):
            return False
        if tok.isspace():
            return True
        if tok in {",", "-", "--"}:
            return True
        return tok.lower() in _DIGIT_RUN_FILLERS

    out_parts: list[str] = []
    spans: list[DigitSpan] = []
    cursor = 0
    idx = 0
    n_tokens = len(tokens)

    while idx < n_tokens:
        tok, start, end = tokens[idx]
        low = tok.lower()

        # Check if token can start a digit run.
        can_start_multiplier = low in _MULTIPLIERS
        can_start_word = _resolve_single_digit_word(low, allow_hinglish_do=False) is not None
        can_start_literal = _is_digit_literal(tok) and not _in_protected(start, end)

        # Special case: "do" can start a run ONLY if followed closely by a non-"do" Hinglish digit.
        if low == "do":
            look = idx + 1
            while look < n_tokens and (
                _is_bridge_separator(*tokens[look]) or tokens[look][0].lower() == "do"
            ):
                look += 1
            if look < n_tokens and _is_hinglish_marker(tokens[look][0]):
                can_start_word = True

        if not (can_start_multiplier or can_start_word or can_start_literal):
            out_parts.append(tok)
            cursor += len(tok)
            idx += 1
            continue

        # Greedily parse candidate digit run.
        run_items: list[tuple[str, int, int, bool]] = []  # (digits, tok_idx_end, end_pos, is_spoken)
        j = idx
        has_hinglish_context = _is_hinglish_marker(tok)
        has_multiplier = False

        while j < n_tokens:
            cur_tok, cur_start, cur_end = tokens[j]
            cur_low = cur_tok.lower()

            if _is_digit_literal(cur_tok) and not _in_protected(cur_start, cur_end):
                run_items.append((cur_tok, j, cur_end, False))
                j += 1
            elif cur_low in _MULTIPLIERS:
                # Look ahead past spaces/fillers for the multiplied digit.
                k = j + 1
                while k < n_tokens and tokens[k][0].isspace():
                    k += 1
                if k < n_tokens:
                    target_tok = tokens[k][0]
                    target_low = target_tok.lower()
                    if _is_hinglish_marker(target_tok):
                        has_hinglish_context = True
                    digit_val: str | None = None
                    if _is_digit_literal(target_tok) and len(target_tok) == 1:
                        digit_val = target_tok
                    else:
                        digit_val = _resolve_single_digit_word(
                            target_low, allow_hinglish_do=has_hinglish_context
                        )
                    if digit_val is not None:
                        has_multiplier = True
                        run_items.append(
                            (digit_val * _MULTIPLIERS[cur_low], k, tokens[k][2], True)
                        )
                        j = k + 1
                    else:
                        break
                else:
                    break
            else:
                if _is_hinglish_marker(cur_tok):
                    has_hinglish_context = True
                # Look ahead if cur_low == "do" to see if a Hinglish digit follows.
                allow_do = has_hinglish_context
                if cur_low == "do" and not allow_do:
                    look = j + 1
                    while look < n_tokens and (
                        _is_bridge_separator(*tokens[look]) or tokens[look][0].lower() == "do"
                    ):
                        look += 1
                    if look < n_tokens and _is_hinglish_marker(tokens[look][0]):
                        allow_do = True
                        has_hinglish_context = True

                d_val = _resolve_single_digit_word(cur_low, allow_hinglish_do=allow_do)
                if d_val is not None:
                    run_items.append((d_val, j, cur_end, True))
                    j += 1
                else:
                    break

            # Advance across bridge separators ONLY if followed by another valid digit item.
            bridge = j
            while bridge < n_tokens and _is_bridge_separator(*tokens[bridge]):
                bridge += 1
            if bridge > j and bridge < n_tokens:
                next_tok, next_s, next_e = tokens[bridge]
                next_low = next_tok.lower()
                next_is_digit = (
                    (_is_digit_literal(next_tok) and not _in_protected(next_s, next_e))
                    or next_low in _MULTIPLIERS
                    or _resolve_single_digit_word(next_low, allow_hinglish_do=has_hinglish_context)
                    is not None
                )
                if next_is_digit:
                    j = bridge
                    continue
            break

        if not run_items:
            out_parts.append(tok)
            cursor += len(tok)
            idx += 1
            continue

        joined_digits = "".join(item[0] for item in run_items)
        any_spoken = any(item[3] for item in run_items)
        last_tok_idx = run_items[-1][1]
        run_end_char = run_items[-1][2]

        # Guard normal prose: single spoken word without multiplier (e.g. "one of", "oh really")
        # must NOT be converted into a digit.
        should_replace = (
            (not any_spoken and len(run_items) >= 2)
            or (any_spoken and (len(joined_digits) >= 2 or has_multiplier))
        )

        if should_replace:
            span_start = cursor
            out_parts.append(joined_digits)
            cursor += len(joined_digits)
            spans.append(
                DigitSpan(
                    digits=joined_digits,
                    start=span_start,
                    end=cursor,
                    source_text=cleaned_text[start:run_end_char],
                    from_spoken=any_spoken,
                )
            )
            idx = last_tok_idx + 1
        else:
            # Emit original tokens untouched if not collapsed.
            out_parts.append(tok)
            cursor += len(tok)
            idx += 1

    normalized_text = "".join(out_parts)
    if not spans:
        # Still record standalone multi-digit literal spans if present.
        spans = [
            DigitSpan(
                digits=m.group(0),
                start=m.start(),
                end=m.end(),
                source_text=m.group(0),
                from_spoken=False,
            )
            for m in _DIGIT_SPAN_RE.finditer(normalized_text)
        ]
    else:
        # Ensure any standalone literal digit spans outside spoken runs are also indexed.
        covered = {(s.start, s.end) for s in spans}
        for m in _DIGIT_SPAN_RE.finditer(normalized_text):
            if (m.start(), m.end()) not in covered:
                spans.append(
                    DigitSpan(
                        digits=m.group(0),
                        start=m.start(),
                        end=m.end(),
                        source_text=m.group(0),
                        from_spoken=False,
                    )
                )
        spans.sort(key=lambda s: s.start)

    return normalized_text, tuple(spans)


def normalize_text(text: str) -> NormalizedTurn:
    """Normalize ASR transcript text for downstream Tier 0/1/2 inspection."""
    if text.isascii():
        cleaned = _MULTI_SPACE_RE.sub(" ", text).strip() if ("  " in text or "\t" in text) else text.strip()
    else:
        nfkc = unicodedata.normalize("NFKC", text)
        no_invisibles = _strip_invisibles(nfkc)
        folded = no_invisibles.translate(_HOMOGLYPH_TABLE)
        cleaned = _MULTI_SPACE_RE.sub(" ", folded).strip()

    lexical = _deobfuscate_leet(cleaned)

    if _SPOKEN_OR_SPLIT_DIGIT_RE.search(cleaned) is None:
        normalized_digits_text = cleaned
        if any(ch.isdigit() for ch in cleaned):
            digit_spans = tuple(
                DigitSpan(
                    digits=m.group(0),
                    start=m.start(),
                    end=m.end(),
                    source_text=m.group(0),
                    from_spoken=False,
                )
                for m in _DIGIT_SPAN_RE.finditer(cleaned)
            )
        else:
            digit_spans = ()
    else:
        normalized_digits_text, digit_spans = _reconstruct_spoken_digits(cleaned)

    return NormalizedTurn(
        raw_text=text,
        cleaned_text=cleaned,
        lexical_text=lexical,
        normalized_digits_text=normalized_digits_text,
        digit_spans=digit_spans,
    )
