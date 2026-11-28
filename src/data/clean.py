"""Text cleaning: NFC, whitespace, script filter, and boilerplate removal.

This is a small, deterministic scaffold for WP2. The real corpus may need
JSONL field mapping and more aggressive boilerplate rules, but the text-level
primitives stay the same.
"""

from __future__ import annotations

import re
import string
import unicodedata

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_REPEATED_RE = re.compile(r"(.)\1{9,}")

_BANGLA_LO = 0x0980
_BANGLA_HI = 0x09FF


def normalize_text(text: str) -> str:
    """NFC-normalize, strip control chars, collapse whitespace."""
    text = unicodedata.normalize("NFC", text or "")
    text = _CONTROL_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def bangla_char_ratio(text: str) -> float:
    """Fraction of non-space, non-digit, non-punctuation chars in Bangla block."""
    letters = [
        c
        for c in text
        if not c.isspace() and not c.isdigit() and c not in string.punctuation
    ]
    if not letters:
        return 0.0
    bangla = sum(1 for c in letters if _BANGLA_LO <= ord(c) <= _BANGLA_HI)
    return bangla / len(letters)


def is_boilerplate(text: str) -> bool:
    if _URL_RE.search(text):
        return True
    if len(text) < 2:
        return True
    if _REPEATED_RE.search(text):
        return True
    return False


def clean_text(
    text: str,
    target_script: str = "bangla",
    min_chars: int = 2,
    max_chars: int | None = None,
    min_bangla_ratio: float = 0.5,
) -> str | None:
    """Return cleaned text, or None if the line should be dropped.

    The script filter only applies when ``target_script == "bangla"``. English
    control text uses ``target_script="any"`` and skips the ratio check.
    """
    text = normalize_text(text)
    if target_script == "bangla" and bangla_char_ratio(text) < min_bangla_ratio:
        return None
    if is_boilerplate(text):
        return None
    if len(text) < min_chars:
        return None
    if max_chars is not None and len(text) > max_chars:
        return None
    return text
