"""WP2: text cleaning edge cases."""

from __future__ import annotations

import unicodedata

from src.data.clean import bangla_char_ratio, clean_text, normalize_text


def test_normalize_text_collapses_whitespace_and_control_chars():
    text = "a\u00a0 b\t\tc\x00"
    assert normalize_text(text) == "a b c"


def test_bangla_filter_drops_english_only_line():
    assert clean_text("Block sparse attention is efficient.", target_script="bangla") is None


def test_bangla_filter_keeps_bangla_line():
    out = clean_text("আমি বাংলা ভাষা ভালোবাসি।", target_script="bangla")
    assert out is not None
    assert out == unicodedata.normalize("NFC", "আমি বাংলা ভাষা ভালোবাসি।")


def test_url_line_is_boilerplate():
    assert clean_text("দেখুন https://example.com/bad-line", target_script="any") is None


def test_short_line_is_dropped():
    assert clean_text("অ", target_script="any", min_chars=2) is None


def test_bangla_char_ratio_is_bounded():
    assert bangla_char_ratio("আমি") == 1.0
    assert bangla_char_ratio("abc") == 0.0
