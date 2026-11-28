"""WP2: Bangla sentence segmentation edge cases."""

from __future__ import annotations

from src.data.segment import segment_sentences


def test_splits_on_danda():
    text = "আমি বাংলা ভালোবাসি। এটা আমার ভাষা।"
    assert segment_sentences(text) == ["আমি বাংলা ভালোবাসি।", "এটা আমার ভাষা।"]


def test_splits_on_question_and_exclamation():
    text = "তুমি কেমন আছ? আমি ভালো আছি!"
    assert segment_sentences(text) == ["তুমি কেমন আছ?", "আমি ভালো আছি!"]


def test_empty_input_returns_empty_list():
    assert segment_sentences("   ") == []


def test_text_without_enders_is_one_span():
    text = "একটানা বাক্য শেষ চিহ্ন ছাড়া"
    assert segment_sentences(text) == [text]
