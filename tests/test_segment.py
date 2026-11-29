"""WP2: Bangla sentence segmentation edge cases."""

from __future__ import annotations

from src.data.segment import sample_sentences, segment_sentences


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


def test_sample_sentences_returns_at_most_n_in_order():
    docs = [["a।", "b।"], ["c।"], ["d।", "e।", "f।"]]
    sample = sample_sentences(docs, 4)
    assert len(sample) == 4
    flat = [s for doc in docs for s in doc]
    assert [flat.index(s) for s in sample] == sorted(flat.index(s) for s in sample)


def test_sample_sentences_handles_small_corpus():
    docs = [["a।", "b।"]]
    assert sample_sentences(docs, 10) == ["a।", "b।"]
    assert sample_sentences(docs, 0) == []


def test_symbol_only_fragments_are_dropped():
    text = "আমি ভালো আছি।”"
    assert segment_sentences(text) == ["আমি ভালো আছি।"]


def test_all_punctuation_input_returns_empty():
    assert segment_sentences("!!!?''") == []


def test_short_real_sentences_are_kept():
    text = "কেন? ’"
    assert segment_sentences(text) == ["কেন?"]
