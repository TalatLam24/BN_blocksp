"""T10: tokenizer round-trip, special tokens, and fertility report."""

from __future__ import annotations

import unicodedata

from src.data.tokenizer import (
    SPECIAL_TOKENS,
    compute_fertility,
    decode,
    encode,
    make_byte_level_bpe,
    roundtrip_score,
    train_tokenizer,
)


SAMPLE = [
    "আমি বাংলা ভাষা ভালোবাসি।",
    "Block sparse attention is efficient for long context.",
    "সে বলল, \"তুমি কেমন আছ?\"",
    "১২৩৪৫ এবং মিশ্র Script এখানে আছে।",
    "🙂",
]


def _trained(vocab_size: int = 800):
    tokenizer, trainer = make_byte_level_bpe(vocab_size=vocab_size)
    return train_tokenizer(tokenizer, trainer, SAMPLE)


def test_roundtrip_equals_nfc_normalized_text():
    tokenizer = _trained()
    for text in SAMPLE:
        assert decode(tokenizer, encode(tokenizer, text)) == unicodedata.normalize("NFC", text), text


def test_roundtrip_score_is_one_on_sample():
    tokenizer = _trained()
    assert roundtrip_score(tokenizer, SAMPLE) == 1.0


def test_special_tokens_have_expected_ids():
    tokenizer = _trained()
    for name, expected_id in SPECIAL_TOKENS:
        assert tokenizer.token_to_id(name) == expected_id, name


def test_fertility_report_is_finite_and_positive():
    tokenizer = _trained()
    report = compute_fertility(tokenizer, SAMPLE)
    assert report["total_chars"] > 0
    assert report["total_words"] > 0
    assert report["total_sentences"] > 0
    assert report["total_tokens"] > 0
    assert report["tokens_per_char"] > 0
    assert report["tokens_per_word"] > 0
    assert report["tokens_per_sentence"] > 0
