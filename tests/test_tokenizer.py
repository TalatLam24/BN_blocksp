"""T10: tokenizer round-trip, special tokens, and fertility report."""

from __future__ import annotations

import unicodedata

import pytest

from src.data.tokenizer import (
    CANDIDATE_BUILDERS,
    SPECIAL_TOKENS,
    compute_fertility,
    decode,
    encode,
    roundtrip_score,
    texts_hash,
    train_tokenizer,
    unk_rate,
)


SAMPLE = [
    "আমি বাংলা ভাষা ভালোবাসি।",
    "Block sparse attention is efficient for long context.",
    "সে বলল, \"তুমি কেমন আছ?\"",
    "১২৩৪৫ এবং মিশ্র Script এখানে আছে।",
    "🙂",
]

# The metaspace candidate has no byte fallback, so characters outside its
# trained vocabulary (like the emoji) become <unk> and cannot round-trip.
# Round-trip is asserted on characters the vocabulary actually covers.
RT_TEXTS = {
    "byte_level": SAMPLE,
    "metaspace": SAMPLE[:-1],
}


def _trained(candidate: str, vocab_size: int = 800):
    tokenizer, trainer = CANDIDATE_BUILDERS[candidate](vocab_size=vocab_size)
    return train_tokenizer(tokenizer, trainer, SAMPLE)


@pytest.mark.parametrize("candidate", ["byte_level", "metaspace"])
def test_roundtrip_equals_nfc_normalized_text(candidate):
    tokenizer = _trained(candidate)
    for text in RT_TEXTS[candidate]:
        assert decode(tokenizer, encode(tokenizer, text)) == unicodedata.normalize("NFC", text), text


@pytest.mark.parametrize("candidate", ["byte_level", "metaspace"])
def test_roundtrip_score_is_one_on_supported_text(candidate):
    tokenizer = _trained(candidate)
    assert roundtrip_score(tokenizer, RT_TEXTS[candidate]) == 1.0


@pytest.mark.parametrize("candidate", ["byte_level", "metaspace"])
def test_special_tokens_have_expected_ids(candidate):
    tokenizer = _trained(candidate)
    for name, expected_id in SPECIAL_TOKENS:
        assert tokenizer.token_to_id(name) == expected_id, name


@pytest.mark.parametrize("candidate", ["byte_level", "metaspace"])
def test_fertility_report_is_finite_and_positive(candidate):
    tokenizer = _trained(candidate)
    report = compute_fertility(tokenizer, SAMPLE)
    assert report["total_chars"] > 0
    assert report["total_words"] > 0
    assert report["total_sentences"] > 0
    assert report["total_tokens"] > 0
    assert report["tokens_per_char"] > 0
    assert report["tokens_per_word"] > 0
    assert report["tokens_per_sentence"] > 0


def test_unk_rate_detects_unknown_char_in_metaspace():
    # Train metaspace without the emoji, then encode text containing it.
    tokenizer, trainer = CANDIDATE_BUILDERS["metaspace"](vocab_size=800)
    tokenizer = train_tokenizer(tokenizer, trainer, SAMPLE[:-1])
    report = unk_rate(tokenizer, ["আমি বাংলা ভাষা 🙂 ভালোবাসি।"])
    assert report["unk_tokens"] >= 1
    assert 0.0 < report["unk_rate"] <= 1.0
    assert report["docs_with_unk"] == 1


def test_unk_rate_is_zero_for_byte_level():
    # Byte fallback means even unseen characters are encodable, so no <unk>.
    tokenizer, trainer = CANDIDATE_BUILDERS["byte_level"](vocab_size=800)
    tokenizer = train_tokenizer(tokenizer, trainer, SAMPLE[:-1])
    report = unk_rate(tokenizer, ["আমি বাংলা ভাষা 🎮 ভালোবাসি।"])
    assert report["unk_tokens"] == 0
    assert report["unk_rate"] == 0.0


def test_texts_hash_is_deterministic_and_order_sensitive():
    assert texts_hash(["a", "b"]) == texts_hash(["a", "b"])
    assert texts_hash(["a", "b"]) != texts_hash(["b", "a"])


def test_newlines_tabs_are_normalized_away_in_metaspace():
    # Eval texts contain literal newlines; the normalizer must map them to
    # spaces so they never become <unk>.
    tokenizer, trainer = CANDIDATE_BUILDERS["metaspace"](vocab_size=800)
    tokenizer = train_tokenizer(tokenizer, trainer, SAMPLE[:-1])
    report = unk_rate(tokenizer, ["আমি বাংলা\nভালোবাসি।\tএখানে।"])
    assert report["unk_tokens"] == 0
    assert report["unk_rate"] == 0.0


def test_roundtrip_matches_full_normalization():
    from src.data.tokenizer import normalize_text, roundtrip_equal

    tokenizer = _trained("metaspace")
    text = "আমি বাংলা\nভালোবাসি।"
    assert roundtrip_equal(tokenizer, text)
    assert decode(tokenizer, encode(tokenizer, text)) == normalize_text(text)
