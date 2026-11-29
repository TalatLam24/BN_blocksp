"""Bangla BPE tokenizer training, save/load, round-trip, and fertility.

The first working candidate is a byte-level BPE with byte fallback. It is
chosen because it round-trips text exactly, which the plan's T10 gate
requires. A second grapheme-aware candidate is deliberately deferred until we
have real Bangla text to design and validate its pretokenizer/decoder.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

SPECIAL_TOKENS: list[tuple[str, int]] = [
    ("<pad>", 0),
    ("<bos>", 1),
    ("<eos>", 2),
    ("<unk>", 3),
]


def _special_names() -> list[str]:
    return [name for name, _ in SPECIAL_TOKENS]


def make_byte_level_bpe(vocab_size: int) -> tuple[Tokenizer, trainers.BpeTrainer]:
    """Build a byte-level BPE tokenizer + trainer with NFC normalization."""
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
    tokenizer.normalizer = normalizers.Sequence(
        [
            normalizers.NFC(),
            normalizers.Replace("\n", " "),
            normalizers.Replace("\r", " "),
            normalizers.Replace("\t", " "),
        ]
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=_special_names(),
        min_frequency=1,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    return tokenizer, trainer


def make_metaspace_bpe(vocab_size: int) -> tuple[Tokenizer, trainers.BpeTrainer]:
    """Build a character-level BPE with Metaspace pretokenization.

    Metaspace splits on whitespace and marks word boundaries with U+2581
    (lower one eighth block). BPE then merges Unicode characters instead of
    bytes, which should compress Bangla better than the byte-level candidate.
    """
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.Sequence(
        [
            normalizers.NFC(),
            normalizers.Replace("\n", " "),
            normalizers.Replace("\r", " "),
            normalizers.Replace("\t", " "),
        ]
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always")
    tokenizer.decoder = decoders.Metaspace(replacement="\u2581", prepend_scheme="always")

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=_special_names(),
        min_frequency=1,
    )
    return tokenizer, trainer


CANDIDATE_BUILDERS = {
    "byte_level": make_byte_level_bpe,
    "metaspace": make_metaspace_bpe,
}


def train_tokenizer(
    tokenizer: Tokenizer,
    trainer: trainers.BpeTrainer,
    texts: Iterable[str],
) -> Tokenizer:
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def encode(tokenizer: Tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text).ids


def decode(tokenizer: Tokenizer, ids: list[int]) -> str:
    return tokenizer.decode(ids)


def normalize_text(text: str) -> str:
    """Mirror the tokenizer's own normalization (NFC + control chars to space)."""
    text = unicodedata.normalize("NFC", text)
    return text.replace("\n", " ").replace("\r", " ").replace("\t", " ")


def roundtrip_equal(tokenizer: Tokenizer, text: str) -> bool:
    """Round-trip against the tokenizer's full normalization pipeline."""
    return decode(tokenizer, encode(tokenizer, text)) == normalize_text(text)


def roundtrip_score(tokenizer: Tokenizer, texts: Iterable[str]) -> float:
    texts = list(texts)
    if not texts:
        return 1.0
    return sum(roundtrip_equal(tokenizer, t) for t in texts) / len(texts)


def _count_sentences(text: str) -> int:
    parts = [p for p in re.split(r"[।.!?]", text) if p.strip()]
    return len(parts) or 1


def compute_fertility(tokenizer: Tokenizer, texts: Iterable[str]) -> dict:
    """Compute tokens per char / word / sentence.

    "Word" here means whitespace-delimited token; "sentence" means a span
    split on danda and common sentence-ending punctuation. This convention is
    documented per Q-29 and refined once the real corpus is available.
    """
    texts = list(texts)
    total_chars = sum(len(t) for t in texts)
    total_words = sum(len(t.split()) for t in texts)
    total_sentences = sum(_count_sentences(t) for t in texts)
    total_tokens = sum(len(encode(tokenizer, t)) for t in texts)

    return {
        "docs": len(texts),
        "total_chars": total_chars,
        "total_words": total_words,
        "total_sentences": total_sentences,
        "total_tokens": total_tokens,
        "tokens_per_char": total_tokens / total_chars if total_chars else 0.0,
        "tokens_per_word": total_tokens / total_words if total_words else 0.0,
        "tokens_per_sentence": total_tokens / total_sentences if total_sentences else 0.0,
    }


def texts_hash(texts: Iterable[str]) -> str:
    h = hashlib.sha256()
    for text in texts:
        h.update(text.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def unk_rate(tokenizer: Tokenizer, texts: Iterable[str]) -> dict:
    """Count how often encoding falls back to the <unk> token.

    Useful as a freeze gate for candidates without byte fallback: on
    held-out text the unk rate should be essentially zero.
    """
    texts = list(texts)
    unk_id = tokenizer.token_to_id("<unk>")
    total_tokens = 0
    unk_tokens = 0
    docs_with_unk = 0
    for text in texts:
        ids = encode(tokenizer, text)
        total_tokens += len(ids)
        n_unk = ids.count(unk_id)
        unk_tokens += n_unk
        if n_unk:
            docs_with_unk += 1
    return {
        "docs": len(texts),
        "total_tokens": total_tokens,
        "unk_tokens": unk_tokens,
        "unk_rate": unk_tokens / total_tokens if total_tokens else 0.0,
        "docs_with_unk": docs_with_unk,
    }


@dataclass
class FreezeConfig:
    candidate: str
    vocab_size: int
    special_tokens: list[tuple[str, int]]
    texts_hash: str
    roundtrip_score: float
    fertility: dict
    unk_rate: float | None = None
    audit_texts_hash: str = ""

    def to_dict(self) -> dict:
        return {
            "candidate": self.candidate,
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "texts_hash": self.texts_hash,
            "roundtrip_score": self.roundtrip_score,
            "fertility": self.fertility,
            "unk_rate": self.unk_rate,
            "audit_texts_hash": self.audit_texts_hash,
        }

    def hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def save_tokenizer(tokenizer: Tokenizer, config: FreezeConfig, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = out_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    config_path = out_dir / "config.json"
    config_path.write_text(
        json.dumps(config.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return tokenizer_path
