"""WP7: packing invariants — fixed-length blocks, eos boundaries, shard hashes."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from src.data.pack import (
    Packer,
    _write_shard,
    iter_shard_blocks,
    pack_and_write,
    save_manifest,
    tokenize_doc,
)
from src.data.tokenizer import CANDIDATE_BUILDERS, train_tokenizer


SAMPLE = [
    "আমি বাংলা ভাষা ভালোবাসি।",
    "Block sparse attention is efficient for long context.",
    "১২৩৪৫ এবং মিশ্র Script এখানে আছে।",
]


@pytest.fixture()
def tokenizer():
    tok, trainer = CANDIDATE_BUILDERS["metaspace"](vocab_size=400)
    return train_tokenizer(tok, trainer, SAMPLE)


def test_packer_blocks_are_exact_seq_len_and_reconstruct():
    packer = Packer(seq_len=8)
    docs = [[1, 2, 3], [4, 5], [6, 7, 8, 9, 10, 11, 12]]
    blocks = []
    for ids in docs:
        blocks.extend(packer.feed(ids))

    assert all(len(b) == 8 for b in blocks)
    joined = [t for b in blocks for t in b]
    full = [t for ids in docs for t in ids]
    assert joined == full[: len(joined)]
    assert packer.remaining() == full[len(joined) :]


def test_tokenize_doc_appends_eos(tokenizer):
    ids = tokenize_doc(tokenizer, "আমি বাংলা", eos_id=2)
    assert ids[-1] == 2
    assert ids[:-1] != []


def test_pack_and_write_manifest_and_shard_hashes(tmp_path, tokenizer):
    docs = [(str(i), t) for i, t in enumerate(SAMPLE)]
    manifest = pack_and_write(docs, tokenizer, seq_len=16, eos_id=2, out_dir=tmp_path, shard_blocks=1000)
    save_manifest(manifest, tmp_path)

    assert manifest["total_docs"] == len(SAMPLE)
    assert manifest["total_blocks"] == manifest["shards"][0]["blocks"]
    assert manifest["total_tokens"] == manifest["total_blocks"] * 16
    assert manifest["dropped_trailing_tokens"] < 16

    shard = tmp_path / manifest["shards"][0]["path"]
    digest = hashlib.sha256(shard.read_bytes()).hexdigest()
    assert digest == manifest["shards"][0]["sha256"]

    read_back = list(iter_shard_blocks(shard))
    assert len(read_back) == manifest["total_blocks"]
    assert all(len(b) == 16 for b in read_back)

    saved = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert saved["total_blocks"] == manifest["total_blocks"]


def test_dropped_tail_is_reported_not_padded(tmp_path, tokenizer):
    docs = [("0", "আমি বাংলা ভাষা ভালোবাসি।")]
    manifest = pack_and_write(docs, tokenizer, seq_len=4, eos_id=2, out_dir=tmp_path, shard_blocks=10)
    assert 0 <= manifest["dropped_trailing_tokens"] < 4
    assert manifest["total_blocks"] >= 1
    arr = np.fromfile(tmp_path / manifest["shards"][0]["path"], dtype=np.uint16)
    assert arr.size == manifest["total_blocks"] * 4


def test_uint16_overflow_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        _write_shard([[65536, 1, 2, 3], [4, 5, 6, 7]], tmp_path, 0)
