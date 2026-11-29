"""M3: packed-shard data loader correctness."""

from __future__ import annotations

import pytest
import torch

from src.data.pack import pack_and_write, save_manifest
from src.data.tokenizer import CANDIDATE_BUILDERS, train_tokenizer
from src.training.data import ShardData


SAMPLE = [
    "আমি বাংলা ভাষা ভালোবাসি।",
    "Block sparse attention is efficient for long context.",
    "১২৩৪৫ এবং মিশ্র Script এখানে আছে।",
]


@pytest.fixture()
def packed_dir(tmp_path):
    tok, trainer = CANDIDATE_BUILDERS["metaspace"](vocab_size=400)
    tokenizer = train_tokenizer(tok, trainer, SAMPLE)
    docs = [(str(i), t) for i, t in enumerate(SAMPLE)]
    manifest = pack_and_write(docs, tokenizer, seq_len=16, eos_id=2, out_dir=tmp_path, shard_blocks=1000)
    save_manifest(manifest, tmp_path)
    return tmp_path


def test_batch_shape_and_block_content(packed_dir):
    data = ShardData(packed_dir, batch_size=2, seq_len=16)
    batch = data.batch_at_step(0)
    assert batch.shape == (2, 16)
    assert batch.dtype == torch.long
    assert data.total_blocks >= 1


def test_step_wraps_around_dataset(packed_dir):
    data = ShardData(packed_dir, batch_size=1, seq_len=16)
    total = data.total_blocks
    first = data.batch_at_step(0)
    again = data.batch_at_step(total)
    assert torch.equal(first, again)


def test_verify_hashes_passes_on_intact_data(packed_dir):
    data = ShardData(packed_dir, batch_size=1, seq_len=16)
    assert data.verify_hashes() is True


def test_verify_hashes_fails_on_corrupted_shard(packed_dir):
    data = ShardData(packed_dir, batch_size=1, seq_len=16)
    shard_path = packed_dir / data.shards[0]["path"]
    raw = bytearray(shard_path.read_bytes())
    raw[0] ^= 0xFF
    shard_path.write_bytes(bytes(raw))
    assert data.verify_hashes() is False


def test_seq_len_mismatch_raises(packed_dir):
    with pytest.raises(ValueError, match="seq_len"):
        ShardData(packed_dir, batch_size=1, seq_len=8)
