"""Document-aware packing into fixed-length training blocks (WP7).

Documents are tokenized, each gets an <eos> appended, then documents are
concatenated and cut into blocks of exactly ``seq_len`` tokens. The trailing
partial block is dropped and reported. Packing is per split, so a document can
never leak into another split's blocks.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .tokenizer import encode

BLOCK_DTYPE = np.uint16  # vocab_size 32000 fits comfortably in uint16


def tokenize_doc(tokenizer, text: str, eos_id: int | None = None) -> list[int]:
    ids = encode(tokenizer, text)
    if eos_id is not None:
        ids.append(eos_id)
    return ids


class Packer:
    """Streaming concatenate-and-cut packer with an internal remainder buffer."""

    def __init__(self, seq_len: int) -> None:
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        self.seq_len = seq_len
        self.buffer: list[int] = []

    def feed(self, ids: list[int]) -> list[list[int]]:
        """Feed one tokenized document; return complete blocks."""
        self.buffer.extend(ids)
        blocks: list[list[int]] = []
        while len(self.buffer) >= self.seq_len:
            blocks.append(self.buffer[: self.seq_len])
            self.buffer = self.buffer[self.seq_len :]
        return blocks

    def remaining(self) -> list[int]:
        """Leftover tokens after all documents were fed (dropped tail)."""
        return self.buffer


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_shard(blocks: list[list[int]], out_dir: Path, index: int) -> dict:
    flat_max = max((max(b) for b in blocks), default=0)
    if flat_max > 65535:
        raise ValueError("token id exceeds uint16 range")
    arr = np.asarray(blocks, dtype=BLOCK_DTYPE)
    path = out_dir / f"blocks_{index:05d}.bin"
    arr.tofile(path)
    return {
        "path": path.name,
        "blocks": len(blocks),
        "tokens": int(arr.size),
        "dtype": "uint16",
        "sha256": _file_sha256(path),
    }


def pack_and_write(
    docs: Iterable[tuple[str, str]],
    tokenizer,
    seq_len: int,
    eos_id: int,
    out_dir: str | Path,
    shard_blocks: int = 1000,
) -> dict:
    """Tokenize+pack documents and write .bin shards. Returns the manifest dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    packer = Packer(seq_len)
    shards: list[dict] = []
    pending: list[list[int]] = []
    total_docs = 0
    total_tokens_in = 0

    def flush(full: bool) -> None:
        nonlocal pending
        while len(pending) >= shard_blocks or (full and pending):
            shard = pending[:shard_blocks]
            pending = pending[shard_blocks:]
            shards.append(_write_shard(shard, out_dir, len(shards)))

    for _, text in docs:
        total_docs += 1
        ids = tokenize_doc(tokenizer, text, eos_id)
        total_tokens_in += len(ids)
        pending.extend(packer.feed(ids))
        flush(full=False)
    flush(full=True)

    dropped = len(packer.remaining())
    manifest = {
        "seq_len": seq_len,
        "eos_id": eos_id,
        "shard_blocks": shard_blocks,
        "shards": shards,
        "total_docs": total_docs,
        "total_tokens_in": total_tokens_in,
        "total_blocks": sum(s["blocks"] for s in shards),
        "total_tokens": sum(s["tokens"] for s in shards),
        "dropped_trailing_tokens": dropped,
    }
    return manifest


def save_manifest(manifest: dict, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def iter_shard_blocks(shard_path: str | Path) -> Iterator[list[int]]:
    """Read a packed .bin shard back as blocks (verification/audit helper)."""
    arr = np.fromfile(shard_path, dtype=BLOCK_DTYPE)
    seq_len = manifest_for(Path(shard_path).parent)["seq_len"]
    for i in range(0, len(arr) - seq_len + 1, seq_len):
        yield arr[i : i + seq_len].tolist()


def manifest_for(out_dir: str | Path) -> dict:
    return json.loads((Path(out_dir) / "manifest.json").read_text(encoding="utf-8"))
