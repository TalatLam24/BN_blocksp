"""Packed-shard data loader (M3).

Reads the WP7 packing output (manifest.json + blocks_*.bin shards) and
serves fixed-length token blocks as training batches. Shards are loaded
lazily and cached; block order is deterministic and wraps around when
training steps exceed the dataset.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


class ShardData:
    def __init__(self, data_dir: str | Path, batch_size: int, seq_len: int) -> None:
        self.data_dir = Path(data_dir)
        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"missing {manifest_path}")

        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.seq_len = self.manifest["seq_len"]
        if self.seq_len != seq_len:
            raise ValueError(
                f"config seq_len={seq_len} does not match packed data seq_len={self.seq_len}"
            )

        self.shards = self.manifest["shards"]
        if not self.shards:
            raise ValueError("packed dataset has no shards")

        self.batch_size = batch_size
        self.total_blocks = sum(s["blocks"] for s in self.shards)

        # block index -> (shard index, local row index)
        self._shard_offsets: list[int] = []
        acc = 0
        for s in self.shards:
            self._shard_offsets.append(acc)
            acc += s["blocks"]
        self._cache: dict[int, np.ndarray] = {}

    def _load_shard(self, index: int) -> np.ndarray:
        if index not in self._cache:
            path = self.data_dir / self.shards[index]["path"]
            arr = np.fromfile(path, dtype=np.uint16).reshape(-1, self.seq_len)
            self._cache[index] = arr
        return self._cache[index]

    def _block(self, index: int) -> np.ndarray:
        index = index % self.total_blocks
        shard_index = next(i for i, off in enumerate(self._shard_offsets) if off <= index < off + self.shards[i]["blocks"])
        local = index - self._shard_offsets[shard_index]
        return self._load_shard(shard_index)[local]

    def batch_at_step(self, step: int) -> torch.Tensor:
        rows = [
            self._block(step * self.batch_size + b)
            for b in range(self.batch_size)
        ]
        return torch.tensor(np.stack(rows), dtype=torch.long)

    def verify_hashes(self) -> bool:
        """Check every shard against the sha256 recorded in the manifest."""
        ok = True
        for s in self.shards:
            path = self.data_dir / s["path"]
            h = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != s["sha256"]:
                ok = False
        return ok
