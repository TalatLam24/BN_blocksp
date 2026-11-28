"""Atomic checkpoint save/load with a checksum sidecar.

Save writes to a temp file and renames into place, so a crash during a save
cannot corrupt the previous good checkpoint. A SHA-256 sidecar is written next
to every checkpoint and verified on load to detect corruption.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch

_CHECKPOINT_SUFFIX = ".sha256"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_save(state: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    digest = _file_sha256(tmp)

    sidecar = path.with_name(path.name + _CHECKPOINT_SUFFIX)
    sidecar_tmp = path.with_name(path.name + _CHECKPOINT_SUFFIX + ".tmp")
    sidecar_tmp.write_text(digest)

    os.replace(tmp, path)
    os.replace(sidecar_tmp, sidecar)


def atomic_load(path: str | Path, map_location: str = "cpu") -> dict:
    path = Path(path)
    sidecar = path.with_name(path.name + _CHECKPOINT_SUFFIX)
    if not sidecar.exists():
        raise FileNotFoundError(f"missing checksum sidecar for {path}")

    expected = sidecar.read_text().strip()
    actual = _file_sha256(path)
    if actual != expected:
        raise RuntimeError(f"checksum mismatch for {path}: expected {expected}, got {actual}")

    return torch.load(path, map_location=map_location, weights_only=False)
