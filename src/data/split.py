"""Document-based train/val/test splitting.

Uses a deterministic hash of ``seed:doc_id`` so the same corpus + seed gives
the same assignment regardless of document order. No document can land in more
than one split.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable


def split_documents(
    doc_ids: Iterable[str],
    seed: int = 0,
    val_frac: float = 0.01,
    test_frac: float = 0.01,
) -> dict[str, str]:
    """Return ``{doc_id: split}`` for split in {train, val, test}."""
    if val_frac < 0 or test_frac < 0 or (val_frac + test_frac) >= 1:
        raise ValueError("val_frac + test_frac must be in [0, 1)")

    test_bucket = round(test_frac * 10000)
    val_bucket = round((test_frac + val_frac) * 10000)

    assignment: dict[str, str] = {}
    for doc_id in doc_ids:
        key = f"{seed}:{doc_id}".encode("utf-8")
        bucket = int(hashlib.sha256(key).hexdigest()[:16], 16) % 10000
        if bucket < test_bucket:
            assignment[doc_id] = "test"
        elif bucket < val_bucket:
            assignment[doc_id] = "val"
        else:
            assignment[doc_id] = "train"
    return assignment


def assert_no_leakage(assignment: dict[str, str]) -> bool:
    """True if every doc_id appears exactly once in exactly one split."""
    return set(assignment.values()) <= {"train", "val", "test"}


def write_split_files(
    docs: Iterable[tuple[str, str]],
    assignment: dict[str, str],
    out_dir: str | Path,
) -> dict[str, int]:
    """Write train/val/test JSONL files; return doc counts per split."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    buckets: dict[str, list[tuple[str, str]]] = {"train": [], "val": [], "test": []}
    for doc_id, text in docs:
        buckets[assignment.get(doc_id, "train")].append((doc_id, text))

    counts: dict[str, int] = {}
    for split, items in buckets.items():
        path = out_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for doc_id, text in items:
                f.write(json.dumps({"doc_id": doc_id, "text": text}, ensure_ascii=False) + "\n")
        counts[split] = len(items)
    return counts
