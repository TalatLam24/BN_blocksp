"""Exact and MinHash-based deduplication.

Exact dedup is the safe, deterministic first pass. MinHash near-dedup is a
conservative second pass whose shingle size, hash count, and threshold must be
recorded when used on real data.
"""

from __future__ import annotations

import hashlib
from typing import Iterable


def doc_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def minhash_signature(text: str, shingle_size: int = 5, num_hashes: int = 64) -> list[int]:
    """Character-shingle MinHash signature. Deterministic, not randomized."""
    if shingle_size < 1:
        raise ValueError("shingle_size must be >= 1")

    shingles = [text[i : i + shingle_size] for i in range(max(1, len(text) - shingle_size + 1))]
    if not shingles:
        shingles = [text]

    sig = []
    for i in range(num_hashes):
        min_h = None
        for shingle in shingles:
            h = int(hashlib.sha256(f"{i}:{shingle}".encode("utf-8")).hexdigest()[:16], 16)
            if min_h is None or h < min_h:
                min_h = h
        sig.append(min_h or 0)
    return sig


def jaccard_estimate(sig_a: list[int], sig_b: list[int]) -> float:
    """Estimate Jaccard similarity from two MinHash signatures."""
    if len(sig_a) != len(sig_b):
        raise ValueError("signatures must have the same length")
    if not sig_a:
        return 0.0
    return sum(a == b for a, b in zip(sig_a, sig_b)) / len(sig_a)


def dedup_documents(
    docs: Iterable[tuple[str, str]],
    method: str = "exact",
    near_dup_threshold: float = 0.8,
    shingle_size: int = 5,
    num_hashes: int = 64,
) -> tuple[list[tuple[str, str]], dict]:
    """Remove exact duplicates, and optionally near-duplicates via MinHash."""
    if method not in {"exact", "minhash"}:
        raise ValueError("method must be 'exact' or 'minhash'")

    seen: set[str] = set()
    signatures: list[list[int]] = []
    kept: list[tuple[str, str]] = []
    stats = {"input": 0, "kept": 0, "exact_dupes": 0, "near_dupes": 0}

    for doc_id, text in docs:
        stats["input"] += 1
        h = doc_hash(text)
        if h in seen:
            stats["exact_dupes"] += 1
            continue

        if method == "minhash":
            sig = minhash_signature(text, shingle_size=shingle_size, num_hashes=num_hashes)
            if any(jaccard_estimate(sig, prev) >= near_dup_threshold for prev in signatures):
                stats["near_dupes"] += 1
                continue
            signatures.append(sig)

        seen.add(h)
        kept.append((doc_id, text))
        stats["kept"] += 1

    return kept, stats
