"""Ruler-cut and sentence-aligned block formers.

Blocks are returned as token ranges ``(start, end)`` (end exclusive), so the
same representation works for the ruler arm (fixed cuts) and the aligned arm
(variable-length sentence groups).
"""

from __future__ import annotations


def ruler_cut(seq_len: int, block_size: int) -> list[tuple[int, int]]:
    """Cut a sequence into fixed-size blocks every ``block_size`` tokens.

    Every block is exactly ``block_size`` except the final block, which holds
    the remainder.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < seq_len:
        end = min(start + block_size, seq_len)
        ranges.append((start, end))
        start = end
    return ranges


def aligned_blocks(
    sentence_lengths: list[int],
    target: int = 512,
    min_size: int = 410,
    max_size: int = 614,
) -> tuple[list[tuple[int, int]], list[bool]]:
    """Greedy sentence accumulation into token-position blocks.

    Sentences are kept atomic. A single sentence longer than ``max_size`` forms
    its own block and is flagged ``oversized``. Otherwise sentences are added
    while the running block stays at or below ``max_size``.

    Returns ``(ranges, oversized)`` where ``oversized[i]`` is True iff block
    ``i`` is a single sentence longer than ``max_size``.

    Note: the exact minimum-fill rule for the rare case where a block closes
    below ``min_size`` is an open decision (Q-19..Q-22 in the knowledge base).
    This reference implementation guarantees atomicity, order preservation, and
    the ``<= max_size`` bound; the final greedy policy is finalized in M2.
    """
    if target < min_size or min_size < 0 or max_size < target:
        raise ValueError("require 0 <= min_size <= target <= max_size")

    ranges: list[tuple[int, int]] = []
    oversized: list[bool] = []

    block_start = 0
    block_size = 0

    for length in sentence_lengths:
        if length > max_size:
            # Close any pending block, then emit the oversized sentence alone.
            if block_size > 0:
                ranges.append((block_start, block_start + block_size))
                oversized.append(False)
                block_start += block_size
                block_size = 0
            ranges.append((block_start, block_start + length))
            oversized.append(True)
            block_start += length
        elif block_size + length <= max_size:
            block_size += length
        else:
            # Adding this sentence would exceed max_size; close and restart.
            ranges.append((block_start, block_start + block_size))
            oversized.append(False)
            block_start += block_size
            block_size = length

    if block_size > 0:
        ranges.append((block_start, block_start + block_size))
        oversized.append(False)

    return ranges, oversized
