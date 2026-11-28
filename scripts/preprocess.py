"""Corpus preprocessing entry point.

Implements the pipeline described in docs/04-experimental-design.md §3.4:
NFC -> language/script filter -> boilerplate removal -> sentence segmentation
-> dedup -> document split -> length histogram -> tokenization -> packing ->
fertility audit -> contamination scan.

Skeleton only. Each stage should live in src/data/ and be invoked here.
"""

from __future__ import annotations


def main() -> None:
    print("Preprocessing pipeline not implemented yet.")
    print("See docs/04-experimental-design.md §3.4 for the stage list.")


if __name__ == "__main__":
    main()
