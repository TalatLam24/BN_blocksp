"""Deterministic dataset downloader.

Reads data/manifest.md for the agreed dataset set and downloads only the
pinned subsets. Never downloads full corpora (no full C4 en, no full
multilingual IndicCorp).

This is a skeleton: implement the actual HF download once the exact
revisions/subset names are finalized in data/manifest.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "data" / "manifest.md",
        help="path to the data manifest",
    )
    args = parser.parse_args()

    print(f"Would read manifest from: {args.manifest}")
    print("Download logic not implemented yet — pin revisions first.")
    print("See docs/05-datasets.md and data/manifest.md.")


if __name__ == "__main__":
    main()
