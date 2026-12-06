"""Build the real Bangla packed data end-to-end (resumable).

Runs the preprocessing stages in order: clean -> segment -> dedup -> split
-> pack train -> pack val. Each stage is skipped if its output file already
exists, so the script can be re-run safely after an interruption.

Usage (lab PC, venv active, repo root):
    .\\.venv\\Scripts\\python.exe scripts\\build_real_data.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

STAGES: list[tuple[str, list[str], str]] = [
    (
        "clean",
        ["--stage", "clean", "--input", "data/raw/indiccorp_ben_beng",
         "--output-dir", "data/processed/clean"],
        "data/processed/clean/cleaned.jsonl",
    ),
    (
        "segment",
        ["--stage", "segment", "--input", "data/processed/clean/cleaned.jsonl",
         "--output-dir", "data/processed/segmented"],
        "data/processed/segmented/segmented.jsonl",
    ),
    (
        "dedup",
        ["--stage", "dedup", "--input", "data/processed/segmented/segmented.jsonl",
         "--output-dir", "data/processed/deduped"],
        "data/processed/deduped/deduped.jsonl",
    ),
    (
        "split",
        ["--stage", "split", "--input", "data/processed/deduped/deduped.jsonl",
         "--output-dir", "data/processed/split"],
        "data/processed/split/train.jsonl",
    ),
    (
        "pack_train",
        ["--stage", "pack", "--input", "data/processed/split/train.jsonl",
         "--tokenizer-dir", "data/processed/tokenizer", "--seq-len", "8192",
         "--output-dir", "data/processed/packed/train"],
        "data/processed/packed/train/manifest.json",
    ),
    (
        "pack_val",
        ["--stage", "pack", "--input", "data/processed/split/val.jsonl",
         "--tokenizer-dir", "data/processed/tokenizer", "--seq-len", "8192",
         "--output-dir", "data/processed/packed/val"],
        "data/processed/packed/val/manifest.json",
    ),
]


def main() -> None:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"

    for name, args, out_rel in STAGES:
        out = REPO / out_rel
        if out.exists():
            print(f"[skip] {name} (output already exists: {out_rel})")
            continue
        print(f"[run ] {name} ...", flush=True)
        result = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "preprocess.py"), *args],
            cwd=REPO,
            env=env,
        )
        if result.returncode != 0:
            raise SystemExit(
                f"stage '{name}' FAILED. Stop here and report the error above — "
                f"do not run later stages."
            )
        if not out.exists():
            raise SystemExit(
                f"stage '{name}' finished but its output {out_rel} is missing. "
                f"Stop here and report."
            )

    print("ALL STAGES DONE.")
    print("Train data dir: data/processed/packed/train")
    print("Val data dir:   data/processed/packed/val")
    print("Now run the section 15.1 auto-find block, then the smoke, then the real run.")


if __name__ == "__main__":
    main()
