"""Clean and sentence-segment text (WP2 scaffold).

Usage:
    # Clean a built-in synthetic sample (no corpus needed)
    .\\.venv\\Scripts\\python.exe scripts\\preprocess.py --stage clean --synthetic --output-dir data/processed/clean

    # Segment the cleaned sample, and write a small audit file
    .\\.venv\\Scripts\\python.exe scripts\\preprocess.py --stage segment --synthetic --output-dir data/processed/segmented --audit-sample 5

    # Later, use real .txt files:
    .\\.venv\\Scripts\\python.exe scripts\\preprocess.py --stage clean --input data/processed/raw_text --output-dir data/processed/clean
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.clean import clean_text
from src.data.segment import segment_sentences


SYNTHETIC_SAMPLE = [
    "আমি বাংলা ভাষা ভালোবাসি। এটা আমার মাতৃভাষা।",
    "সে বলল, \"তুমি কেমন আছ?\" আমি বললাম, ভালো আছি।",
    "এই লাইনে কোনও বাংলা নেই।",
    "Block sparse attention is efficient.",
    "https://example.com/bad-line",
    "১২৩৪৫ এবং মিশ্র Script এখানে আছে!",
]


def _iter_input_docs(args: argparse.Namespace):
    if args.synthetic:
        for text in SYNTHETIC_SAMPLE:
            yield text
        return

    if not args.input:
        raise SystemExit("provide --input or --synthetic")

    path = Path(args.input)
    files = [path] if path.is_file() else sorted(path.glob("*.txt"))
    count = 0
    for fp in files:
        for line in fp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                yield line
                count += 1
                if args.limit_docs and count >= args.limit_docs:
                    return


def _clean(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cleaned.jsonl"

    kept = 0
    dropped = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i, text in enumerate(_iter_input_docs(args)):
            cleaned = clean_text(
                text,
                target_script=args.target_script,
                min_chars=args.min_chars,
                max_chars=args.max_chars,
                min_bangla_ratio=args.min_bangla_ratio,
            )
            if cleaned is None:
                dropped += 1
                continue
            f.write(json.dumps({"doc_id": i, "text": cleaned}, ensure_ascii=False) + "\n")
            kept += 1

    print(f"clean: kept={kept} dropped={dropped}")
    print(f"wrote -> {out_path}")


def _segment(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "segmented.jsonl"

    audit_path = out_dir / "audit_sample.txt" if args.audit_sample else None
    audit_written = 0

    doc_count = 0
    sentence_count = 0
    with out_path.open("w", encoding="utf-8") as f, (
        audit_path.open("w", encoding="utf-8") if audit_path else open(Path(os.devnull), "w", encoding="utf-8")
    ) as af:
        for i, text in enumerate(_iter_input_docs(args)):
            sentences = segment_sentences(text)
            f.write(json.dumps({"doc_id": i, "sentences": sentences}, ensure_ascii=False) + "\n")
            doc_count += 1
            sentence_count += len(sentences)

            if audit_path and audit_written < args.audit_sample:
                af.write(f"# doc {i}\n")
                for s in sentences:
                    af.write(s + "\n")
                af.write("\n")
                audit_written += 1

    print(f"segment: docs={doc_count} sentences={sentence_count}")
    print(f"wrote -> {out_path}")
    if audit_path:
        print(f"wrote audit -> {audit_path}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["clean", "segment"])
    parser.add_argument("--input", type=str, help="path to a .txt file or directory of .txt files")
    parser.add_argument("--synthetic", action="store_true", help="use a built-in sample")
    parser.add_argument("--output-dir", type=str, default="data/processed")
    parser.add_argument("--limit-docs", type=int, default=0, help="stop after N documents (0 = no limit)")

    # Clean options
    parser.add_argument("--target-script", choices=["bangla", "any"], default="bangla")
    parser.add_argument("--min-chars", type=int, default=2)
    parser.add_argument("--max-chars", type=int, default=None)
    parser.add_argument("--min-bangla-ratio", type=float, default=0.5)

    # Segment options
    parser.add_argument("--audit-sample", type=int, default=0, help="write first N docs to audit_sample.txt")

    args = parser.parse_args()

    if not args.synthetic and not args.input:
        parser.error("provide --input or --synthetic")

    if args.stage == "clean":
        _clean(args)
    else:
        _segment(args)


if __name__ == "__main__":
    main()
