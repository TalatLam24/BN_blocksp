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
from src.data.dedup import dedup_documents
from src.data.pack import pack_and_write, save_manifest
from src.data.segment import sample_sentences, segment_sentences
from src.data.split import split_documents, write_split_files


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
    if path.is_file():
        files = [path]
    else:
        files = sorted(list(path.glob("*.txt")) + list(path.glob("*.jsonl")))
    count = 0
    for fp in files:
        if fp.suffix == ".jsonl":
            for line in fp.read_text(encoding="utf-8").split("\n"):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = obj.get("text")
                if text is None:
                    text = " ".join(v for v in obj.values() if isinstance(v, str))
                if text and text.strip():
                    yield text
                    count += 1
                    if args.limit_docs and count >= args.limit_docs:
                        return
        else:
            for line in fp.read_text(encoding="utf-8").split("\n"):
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
        for doc_id, text in _load_docs(args):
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
            f.write(json.dumps({"doc_id": doc_id, "text": cleaned}, ensure_ascii=False) + "\n")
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
        for doc_id, text in _load_docs(args):
            sentences = segment_sentences(text)
            f.write(json.dumps({"doc_id": doc_id, "sentences": sentences}, ensure_ascii=False) + "\n")
            doc_count += 1
            sentence_count += len(sentences)

            if audit_path and audit_written < args.audit_sample:
                af.write(f"# doc {doc_id}\n")
                for s in sentences:
                    af.write(s + "\n")
                af.write("\n")
                audit_written += 1

    print(f"segment: docs={doc_count} sentences={sentence_count}")
    print(f"wrote -> {out_path}")
    if audit_path:
        print(f"wrote audit -> {audit_path}")


def _audit(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    doc_sentences: list[list[str]] = []
    source = "synthetic"
    if args.synthetic:
        doc_sentences = [segment_sentences(t) for t in SYNTHETIC_SAMPLE]
    else:
        source = args.input
        path = Path(args.input)
        if path.suffix == ".jsonl":
            for line in path.read_text(encoding="utf-8").split("\n"):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "sentences" in obj:
                    doc_sentences.append([str(s) for s in obj["sentences"]])
                elif obj.get("text"):
                    doc_sentences.append(segment_sentences(obj["text"]))
                if args.limit_docs and len(doc_sentences) >= args.limit_docs:
                    break
        else:
            doc_sentences = [segment_sentences(t) for t in _iter_input_docs(args)]

    flat = [s for doc in doc_sentences for s in doc]
    lens = [len(s) for s in flat]
    endings = {"danda": 0, "question": 0, "exclamation": 0, "other": 0}
    for s in flat:
        last = s[-1] if s else ""
        if last == "।":
            endings["danda"] += 1
        elif last == "?":
            endings["question"] += 1
        elif last == "!":
            endings["exclamation"] += 1
        else:
            endings["other"] += 1
    long_sentences = [s for s in flat if len(s) > 500]

    n_sample = args.audit_sample if args.audit_sample > 0 else 200
    sample = sample_sentences(doc_sentences, n_sample)

    report_path = out_dir / "audit_report.txt"
    lines = [
        "Bangla sentence-segmentation audit",
        f"input: {source}",
        f"docs: {len(doc_sentences)}",
        f"sentences: {len(flat)}",
        (
            "sentence lengths (chars): "
            f"min={min(lens) if lens else 0} "
            f"mean={round(sum(lens) / len(lens), 1) if lens else 0} "
            f"max={max(lens) if lens else 0}"
        ),
        f"long sentences (>500 chars): {len(long_sentences)}",
        f"sentence endings: {endings}",
        "",
        f"--- sampled sentences ({len(sample)}) ---",
    ]
    for i, s in enumerate(sample, 1):
        lines.append(f"{i}. {s}")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"audit: docs={len(doc_sentences)} sentences={len(flat)} "
          f"mean_len={round(sum(lens) / len(lens), 1) if lens else 0} "
          f"long={len(long_sentences)} endings={endings}")
    print(f"wrote -> {report_path}")


def _load_docs(args: argparse.Namespace) -> list[tuple[str, str]]:
    """Load (doc_id, text) pairs from synthetic sample or a JSONL/text input."""
    if args.synthetic:
        return [(str(i), text) for i, text in enumerate(SYNTHETIC_SAMPLE)]

    path = Path(args.input)
    if path.suffix == ".jsonl":
        # Stream line by line — corpus files can be tens of GB and must never
        # be read into memory whole.
        docs: list[tuple[str, str]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = obj.get("text") or " ".join(obj.get("sentences", []))
                doc_id = str(obj.get("doc_id", len(docs)))
                docs.append((doc_id, text))
                if args.limit_docs and len(docs) >= args.limit_docs:
                    break
        return docs

    return [(str(i), text) for i, text in enumerate(_iter_input_docs(args))]


def _dedup(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "deduped.jsonl"

    docs = _load_docs(args)
    method = args.dedup_method
    kept, stats = dedup_documents(
        docs,
        method=method,
        near_dup_threshold=args.jaccard_threshold,
    )

    with out_path.open("w", encoding="utf-8") as f:
        for doc_id, text in kept:
            f.write(json.dumps({"doc_id": doc_id, "text": text}, ensure_ascii=False) + "\n")

    print(f"dedup method={method}: {stats}")
    print(f"wrote -> {out_path}")


def _split(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    docs = _load_docs(args)
    doc_ids = [doc_id for doc_id, _ in docs]
    assignment = split_documents(doc_ids, seed=args.seed, val_frac=args.val_frac, test_frac=args.test_frac)

    counts = write_split_files(docs, assignment, out_dir)
    print(f"split seed={args.seed}: {counts}")
    print(f"wrote -> {out_dir}/{{train,val,test}}.jsonl")


def _pack(args: argparse.Namespace) -> None:
    from tokenizers import Tokenizer

    tok_dir = Path(args.tokenizer_dir)
    tokenizer = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    eos_id = tokenizer.token_to_id("<eos>")
    if eos_id is None:
        raise SystemExit("frozen tokenizer has no <eos> token")

    tok_cfg = json.loads((tok_dir / "config.json").read_text(encoding="utf-8"))

    docs = _load_docs(args)
    out_dir = Path(args.output_dir)
    manifest = pack_and_write(
        docs,
        tokenizer,
        seq_len=args.seq_len,
        eos_id=eos_id,
        out_dir=out_dir,
        shard_blocks=args.shard_blocks,
    )
    manifest["tokenizer_config_hash"] = tok_cfg.get("texts_hash", "")
    save_manifest(manifest, out_dir)

    print(f"pack: docs={manifest['total_docs']} blocks={manifest['total_blocks']} "
          f"tokens={manifest['total_tokens']} dropped_tail={manifest['dropped_trailing_tokens']}")
    print(f"wrote -> {out_dir}/manifest.json + {len(manifest['shards'])} shard(s)")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["clean", "segment", "dedup", "split", "pack", "audit"])
    parser.add_argument("--input", type=str, help="path to a .txt/.jsonl file or directory of .txt files")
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

    # Dedup options
    parser.add_argument("--dedup-method", choices=["exact", "minhash"], default="exact")
    parser.add_argument("--jaccard-threshold", type=float, default=0.8)

    # Split options
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-frac", type=float, default=0.01)
    parser.add_argument("--test-frac", type=float, default=0.01)

    # Pack options
    parser.add_argument("--tokenizer-dir", type=str, default="data/processed/tokenizer")
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--shard-blocks", type=int, default=1000, help="blocks per .bin shard")

    args = parser.parse_args()

    if not args.synthetic and not args.input:
        parser.error("provide --input or --synthetic")

    if args.stage == "clean":
        _clean(args)
    elif args.stage == "segment":
        _segment(args)
    elif args.stage == "dedup":
        _dedup(args)
    elif args.stage == "split":
        _split(args)
    elif args.stage == "pack":
        _pack(args)
    else:
        _audit(args)


if __name__ == "__main__":
    main()
