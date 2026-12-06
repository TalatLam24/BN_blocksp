"""Train a Bangla BPE tokenizer candidate and (optionally) freeze it.

Usage:
    # Train on a small built-in synthetic sample (no dataset download)
    .\\.venv\\Scripts\\python.exe scripts\\train_tokenizer.py --synthetic --output-dir data/processed/tokenizer

    # Train on real text files later
    .\\.venv\\Scripts\\python.exe scripts\\train_tokenizer.py --corpus data/processed/clean --output-dir data/processed/tokenizer
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.tokenizer import (
    CANDIDATE_BUILDERS,
    SPECIAL_TOKENS,
    FreezeConfig,
    compute_fertility,
    roundtrip_score,
    save_tokenizer,
    texts_hash,
    train_tokenizer,
    unk_rate,
)


SYNTHETIC_SAMPLE = [
    "আমি বাংলা ভাষা ভালোবাসি।",
    "Block sparse attention is efficient for long context.",
    "সে বলল, \"তুমি কেমন আছ?\"",
    "১২৩৪৫ এবং মিশ্র Script এখানে আছে।",
    "বাংলা ব্লক স্পার্স অ্যাটেনশন নিয়ে গবেষণা চলছে।",
]


def _extract_text(obj: dict, field: str) -> str:
    """Get the text from a JSON record.

    Uses the named field if present; otherwise collects all string values
    recursively, which covers eval sets with different field layouts
    (question/passage/choices etc.).
    """
    value = obj.get(field)
    if isinstance(value, str) and value.strip():
        return value.strip()

    parts: list[str] = []

    def walk(node) -> None:
        if isinstance(node, str):
            parts.append(node)
        elif isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(obj)
    return " ".join(p.strip() for p in parts if p.strip())


def _iter_texts(corpus: str | None, field: str, synthetic: bool, max_docs: int):
    if synthetic:
        for _ in range(max(1, max_docs)):
            for text in SYNTHETIC_SAMPLE:
                yield text
        return

    path = Path(corpus)
    if path.is_file():
        files = [path]
    else:
        files = sorted(list(path.glob("*.txt")) + list(path.glob("*.jsonl")))
    if max_docs > 0:
        files = files[: max_docs]

    yielded = 0
    for fp in files:
        # Stream line by line — corpus files can be tens of GB and must never
        # be read into memory whole.
        with fp.open("r", encoding="utf-8") as fh:
            for line in fh:
                # Use split("\n") instead of splitlines(): Bangla text can contain
                # U+2028/U+2029 line separators, which splitlines() would split
                # mid-JSON and corrupt a valid JSONL record.
                line = line.strip()
                if not line:
                    continue
                if fp.suffix == ".jsonl":
                    obj = json.loads(line)
                    text = _extract_text(obj, field)
                else:
                    text = line
                if text:
                    yield text
                    yielded += 1
                    if max_docs > 0 and yielded >= max_docs:
                        return


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=str, help="path to a .txt/.jsonl file or directory of .txt files")
    parser.add_argument("--field", type=str, default="text", help="JSON field name when --corpus is .jsonl")
    parser.add_argument("--synthetic", action="store_true", help="use a built-in sample instead of --corpus")
    parser.add_argument("--candidate", choices=["a", "b", "byte_level", "metaspace"], default="a")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--max-docs", type=int, default=1000)
    parser.add_argument("--output-dir", type=str, default="data/processed/tokenizer")
    parser.add_argument("--audit-corpus", type=str, default=None, help="held-out .txt/.jsonl file(s) or dirs for unk-rate audit; comma-separated")
    parser.add_argument("--freeze", action="store_true", help="mark run as official freeze; requires --audit-corpus")
    parser.add_argument("--no-save", action="store_true", help="only print metrics, do not write files")
    args = parser.parse_args()

    if not args.synthetic and not args.corpus:
        parser.error("provide --corpus or --synthetic")
    if args.freeze and not args.audit_corpus:
        parser.error("--freeze requires --audit-corpus")

    texts = list(_iter_texts(args.corpus, args.field, args.synthetic, args.max_docs))
    if not texts:
        parser.error("no text found from the provided corpus")

    candidate = {"a": "byte_level", "b": "metaspace"}.get(args.candidate, args.candidate)
    tokenizer, trainer = CANDIDATE_BUILDERS[candidate](vocab_size=args.vocab_size)
    train_tokenizer(tokenizer, trainer, texts)

    fertility = compute_fertility(tokenizer, texts)
    rt_score = roundtrip_score(tokenizer, texts)

    print(f"candidate={candidate} vocab_size={args.vocab_size} docs={len(texts)}")
    print(f"roundtrip_score={rt_score:.4f}")
    print(
        "fertility: "
        f"tokens_per_char={fertility['tokens_per_char']:.3f} "
        f"tokens_per_word={fertility['tokens_per_word']:.3f} "
        f"tokens_per_sentence={fertility['tokens_per_sentence']:.3f}"
    )
    print(
        "totals: "
        f"chars={fertility['total_chars']} "
        f"words={fertility['total_words']} "
        f"sentences={fertility['total_sentences']} "
        f"tokens={fertility['total_tokens']}"
    )

    audit = None
    audit_texts: list[str] = []
    if args.audit_corpus:
        for part in args.audit_corpus.split(","):
            audit_texts.extend(_iter_texts(part.strip(), args.field, False, args.max_docs))
        if not audit_texts:
            parser.error("no text found from the audit corpus")
        audit = unk_rate(tokenizer, audit_texts)
        audit_rt = roundtrip_score(tokenizer, audit_texts)
        print(
            f"audit: docs={audit['docs']} "
            f"unk_tokens={audit['unk_tokens']}/{audit['total_tokens']} "
            f"unk_rate={audit['unk_rate']:.6f} "
            f"docs_with_unk={audit['docs_with_unk']} "
            f"roundtrip={audit_rt:.4f}"
        )

    if not args.no_save:
        config = FreezeConfig(
            candidate=candidate,
            vocab_size=args.vocab_size,
            special_tokens=[(name, tokenizer.token_to_id(name)) for name, _ in SPECIAL_TOKENS],
            texts_hash=texts_hash(texts),
            roundtrip_score=rt_score,
            fertility=fertility,
            unk_rate=audit["unk_rate"] if audit else None,
            audit_texts_hash=texts_hash(audit_texts) if audit else "",
        )
        save_tokenizer(tokenizer, config, args.output_dir)
        print(f"saved tokenizer -> {Path(args.output_dir) / 'tokenizer.json'}")
        print(f"saved config    -> {Path(args.output_dir) / 'config.json'}")
        if args.freeze:
            print(f"FROZEN: candidate={candidate} config_hash={config.hash()}")


if __name__ == "__main__":
    main()
