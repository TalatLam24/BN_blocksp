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
    SPECIAL_TOKENS,
    FreezeConfig,
    compute_fertility,
    make_byte_level_bpe,
    roundtrip_score,
    save_tokenizer,
    train_tokenizer,
)


SYNTHETIC_SAMPLE = [
    "আমি বাংলা ভাষা ভালোবাসি।",
    "Block sparse attention is efficient for long context.",
    "সে বলল, \"তুমি কেমন আছ?\"",
    "১২৩৪৫ এবং মিশ্র Script এখানে আছে।",
    "বাংলা ব্লক স্পার্স অ্যাটেনশন নিয়ে গবেষণা চলছে।",
]


def _iter_texts(args: argparse.Namespace):
    if args.synthetic:
        for _ in range(max(1, args.max_docs)):
            for text in SYNTHETIC_SAMPLE:
                yield text
        return

    corpus = Path(args.corpus)
    if corpus.is_file():
        files = [corpus]
    else:
        files = sorted(corpus.glob("*.txt"))[: args.max_docs]

    for path in files:
        if path.suffix == ".jsonl":
            # Use split("\\n") instead of splitlines(): Bangla text can contain
            # U+2028/U+2029 line separators, which splitlines() would split
            # mid-JSON and corrupt a valid JSONL record.
            for line in path.read_text(encoding="utf-8").split("\n"):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = obj.get(args.field)
                if text and text.strip():
                    yield text.strip()
        else:
            for line in path.read_text(encoding="utf-8").split("\n"):
                line = line.strip()
                if line:
                    yield line


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=str, help="path to a .txt/.jsonl file or directory of .txt files")
    parser.add_argument("--field", type=str, default="text", help="JSON field name when --corpus is .jsonl")
    parser.add_argument("--synthetic", action="store_true", help="use a built-in sample instead of --corpus")
    parser.add_argument("--candidate", choices=["byte_level"], default="byte_level")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--max-docs", type=int, default=1000)
    parser.add_argument("--output-dir", type=str, default="data/processed/tokenizer")
    parser.add_argument("--no-save", action="store_true", help="only print metrics, do not write files")
    args = parser.parse_args()

    if not args.synthetic and not args.corpus:
        parser.error("provide --corpus or --synthetic")

    texts = list(_iter_texts(args))
    if not texts:
        parser.error("no text found from the provided corpus")

    tokenizer, trainer = make_byte_level_bpe(vocab_size=args.vocab_size)
    train_tokenizer(tokenizer, trainer, texts)

    fertility = compute_fertility(tokenizer, texts)
    rt_score = roundtrip_score(tokenizer, texts)

    print(f"candidate={args.candidate} vocab_size={args.vocab_size} docs={len(texts)}")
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

    if not args.no_save:
        config = FreezeConfig(
            candidate=args.candidate,
            vocab_size=args.vocab_size,
            special_tokens=[(name, tokenizer.token_to_id(name)) for name, _ in SPECIAL_TOKENS],
            texts_hash="",
            roundtrip_score=rt_score,
            fertility=fertility,
        )
        save_tokenizer(tokenizer, config, args.output_dir)
        print(f"saved tokenizer -> {Path(args.output_dir) / 'tokenizer.json'}")
        print(f"saved config    -> {Path(args.output_dir) / 'config.json'}")


if __name__ == "__main__":
    main()
