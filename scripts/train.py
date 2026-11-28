"""Training entry point.

Usage:
    python scripts/train.py --config configs/training/smoke.yaml

Skeleton note: a YAML config loader is not yet wired. For now this script
accepts a small set of CLI flags so the home smoke test can run end-to-end.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.model.config import ModelConfig
from src.model.transformer import Transformer
from src.training.config import TrainingConfig
from src.training.trainer import RandomTokenData, Trainer
from src.utils.seeds import seed_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention", choices=["dense", "block_sparse"], default="dense")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=1000)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument("--run-dir", type=str, default="experiments/runs/smoke")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--resume", type=str, default=None, help="checkpoint path to resume from")
    args = parser.parse_args()

    seed_all(args.seed)
    device = "cuda" if (args.cuda and torch.cuda.is_available()) else "cpu"

    model_cfg = ModelConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        attention=args.attention,
        max_seq_len=args.seq_len,
    )
    model = Transformer(model_cfg)

    train_cfg = TrainingConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        total_steps=args.steps,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        checkpoint_interval=args.checkpoint_interval,
    )

    total_tokens = args.steps * args.batch_size * args.seq_len
    data = RandomTokenData(
        vocab_size=args.vocab_size,
        total_tokens=total_tokens,
        seed=args.seed,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
    )

    trainer = Trainer(model, train_cfg, device=device, run_dir=args.run_dir)

    start_step = 0
    if args.resume:
        trainer.load(args.resume)
        start_step = trainer.step
        print(f"resumed from {args.resume} at step {start_step}")

    trainer.train(data, start_step=start_step)


if __name__ == "__main__":
    main()
