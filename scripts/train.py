"""Training entry point.

Two ways to run:

1. YAML run config (M3, recommended):
   python scripts/train.py --config configs/training/smoke.yaml [--cuda] [--resume <ckpt>]

2. CLI flags only (smoke/plumbing backwards-compat path):
   python scripts/train.py --attention dense --steps 50 ...

When --config is given, the YAML model+training sections are used and the
CLI model/training flags are ignored.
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
from src.training.config_io import load_run_config
from src.training.data import ShardData
from src.training.trainer import RandomTokenData, Trainer
from src.utils.seeds import seed_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default=None, help="YAML run config (model+training)")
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
    parser.add_argument("--data-dir", type=str, default=None, help="packed data dir (manifest.json + blocks_*.bin) to train on instead of random tokens")
    parser.add_argument("--val-data-dir", type=str, default=None, help="packed val data dir; validation runs every train_cfg.val_interval steps")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--resume", type=str, default=None, help="checkpoint path to resume from")
    args = parser.parse_args()

    if args.config:
        model_cfg, train_cfg = load_run_config(args.config)
        print(f"loaded config {args.config}")
    else:
        model_cfg = ModelConfig(
            vocab_size=args.vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            d_ff=args.d_ff,
            attention=args.attention,
            max_seq_len=args.seq_len,
        )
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

    seed_all(train_cfg.seed)
    device = "cuda" if (args.cuda and torch.cuda.is_available()) else "cpu"

    model = Transformer(model_cfg)

    if args.data_dir:
        data = ShardData(args.data_dir, batch_size=train_cfg.batch_size, seq_len=train_cfg.seq_len)
        if not data.verify_hashes():
            raise SystemExit("packed data failed sha256 verification; do not train on corrupted data")
        print(f"training on packed data: {data.total_blocks} blocks from {args.data_dir}")
    else:
        total_tokens = (
            train_cfg.total_steps
            * max(1, train_cfg.grad_accum_steps)
            * train_cfg.batch_size
            * train_cfg.seq_len
        )
        data = RandomTokenData(
            vocab_size=model_cfg.vocab_size,
            total_tokens=total_tokens,
            seed=train_cfg.seed,
            batch_size=train_cfg.batch_size,
            seq_len=train_cfg.seq_len,
        )

    val_data = None
    if args.val_data_dir:
        val_data = ShardData(args.val_data_dir, batch_size=train_cfg.batch_size, seq_len=train_cfg.seq_len)
        if not val_data.verify_hashes():
            raise SystemExit("packed val data failed sha256 verification")
        print(f"validation on packed data: {val_data.total_blocks} blocks from {args.val_data_dir}")

    trainer = Trainer(model, train_cfg, device=device, run_dir=args.run_dir)

    start_step = 0
    if args.resume:
        trainer.load(args.resume)
        start_step = trainer.step
        print(f"resumed from {args.resume} at step {start_step}")

    trainer.train(data, start_step=start_step, val_data=val_data)


if __name__ == "__main__":
    main()
