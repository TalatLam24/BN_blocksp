"""Home smoke test: rehearse train -> checkpoint -> resume end-to-end.

Run on the home PC (CPU is fine; --cuda exercises the GTX 1660). This is a
workflow rehearsal, not a scientific run. It proves the loop, checkpoint, and
resume work; it does not measure model quality.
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


def _build(attention: str, device: str) -> tuple[Transformer, TrainingConfig, RandomTokenData]:
    model_cfg = ModelConfig(
        vocab_size=1000,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        attention=attention,
        max_seq_len=64,
    )
    train_cfg = TrainingConfig(
        seed=0,
        batch_size=2,
        seq_len=64,
        total_steps=40,
        learning_rate=3e-4,
        warmup_steps=0,
        weight_decay=0.1,
        grad_clip=1.0,
        log_interval=40,
        checkpoint_interval=20,
    )
    data = RandomTokenData(
        vocab_size=model_cfg.vocab_size,
        total_tokens=40 * 2 * 64,
        seed=0,
        batch_size=2,
        seq_len=64,
    )
    return Transformer(model_cfg), train_cfg, data


def run_continuous(attention: str, device: str) -> float:
    seed_all(0)
    model, cfg, data = _build(attention, device)
    trainer = Trainer(model, cfg, device=device, run_dir=f"experiments/runs/smoke_{attention}")
    trainer.train(data)
    return trainer.last_loss


def run_resumed(attention: str, device: str) -> float:
    seed_all(0)
    model, cfg, data = _build(attention, device)
    run_dir = Path(f"experiments/runs/smoke_{attention}_resume")

    # Train first half, save checkpoint.
    trainer = Trainer(model, cfg, device=device, run_dir=str(run_dir))
    trainer.train(data, total_steps=20)
    ckpt = run_dir / "checkpoints" / "step_0000020.pt"

    # Fresh trainer, same config, resume from checkpoint.
    model2, cfg2, _ = _build(attention, device)
    trainer2 = Trainer(model2, cfg2, device=device, run_dir=str(run_dir))
    trainer2.load(ckpt)
    trainer2.train(data, start_step=trainer2.step, total_steps=40)
    return trainer2.last_loss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="run on GPU if available")
    parser.add_argument("--attention", choices=["dense", "block_sparse"], default="dense")
    args = parser.parse_args()

    device = "cuda" if (args.cuda and torch.cuda.is_available()) else "cpu"
    print(f"smoke test device={device} attention={args.attention}")

    cont = run_continuous(args.attention, device)
    res = run_resumed(args.attention, device)

    print(f"continuous final loss: {cont:.6f}")
    print(f"resumed final loss:    {res:.6f}")
    if abs(cont - res) < 1e-6:
        print("PASS: resume reproduced the continuous trajectory.")
    else:
        print("FAIL: resumed trajectory diverged from continuous.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
