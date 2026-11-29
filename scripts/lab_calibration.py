"""Lab calibration (T15): 8K GPU memory + tokens/sec measurement.

Runs the real 30M block-sparse config on the lab GPU with random tokens
(memory and speed do not depend on token values) and reports steps/sec,
tokens/sec, peak allocated/reserved GPU memory, and writes a JSON report.

Usage:
    # Quick smoke (10 steps)
    .\\.venv\\Scripts\\python.exe scripts\\lab_calibration.py --steps 10

    # Full 100-step 8K memory test (the T15 gate)
    .\\.venv\\Scripts\\python.exe scripts\\lab_calibration.py --steps 100
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.model.transformer import Transformer
from src.training.config_io import load_run_config
from src.training.trainer import RandomTokenData, Trainer
from src.utils.seeds import seed_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/training/calib_8k_30m.yaml")
    parser.add_argument("--steps", type=int, default=None, help="override total_steps (default: from config)")
    parser.add_argument("--attention", choices=["dense", "block_sparse"], default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default=None)
    parser.add_argument("--report", type=str, default="experiments/calibration_report.json")
    args = parser.parse_args()

    model_cfg, train_cfg = load_run_config(args.config)
    if args.attention:
        model_cfg.attention = args.attention
    if args.batch_size:
        train_cfg.batch_size = args.batch_size
    if args.seq_len:
        model_cfg.max_seq_len = args.seq_len
        train_cfg.seq_len = args.seq_len
    if args.precision:
        train_cfg.precision = args.precision
    if args.steps:
        train_cfg.total_steps = args.steps
    train_cfg.log_interval = 100000
    train_cfg.checkpoint_interval = 0
    train_cfg.val_interval = 0

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; run this on the lab PC")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"torch: {torch.__version__}")
    print(f"config: {args.config}")
    print(
        f"model: vocab={model_cfg.vocab_size} d_model={model_cfg.d_model} "
        f"layers={model_cfg.n_layers} attention={model_cfg.attention} "
        f"grad_checkpoint={model_cfg.grad_checkpoint} "
        f"params={Transformer(model_cfg).num_params()}"
    )
    print(
        f"training: steps={train_cfg.total_steps} batch={train_cfg.batch_size} "
        f"seq_len={train_cfg.seq_len} precision={train_cfg.precision} "
        f"doc_mask={train_cfg.doc_mask}"
    )

    seed_all(train_cfg.seed)
    model = Transformer(model_cfg)
    total_tokens = (
        (train_cfg.total_steps + 2)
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
    trainer = Trainer(model, train_cfg, device="cuda", run_dir="experiments/runs/calibration")

    # Warmup: 2 steps, untimed, to initialize cuDNN/cublas and allocator.
    trainer.train(data, total_steps=2)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    trainer.train(data, start_step=2, total_steps=train_cfg.total_steps + 2)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    steps_run = train_cfg.total_steps
    tokens_run = steps_run * max(1, train_cfg.grad_accum_steps) * train_cfg.batch_size * train_cfg.seq_len
    peak_alloc_mb = torch.cuda.max_memory_allocated() / 1e6
    peak_reserved_mb = torch.cuda.max_memory_reserved() / 1e6

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "config": args.config,
        "model": {
            "vocab_size": model_cfg.vocab_size,
            "d_model": model_cfg.d_model,
            "n_layers": model_cfg.n_layers,
            "attention": model_cfg.attention,
            "grad_checkpoint": model_cfg.grad_checkpoint,
            "params": model.num_params(),
        },
        "training": {
            "steps": steps_run,
            "batch_size": train_cfg.batch_size,
            "seq_len": train_cfg.seq_len,
            "precision": train_cfg.precision,
            "doc_mask": train_cfg.doc_mask,
            "grad_accum_steps": train_cfg.grad_accum_steps,
        },
        "results": {
            "seconds": round(dt, 2),
            "steps_per_sec": round(steps_run / dt, 3),
            "tokens_per_sec": round(tokens_run / dt, 1),
            "final_loss": trainer.last_loss,
            "peak_alloc_mb": round(peak_alloc_mb, 1),
            "peak_reserved_mb": round(peak_reserved_mb, 1),
            "vram_total_mb": round(torch.cuda.get_device_properties(0).total_memory / 1e6, 1),
        },
    }

    print(f"steps: {steps_run} in {dt:.1f}s -> {steps_run / dt:.3f} steps/sec")
    print(f"tokens/sec: {tokens_run / dt:.1f}")
    print(f"final loss: {trainer.last_loss:.4f}")
    print(f"peak allocated: {peak_alloc_mb:.1f} MB")
    print(f"peak reserved:  {peak_reserved_mb:.1f} MB")

    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote report -> {out}")


if __name__ == "__main__":
    main()
