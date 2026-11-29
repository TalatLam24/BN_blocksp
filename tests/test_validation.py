"""M3: gradient accumulation and validation-loop correctness."""

from __future__ import annotations

import torch

from src.model.config import ModelConfig
from src.model.transformer import Transformer
from src.training.config import TrainingConfig
from src.training.trainer import Trainer


class _FixedBatchData:
    """Returns the same batch every step, for controlled comparisons."""

    def __init__(self, x: torch.Tensor) -> None:
        self.x = x

    def batch_at_step(self, step: int) -> torch.Tensor:
        return self.x


def _build(seed: int = 0):
    torch.manual_seed(seed)
    model_cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        attention="dense",
        max_seq_len=32,
    )
    model = Transformer(model_cfg)
    x = torch.randint(0, 64, (2, 32))
    return model, x


def test_grad_accum_identical_batches_matches_no_accum():
    # With identical micro-batches, accum=N and accum=1 produce the same
    # per-optimizer-step loss trajectory.
    torch.manual_seed(0)
    model, x = _build(seed=0)

    cfg_accum = TrainingConfig(
        seed=0,
        batch_size=2,
        seq_len=32,
        total_steps=6,
        learning_rate=3e-4,
        warmup_steps=0,
        weight_decay=0.1,
        grad_clip=1.0,
        grad_accum_steps=3,
        log_interval=100000,
        checkpoint_interval=0,
    )
    trainer = Trainer(model, cfg_accum, device="cpu", run_dir="experiments/runs/accum_test")
    trainer.train(_FixedBatchData(x), total_steps=2)
    accum_loss = trainer.last_loss

    torch.manual_seed(0)
    model2, _ = _build(seed=0)
    cfg_plain = TrainingConfig(
        seed=0,
        batch_size=2,
        seq_len=32,
        # Same total_steps so both runs use the same cosine schedule; only
        # 2 optimizer steps are taken (matching the 2 accumulated steps above).
        total_steps=6,
        learning_rate=3e-4,
        warmup_steps=0,
        weight_decay=0.1,
        grad_clip=1.0,
        grad_accum_steps=1,
        log_interval=100000,
        checkpoint_interval=0,
    )
    trainer2 = Trainer(model2, cfg_plain, device="cpu", run_dir="experiments/runs/accum_test2")
    trainer2.train(_FixedBatchData(x), total_steps=2)

    assert abs(accum_loss - trainer2.last_loss) < 1e-6, (accum_loss, trainer2.last_loss)


def test_validation_runs_and_updates_best():
    torch.manual_seed(0)
    model, x = _build(seed=0)
    cfg = TrainingConfig(
        seed=0,
        batch_size=2,
        seq_len=32,
        total_steps=6,
        learning_rate=3e-4,
        warmup_steps=0,
        weight_decay=0.1,
        grad_clip=1.0,
        val_interval=3,
        val_steps=2,
        log_interval=100000,
        checkpoint_interval=0,
    )
    trainer = Trainer(model, cfg, device="cpu", run_dir="experiments/runs/val_test")
    trainer.train(_FixedBatchData(x), val_data=_FixedBatchData(x), total_steps=6)

    assert trainer.last_val_loss is not None
    assert trainer.last_val_loss > 0
    assert trainer.best_val_loss <= trainer.last_val_loss
    assert trainer.best_val_loss < float("inf")


def test_no_validation_without_val_data():
    torch.manual_seed(0)
    model, x = _build(seed=0)
    cfg = TrainingConfig(
        seed=0,
        batch_size=2,
        seq_len=32,
        total_steps=4,
        learning_rate=3e-4,
        warmup_steps=0,
        weight_decay=0.1,
        grad_clip=1.0,
        val_interval=2,
        val_steps=2,
        log_interval=100000,
        checkpoint_interval=0,
    )
    trainer = Trainer(model, cfg, device="cpu", run_dir="experiments/runs/val_test2")
    trainer.train(_FixedBatchData(x), total_steps=4)
    assert trainer.last_val_loss is None
