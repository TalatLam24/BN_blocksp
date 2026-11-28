"""T13: dense baseline sanity — initial loss near ln(vocab) and tiny overfit."""

from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F

from src.model.config import ModelConfig
from src.model.transformer import Transformer
from src.training.config import TrainingConfig
from src.training.trainer import Trainer


def test_initial_loss_near_ln_vocab():
    cfg = replace(ModelConfig.small(), attention="dense")
    torch.manual_seed(0)
    model = Transformer(cfg).eval()

    idx = torch.randint(0, cfg.vocab_size, (2, cfg.max_seq_len))
    with torch.no_grad():
        logits = model(idx)

    loss = F.cross_entropy(
        logits[:, :-1].reshape(-1, cfg.vocab_size),
        idx[:, 1:].reshape(-1),
    ).item()

    # A randomly initialized model should be near uniform: loss ~= ln(V).
    # Small width/depth means a modest spread, so allow a generous band.
    assert abs(loss - math.log(cfg.vocab_size)) < 0.5, loss


class _FixedBatchData:
    """Returns the same batch every step, for the overfit sanity check."""

    def __init__(self, x: torch.Tensor) -> None:
        self.x = x

    def batch_at_step(self, step: int) -> torch.Tensor:
        return self.x


def test_tiny_overfit_reaches_near_zero():
    cfg = ModelConfig(
        vocab_size=32,
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        attention="dense",
        max_seq_len=16,
    )

    train_cfg = TrainingConfig(
        seed=0,
        batch_size=2,
        seq_len=16,
        # Keep the cosine schedule in its high-LR region during this short run.
        total_steps=2000,
        learning_rate=3e-3,
        warmup_steps=0,
        weight_decay=0.0,
        grad_clip=1.0,
        log_interval=100000,
        checkpoint_interval=0,
    )

    torch.manual_seed(0)
    model = Transformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.max_seq_len))
    data = _FixedBatchData(x)

    trainer = Trainer(model, train_cfg, device="cpu", run_dir="experiments/runs/overfit_test")
    trainer.train(data, total_steps=500)

    assert trainer.last_loss < 0.05, f"tiny batch did not overfit: {trainer.last_loss}"
