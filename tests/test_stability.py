"""T14: 1000-step training stability and learnability.

Stability: 1000 steps on random tokens must stay finite and bounded near
ln(vocab) — random next-token prediction has no learnable signal, so loss
cannot decrease; it must simply not explode.

Learnability: 1000 steps on a fixed repeated batch (which IS learnable)
must drive loss down substantially. Random-token runs check the plumbing;
fixed-batch runs check optimization actually works over 1000 steps.
"""

from __future__ import annotations

import math

import torch

from src.model.config import ModelConfig
from src.model.transformer import Transformer
from src.training.config import TrainingConfig
from src.training.trainer import RandomTokenData, Trainer


VOCAB = 1000
LN_V = math.log(VOCAB)


class _FixedBatchData:
    def __init__(self, x: torch.Tensor) -> None:
        self.x = x

    def batch_at_step(self, step: int) -> torch.Tensor:
        return self.x


def _random_run(attention: str, seq_len: int, steps: int = 1000) -> list[float]:
    torch.manual_seed(0)
    model_cfg = ModelConfig(
        vocab_size=VOCAB,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        attention=attention,
        max_seq_len=seq_len,
        block_size=8,
        top_k=3,
    )
    train_cfg = TrainingConfig(
        seed=0,
        batch_size=2,
        seq_len=seq_len,
        total_steps=steps,
        learning_rate=3e-4,
        warmup_steps=0,
        weight_decay=0.1,
        grad_clip=1.0,
        log_interval=100000,
        checkpoint_interval=0,
    )
    data = RandomTokenData(
        vocab_size=VOCAB,
        total_tokens=steps * 2 * seq_len,
        seed=0,
        batch_size=2,
        seq_len=seq_len,
    )
    trainer = Trainer(Transformer(model_cfg), train_cfg, device="cpu", run_dir="experiments/runs/t14")

    losses: list[float] = []
    for chunk in range(steps // 100):
        trainer.train(data, start_step=trainer.step, total_steps=(chunk + 1) * 100)
        losses.append(trainer.last_loss)
    return losses


def _fixed_batch_run(attention: str, seq_len: int, steps: int = 1000) -> float:
    torch.manual_seed(0)
    model_cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        attention=attention,
        max_seq_len=seq_len,
        block_size=4,
        top_k=2,
    )
    train_cfg = TrainingConfig(
        seed=0,
        batch_size=2,
        seq_len=seq_len,
        total_steps=steps,
        learning_rate=3e-3,
        warmup_steps=0,
        weight_decay=0.0,
        grad_clip=1.0,
        log_interval=100000,
        checkpoint_interval=0,
    )
    x = torch.randint(0, 64, (2, seq_len))
    trainer = Trainer(Transformer(model_cfg), train_cfg, device="cpu", run_dir="experiments/runs/t14_learn")
    trainer.train(_FixedBatchData(x), total_steps=steps)
    return trainer.last_loss


def test_1000_step_dense_stability_random_tokens():
    losses = _random_run("dense", seq_len=64)
    assert all(math.isfinite(l) for l in losses), losses
    assert all(LN_V - 1 < l < LN_V + 1 for l in losses), losses


def test_1000_step_block_sparse_stability_random_tokens():
    losses = _random_run("block_sparse", seq_len=32)
    assert all(math.isfinite(l) for l in losses), losses
    assert all(LN_V - 1 < l < LN_V + 1 for l in losses), losses


def test_1000_step_dense_fixed_batch_learns():
    first = _fixed_batch_run("dense", seq_len=16, steps=100)
    last = _fixed_batch_run("dense", seq_len=16, steps=1000)
    assert math.isfinite(last)
    assert last < 0.1, last
    assert last < first


def test_1000_step_block_sparse_fixed_batch_learns():
    first = _fixed_batch_run("block_sparse", seq_len=8, steps=100)
    last = _fixed_batch_run("block_sparse", seq_len=8, steps=1000)
    assert math.isfinite(last)
    assert last < 0.5, last
    assert last < first
