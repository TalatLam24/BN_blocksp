"""M3: mixed precision (AMP) and gradient checkpointing."""

from __future__ import annotations

import pytest
import torch

from src.model.config import ModelConfig
from src.model.transformer import Transformer
from src.training.config import TrainingConfig
from src.training.trainer import Trainer


class _FixedBatchData:
    def __init__(self, x: torch.Tensor) -> None:
        self.x = x

    def batch_at_step(self, step: int) -> torch.Tensor:
        return self.x


def _build(grad_checkpoint: bool = False):
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        attention="dense",
        max_seq_len=32,
        grad_checkpoint=grad_checkpoint,
    )
    model = Transformer(cfg)
    x = torch.randint(0, 64, (2, 32))
    return model, x


def _run_steps(device: str, precision: str, steps: int = 3, grad_checkpoint: bool = False) -> float:
    model, x = _build(grad_checkpoint=grad_checkpoint)
    train_cfg = TrainingConfig(
        seed=0,
        batch_size=2,
        seq_len=32,
        total_steps=steps,
        learning_rate=3e-4,
        warmup_steps=0,
        weight_decay=0.1,
        grad_clip=1.0,
        precision=precision,
        log_interval=100000,
        checkpoint_interval=0,
    )
    trainer = Trainer(model, train_cfg, device=device, run_dir="experiments/runs/amp_test")
    trainer.train(_FixedBatchData(x.to(device)), total_steps=steps)
    return trainer.last_loss


def test_grad_checkpoint_forward_matches_plain_forward():
    torch.manual_seed(0)
    model, x = _build(grad_checkpoint=False)
    torch.manual_seed(0)
    model_ckpt, _ = _build(grad_checkpoint=True)

    model.train()
    model_ckpt.train()
    with torch.no_grad():
        plain = model(x)
        ckpt = model_ckpt(x)
    assert torch.allclose(plain, ckpt, atol=1e-5)


def test_grad_checkpoint_backward_produces_grads():
    model, x = _build(grad_checkpoint=True)
    model.train()
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        x[:, 1:].reshape(-1),
    )
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda not available")
def test_fp16_amp_training_is_finite():
    loss = _run_steps("cuda", "fp16", steps=3)
    assert loss > 0
    assert loss < float("inf")


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
    reason="cuda bf16 not available",
)
def test_bf16_amp_training_is_finite():
    loss = _run_steps("cuda", "bf16", steps=3)
    assert loss > 0
    assert loss < float("inf")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda not available")
def test_fp16_with_grad_checkpoint_training_is_finite():
    loss = _run_steps("cuda", "fp16", steps=3, grad_checkpoint=True)
    assert loss > 0
    assert loss < float("inf")
