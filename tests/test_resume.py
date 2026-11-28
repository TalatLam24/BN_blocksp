"""T6: resume determinism — stop/resume reproduces the loss trajectory."""

from __future__ import annotations

import pytest
import torch

from src.model.config import ModelConfig
from src.model.transformer import Transformer
from src.training.config import TrainingConfig
from src.training.trainer import RandomTokenData, Trainer
from src.utils.seeds import seed_all


@pytest.mark.parametrize("attention", ["dense", "block_sparse"])
def test_resume_reproduces_continuous_loss(tmp_path, attention):
    total_steps = 30
    split_step = 15

    def build():
        seed_all(0)
        model_cfg = ModelConfig(
            vocab_size=64,
            d_model=32,
            n_heads=4,
            n_layers=2,
            d_ff=64,
            attention=attention,
            max_seq_len=32,
        )
        train_cfg = TrainingConfig(
            seed=0,
            batch_size=2,
            seq_len=32,
            total_steps=total_steps,
            learning_rate=3e-4,
            warmup_steps=0,
            weight_decay=0.1,
            grad_clip=1.0,
            log_interval=100000,
            checkpoint_interval=0,
        )
        data = RandomTokenData(
            vocab_size=64,
            total_tokens=total_steps * 2 * 32,
            seed=0,
            batch_size=2,
            seq_len=32,
        )
        return Transformer(model_cfg), train_cfg, data

    # Continuous reference.
    model, cfg, data = build()
    trainer = Trainer(model, cfg, device="cpu", run_dir=str(tmp_path / "cont"))
    trainer.train(data)
    continuous_loss = trainer.last_loss

    # Interrupt and resume from a checkpoint.
    model, cfg, data = build()
    trainer = Trainer(model, cfg, device="cpu", run_dir=str(tmp_path / "resume"))
    trainer.train(data, total_steps=split_step)
    ckpt = tmp_path / "resume" / "step_0000015.pt"
    trainer.save(ckpt)

    model2, cfg2, _ = build()
    trainer2 = Trainer(model2, cfg2, device="cpu", run_dir=str(tmp_path / "resume"))
    trainer2.load(ckpt)
    trainer2.train(data, start_step=trainer2.step, total_steps=total_steps)

    assert trainer2.step == total_steps
    assert abs(continuous_loss - trainer2.last_loss) < 1e-5, (
        f"continuous={continuous_loss} resumed={trainer2.last_loss}"
    )
