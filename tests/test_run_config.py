"""M3: YAML run config load/save/validation."""

from __future__ import annotations

import pytest

from src.training.config_io import load_run_config, save_run_config


SMOKE_PATH = "configs/training/smoke.yaml"


def test_load_smoke_config_has_expected_values():
    model, training = load_run_config(SMOKE_PATH)
    assert model.vocab_size == 1000
    assert model.d_model == 64
    assert model.attention == "dense"
    assert training.total_steps == 40
    assert training.betas == (0.9, 0.95)
    assert training.checkpoint_interval == 20


def test_unknown_key_raises(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(
        "model:\n  vocab_size: 1000\n  typo_key: 1\ntraining:\n  seed: 0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="typo_key"):
        load_run_config(path)


def test_missing_keys_keep_defaults(tmp_path):
    path = tmp_path / "minimal.yaml"
    path.write_text("model:\n  vocab_size: 1000\ntraining:\n  seed: 7\n", encoding="utf-8")
    model, training = load_run_config(path)
    assert model.d_model == 512  # ModelConfig default
    assert training.batch_size == 2  # TrainingConfig default
    assert training.seed == 7


def test_save_load_roundtrip(tmp_path):
    model, training = load_run_config(SMOKE_PATH)
    out = tmp_path / "rt.yaml"
    save_run_config(model, training, out)
    model2, training2 = load_run_config(out)
    assert model2 == model
    assert training2 == training
    assert training2.hash() == training.hash()
