"""YAML load/save for run configs (M3).

A run config file has two sections, ``model`` and ``training``, matching
:class:`ModelConfig` and :class:`TrainingConfig`. Unknown keys raise an error
so typos fail loudly; missing keys keep the dataclass defaults.
"""

from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path

import yaml

from src.model.config import ModelConfig
from src.training.config import TrainingConfig


def _strict(cls, section: dict, name: str):
    allowed = {f.name for f in fields(cls)}
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"unknown keys in '{name}' section: {sorted(unknown)}")
    kwargs = dict(section)
    if "betas" in kwargs and isinstance(kwargs["betas"], list):
        kwargs["betas"] = tuple(kwargs["betas"])
    return cls(**kwargs)


def load_run_config(path: str | Path) -> tuple[ModelConfig, TrainingConfig]:
    """Load a {model, training} YAML file into (ModelConfig, TrainingConfig)."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "model" not in data or "training" not in data:
        raise ValueError("run config must have 'model' and 'training' sections")

    model = _strict(ModelConfig, data["model"], "model")
    training = _strict(TrainingConfig, data["training"], "training")
    return model, training


def save_run_config(model: ModelConfig, training: TrainingConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "model": asdict(model),
        "training": training.to_dict(),
    }
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
