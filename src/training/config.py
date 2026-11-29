"""Training configuration dataclass.

These are smoke-test defaults, not the final M6 training settings. The final
optimization slots (learning rate, schedule, batch size, seeds) are still open
in `docs/06-models-and-hyperparameters.md`; this class is only the shape.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass
class TrainingConfig:
    seed: int = 0
    batch_size: int = 2
    seq_len: int = 64
    total_steps: int = 50
    learning_rate: float = 3e-4
    warmup_steps: int = 0
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    betas: tuple[float, float] = (0.9, 0.95)
    log_interval: int = 10
    checkpoint_interval: int = 25
    grad_accum_steps: int = 1  # micro-batches per optimizer step
    val_interval: int = 0  # steps between validation runs (0 = no validation)
    val_steps: int = 5  # validation batches averaged per validation run
    precision: str = "fp32"  # "fp32" | "fp16" | "bf16" (fp16/bf16 need CUDA)
    eos_id: int = 2  # token id that marks document ends (T7)
    doc_mask: bool = False  # T7: block cross-document attention in packed blocks

    def to_dict(self) -> dict:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TrainingConfig":
        d = dict(d)
        d["betas"] = tuple(d.get("betas", (0.9, 0.95)))
        return cls(**d)

    def hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
