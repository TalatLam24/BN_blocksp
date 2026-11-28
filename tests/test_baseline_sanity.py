"""T13: dense baseline sanity — initial loss near ln(vocab)."""

from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F

from src.model.config import ModelConfig
from src.model.transformer import Transformer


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
