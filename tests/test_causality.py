"""T2: future tokens must not change past logits."""

from __future__ import annotations

from dataclasses import replace

import torch

from src.model.config import ModelConfig
from src.model.transformer import Transformer


def test_causality_dense():
    cfg = replace(ModelConfig.small(), attention="dense")
    torch.manual_seed(0)
    model = Transformer(cfg).eval()
    _check_causality(model, cfg)


def test_causality_sparse():
    cfg = replace(ModelConfig.small(), attention="block_sparse")
    torch.manual_seed(0)
    model = Transformer(cfg).eval()
    _check_causality(model, cfg)


def _check_causality(model: Transformer, cfg: ModelConfig) -> None:
    idx = torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len))
    with torch.no_grad():
        out1 = model(idx)

    # Positions chosen to straddle block boundaries (block_size=8).
    for i in (7, 8, 15, 16, 23):
        idx2 = idx.clone()
        # Change every token after i to a guaranteed-different value.
        idx2[:, i + 1 :] = (idx2[:, i + 1 :] + 1) % cfg.vocab_size
        with torch.no_grad():
            out2 = model(idx2)
        assert torch.allclose(out1[:, : i + 1], out2[:, : i + 1], atol=1e-5), (
            f"causality leak at position {i}"
        )
