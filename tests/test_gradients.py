"""T5: every trainable parameter receives a finite, nonzero gradient."""

from __future__ import annotations

from dataclasses import replace

import torch

from src.model.config import ModelConfig
from src.model.transformer import Transformer


def test_gradient_flow_dense():
    cfg = replace(ModelConfig.small(), attention="dense")
    _check_gradients(cfg)


def test_gradient_flow_sparse():
    cfg = replace(ModelConfig.small(), attention="block_sparse")
    _check_gradients(cfg)


def _check_gradients(cfg: ModelConfig) -> None:
    torch.manual_seed(0)
    model = Transformer(cfg)

    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    logits = model(idx)
    loss = logits.sum()
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient for {name}"
        # A parameter is "active" if at least one of its entries receives
        # gradient. Tied embeddings will have zero grad on unused vocab rows,
        # which is expected; the tensor as a whole must still be nonzero.
        assert (p.grad != 0).any(), f"zero gradient for {name}"
