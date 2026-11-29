"""T7: cross-document attention masking for packed blocks."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.model.config import ModelConfig
from src.model.transformer import Transformer
from src.training.trainer import build_doc_start


EOS = 2


def test_build_doc_start_boundaries():
    tokens = torch.tensor([[5, EOS, 7, 9, EOS, 3]])
    doc_start = build_doc_start(tokens, EOS)
    assert doc_start.tolist() == [[0, 0, 2, 2, 2, 5]]


def _make_block():
    # Two documents: [11, 12, 13, EOS] then [21, 22, 23, 24, 25, 26, 27, EOS]
    return torch.tensor([[11, 12, 13, EOS, 21, 22, 23, 24, 25, 26, 27, EOS]])


def _build(attention: str, seed: int = 0, tie_embeddings: bool = True):
    torch.manual_seed(seed)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        attention=attention,
        max_seq_len=16,
        block_size=4,
        top_k=2,
        tie_embeddings=tie_embeddings,
    )
    return Transformer(cfg)


def test_dense_doc_mask_invariance_to_other_doc_tokens():
    x = _make_block()
    doc_start = build_doc_start(x, EOS)
    model = _build("dense").eval()

    with torch.no_grad():
        out1 = model(x, doc_start=doc_start)

        # Replace every token of document 2 with random ids; document 1's
        # positions must produce identical outputs.
        x2 = x.clone()
        x2[:, 4:] = torch.randint(0, 64, x2[:, 4:].shape)
        out2 = model(x2, doc_start=doc_start)

    assert torch.allclose(out1[:, :4, :], out2[:, :4, :], atol=1e-5)
    # Document 2 positions did change (they can attend to their own changed
    # tokens), so the full output must differ.
    assert not torch.allclose(out1, out2, atol=1e-5)


def test_dense_doc_mask_blocks_cross_doc_gradients():
    x = _make_block()
    doc_start = build_doc_start(x, EOS)
    # Untied LM head: the embedding gradient then flows only through the
    # input path, so masked-out document-1 inputs must have zero grad.
    model = _build("dense", tie_embeddings=False).train()

    logits = model(x, doc_start=doc_start)
    # Loss only on document-2 positions.
    loss = F.cross_entropy(logits[:, 4:-1].reshape(-1, 64), x[:, 5:].reshape(-1))
    loss.backward()

    grad = model.tok_emb.weight.grad
    doc1_ids = x[:, :4].flatten().tolist()
    doc2_ids = x[:, 4:].flatten().tolist()
    assert grad[doc1_ids].abs().sum() == 0.0
    assert grad[doc2_ids].abs().sum() > 0.0


def test_block_sparse_doc_mask_blocks_cross_doc_gradients():
    x = _make_block()
    doc_start = build_doc_start(x, EOS)
    model = _build("block_sparse", tie_embeddings=False).train()

    logits = model(x, doc_start=doc_start)
    loss = F.cross_entropy(logits[:, 4:-1].reshape(-1, 64), x[:, 5:].reshape(-1))
    loss.backward()

    grad = model.tok_emb.weight.grad
    doc1_ids = x[:, :4].flatten().tolist()
    doc2_ids = x[:, 4:].flatten().tolist()
    assert grad[doc1_ids].abs().sum() == 0.0
    assert grad[doc2_ids].abs().sum() > 0.0


def test_block_sparse_attention_is_confined_to_own_document():
    x = _make_block()
    doc_start = build_doc_start(x, EOS)
    model = _build("block_sparse").eval()

    with torch.no_grad():
        out1 = model(x, doc_start=doc_start)
        x2 = x.clone()
        x2[:, 4:] = torch.randint(0, 64, x2[:, 4:].shape)
        out2 = model(x2, doc_start=doc_start)

    # Document-1 outputs unaffected by document-2 tokens (selection is
    # restricted to the query's own document).
    assert torch.allclose(out1[:, :4, :], out2[:, :4, :], atol=1e-5)
