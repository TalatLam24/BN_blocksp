"""Model configuration dataclass.

The architecture is frozen as D-55 (Llama-style decoder). Values here are the
working config; the exact parameter count is computed, not estimated.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 1024
    rope_theta: float = 10000.0
    dropout: float = 0.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    block_size: int = 512
    top_k: int = 3
    attention: str = "dense"  # "dense" | "block_sparse"
    max_seq_len: int = 8192
    grad_checkpoint: bool = False

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def param_count(self) -> int:
        """Exact parameter count for this Llama-style config.

        Components per layer: attention 4*d^2 (Wq, Wk, Wv, Wo, no bias),
        SwiGLU FFN 3*d*d_ff (gate, up, down, no bias), and two RMSNorm
        scales (2*d). Plus embedding V*d, final norm d, and (if untied) the
        LM head V*d.
        """
        emb = self.vocab_size * self.d_model
        attn = 4 * self.d_model * self.d_model
        ffn = 3 * self.d_model * self.d_ff
        norms = 2 * self.d_model
        per_layer = attn + ffn + norms
        final_norm = self.d_model
        head = 0 if self.tie_embeddings else self.vocab_size * self.d_model
        return emb + self.n_layers * per_layer + final_norm + head

    @classmethod
    def small(cls) -> "ModelConfig":
        """Tiny config used only for correctness tests and smoke runs."""
        return cls(
            vocab_size=1000,
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            block_size=8,
            top_k=3,
            max_seq_len=64,
        )

    @classmethod
    def m30(cls) -> "ModelConfig":
        return cls(vocab_size=32000, d_model=512, n_heads=8, n_layers=6, d_ff=1024)

    @classmethod
    def m125(cls) -> "ModelConfig":
        return cls(vocab_size=32000, d_model=768, n_heads=12, n_layers=14, d_ff=2048)
