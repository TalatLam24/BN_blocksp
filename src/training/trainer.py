"""Minimal training loop with checkpoint/resume.

Reference implementation for the smoke test and later the M3 training harness.
It is deliberately simple: FP32 only, synthetic token stream, no data loading
machinery yet. The real data pipeline plugs in during M2.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .checkpoint import atomic_load, atomic_save
from .config import TrainingConfig


def build_doc_start(token_ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    """(B, L) tensor: first position of the document each token belongs to.

    A token at position i belongs to the document that starts after the
    latest <eos> strictly before i; the <eos> token itself belongs to the
    document it terminates.
    """
    b, L = token_ids.shape
    arange = torch.arange(L, device=token_ids.device)
    idx = torch.where(
        token_ids == eos_id,
        arange.expand(b, L),
        torch.full((b, L), -1, dtype=torch.long, device=token_ids.device),
    )
    idx_prev = torch.cat([torch.full((b, 1), -1, dtype=torch.long, device=token_ids.device), idx[:, :-1]], dim=1)
    last_eos_before = idx_prev.cummax(dim=-1).values
    return last_eos_before + 1


class RandomTokenData:
    """Deterministic synthetic token stream for smoke tests (no dataset needed)."""

    def __init__(
        self,
        vocab_size: int,
        total_tokens: int,
        seed: int,
        batch_size: int,
        seq_len: int,
    ) -> None:
        g = torch.Generator().manual_seed(seed)
        self.tokens = torch.randint(0, vocab_size, (total_tokens,), generator=g)
        self.batch_size = batch_size
        self.seq_len = seq_len

    def batch_at_step(self, step: int) -> torch.Tensor:
        start = step * self.batch_size * self.seq_len
        x = self.tokens[start : start + self.batch_size * self.seq_len]
        return x.view(self.batch_size, self.seq_len)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        device: str = "cpu",
        run_dir: str = "experiments/runs/smoke",
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.run_dir = Path(run_dir)

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            betas=config.betas,
            weight_decay=config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self._lr_lambda)

        self.use_amp = device.startswith("cuda") and config.precision in {"fp16", "bf16"}
        self.amp_dtype = torch.bfloat16 if config.precision == "bf16" else torch.float16
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=(self.use_amp and config.precision == "fp16")
        )

        self.step = 0
        self.tokens_seen = 0
        self.best_val_loss = float("inf")
        self.last_loss = None
        self.last_val_loss = None
        self.log_path = self.run_dir / "train_log.csv"

    def _write_log(self, line: str) -> None:
        """Append one line to train_log.csv; never let a locked file kill training."""
        for _ in range(3):
            try:
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(line)
                return
            except PermissionError:
                time.sleep(1.0)
        tqdm.write(
            f"WARNING: could not write {self.log_path} — is it open in another "
            f"program? Training continues without this log line."
        )

    def _lr_lambda(self, step: int) -> float:
        c = self.config
        if c.warmup_steps > 0 and step < c.warmup_steps:
            return (step + 1) / c.warmup_steps
        progress = (step - c.warmup_steps) / max(1, c.total_steps - c.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def train(
        self,
        data: RandomTokenData,
        start_step: int = 0,
        total_steps: int | None = None,
        val_data=None,
    ) -> int:
        total = self.config.total_steps if total_steps is None else total_steps
        tqdm.write(
            f"training device={self.device} start_step={start_step} "
            f"total_steps={total}"
        )

        pbar = tqdm(
            range(start_step, total),
            initial=start_step,
            total=total,
            desc="train",
            unit="step",
        )

        # Automatic per-step statistics log (step,loss,lr,tokens). Written on
        # every step so an interrupted session loses nothing; resumed runs
        # append to the same file.
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if start_step == 0:
            try:
                self.log_path.write_text("step,loss,lr,tokens\n", encoding="utf-8")
            except PermissionError:
                tqdm.write(f"WARNING: could not create {self.log_path} header")

        accum = max(1, self.config.grad_accum_steps)
        for s in pbar:
            loss = self._train_step(data, s)
            self.step = s + 1
            self.tokens_seen += accum * self.config.batch_size * self.config.seq_len
            self._write_log(
                f"{self.step},{loss:.6f},{self.scheduler.get_last_lr()[0]:.6e},{self.tokens_seen}\n"
            )
            self.last_loss = loss
            lr = self.scheduler.get_last_lr()[0]

            pbar.set_postfix(
                loss=f"{loss:.4f}",
                lr=f"{lr:.2e}",
                tokens=self.tokens_seen,
            )

            if self.config.log_interval > 0 and (
                (s + 1) % self.config.log_interval == 0 or (s + 1) == total
            ):
                tqdm.write(
                    f"step {self.step}/{total} loss={loss:.4f} "
                    f"lr={lr:.6e} tokens={self.tokens_seen}"
                )

            if val_data is not None and self.config.val_interval > 0 and (
                (s + 1) % self.config.val_interval == 0 or (s + 1) == total
            ):
                vloss = self._validate(val_data, self.config.val_steps)
                self.last_val_loss = vloss
                improved = vloss < self.best_val_loss
                if improved:
                    self.best_val_loss = vloss
                tqdm.write(
                    f"  val step {self.step}: loss={vloss:.4f} "
                    f"best={self.best_val_loss:.4f} improved={improved}"
                )

            if self.config.checkpoint_interval > 0 and (
                s + 1
            ) % self.config.checkpoint_interval == 0:
                path = self.run_dir / "checkpoints" / f"step_{self.step:07d}.pt"
                self.save(path)
                tqdm.write(f"  saved checkpoint {path}")

        tqdm.write(f"training complete step={self.step}/{total} loss={self.last_loss:.4f}")
        return self.step

    def _forward_backward(self, x: torch.Tensor) -> float:
        self.model.train()
        doc_start = build_doc_start(x, self.config.eos_id) if self.config.doc_mask else None
        if self.use_amp:
            with torch.autocast(device_type=self.device, dtype=self.amp_dtype):
                logits = self.model(x, doc_start=doc_start)
                # Causal LM: logits at position t predict token t+1.
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)),
                    x[:, 1:].reshape(-1),
                )
        else:
            logits = self.model(x, doc_start=doc_start)
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                x[:, 1:].reshape(-1),
            )
        self.scaler.scale(loss).backward()
        return loss.item()

    def _train_step(self, data, step: int) -> float:
        """One optimizer step over grad_accum_steps micro-batches."""
        accum = max(1, self.config.grad_accum_steps)
        self.optimizer.zero_grad()
        total_loss = 0.0
        for m in range(accum):
            x = data.batch_at_step(step * accum + m).to(self.device)
            total_loss += self._forward_backward(x)
        if self.config.grad_clip > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        return total_loss / accum

    def _validate(self, val_data, steps: int) -> float:
        """Average validation loss over a few batches without touching grads."""
        self.model.eval()
        losses = []
        with torch.no_grad():
            for m in range(max(1, steps)):
                x = val_data.batch_at_step(m).to(self.device)
                doc_start = build_doc_start(x, self.config.eos_id) if self.config.doc_mask else None
                logits = self.model(x, doc_start=doc_start)
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)),
                    x[:, 1:].reshape(-1),
                )
                losses.append(loss.item())
        self.model.train()
        return sum(losses) / len(losses)

    def save(self, path: str | Path) -> None:
        state = {
            "format_version": 1,
            "config": self.config.to_dict(),
            "config_hash": self.config.hash(),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "best_val_loss": self.best_val_loss,
            "last_loss": self.last_loss,
            "last_val_loss": self.last_val_loss,
            "rng": {
                # Store CPU copies explicitly: torch.save may keep CUDA tensors,
                # and torch.set_rng_state / numpy/random expect CPU-side state.
                "torch": torch.get_rng_state().cpu(),
                "cuda": [t.cpu() for t in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available()
                else [],
                "numpy": np.random.get_state(),
                "random": random.getstate(),
            },
        }
        atomic_save(state, path)

    def load(self, path: str | Path) -> None:
        state = atomic_load(path, map_location=self.device)
        if state.get("config_hash") != self.config.hash():
            raise RuntimeError(
                "config hash mismatch: checkpoint was saved with a different config"
            )

        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])
        self.step = state["step"]
        self.tokens_seen = state["tokens_seen"]
        self.best_val_loss = state["best_val_loss"]
        self.last_loss = state.get("last_loss")
        self.last_val_loss = state.get("last_val_loss")

        rng = state["rng"]
        torch.set_rng_state(rng["torch"].cpu())
        if torch.cuda.is_available() and rng.get("cuda"):
            torch.cuda.set_rng_state_all([t.cpu() for t in rng["cuda"]])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["random"])
