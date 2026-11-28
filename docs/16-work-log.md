# Work Log

**Purpose:** a running record of what was done, what broke, what was measured, and what decision is needed. Append at the end; never rewrite history.

**Format per entry:**

```
## 2026-MM-DD — <short title>

- **Milestone:** M0 / M1 / M3 ...
- **Done:** ...
- **Evidence:** files, hashes, measurements ...
- **Broke / uncertain:** ...
- **Decision needed:** ...
- **Next:** ...
```

---

## 2026-11-28 — Workspace, Git, and environment setup

- **Milestone:** M0 (close-out) → M1 (environment).
- **Done:**
  - Moved `New folder` from `C:` to `H:` (verified 49 files, source emptied).
  - Created `BN_blocksp/` with the full directory tree (31 dirs).
  - Wrote 16 numbered docs under `docs/`, consolidating all prior knowledge with evidence labels preserved.
  - Wrote root files (README, LICENSE, .gitignore, .gitattributes, requirements.txt).
  - Seeded `src/`, `scripts/`, `configs/`, `tests/` skeletons.
  - Copied 18 PDFs + 18 extracted texts into `literature/`, historical files into `archive/`.
  - `git init`, first commit (77 files tracked, no data/checkpoints/papers leaked), branch `main`.
  - Added remote `origin → https://github.com/TalatLam24/BN_blocksp.git`; pushed successfully.
  - Advisor accepted the proposal (student statement) → D-51.
  - Created venv with Python 3.12.3; installed torch 2.6.0+cu124 (CUDA verified on GTX 1660), datasets, tokenizers, numpy, pandas, pyarrow, pyyaml, tqdm, pytest.
  - Froze `requirements.txt` with exact versions.
- **Evidence:** `git log` commit `1c4083d`; `python -c "import torch; torch.cuda.is_available()"` → True on GTX 1660.
- **Broke / uncertain:** default `pip install torch` pulled CPU wheel; fixed by installing from the cu124 index with `--force-reinstall`. Python 3.15 (system) has no torch wheels — must use 3.12.
- **Decision needed:** none at this moment.
- **Next:** implement M3 core — dense transformer + block-sparse layer + ruler/aligned block formers + tests T1–T5/T8/T9.

## 2026-11-28 — Model architecture decided (D-55)

- **Milestone:** M3 (configuration freeze, first half).
- **Done:**
  - Computed exact parameter counts for candidate configs via a Python script.
  - Chose Llama-style decoder: RMSNorm pre-norm, SwiGLU, RoPE θ=10,000, no bias, tied embeddings, MHA `d_head=64`.
  - 30M = `V=32,000, d=512, H=8, L=6, d_ff=1024` → 32,118,784 params.
  - 125M = `V=32,000, d=768, H=12, L=14, d_ff=2048` → 123,687,936 params.
  - Recorded D-55; updated `06-models-and-hyperparameters.md`, `09-decisions-log.md`, `10-open-questions.md` (Q-32 RESOLVED).
- **Evidence:** exact counts from the param-count script; both sizes `d_head=64`.
- **Broke / uncertain:** the `V=32,000` value is still coupled to the tokenizer (Q-33); a different trained vocab shifts the embedding count and thus the total.
- **Decision needed:** none right now.
- **Next:** implement `src/model/transformer.py`, `block_sparse.py`, `blocks.py`, then tests T1/T2/T8/T9.
