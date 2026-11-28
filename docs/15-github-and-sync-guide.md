# GitHub and Two-PC Sync Guide

**Status:** Operational guide for the home PC ↔ lab PC workflow.
**Companion:** `17-lab-runbook.md` — the full, step-by-step lab operating guide.

---

## 1. What Git tracks (and what it never tracks)

Git tracks only **small files**:

- `docs/` — all documentation
- `src/`, `scripts/`, `configs/`, `tests/` — code and configuration
- `results/` — final figures/tables (small)
- `literature/notes/` — reading notes
- `archive/` — historical text files

Git **never** tracks:

- `data/` — datasets
- `models/checkpoints/` — model weights
- `experiments/` — run logs and metrics
- `literature/papers/` and `literature/extracted/` — PDFs and extracted text

This keeps the repository small and fast to push/pull between the two PCs.

## 2. Repository layout on each PC

The repo lives inside `BN_blocksp/`. The two PCs can have **different local paths**; Git does not care. What matters is that both clones have the same structure relative to the repo root.

Large files are **recreated on each PC** by running `scripts/download_data.py`, not by copying the repo. Checkpoints stay on the machine that trained them; copy a checkpoint manually (external drive / cloud) only when you need to evaluate it on the other machine.

## 3. First-time setup (one per PC)

```powershell
# from inside BN_blocksp
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# download the exact datasets listed in data/manifest.md
python scripts\download_data.py
```

CUDA/PyTorch install is machine-specific and documented in the root `README.md`; the `requirements.txt` pins the rest.

## 4. Daily sync discipline

Lab PC (training) and Home PC (prep/eval) use the same cycle:

```powershell
git pull          # start of session
# ... do work ...
git add docs results configs
git commit -m "Describe what changed"
git push          # end of session
```

Rules:

- Pull **before** starting, push **after** finishing.
- Never `git add data models/checkpoints experiments literature/papers`.
- If a checkpoint must move, copy it via external drive/cloud and place it at the same relative path on the other PC. Never push weights to Git.

## 5. Backup rule

Treat each drive as working storage, not the only copy. At minimum:

- push code + docs to GitHub regularly,
- keep a second copy of irreplaceable checkpoints/results on the other PC or an external drive.

## 6. Branch and commit discipline (suggested)

- `main` holds only working, reviewed state.
- Use short-lived branches for risky changes (`feat/moba-gate`, `fix/resume`), then merge.
- Commit messages state *what changed and why*, e.g. `docs: record final dataset decisions` or `fix: causality mask for block gate`.
- If a change affects reproducibility (config, tokenizer, data manifest), say so in the commit message.
