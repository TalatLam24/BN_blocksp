# BN_blocksp — Block Sparse Attention for Bangla

A controlled empirical master's thesis adapting **MoBA-style block sparse attention** to the **Bangla** language, with a synthetic long-range retrieval benchmark (RULER-Bn), a block-boundary ablation (Q1), and a matched EN↔BN attention-forensics study (Q3).

**Status:** Planning only. No implementation, data download, model training, or supervisor sign-off yet.

---

## Repository structure

| Directory | Purpose | In Git? |
|---|---|---|
| `docs/` | All project knowledge, decisions, methodology, literature, gaps — separate markdown files | yes |
| `src/` | Python source (data, tokenizer, model, training, eval, benchmark) | yes |
| `scripts/` | Runnable entry points (setup, download, train, evaluate) | yes |
| `configs/` | Experiment configuration files | yes |
| `tests/` | Correctness tests (T1–T9 from the experimental design) | yes |
| `data/` | Datasets (raw + processed) | **no** (gitignored) |
| `models/` | Model configs (tracked) + checkpoints (gitignored) | partial |
| `experiments/` | Run logs and metrics | **no** (gitignored) |
| `results/` | Final figures and tables | yes |
| `literature/` | Papers + extracted text (gitignored) + reading notes (tracked) | partial |
| `archive/` | Frozen historical source files | yes (text only) |

## Read the documentation first

Start with `docs/00-overview.md`, then `docs/09-decisions-log.md` and `docs/10-open-questions.md`. The full reading order is in `docs/00-overview.md`.

## Environment setup

Python **3.12** is required (3.15 has no PyTorch wheels). The environment is already set up on the home PC; recreate it on the lab PC with:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

`torch` must come from the CUDA index (`+cu124` is not on PyPI); everything else installs from `requirements.txt`. See `docs/14-compute-and-hardware.md` for GPU-specific notes (GTX 1660 = FP16/FP32, no BF16; RTX 3060 = BF16).

## Downloading data

Datasets are **not** committed to Git. Download the exact pinned subsets on each PC with:

```powershell
python scripts\download_data.py
```

The source, license, and access status for every dataset are recorded in `docs/05-datasets.md` and `data/manifest.md`.

## Two-PC sync

See `docs/15-github-and-sync-guide.md` and `docs/17-lab-runbook.md`. In short: `git pull` at the start of a session, `git push` at the end. Never commit `data/`, `models/checkpoints/`, or raw `experiments/` run artifacts (the tracked `experiments/run_registry.md` is the exception).

## License

Code and documentation are MIT (see `LICENSE`). Third-party datasets and papers retain their own licenses — see `docs/05-datasets.md`.
