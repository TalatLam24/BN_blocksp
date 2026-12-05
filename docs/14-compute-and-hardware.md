# Compute and Hardware

**Status:** **CALIBRATED (2026-12-05).** Measured on the lab RTX 3060: **2,100 tokens/sec at 8K** (30M model, batch 1, bf16, fused Triton kernels, 3.9 s/step, 3.7 GB peak). All earlier placeholder figures below are superseded.
**Companions:** `04-experimental-design.md` §9 · `09-decisions-log.md` D-20, D-21, D-57 · `16-work-log.md` (M8b/T15 rounds)

---

## 1. Hardware split

| Machine | GPU | VRAM | RAM | Role |
|---|---|---|---|---|
| Home PC | GTX 1660 | 6 GB | 16 GB | CPU preprocessing, tokenizer training, debugging, toy smoke runs, M1 calibration |
| Lab PC | RTX 3060 | 12 GB | 32 GB | Three main 30M training runs (D-57) |

**Disk:**
- Home PC `H:` drive: ~110 GB free (internal HDD).
- Lab PC: ~196 GB free (student's corrected estimate; the earlier ~400 GB guess was wrong).

**CPU (lab):** not yet confirmed (student said "probably 13th-gen i5/i7 or AMD equivalent"). The exact CPU matters less than GPU/VRAM for training, but record it during M1.

## 2. Disk budget (what actually fits)

| Item | Full size | What we need |
|---|---|---|
| IndicCorp v2 (all languages) | ~301 GB | `ben_Beng` ≈ 2.06 GB |
| VĀCASPATI | ~0.99 GB | ~0.99 GB |
| C4 English | ~326 GB | matched subsample, a few GB |
| hishab eval sets | <100 MB | <100 MB |
| Wikipedia | full dumps large | small haystack subsets |

**Rules:**
- Never download full C4 `en` or full multilingual IndicCorp.
- Home (110 GB): raw Bangla + English subsample + processed data + eval sets. Fits comfortably.
- Lab (~196 GB): full processed corpus (~5 GB) + three 30M runs' checkpoints (~22 GB each ≈ 66 GB). Fits; delete intermediate checkpoints after a run if space gets tight.
- Checkpoints live on the lab PC; copy to home only when needed for evaluation.

## 3. HDD note (important)

The home `H:` drive is an internal HDD. HDDs are slower than SSDs at random small-file reads. Mitigation: **pre-tokenize and pack** the corpus into a few large contiguous files (`data/processed/*.bin` or `*.parquet`) so training reads sequentially. Checkpoint writes are infrequent and fine.

## 4. Compute arithmetic (measured)

Training FLOPs ≈ `6 × N_params × N_tokens`. **Measured throughput: 2,100 tokens/sec at 8K** (batch 1, bf16; batch 2 is the same tokens/sec and batch 4 overflows 12 GB).

Revised run matrix (D-57): three 30M runs × 500M tokens. Per run: 61,000 steps × 3.9 s ≈ **66 GPU-hours ≈ 7 sessions of 9.5 h**. Three runs + smoke ≈ 22 sessions of the available 24.

The old six-run × 2-4B worksheet (≈310-620 GPU-hours at a placeholder 5 TFLOPS) is superseded: it needed 12-24B tokens ≈ 240-490 sessions, which the lab calendar cannot provide.

## 5. M1 calibration (DONE — see rounds in `16-work-log.md`)

Measured on the RTX 3060 (bf16, batch 1, grad checkpoint, doc mask): seq 512 → 8,788 tok/s; **seq 8192 → 2,100 tok/s, peak 3.7 GB**. Batch 2 = same tok/s; batch 4 overflows 12 GB. The fused Triton path is production for uniform 512-token blocks; variable (aligned) blocks need the pending kernel generalization.

## 6. Daily lab routine (6–7 hours/day)

1. Verify GPU health and free disk.
2. Resume from last checkpoint; verify step/token count.
3. Run for the available window.
4. Stop cleanly; write final checkpoint; record tokens and wall-clock.
5. Copy log/checkpoint metadata to the project record.

Never leave a run to be killed by shutdown without a recent checkpoint.
