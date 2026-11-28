# Compute and Hardware

**Status:** Planning record. All throughput figures are placeholders until M1 calibration.
**Companions:** `04-experimental-design.md` §9 · `09-decisions-log.md` D-20, D-21

---

## 1. Hardware split

| Machine | GPU | VRAM | RAM | Role |
|---|---|---|---|---|
| Home PC | GTX 1660 | 6 GB | 16 GB | CPU preprocessing, tokenizer training, debugging, toy smoke runs, M1 calibration |
| Lab PC | RTX 3060 | 12 GB | 32 GB | All six main training runs |

**Disk:**
- Home PC `H:` drive: ~110 GB free (internal HDD).
- Lab PC: ~400 GB free.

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
- Lab (400 GB): full processed corpus + all six runs' checkpoints + logs. Comfortable.
- Checkpoints live on the lab PC; copy to home only when needed for evaluation.

## 3. HDD note (important)

The home `H:` drive is an internal HDD. HDDs are slower than SSDs at random small-file reads. Mitigation: **pre-tokenize and pack** the corpus into a few large contiguous files (`data/processed/*.bin` or `*.parquet`) so training reads sequentially. Checkpoint writes are infrequent and fine.

## 4. Compute arithmetic (placeholders)

Training FLOPs ≈ `6 × N_params × N_tokens`. Wall-clock depends on measured tokens/sec, which is **not yet known**.

The six-run worksheet (see `04-experimental-design.md` §9.3) gives a rough upper bound of **~310–620 GPU-hours** at a placeholder 5 TFLOPS effective. At 6.5 h/day that is roughly **7–14 weeks** of lab access.

**Do not trust the "1–2 days per 125M run" figure.** It is uncalibrated and likely optimistic by 2–5×. M1 calibration is a go/no-go gate.

## 5. M1 calibration (the first real hardware task)

1. Instantiate the 30M and 125M configs (or closest placeholders).
2. Run 50 warmup + 100 measured steps at 8K on the RTX 3060.
3. Record tokens/sec, peak memory, step time.
4. Repeat for the sparse kernel.
5. Repeat on the GTX 1660 for the toy config.
6. Confirm resume works; confirm flash-attention/whatever kernel works on both GPUs.
7. Record real disk free space on both machines.

Only after these measurements should the token budget and run matrix be finalized.

## 6. Daily lab routine (6–7 hours/day)

1. Verify GPU health and free disk.
2. Resume from last checkpoint; verify step/token count.
3. Run for the available window.
4. Stop cleanly; write final checkpoint; record tokens and wall-clock.
5. Copy log/checkpoint metadata to the project record.

Never leave a run to be killed by shutdown without a recent checkpoint.
