# Smoke Test Report — Training Loop + Checkpoint/Resume

**Date:** 2026-11-28  
**Machine:** Home PC (CPU run; GPU path available via `--cuda`, not yet executed in this session)  
**Status:** PASS (dense + block-sparse, CPU)  
**Git commit:** `aab5196` (`feat: training loop, checkpoint/resume, smoke test, init fix`)

This document records exactly what the smoke test is, what it proves, what it does **not** prove, and the actual results. It is a workflow rehearsal, not a scientific run.

---

## 1. Purpose

Before doing any real training (lab runs, real data, real hyperparameters), we needed to prove the basic training plumbing works:

1. a model can take a batch, compute a loss, and take an optimizer step;
2. checkpoints can be saved during training;
3. training can be stopped and resumed from a checkpoint;
4. the resumed run continues from the correct step with the correct state (not "start over from scratch");
5. the same smoke path works for both `dense` and `block_sparse` attention modes.

This is the M3 training-harness rehearsal and also exercises the T6-style "interrupt/resume" confidence gate at tiny scale.

---

## 2. What was built

| File | Role | Smoke-only? |
|---|---|---|
| `src/training/config.py` | `TrainingConfig` dataclass: seed, batch/seq/steps, LR, warmup, weight decay, grad clip, betas, log/checkpoint intervals, precision. Has `to_dict/from_dict/hash`. | The *class* is real. The *default values* are smoke defaults, not final M6 training settings. |
| `src/training/checkpoint.py` | `atomic_save` / `atomic_load` with SHA-256 sidecar. Save writes `.tmp`, hashes it, writes `.sha256.tmp`, then renames both into place. Load verifies checksum before `torch.load`. | Real implementation. |
| `src/training/trainer.py` | `RandomTokenData` synthetic token stream; `Trainer` with AdamW, cosine LR lambda, causal LM loss, grad clipping, logging, periodic checkpoints, save/load including optimizer/scheduler/RNG. | Real training loop core; **FP32-only**, no validation loop, no real data loader, no mixed precision, no distributed training. |
| `scripts/train.py` | CLI entry point. Builds model+config+synthetic data, optionally resumes from `--resume`. | Real entry point shape, but config is CLI flags / synthetic data only; YAML config loading is **not wired yet**. |
| `scripts/smoke_test.py` | End-to-end rehearsal: run continuous 40 steps; run 20 steps, save checkpoint, load into fresh trainer, run to 40; compare final losses. | Smoke-only test harness. |
| `tests/test_baseline_sanity.py` | T13: initial random-model loss near `ln(vocab_size)`. | Real test (should stay in the suite). |

---

## 3. The smoke configuration (explicitly not final)

The smoke config used by `scripts/smoke_test.py` is intentionally tiny:

```text
attention:        dense | block_sparse
vocab_size:       1000
d_model:          64
n_heads:          4
n_layers:         2
d_ff:             128
max_seq_len:      64
block_size:       8        (ModelConfig.small default)
top_k:            3

seed:             0
batch_size:       2
seq_len:          64
total_steps:      40
learning_rate:    3e-4
warmup_steps:     0
weight_decay:     0.1
grad_clip:        1.0
betas:            (0.9, 0.95)
log_interval:     40        (log only at end in smoke script)
checkpoint_interval: 20
precision:        fp32
data:             RandomTokenData (deterministic random token IDs)
device:           cpu (or cuda if --cuda passed)
```

**Why this is smoke-only:**

- Model is `ModelConfig.small()`, not 30M/125M.
- Sequence length is 64, not 8K.
- Data is random token IDs, not real Bangla/English corpora.
- 40 steps is a plumbing check, not training to convergence.
- No validation split, no eval, no throughput target, no BF16/FP16, no gradient accumulation, no lab-run logging schema beyond stdout/checkpoint files.
- LR/schedule/batch/weight-decay/betas are **placeholders** until M6 optimization slots are decided (see `docs/06-models-and-hyperparameters.md`, open slots section).

Do **not** treat these numbers as training settings for the real experiment.

---

## 4. How the smoke test works

For each attention mode (`dense`, `block_sparse`):

### Continuous run
1. Seed everything (`random`, `numpy`, `torch`, CUDA if available) with seed 0.
2. Build a small model + training config + deterministic synthetic data.
3. Train for 40 steps.
4. Record final loss.

### Resume run
1. Seed everything with seed 0 again.
2. Build a fresh model/config/data and train for 20 steps.
3. Save checkpoint at step 20: `experiments/runs/smoke_<mode>_resume/checkpoints/step_0000020.pt`.
4. Build a **new** model/config/trainer (fresh objects).
5. Load the step-20 checkpoint into the fresh trainer. This restores model, optimizer, scheduler, step, tokens_seen, best_val_loss, last_loss, and RNG states.
6. Continue training from `start_step=20` to `total_steps=40`.
7. Record final loss.

### Pass condition

```text
abs(continuous_final_loss - resumed_final_loss) < 1e-6
```

This is strict on purpose. With identical data, identical seed, identical config, and restored optimizer/scheduler/RNG, the resumed trajectory should match the continuous trajectory exactly (up to floating-point noise; on CPU/FP32 in this small case it matched exactly).

---

## 5. Actual results

### 5.1 Pytest suite (after the init fix)

Command:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

Result:

```text
12 passed in 6.41s
```

### 5.2 Dense smoke test (CPU)

Command:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_test.py
```

Observed output (key lines):

```text
smoke test device=cpu attention=dense
  saved checkpoint experiments\runs\smoke_dense\checkpoints\step_0000020.pt
step 40/40 loss=6.9248 lr=0.000000e+00 tokens=5120
  saved checkpoint experiments\runs\smoke_dense\checkpoints\step_0000040.pt
step 20/20 loss=6.9066 lr=1.500000e-04 tokens=2560
  saved checkpoint experiments\runs\smoke_dense_resume\checkpoints\step_0000020.pt
step 40/40 loss=6.9248 lr=0.000000e+00 tokens=5120
  saved checkpoint experiments\runs\smoke_dense_resume\checkpoints\step_0000040.pt
continuous final loss: 6.924754
resumed final loss:    6.924754
PASS: resume reproduced the continuous trajectory.
```

### 5.3 Block-sparse smoke test (CPU)

Command:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_test.py --attention block_sparse
```

Observed output (key lines):

```text
smoke test device=cpu attention=block_sparse
  saved checkpoint experiments\runs\smoke_block_sparse\checkpoints\step_0000040.pt
step 20/20 loss=6.9066 lr=1.500000e-04 tokens=2560
  saved checkpoint experiments\runs\smoke_block_sparse_resume\checkpoints\step_0000020.pt
step 40/40 loss=6.9248 lr=0.000000e+00 tokens=5120
  saved checkpoint experiments\runs\smoke_block_sparse_resume\checkpoints\step_0000040.pt
continuous final loss: 6.924755
resumed final loss:    6.924755
PASS: resume reproduced the continuous trajectory.
```

### 5.4 GPU smoke tests (GTX 1660) — after the RNG fix

Command:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_test.py --cuda
.\.venv\Scripts\python.exe scripts\smoke_test.py --attention block_sparse --cuda
```

Result (key lines for dense; block-sparse is identical in outcome):

```text
smoke test device=cuda attention=dense
  saved checkpoint ...\smoke_dense\checkpoints\step_0000020.pt
step 40/40 loss=6.9248 lr=0.000000e+00 tokens=5120
  saved checkpoint ...\smoke_dense\checkpoints\step_0000040.pt
step 20/20 loss=6.9066 lr=1.500000e-04 tokens=2560
  saved checkpoint ...\smoke_dense_resume\checkpoints\step_0000020.pt
step 40/40 loss=6.9248 lr=0.000000e+00 tokens=5120
  saved checkpoint ...\smoke_dense_resume\checkpoints\step_0000040.pt
continuous final loss: 6.924755
resumed final loss:    6.924755
PASS: resume reproduced the continuous trajectory.
```

Both dense and block-sparse CUDA smoke tests **PASS**.

### 5.5 Initial-loss sanity check (the bug we caught)

Before the init fix, the same smoke model produced initial loss ~62 instead of ~6.9. After adding Llama-style `N(0, 0.02)` initialization in `Transformer._init_weights()`:

```text
initial loss 6.927518367767334 ln(V)= 6.907755278982137
```

That is the expected behavior for a randomly initialized LM: before learning, it should be close to uniform over the vocabulary, so cross-entropy ≈ `ln(V)`.

---

## 6. What each test means (the full suite)

The suite currently has **12 tests**. They are not all "training tests" — most are model/correctness gates that make the smoke test meaningful.

### T1 — `test_dense_equivalence_force_all` (`tests/test_attention_equivalence.py`)

**Question:** If block-sparse attention is told "select every block" (`force_all=True`), does it produce the same output as dense attention?

**How:** Build a dense model and a block-sparse model with identical config/weights. Run the same input through dense and through sparse-with-force-all. Assert outputs are `allclose(atol=1e-5)`.

**Why it matters:** This catches mask/selection bugs where "sparse mode" accidentally changes the math even when no sparsity is applied. It's the cleanest equivalence gate.

**Result:** PASS.

### T3 — `test_sparse_matches_manual_gather` (`tests/test_attention_equivalence.py`)

**Question:** Does the block-sparse layer match an independent, explicit reference implementation of the MoBA rule?

**How:** A separate `_manual_block_sparse` function reimplements the spec from scratch: mean-key summaries, top-k gate, own-block inclusion, exact attention over selected tokens. It does **not** reuse the layer's internal selection code. The test compares layer output to this reference for both `force_all=False` (gated) and `force_all=True`.

**Why it matters:** T1 only covers the force-all case. T3 covers the actual sparse/gated case. Because the reference is written independently, it catches bugs where the implementation is internally consistent but wrong relative to the intended rule.

**Result:** PASS.

### T4 — `test_own_block_is_always_selected` (`tests/test_attention_equivalence.py`)

**Question:** Does a query always attend to its own block, even with aggressive top-k?

**How:** Use `top_k=1` (only the own block). Check that perturbing a token in a different block does **not** change the output at a position in a later block; perturbing a token in the own block **does** change it.

**Why it matters:** The MoBA rule requires own-block inclusion. Without it, a query could ignore its local context, which would be a serious correctness bug.

**Result:** PASS.

### T2 — `test_causality_dense` / `test_causality_sparse` (`tests/test_causality.py`)

**Question:** Can a future token change a past output?

**How:** Run the model on a sequence, then modify tokens after position `i` (including across block boundaries: positions 7, 8, 15, 16, 23 with block_size 8). Assert outputs at positions `<= i` are unchanged.

**Why it matters:** Causal masking is fundamental. A leak means the model is "cheating" by seeing the future; training/eval numbers would be meaningless.

**Result:** PASS (both dense and sparse).

### T5 — `test_gradient_flow_dense` / `test_gradient_flow_sparse` (`tests/test_gradients.py`)

**Question:** Does every trainable parameter receive a finite, nonzero gradient?

**How:** Forward pass, `loss = logits.sum()`, `backward()`. For every parameter: gradient exists, is finite, and has at least one nonzero entry.

**Why it matters:** A zero gradient means a parameter is disconnected/dead; a NaN/Inf gradient means numerical instability. Either one breaks training. This is especially important for the sparse path, where selection logic can accidentally detach tensors.

**Result:** PASS (both dense and sparse).

### T8 — `test_ruler_blocks_are_exact_except_final` / `test_aligned_blocks_*` (`tests/test_blocks.py`)

**Question:** Do the block-formation rules produce the right ranges?

**How:** 
- Ruler: seq_len 2050, block_size 512 → sizes `[512,512,512,512,2]`, and concatenation covers every token exactly once in order.
- Aligned: 10 sentences of 300 tokens with target 512/min 410/max 614 → all blocks in range, total preserved, contiguous/ordered, no gaps.
- Oversized sentence: `[100, 700, 100]` with max 614 → middle sentence flagged oversized and kept atomic.

**Why it matters:** Q1 is about block *formation*. If the block ranges are wrong, the experiment is wrong even if attention is correct.

**Result:** PASS.

### Parameter-count test — `test_parameter_counts_match_decided_config` (`tests/test_blocks.py`)

**Question:** Does the instantiated model have exactly the parameter count the config formula predicts?

**How:** Check `ModelConfig.m30().param_count() == 32,119,296`, `m125 == 123,688,704`, and also instantiate `Transformer(cfg)` and assert `model.num_params() == cfg.param_count()`.

**Why it matters:** The 30M/125M sizes are part of the research design (D-16/D-55). If the actual model is a different size than we think, the experiment label is wrong.

**Result:** PASS.

### T13 — `test_initial_loss_near_ln_vocab` (`tests/test_baseline_sanity.py`)

**Question:** Does a freshly initialized model start near uniform prediction?

**How:** Build small dense model, random input, compute cross-entropy. Assert `abs(loss - ln(vocab_size)) < 0.5`.

**Why it matters:** This catches bad initialization. We actually caught a real bug with it: the default PyTorch embedding init (`N(0,1)`) made logits huge, giving initial loss ~62 instead of ~6.9. The model was "overconfidently wrong" at birth. Fixing init to `N(0,0.02)` brought it to 6.93.

**Result:** PASS (after the init fix).

---

## 7. The initialization bug we found (important)

This is worth understanding because it was a real correctness issue, not a cosmetic one.

- **Symptom:** initial cross-entropy loss was ~62 for vocab_size=1000.
- **Expected:** ~`ln(1000) = 6.9078` for a uniform/uninformed model.
- **Cause:** `nn.Embedding` defaults to `N(0,1)` weights. With a 64-dim model and tied LM head (`logits = hidden @ emb.weight.T`), that produced logits with std ~8.2 and max abs ~76 — extreme overconfidence.
- **Fix:** added `Transformer._init_weights()` setting embeddings and linear projections to `N(0, 0.02)` (standard small-init / Llama-style practice).
- **After fix:** initial loss 6.9275, close to ln(V).
- **Guard:** `tests/test_baseline_sanity.py` (T13) now prevents regression.

This did **not** invalidate the earlier smoke plumbing result, but it did mean the earlier "62 loss" smoke run was training from a badly initialized model. After the fix, I reran the smoke tests and the full pytest suite.

---

## 8. What the smoke test proves

- The training loop runs end-to-end on CPU for both dense and block-sparse attention.
- Forward, loss, backward, optimizer step, scheduler step, gradient clipping all execute without NaN/Inf in this setup.
- Checkpoints are written atomically with a checksum sidecar.
- Resume restores model/optimizer/scheduler/step/tokens/RNG and continues from the right step.
- Resumed training reproduces the continuous trajectory exactly in this controlled CPU/FP32 smoke case.
- The code path works through the real `scripts/train.py`-style components (config, trainer, checkpoint), not just a toy inline script.

## 9. What the smoke test does NOT prove

- **No real data.** Random token IDs only; tokenizer/data pipeline/packing/masking for real corpora are not exercised.
- **No real training quality.** Loss going down a bit on random data means nothing about Bangla/English learning.
- **No long-run GPU evidence.** The CUDA smoke passed, but that is still a 40-step tiny-config run, not a real 8K training step.
- **No long-run stability.** 40 steps is nothing; real runs are hours/days.
- **No BF16/FP16/mixed precision.** Trainer is FP32-only.
- **No validation/eval loop.** `best_val_loss` is stored but not computed from a validation set.
- **No gradient accumulation / effective batch scaling.** 
- **No throughput measurement.** 
- **No lab logging format / run registry integration.** 
- **No resume under crash/interruption during checkpoint write.** Atomic rename protects against partial-file corruption, but I haven't done a kill-during-write fault-injection test.
- **No distributed/multi-GPU.**
- **Block-sparse is still slow.** The block-sparse forward is a correctness-first reference implementation (per-position), not the M8 performance kernel.

## 10. Commands

From repo root (`H:\New folder\BN_blocksp`), with venv active or using the venv Python directly:

```powershell
# Full test suite
.\.venv\Scripts\python.exe -m pytest tests -q

# Dense smoke (CPU)
.\.venv\Scripts\python.exe scripts\smoke_test.py

# Block-sparse smoke (CPU)
.\.venv\Scripts\python.exe scripts\smoke_test.py --attention block_sparse

# Either smoke on GPU (when ready)
.\.venv\Scripts\python.exe scripts\smoke_test.py --cuda
.\.venv\Scripts\python.exe scripts\smoke_test.py --attention block_sparse --cuda

# Manual training entry point (synthetic data, smoke defaults)
.\.venv\Scripts\python.exe scripts\train.py --steps 50 --attention dense
.\.venv\Scripts\python.exe scripts\train.py --steps 50 --attention dense --resume experiments/runs/smoke/checkpoints/step_0000025.pt
```

## 11. Known limitations / next plumbing work

- ~~Wire YAML config loading in `scripts/train.py`~~ **DONE** — `--config` loads `{model, training}` YAML (M3); real-run configs live in `configs/training/real_*.yaml`.
- Add a real validation loop and `best_val_loss` updates.
- Add proper run metadata (config hash, git commit, machine, seed, dataset manifest hash) to checkpoint/log output.
- ~~Add gradient accumulation / effective batch size~~ **DONE** — `grad_accum_steps` in the training config.
- ~~Add BF16/FP16 support~~ **DONE** — AMP + GradScaler wired; bf16 measured at 2,100 tok/s at 8K on the 3060.
- Add a kill/resume fault-injection test (T6 in the test matrix).
- ~~Replace `RandomTokenData` with the real data pipeline when M2 is ready~~ **DONE** — `ShardData` reads packed shards; `scripts/train.py --data-dir` wires it.
- ~~Move block-sparse attention off the per-position reference path before caring about speed (M8)~~ **DONE** — fused Triton forward+backward (M8b), 2,100 tok/s at 8K on the 3060.

## 12. Evidence

- Work log: `docs/16-work-log.md`, entry `2026-11-28 — Training loop, checkpoint/resume, smoke test`.
- Git commit: `aab5196` on `main`, pushed to `origin`.
- Test suite: `12 passed in 6.41s`.
- Smoke outputs: recorded above; reproduced by running the commands in Section 10.
