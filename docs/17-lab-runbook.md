# Lab PC Runbook — Complete Operating Guide

**Purpose:** This is the **only** instruction set you will have in the lab. You will not have Command Code or this chat there. Read the whole file once before your first lab day, then follow it section by section.

**Machine covered:** Lab PC (RTX 3060, 12 GB VRAM, ~400 GB free disk, 6–7 hours/day access).
**Companion docs:** `docs/14-compute-and-hardware.md` (hardware/disk) · `docs/15-github-and-sync-guide.md` (Git rules) · `docs/11-roadmap.md` (milestones) · `docs/16-work-log.md` (what's next).

---

## 0. READ THIS FIRST — status of the scripts

**Current state (2026-12-05):** the full pipeline is built and measured. The
fused Triton attention kernels give **2,100 tokens/sec at 8K on the lab RTX
3060** (3.9 s/step, 3.7 GB, bf16, batch 1). The real training runs (section
15) are **[READY]** for the ruler and dense arms; the aligned arm waits for
variable-block kernel support (see `docs/16-work-log.md`).

What this means for you:

- Everything in this runbook about **setup, Git, environment, checkpoints policy, logging, error reporting, and worst-case recovery** is real and applies from day one.
- **Smoke-test rehearsal commands (Section 6) are [READY].** They verify the machine and training plumbing with tiny random-token data.
- **Real training (Section 15) is [READY] for ruler + dense.** Section 5 is the contingency if the packed data is missing.

### Status legend used throughout

| Marker | Meaning |
|---|---|
| **[READY]** | Command or step is real and works now. |
| **[PENDING]** | The underlying code/script does not exist yet. Do not run it yet; wait until it is marked READY in a later update. |
| **[CHECK]** | A verification step; do it and record the result. |

---

## 1. The big picture (30 seconds)

- **Home PC** = prepare data, write code, run small tests, analyze results, write the thesis.
- **Lab PC** = run the long training jobs (the three 30M runs) using the RTX 3060.
- **GitHub** = the sync bridge. Small files (code, docs, configs, small metrics) go through Git. Big files (datasets, checkpoints, big logs) never go through Git.

You are not required to understand every line of code. You **are** required to follow the discipline: **pull before starting, push after finishing, never push big files, never guess through a serious failure.**

The single most important habit: **write everything down.** If you don't record what you did, nobody (including you, later) can reconstruct the run.

---

## 2. First-time lab PC setup

Do this **once** on the lab PC. Work through it top to bottom and record results in a new file `docs/lab_setup_log.md` (create it with a text editor, or copy the template in Section 11).

### 2.1 Record the hardware inventory **[CHECK]**

Open PowerShell and run these, then write the outputs into `docs/lab_setup_log.md`:

```powershell
# 1. GPU, driver, memory
nvidia-smi

# 2. CPU and RAM
Get-CimInstance Win32_Processor | Select-Object -Property Name,NumberOfCores,NumberOfLogicalProcessors
Get-CimInstance Win32_ComputerSystem | Select-Object -Property TotalPhysicalMemory

# 3. Disk free space (adjust drive letters to what you actually have)
Get-PSDrive -PSProvider FileSystem | Select-Object Name,@{n='FreeGB';e={[math]::Round($_.Free/1GB,1)}},@{n='UsedGB';e={[math]::Round($_.Used/1GB,1)}}

# 4. Python versions available
py -0p

# 5. Git
git --version
```

Record the **GPU name, driver version, CUDA version shown in nvidia-smi, total RAM, free disk, and Python versions**. These go into the run registry later.

### 2.2 Check Python 3.12 exists **[CHECK]**

You need **Python 3.12** (3.15 has no PyTorch wheels).

```powershell
py -0p
```

If `-V:3.12` is not listed, install Python 3.12 first (`winget install Python.Python.3.12`), then open a new PowerShell and verify again.

### 2.3 Clone the repository **[READY]**

Pick a stable location (for example `C:\BN_blocksp` or a data drive). Then:

```powershell
git clone https://github.com/TalatLam24/BN_blocksp.git
cd BN_blocksp
git status
```

If `git clone` fails with an authentication error, see Section 10 ("Git push/pull fails").

### 2.4 Create the virtual environment **[READY]**

From inside the repo root (the folder containing `README.md`):

```powershell
# Force Python 3.12 even if another version is the system default.
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version          # must print 3.12.x
```

If the activation command is blocked by the execution policy, run this first, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2.5 Install PyTorch with CUDA **[READY]**

The lab GPU is an **RTX 3060 (Ampere)**. Install the CUDA 12.4 PyTorch build to match the home PC. This line is the one part that must come **before** `requirements.txt`:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Then verify CUDA actually works:

```powershell
python -c "import torch; print(torch.__version__); print('cuda', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"
```

Expected: `torch` version prints, `cuda True`, and `NVIDIA GeForce RTX 3060`.

**If CUDA is False or the GPU name is wrong**, do not proceed to training. See Section 10 ("CUDA / GPU problems").

### 2.6 Install the rest of the requirements **[READY]**

```powershell
pip install -r requirements.txt
```

### 2.7 Set up the Hugging Face token (for gated VĀCASPATI) **[READY]**

VĀCASPATI is gated. You already accepted access on your Hugging Face account. On the lab PC you need a token to download it.

1. On Hugging Face (in a browser): go to your profile → Settings → Access Tokens → create a **read** token.
2. On the lab PC, run:

```powershell
pip install huggingface_hub   # already installed, but safe to re-run
huggingface-cli login
```

Paste the token when asked. **Never paste the token into a file that gets committed to Git.**

If you prefer a `.env` file, copy `.env.example` to `.env` and put `HF_TOKEN=...` there. The `.env` file is already gitignored, so it will not be pushed.

### 2.8 Confirm the setup with a smoke check **[READY]**

```powershell
python -c "import torch, numpy, datasets, tokenizers, pandas; print('imports OK'); print('cuda', torch.cuda.is_available())"
```

Write the result into `docs/lab_setup_log.md`. You are now ready to pull code and follow the daily workflow.

---

## 3. Daily workflow (the core loop)

This section applies **every single lab day**, no matter which milestone you are on.

### Start of session

```powershell
cd <path-to-BN_blocksp>
git pull                     # 1. get latest code/docs from home
.\.venv\Scripts\Activate.ps1 # 2. activate environment
git log --oneline -5         # 3. see what changed since last time
```

Then read the **"Current lab task"** block at the top of `docs/16-work-log.md`. It tells you exactly what to do today.

Check disk before running anything long:

```powershell
Get-PSDrive -PSProvider FileSystem | Where-Object {$_.Free -gt 0} | Select-Object Name,@{n='FreeGB';e={[math]::Round($_.Free/1GB,1)}}
```

### During the session

- Follow the exact command in the current-lab-task block.
- Watch the first minute of logs to confirm the run is healthy (loss is a finite number, steps are advancing, no errors).
- Note anything unusual in `docs/16-work-log.md` immediately — do not rely on memory.

### End of session (do not skip)

1. Stop the run cleanly (the run script will have a documented stop method).
2. Confirm the latest checkpoint was written.
3. Record: run id, last step, tokens seen, loss, any issue.
4. Commit and push small tracked files (Section 8).
5. Confirm `git status` is clean and the push succeeded.

**Never** end the day by killing the machine without confirming a recent checkpoint exists.

---

## 4. What goes to Git and what does not

This is the rule that prevents disaster. If unsure, **do not push it** and ask at home later.

| Push to GitHub (tracked, small) | Never push (gitignored) |
|---|---|
| `docs/` — all markdown | `data/` — datasets |
| `src/`, `scripts/`, `configs/`, `tests/` | `models/checkpoints/` — model weights |
| `results/` — final small figures/tables | `experiments/runs/`, `experiments/logs/` — big run artifacts |
| `experiments/run_registry.md` — the run summary table | `literature/papers/`, `literature/extracted/` |
| `docs/lab_setup_log.md` — your lab setup notes | `.env`, `.venv/`, any `*.log`, any `*.key` |

When in doubt, run `git status --short` before every commit and look at what is staged. Only stage files you recognize as small text files.

---

## 5. Downloading and packing the datasets on the lab PC **[READY — contingency if section 15.1 finds no data]**

If section 15.1 finds no `manifest.json` under `data\`, run this full pipeline once.
It takes roughly 4-8 hours wall-clock (downloads + CPU jobs) — start it early in
the session and let each step finish before the next.

```powershell
cd E:\Lam\BN_blocksp
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8='1'

# 0. HF token for the gated VĀCASPATI dataset (set once per session)
$env:HF_TOKEN='hf_...'   # paste your Hugging Face token

# 1. Download the pinned Bangla pretraining subset (~2-3 GB). Run the dry-run
#    first if you want to see sizes without downloading. When it finishes,
#    check that data\raw\indiccorp_ben_beng\data.jsonl exists and is large.
#    (IndicCorp is public — no HF token is needed for this subset.)
.\.venv\Scripts\python.exe scripts\download_data.py --subset bangla_pretrain
.\.venv\Scripts\python.exe scripts\download_data.py --subset bangla_pretrain --download
Get-Item data\raw\indiccorp_ben_beng\data.jsonl | Select-Object Length

# 2. Clean the downloaded text into JSONL docs
.\.venv\Scripts\python.exe scripts\preprocess.py --stage clean --input data\raw\indiccorp_ben_beng --output-dir data\processed\clean

# 3. Segment sentences (needed later for the aligned arm) and dedup
.\.venv\Scripts\python.exe scripts\preprocess.py --stage segment --input data\processed\clean\cleaned.jsonl --output-dir data\processed\segmented
.\.venv\Scripts\python.exe scripts\preprocess.py --stage dedup --input data\processed\segmented\segmented.jsonl --output-dir data\processed\deduped

# 4. Train/val/test split (1% val, 1% test)
.\.venv\Scripts\python.exe scripts\preprocess.py --stage split --input data\processed\deduped\deduped.jsonl --output-dir data\processed\split

# 5. Train the tokenizer on the clean corpus (only if data\processed\tokenizer
#    does not already exist from M2)
.\.venv\Scripts\python.exe scripts\train_tokenizer.py --corpus data\processed\clean --output-dir data\processed\tokenizer

# 6. Pack the TRAIN split into 8K blocks (the folder found by the 15.1 auto-find)
.\.venv\Scripts\python.exe scripts\preprocess.py --stage pack --input data\processed\split\train.jsonl --tokenizer-dir data\processed\tokenizer --seq-len 8192 --output-dir data\processed\packed\train

# 7. Pack the VAL split too (used later for evaluation)
.\.venv\Scripts\python.exe scripts\preprocess.py --stage pack --input data\processed\split\val.jsonl --tokenizer-dir data\processed\tokenizer --seq-len 8192 --output-dir data\processed\packed\val
```

After step 6, the packed train data is `data\processed\packed\train` (this is
what the section 15.1 auto-find block locates). Steps 2-7 are CPU
jobs and print a summary line each — check that none reports 0 documents.
Record the download date/revision into `data/manifest.md` afterwards.

---

## 6. Running the home smoke test (rehearsal) **[READY]**

Before you do real lab training, rehearse the training plumbing with a tiny synthetic-data run. This is **not** a scientific run and **not** a real-data run. It uses random token IDs only.

**Detailed report:** `docs/18-smoke-test-report.md` (what was built, exact config, results, what it proves/does not prove).

### 6.1 What the smoke test proves

- training loop runs (forward, loss, backward, optimizer step, scheduler step);
- checkpoint save writes an atomic checkpoint + SHA-256 sidecar;
- resume loads model/optimizer/scheduler/step/RNG and continues from the right step;
- resumed trajectory matches the continuous trajectory in the controlled smoke case.

### 6.2 Run it

From repo root, with `.venv` active:

```powershell
# Dense, CPU
.\.venv\Scripts\python.exe scripts\smoke_test.py

# Block-sparse, CPU
.\.venv\Scripts\python.exe scripts\smoke_test.py --attention block_sparse

# GPU (GTX 1660 / RTX 3060) — run this before trusting lab CUDA training
.\.venv\Scripts\python.exe scripts\smoke_test.py --cuda
.\.venv\Scripts\python.exe scripts\smoke_test.py --attention block_sparse --cuda
```

Expected final lines:

```text
continuous final loss: ...
resumed final loss:    ...
PASS: resume reproduced the continuous trajectory.
```

If you see `FAIL: resumed trajectory diverged...`, stop and record it — do not proceed to real training.

### 6.3 Smoke config (SMOKE-ONLY, NOT FINAL)

The smoke script uses a tiny `ModelConfig.small()`-style model (vocab 1000, d_model 64, 4 heads, 2 layers, seq_len 64, 40 steps, random tokens). **All optimization/training values are placeholders** until M6 decisions are frozen. Do not copy them into real experiment configs.

### 6.4 Current status

- CPU dense smoke: **PASS** (2026-11-28, home PC).
- CPU block-sparse smoke: **PASS** (2026-11-28, home PC).
- CUDA dense smoke: **PASS** (2026-11-28, GTX 1660).
- CUDA block-sparse smoke: **PASS** (2026-11-28, GTX 1660).

---

## 7. Starting and monitoring a real training run **[READY — see Section 15]**

The exact commands, log locations, checkpoint locations, and healthy-run
expectations now live in **Section 15**. Warning signs to watch for while a
run is active:

- loss = NaN, or loss stuck near `ln(vocab) ≈ 10.4` for hours → stop and report;
- step time far above ~4 s/step at 8K → the fast kernel is not active, stop and report;
- OOM or repeated CUDA errors in the output → stop and report.

---

## 8. Checkpoint, resume, and end-of-day **[READY — commands in Section 15.2]**

The **policy** is fixed:

- Checkpoints save automatically every 1,000 steps to
  `experiments\runs\<run>\checkpoints\step_NNNNNNN.pt` (~360 MB each).
- The writer is atomic (temp file then rename) so a crash during a save cannot
  corrupt the last good checkpoint.
- A checkpoint contains model + optimizer + scheduler + RNG + step + tokens —
  resume means "continue from the exact state," not "start over."
- You never stop a run manually for saving — checkpoints happen on their own.
  Closing the window or Ctrl+C is safe; at most ~65 minutes of steps are lost.
- The per-step statistics file `experiments\runs\<run>\train_log.csv` is
  written and flushed every step and survives any crash.

The exact resume commands are in **Section 15.2**.

---

## 9. Saving results and pushing to GitHub **[READY]**

The safe sequence for ending a lab day:

```powershell
# 1. Record the day's work in the work log
#    (edit docs/16-work-log.md with a text editor or `notepad docs\16-work-log.md`)

# 2. Stage only the small tracked files
git add docs results experiments/run_registry.md

# 3. Review what is staged — this is your safety check
git status --short

# 4. Commit with a clear message
git commit -m "lab: run-<id> checkpoint <step> — <one-line note>"

# 5. Push
git push
```

**Checklist before pushing:**

- [ ] `git status --short` shows only small text files, not data/checkpoints/logs.
- [ ] The commit message says what changed and why.
- [ ] The push output ends with something like `xxxxx..yyyyy main -> main` (this means success).

The red "NativeCommandError" text that PowerShell sometimes shows around `git push` is **normal** — it is git writing progress to stderr, not a failure. Confirm success by looking for the `main -> main` line, then run `git status` (it should show `Your branch is up to date with 'origin/main'`).

### 9.1 First push from this PC (one-time setup, ~2 minutes)

Pulling works without a login because the repo is public; **pushing needs your
GitHub identity**. Before the first `git commit`:

```powershell
git config --global user.name "TalatLam24"
git config --global user.email "your-github-email@example.com"
```

Then on the first `git push`:
- Usually a browser window opens (Git Credential Manager) — sign in to GitHub, done.
- If instead the terminal asks for a **password**: enter a **Personal Access
  Token**, not your GitHub password. Create one at github.com → Settings →
  Developer settings → Personal access tokens → Tokens (classic) → scope `repo`.

If a push is rejected with "non-fast-forward": `git pull --rebase` then
`git push` again (happens when the home PC pushed in the meantime).

**What belongs in Git vs on the USB drive:** checkpoints and `train_log.csv`
live under `experiments/` and are gitignored — they never go to GitHub. They
travel home on the USB drive. Git carries only docs, configs, and code.

---

## 10. If something goes wrong — read this before touching anything

The golden rule: **stop, capture, do not improvise destructive fixes.**

For a confusing or blocking failure, do this:

1. **Do not delete checkpoints, data, or `.git`.** Do not run `git reset --hard` or `git push --force` unless the runbook or I explicitly tell you to.
2. Capture the facts into a new file (or the work log) using the template in Section 11.
3. Save and push the error report if possible.
4. If you are unsure, stop the session and bring the report home. Wasting an hour is better than losing a week of training.

### Common failures and what to do

#### (A) `git clone` / `git push` fails with authentication error
- **Meaning:** the lab PC is not authenticated to GitHub.
- **Fix:** set up a GitHub Personal Access Token (PAT) or credential manager, or use SSH. Do not paste a token into a file that gets committed. If you cannot fix it on the spot, write down the exact error and finish the session; sync the files another way (e.g., a USB copy of the repo folder) and resolve auth at home.

#### (B) `python --version` is 3.15 instead of 3.12
- **Meaning:** the wrong Python is being used, or you forgot to activate the venv.
- **Fix:** activate the venv first (`.\.venv\Scripts\Activate.ps1`), or create the venv with `py -3.12 -m venv .venv`.

#### (C) `torch.cuda.is_available()` is False, or GPU name is wrong
- **Meaning:** the CUDA build of PyTorch is not installed, or the driver is too old for CUDA 12.4.
- **Fix:** confirm the driver supports CUDA 12.4 (`nvidia-smi` shows a driver version ≥ 550, and `NVIDIA-SMI ... CUDA Version: 12.x`). If the driver is older, record it and do not downgrade/upgrade the driver without checking lab policy. Bring the `nvidia-smi` output home.

#### (D) Out-of-memory (OOM) during training
- **Meaning:** the model + activations + optimizer exceed 12 GB at the chosen batch/context.
- **Fix (only the documented ones):** reduce micro-batch size, enable gradient checkpointing, or reduce context. Record exactly which one you changed. Do **not** silently change the model config — that changes the experiment. Bring the memory error home.

#### (E) Loss becomes NaN or Inf
- **Meaning:** training diverged; the run is not producing usable numbers.
- **Fix:** stop the run. Record the step where it happened and the loss history just before it. Push the log. Do not keep training on top of NaN.

#### (F) Power loss / process killed mid-run
- **Meaning:** the last checkpoint may be the only good state.
- **Fix:** after the machine is back, check the checkpoint directory for the newest valid checkpoint (and its metadata). Resume from it if the runbook says the resume command is READY. If a checkpoint looks corrupted, fall back to the previous one. Record the interruption in the work log and run registry.

#### (G) Checkpoint corrupted / resume fails
- **Meaning:** the file is incomplete or mismatched.
- **Fix:** do not overwrite it. Try the previous checkpoint. Record the error text exactly. Bring it home if it recurs.

#### (H) Disk almost full
- **Meaning:** checkpoints/logs are accumulating.
- **Fix:** confirm which drive is full with `Get-PSDrive`. Do **not** delete the best-validation or final checkpoint. If a retention policy is documented (e.g., keep last N + best), follow it; otherwise record the situation and stop new runs until you've freed space safely.

#### (I) Hugging Face download fails with 401/403 (gated dataset)
- **Meaning:** the HF token is missing or lacks access to VĀCASPATI.
- **Fix:** run `huggingface-cli login` again and paste the read token; confirm the account has accepted VĀCASPATI's terms. Do not commit the token.

#### (J) "Script not found" or wrong working directory
- **Meaning:** you are not in the repo root.
- **Fix:** `cd` to the folder that contains `README.md`, then `pwd` (or `Get-Location`) and confirm before running scripts.

---

## 11. Templates to copy

### 11.1 Lab setup log (`docs/lab_setup_log.md`)

```markdown
# Lab PC Setup Log

## Machine details
- Date set up:
- GPU:
- Driver / CUDA:
- CPU:
- RAM:
- Free disk:
- Python versions:
- Git version:
- Repo path:
- PyTorch version and CUDA check:

## Environment
- venv created: yes/no
- torch installed from: cu124 index
- requirements installed: yes/no
- HF login done: yes/no (token stored in .env, not committed)

## Notes / issues
- ...
```

### 11.2 Error report (copy into `docs/16-work-log.md` or a new file)

```markdown
## ERROR REPORT — YYYY-MM-DD

- **Machine:** lab PC
- **Date/time:**
- **What I was trying to do:**
- **Exact command:**
- **Git commit:** `git rev-parse --short HEAD`
- **Config file used:**
- **Run id / checkpoint:**
- **What happened before the error:**
- **Full error text:**
- **What I changed (if anything):**
- **Did I delete or overwrite anything?** (should be no)
```

### 11.3 Daily work-log entry

```markdown
## YYYY-MM-DD — <one-line title>

- **Milestone:** M1 / M3 / M6 ...
- **Machine:** lab PC
- **Done:**
- **Checkpoint / tokens / loss:**
- **Broke / uncertain:**
- **Decision needed:**
- **Next lab action:**
```

---

## 12. Quick reference card (print or save this)

```powershell
# Start of day
cd <repo>; git pull; .\.venv\Scripts\Activate.ps1; git log --oneline -5

# Check GPU
nvidia-smi

# Check disk
Get-PSDrive -PSProvider FileSystem | Where-Object {$_.Free -gt 0} | Select-Object Name,@{n='FreeGB';e={[math]::Round($_.Free/1GB,1)}}

# Verify env
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# End of day (only small files)
git add docs results experiments/run_registry.md
git status --short
git commit -m "lab: <what changed>"
git push
```

**Never:** `git add data models/checkpoints experiments/runs experiments/logs literature/papers literature/extracted .env .venv`
**Never:** `git push --force` or `git reset --hard` without explicit instruction.

---

## 13. How this runbook is kept current

- After every home work session, the "Current lab task" block in `docs/16-work-log.md` and the **[READY]/[PENDING]** markers in this file are updated.
- Before every lab day, `git pull` and read the top of `docs/16-work-log.md` first.
- If a section here is wrong or confusing, write it down and fix it when you are home. Do not silently improvise a different procedure.

---

## 14. Lab calibration (T15) — 8K memory + speed on the RTX 3060 **[READY]**

**Goal:** measure the real 30M model at seq_len 8192 on the lab GPU: steps/sec,
tokens/sec, peak GPU memory. This is the go/no-go measurement for the six-run plan.

**Do NOT run anything else during the measurement** (close Chrome/VSCode GPU
processes if possible; the numbers must reflect the training process alone).

### 14.1 From a freshly booted lab PC

```powershell
# 1. Open PowerShell and go to the repo (adjust path if yours differs)
cd E:\Lam\BN_blocksp

# 2. Pull the latest code (this brings scripts/lab_calibration.py and the calib config)
git pull

# 3. Activate the environment
.\.venv\Scripts\Activate.ps1

# 4. Confirm GPU and torch
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If step 4 does not show `True` and `NVIDIA GeForce RTX 3060`, STOP and report —
do not continue.

### 14.2 Quick sanity (short sequence, ~1 minute)

```powershell
.\.venv\Scripts\python.exe scripts\lab_calibration.py --steps 10 --seq-len 512 --batch-size 1
```

Expected: prints steps/sec, tokens/sec, peak memory, `wrote report -> ...`.
This proves the script, model, and bf16 path work before the slow 8K run.

### 14.3 The 8K memory + speed measurement (~10-20 minutes)

```powershell
.\.venv\Scripts\python.exe scripts\lab_calibration.py --steps 3
```

- 2 warmup steps run untimed first, then 3 timed steps at seq_len 8192.
- The reference block-sparse kernel is slow at 8K; a few minutes per step is
  **expected**. Do not interrupt it unless a step takes more than ~20 minutes.
- Wait for the final lines: `steps/sec`, `tokens/sec`, `peak allocated`,
  `peak reserved`, and `wrote report -> experiments\calibration_report.json`.

### 14.4 Record and report

Copy the full terminal output into a Notepad file. Bring back at minimum:
`nvidia-smi` top lines, the whole `lab_calibration.py` output, and the content of
`experiments\calibration_report.json`.

Do **not** push the report. Just bring the numbers home.

**How to read the result (go/no-go):**
- If `tokens/sec` at 8K is far below ~10,000 (e.g., hundreds), the reference
  block-sparse kernel is too slow for the six-run plan and M8 (the efficient
  kernel) becomes the top priority.
- If peak allocated memory is close to 12,288 MB, batch size / checkpointing
  must be adjusted before real runs.
- Either way, this measurement decides the next work item. No real training
  runs happen yet.

### 14.5 Re-measurement after the M8 vectorized kernel **[READY — updated 2026-11-30]**

The block-sparse attention now has a vectorized fast path (no per-token loop).

**Round 2 already ran (2026-11-30):** seq 512 gave **1436 tokens/sec** (28× the
old 51) at 2488 MB peak. The 8K run still OOM'd because all 16 chunk graphs
stayed alive during backward; that is now fixed with per-chunk gradient
checkpointing (pushed in `9660c43`).

**Round 4 — M8b fused Triton kernels (current).** Install Triton first, then
measure. From power-on:

```powershell
cd E:\Lam\BN_blocksp
git pull

# Install the Windows Triton build (once; needs internet)
.\.venv\Scripts\python.exe -m pip install triton-windows
.\.venv\Scripts\Activate.ps1

# Verify Triton compiles a kernel on this GPU
.\.venv\Scripts\python.exe -c "import torch, triton; print('triton', triton.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0))"

# Quick check (seq 512)
.\.venv\Scripts\python.exe scripts\lab_calibration.py --steps 10 --seq-len 512 --batch-size 1

# The 8K measurement (2 warmup + 3 timed steps)
.\.venv\Scripts\python.exe scripts\lab_calibration.py --steps 3
```

Notes for round 4:
- The first training step compiles the Triton kernels (up to ~1-2 min); later
  steps are fast. The warmup steps inside the script absorb most of this.
- The fused path activates automatically for bf16/fp16 CUDA runs (gated mode).
  If Triton is missing or the input is fp32, the model silently uses the old
  torch path — check the log for a sensible step time to confirm the fast path.
- Run with no other GPU job active for clean numbers.

Expected: the 8K run completes quickly with peak memory well under 12 GB.
Exact tokens/sec decides whether the six-run plan can proceed at the planned
2-4B tokens per run or needs a scope reduction. *(Resolved 2026-12-05: the
plan was reduced to three 30M runs × 500M — see Section 15 and D-57.)*

## 15. Real training runs (M6) — 3 × 30M arms, 500M tokens each **[READY: ruler + dense]**

Final calibration: 2,100 tok/s at 8K, batch 1, bf16 (3.9 s/step, 3.7 GB).
Each run is 61,000 steps ≈ 66 h ≈ 7 sessions of 9.5 h. Run order:
**ruler → aligned → dense** (aligned config arrives later — its kernel work
is in progress; dense is the expendable one if time runs short).

### 15.1 First session — preflight, smoke, start run 1

```powershell
cd E:\Lam\BN_blocksp
git pull
.\.venv\Scripts\Activate.ps1

# 1. Find the packed 8K training data automatically (no manual typing).
#    This block sets $DATA to the right folder, or tells you data is missing.
$DATA = $null
Get-ChildItem -Recurse -Filter manifest.json data -ErrorAction SilentlyContinue | ForEach-Object {
  $m = Get-Content $_.FullName -Raw | ConvertFrom-Json
  if ($_.DirectoryName -match 'train' -and $m.seq_len -eq 8192 -and -not $DATA) { $DATA = $_.DirectoryName }
}
if (-not $DATA) { Write-Host 'NO packed 8K train data found - run section 5 first' }
else { Write-Host "using data dir: $DATA" }
# If the message says NO packed data: the datasets were never downloaded/packed
# on this PC. Do section 5 (download + pipeline), then re-run this block.

# 2. Smoke run on real data (~2 min). Expect loss ~10.5 decreasing and
#    ~4 s/step at 8K. If steps take 15+ s, the Triton fast path did not
#    activate (missing triton-windows?) — stop and report before the real run.
.\.venv\Scripts\python.exe scripts\train.py --config configs\training\real_smoke.yaml --cuda --data-dir "$DATA"

# 3. Start run 1 (MoBA-ruler). This IS the real run; checkpoints every 1000
#    steps mean an interrupted session loses at most ~1 hour.
.\.venv\Scripts\python.exe scripts\train.py --config configs\training\real_ruler_30m.yaml --cuda --data-dir "$DATA" --run-dir experiments\runs\real_ruler_30m
```

The `$DATA` variable lives for the whole PowerShell window — every later
command in the same session uses it. If you open a new window, run block 1
again first.

### 15.2 Every later session — resume

```powershell
cd E:\Lam\BN_blocksp
git pull
.\.venv\Scripts\Activate.ps1

# 1. Find the packed data again (same block as 15.1, no typing)
$DATA = $null
Get-ChildItem -Recurse -Filter manifest.json data -ErrorAction SilentlyContinue | ForEach-Object {
  $m = Get-Content $_.FullName -Raw | ConvertFrom-Json
  if ($_.DirectoryName -match 'train' -and $m.seq_len -eq 8192 -and -not $DATA) { $DATA = $_.DirectoryName }
}
Write-Host "using data dir: $DATA"

# 2. Find the latest checkpoint automatically (no typing)
$CKPT = Get-ChildItem experiments\runs\real_ruler_30m\checkpoints\*.pt | Sort-Object LastWriteTime | Select-Object -Last 1
Write-Host "resuming from: $CKPT"

# 3. Resume
.\.venv\Scripts\python.exe scripts\train.py --config configs\training\real_ruler_30m.yaml --cuda --data-dir "$DATA" --run-dir experiments\runs\real_ruler_30m --resume "$CKPT"
```

For the dense run, replace `real_ruler_30m` with `real_dense_30m` in the last
two blocks (both the checkpoint search path and the command).

### 15.3 Every session — record and keep

1. **Statistics are recorded automatically — do not copy numbers by hand.**
   Every step is written to `experiments\runs\real_ruler_30m\train_log.csv`
   (columns: step, loss, lr, tokens) and flushed to disk immediately, so a
   crash loses no rows and resumed sessions append. Bring this CSV home.
2. Add a one-line summary of the day to `docs/16-work-log.md` (start/end step,
   loss, any warnings) — one sentence is enough; the CSV holds the exact data.
3. **Checkpoints are large (~360 MB each, ~22 GB per run) — never `git add`
   them.** Only docs, configs, and the small CSV files go to GitHub.
4. Disk: three runs ≈ 66 GB of checkpoints + ~5 GB data fits the lab's ~196 GB
   free space. After a run finishes, keep the final checkpoint + two
   mid-training ones and delete the rest if space gets tight.
5. Copy to a USB drive (or Google Drive) and bring home: the `train_log.csv`,
   the final checkpoint, and one mid-training checkpoint. That is all the
   evaluation needs.

### 15.4 Dense run (run 3)

Same commands with `configs\training\real_dense_30m.yaml` and run dir
`experiments\runs\real_dense_30m`. The aligned run gets its own config when
its kernel work lands — watch the work log.
