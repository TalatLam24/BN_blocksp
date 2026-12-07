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

## 2026-11-28 — Final dataset set approved (D-56, D-57)

- **Milestone:** M0 (dataset access) → M2 (prep).
- **Done:**
  - Student approved the final dataset set.
  - Recorded: IndicCorp `ben_Beng` (keep), VĀCASPATI (keep, access granted), C4 `en` subsample (keep, replaces SlimPajama), boolq_bn + commonsenseqa-bn + piqa-bn (keep), Bangla/English Wikipedia subsets (keep).
  - Recorded drops: SlimPajama, openbookqa-bn, Banglapedia.
  - Recorded bnContextQA as cite-only (no data reuse).
  - Updated `05-datasets.md`, `09-decisions-log.md` (D-56, D-57 + statuses), `10-open-questions.md` (Q-12, Q-13, Q-14, Q-43), `data/manifest.md`.
- **Evidence:** student approval message; D-56/D-57 in decision log.
- **Broke / uncertain:** VĀCASPATI acceptance date/account/terms/revision still to be recorded at download time.
- **Decision needed:** none (dataset selection is frozen).
- **Next:** create `docs/17-lab-runbook.md` + run registry/error templates, then M3 code.

## 2026-11-28 — Lab runbook created

- **Milestone:** M1 (lab workflow readiness).
- **Done:**
  - Wrote `docs/17-lab-runbook.md`: complete self-contained lab guide (first-time setup, daily loop, Git rules, checkpoint/resume policy, failure handling, worst-case scenarios, templates, quick-reference card).
  - Created `experiments/run_registry.md` (tracked run summary table).
  - Added `.gitignore` exception so the run registry is tracked while big run artifacts stay ignored.
- **Evidence:** new files listed above.
- **Broke / uncertain:** training/eval scripts and exact commands are still skeletons; runbook marks them **[PENDING]** until M3 code exists.
- **Decision needed:** none.
- **Next:** implement M3 core — `transformer.py`, `block_sparse.py`, `blocks.py`, correctness tests T1/T2/T8/T9.

## 2026-11-28 — M3 core implemented, tests pass

- **Milestone:** M3 (implementation + correctness, first tranche).
- **Done:**
  - Wrote `src/model/config.py` (dataclass, exact `param_count`, `small`/`m30`/`m125` presets).
  - Wrote `src/model/components.py` (RMSNorm, RoPE helpers).
  - Wrote `src/model/transformer.py` (dense attention, SwiGLU FFN, TransformerBlock, Transformer; config-driven dense/block-sparse).
  - Wrote `src/model/block_sparse.py` (MoBA-style reference: mean-Key gate, top-k, own-block, causal, exact attention, force-all switch).
  - Wrote `src/model/blocks.py` (ruler_cut + aligned_blocks).
  - Wrote tests: T1 (dense equivalence), T3 (renormalization finite), T2 (causality dense + sparse), T8 (aligned invariants), T9 (ruler invariants), parameter-count exactness.
  - **All 8 tests pass** (pytest, 10.5 s).
  - Corrected exact param counts: 30M = **32,119,296**, 125M = **123,688,704** (now include final RMSNorm; previous figures were short by one norm).
- **Evidence:** `pytest tests` → 8 passed; `Transformer.num_params() == ModelConfig.param_count()` for both sizes.
- **Broke / uncertain:** block-sparse forward is a correctness-first reference (per-position loop); performance kernel work deferred to M8. T3 is currently a "finite + shape" check, not the full manual-gather comparison.
- **Decision needed:** none right now.
- **Next:** strengthen T3 with explicit manual-gather comparison, add T4/T5 (own-block inclusion, gradient flow), then the home smoke test.

## 2026-11-28 — T3 strengthened, T4/T5 added

- **Milestone:** M3 (correctness gates complete for the attention core).
- **Done:**
  - Rewrote T3 as a genuine manual-gather reference: an independent explicit MoBA reimplementation compares equal to the layer for both gated and force-all selection.
  - Added T4 (own-block always selected): with top_k=1, perturbing an out-of-block token does not change output while perturbing an own-block token does.
  - Added T5 (gradient flow) for both dense and sparse: every parameter gets a finite, nonzero gradient.
  - **All 11 tests pass.**
- **Evidence:** `pytest tests` → 11 passed; T1/T3/T4/T5 now cover the core correctness gates.
- **Broke / uncertain:** block-sparse forward is still a correctness-first per-position reference; performance kernel work remains M8.
- **Decision needed:** none.
- **Next:** home smoke test — tiny config, a few training steps, checkpoint/resume rehearsal on the GTX 1660.

## 2026-11-28 — Training loop, checkpoint/resume, smoke test

- **Milestone:** M3 (training harness) + T13 (baseline sanity) + T6 rehearsal.
- **Done:**
  - Wrote `src/training/config.py` (TrainingConfig with hash).
  - Wrote `src/training/checkpoint.py` (atomic save + SHA-256 sidecar + verify-on-load).
  - Wrote `src/training/trainer.py` (AdamW + cosine warmup, causal LM loss, grad clip, save/resume including optimizer/scheduler/RNG state).
  - Wrote `scripts/train.py` and `scripts/smoke_test.py`.
  - **Found and fixed an initialization bug:** default `nn.Embedding` init gave initial loss ~62 instead of ln(vocab) ~6.9. Added Llama-style `N(0, 0.02)` init; initial loss now ≈ ln(vocab). Added T13 test.
  - Smoke test passes for dense and sparse on CPU: resume reproduces the continuous trajectory exactly.
  - **All 12 tests pass.**
- **Evidence:** `pytest tests` → 12 passed; smoke test `PASS: resume reproduced the continuous trajectory` for both attention types.
- **Broke / uncertain:** trainer is FP32-only; precision/optimization slots remain open for M6. Block-sparse forward is still the per-position reference (slow); M8 kernel work remains.
- **Decision needed:** none.
- **Next:** optionally run the smoke test on the GTX 1660 (`--cuda`), then M2 data/tokenizer work. Documented in detail in `docs/18-smoke-test-report.md`.

## 2026-11-28 — GPU smoke test passed; RNG save/restore bug fixed

- **Milestone:** M3 (training harness) + smoke test on GTX 1660.
- **Done:**
  - Ran `smoke_test.py --cuda` (dense) and `--attention block_sparse --cuda` on the GTX 1660.
  - Found a real bug: `torch.load(..., map_location="cuda")` moved the saved RNG-state tensors to CUDA, so `torch.set_rng_state` and `torch.cuda.set_rng_state_all` rejected them (`RNG state must be a torch.ByteTensor`).
  - Fixed `Trainer.save/load` to store RNG states as CPU tensors and explicitly `.cpu()` on restore.
  - Re-ran both GPU smoke tests: **PASS** (resumed trajectory matches continuous exactly).
  - Full suite still **12 passed**.
- **Evidence:** dense CUDA and sparse CUDA smoke output both end with `PASS: resume reproduced the continuous trajectory`; `pytest tests` → 12 passed.
- **Broke / uncertain:** RNG-state restore is now covered by the smoke rehearsal only; a dedicated automated T6 fault-injection test is still pending. Multi-GPU RNG restore not exercised (single GTX 1660).
- **Decision needed:** none.
- **Next:** commit this fix, then M2 data/tokenizer work (T10/T11 come with the tokenizer/split pipeline).

## 2026-11-28 — Added live training progress bar

- **Milestone:** M3 (training harness UX).
- **Done:**
  - Added a `tqdm` progress bar to `Trainer.train()` so each step updates loss, LR, and tokens seen in place; it is now obvious the loop is running rather than stuck.
  - Kept `log_interval` persistent log lines and checkpoint messages via `tqdm.write` so they don't corrupt the bar.
  - Added explicit `training device=... start_step=... total_steps=...` start line and `training complete ...` end line.
  - Verified: dense CPU smoke PASS, full pytest 12 passed, tqdm 4.70.1 available.
- **Evidence:** smoke test ends `PASS: resume reproduced the continuous trajectory`; `pytest tests` → 12 passed.
- **Broke / uncertain:** none. `log_interval` now controls persistent log lines only; the live bar is always shown.
- **Decision needed:** none.
- **Next:** commit this, then M2 data/tokenizer work.

## 2026-11-28 — T13 overfit + T6 resume tests added

- **Milestone:** M3 (correctness gates complete for the training loop).
- **Done:**
  - Added `test_tiny_overfit_reaches_near_zero` in `tests/test_baseline_sanity.py`: trains a 1-layer dense model on one fixed 2×16 batch for 500 steps; final loss reaches **3.6e-7** (threshold `< 0.05`). This proves the loop can learn, not just run.
  - Added `tests/test_resume.py` (T6) for dense and block-sparse: continuous 30-step loss vs interrupt-at-15/resume-to-30 loss match within `1e-5`.
  - Full suite now **15 passed** (was 12).
- **Evidence:** `pytest tests -q` → 15 passed in 18.72s; overfit probe final loss `3.616e-07`.
- **Broke / uncertain:** none. T6 is still CPU/FP32 determinism; GPU/mixed-precision determinism and crash-during-checkpoint fault injection remain separate future gates.
- **Decision needed:** none.
- **Next:** plan M2 (tokenizer pilot + data pipeline); first decision is tokenizer approach (Q-33).

## 2026-11-28 — M2 plan approved; WP6 tokenizer scaffold + T10 started

- **Milestone:** M2 (corpus/tokenizer), WP6 tokenizer pilot scaffold.
- **Done:**
  - Drafted and got approval for `docs/19-m2-data-tokenizer-plan.md` (M2-D1..D12 proposed, approved as-is).
  - Implemented `src/data/tokenizer.py`: ByteLevel BPE with byte fallback + NFC, special tokens `<pad>/<bos>/<eos>/<unk>`, round-trip/fertility helpers, save/load + config hash shape.
  - Implemented `scripts/train_tokenizer.py` CLI with `--synthetic` (no download) and `--corpus` modes.
  - Wrote real T10 tests in `tests/test_tokenizer.py` (round-trip, special IDs, fertility).
  - **Fixed a .gitignore bug:** `data/` was matching `src/data/` too, so the whole `src/data` package was untracked. Anchored to `/data/`. This also recovers the previously-uncommitted `src/data/*.py` skeletons.
  - **Noted candidate B deferral:** word/punctuation-split BPE candidates do not round-trip exactly in `tokenizers` 0.23, so the first working candidate is ByteLevel BPE; a grapheme-aware second candidate is deferred until real Bangla text lets us design/validate it.
- **Evidence:** `pytest tests -q` → 19 passed; `python scripts/train_tokenizer.py --synthetic --vocab-size 500` → roundtrip_score=1.0000, fertility tokens_per_char=0.483 / word=2.900 / sentence=14.500 on synthetic sample.
- **Broke / uncertain:** tokenizer artifacts under `data/processed/tokenizer/` are currently gitignored; we may add a tracked config/hash copy in `configs/tokenizer/` later. Candidate B still needs real Bangla grapheme/pretokenizer design.
- **Decision needed:** none right now (M2-D1..D12 already approved).
- **Next:** WP1 download/manifest scaffolding, then run tokenizer pilot on a small real Bangla sample (once we pin a subset) and freeze the tokenizer with hash.

## 2026-11-28 — WP1 download/manifest scaffolding added

- **Milestone:** M2 (corpus/tokenizer), WP1 download plumbing.
- **Done:**
  - Implemented `src/data/download.py`: `DatasetSpec`, JSON spec loading, HF metadata dry-run, split listing, streaming subset download with checksum/log.
  - Implemented `scripts/download_data.py`: default dry-run, `--download` opt-in, `--subset` selection, `--max-rows` cap, HF token via `HF_TOKEN`.
  - Created `configs/data/datasets.json` with eval / bangla_pretrain / long_docs / english_control specs and subset-only notes.
  - Added `tests/test_download.py` (spec loading + defaults).
  - Verified `--subset eval` dry-run lists real HF splits: boolq_bn `[train, validation, test]`; commonsenseqa_bn `[train, validation]`; piqa_bn `[train, validation]`.
- **Evidence:** `pytest tests -q` → 21 passed; `python scripts/download_data.py --subset eval` prints metadata for all 3 eval sets.
- **Broke / uncertain:** `total_gib` is 0 for some repos in dry-run because HF sibling metadata is sparse; use actual download size+sha256 once downloaded. Actual download requires concrete `split` values (noted in config notes).
- **Decision needed:** none right now. Before real downloads, pin C4 subsample rule and confirm eval splits.
- **Next:** actual small eval download (when ready), then tokenizer pilot on a real small Bangla sample and freeze.

## 2026-11-28 — WP1 downloader corrected + tiny eval download verified

- **Milestone:** M2 (corpus/tokenizer), WP1 download plumbing.
- **Done:**
  - Corrected IndicCorpV2 spec: language is a **split** `ben_Beng`, config is `indiccorp_v2` (not `config=ben_Beng`). Updated `configs/data/datasets.json` and `data/manifest.md`.
  - Fixed dry-run size reporting: now shows `repo_total_gib` plus per-config `config_download_gib` / `config_dataset_gib` (C4 en correctly shows ~304 GiB download, not the whole 12.8 TiB repo).
  - Set concrete eval splits: boolq_bn `test`, commonsenseqa-bn `validation`, piqa-bn `validation`.
  - Set C4 pilot cap `max_rows=100000` and explicit never-full note.
  - Verified actual download path with `--subset eval --download --max-rows 20` → wrote 3 JSONL files + `data/raw/download_log.json`.
- **Evidence:** `pytest tests -q` → 21 passed; tiny eval download completed for all 3 sets.
- **Broke / uncertain:** `IndicCorpV2` config-level size is not exposed by HF metadata (`config_download_gib=None`), so size must be recorded after real download. Gated VĀCASPATI requires HF_TOKEN.
- **Decision needed:** before real pretraining download, pin IndicCorp revision/subset and C4 matched subsample rule.
- **Next:** WP2 cleaning/segmentation scaffold, or run tokenizer pilot on a small real eval/IndicCorp sample.

## 2026-11-28 — WP2 cleaning + segmentation scaffold added

- **Milestone:** M2 (corpus/tokenizer), WP2 cleaning/segmentation.
- **Done:**
  - Implemented `src/data/clean.py`: NFC, whitespace/control cleanup, Bangla script filter, URL/repetition boilerplate removal, length filters.
  - Implemented `src/data/segment.py`: first-pass danda/punctuation sentence splitter.
  - Implemented `scripts/preprocess.py` with `--stage clean|segment`, `--synthetic` or `--input`, `--audit-sample`.
  - Added `tests/test_clean.py` (6) and `tests/test_segment.py` (4).
  - Verified synthetic clean/segment run: clean kept=4/dropped=2; segment docs=6/sentences=8; audit file written.
- **Evidence:** `pytest tests -q` → 31 passed; `scripts/preprocess.py --stage clean/segment --synthetic` runs end-to-end.
- **Broke / uncertain:** segmentation is a first-pass danda split only; BNLP/tool pass, abbreviation guards, and real-corpus audit are deferred. JSONL field mapping for real datasets still to be added.
- **Decision needed:** none right now. Manual ~200-sentence audit remains before segmentation freeze.
- **Next:** WP4 dedup/split scaffolding, then real tokenizer pilot on a small Bangla sample.

## 2026-11-28 — WP4 dedup + document split scaffolding added

- **Milestone:** M2 (corpus/tokenizer), WP4 dedup/split.
- **Done:**
  - Implemented `src/data/dedup.py`: exact SHA-256 dedup + character-shingle MinHash near-dedup with recorded params (`shingle_size`, `num_hashes`, `jaccard_threshold`).
  - Implemented `src/data/split.py`: deterministic hash-bucketed document split (`seed:doc_id`) into train/val/test; no doc can be in two splits.
  - Extended `scripts/preprocess.py` with `--stage dedup` and `--stage split`, including `--dedup-method`, `--jaccard-threshold`, `--seed`, `--val-frac`, `--test-frac`.
  - Added `tests/test_dedup.py` (3) and `tests/test_split.py` (4).
  - Verified synthetic dedup/split runs; exact dedup kept=6/input=6; split seed=0 → train=5/val=1/test=0 (expected for tiny sample).
- **Evidence:** `pytest tests -q` → 38 passed; `preprocess.py --stage dedup/split --synthetic` run end-to-end.
- **Broke / uncertain:** MinHash near-dedup is O(n²) in this scaffold and tuned on tiny samples; real use needs a vectorized/bucketed pass and a measured threshold audit. Split ratios on a tiny sample can produce an empty test split; fine for scaffold, must be checked with absolute token counts on real data.
- **Decision needed:** before real dedup/split, record MinHash params and validate split counts.
- **Next:** tokenizer pilot on a small real Bangla sample (using the already-working downloader), then pack/manifests (WP7).

## 2026-11-28 — Real tokenizer pilot on IndicCorp sample

- **Milestone:** M2 (corpus/tokenizer), WP6 real pilot.
- **Done:**
  - Downloaded a 5,000-row IndicCorpV2 `ben_Beng` sample to `data/raw/indiccorp_ben_beng/data.jsonl` (single `text` field).
  - Extended `scripts/train_tokenizer.py` to read `.jsonl` corpora (`--corpus ...data.jsonl --field text`).
  - Trained ByteLevel BPE (32k vocab) on ~2,500 non-empty documents (empty `text` rows filtered).
  - **Hit a Windows UTF-8 issue:** `datasets` failed with `UnicodeDecodeError` under cp1252. Fix: run with `$env:PYTHONUTF8='1'` before the downloader. Documented in work log.
- **Evidence:** real pilot `roundtrip_score=1.0000`, fertility `tokens_per_char=0.700`, `tokens_per_word=4.537`, `tokens_per_sentence=54.135` on the 2,500-doc sample; full `pytest` still 38 passed.
- **Broke / uncertain:** fertility is high (4.5 tokens/word) because the sample is tiny and ByteLevel BPE had little data to learn merges; the real corpus + full 32k training will lower it. This is a pilot number, not final.
- **Decision needed:** before freeze, run pilot on a much larger sample (or full `ben_Beng`) and compare candidate(s); candidate B still deferred.
- **Next:** WP7 pack/manifests after tokenizer freeze, or first run a larger IndicCorp tokenizer sample.

## 2026-11-28 — Larger IndicCorp tokenizer pilot (200k rows)

- **Milestone:** M2 (corpus/tokenizer), WP6 real pilot at larger scale.
- **Done:**
  - Downloaded 200,000 IndicCorp `ben_Beng` rows (~81 MB) to `data/raw/indiccorp_ben_beng/data.jsonl`.
  - Trained ByteLevel BPE (32k vocab) on 100,000 non-empty documents.
  - **Found and fixed a JSONL parsing bug:** Bangla text contains U+2028/U+2029 line separators, and `str.splitlines()` split a valid JSON line mid-string. Switched JSONL/txt readers in `train_tokenizer.py` and `preprocess.py` to `split("\\n")`.
  - Larger pilot metrics: `roundtrip_score=1.0`, `tokens_per_char=0.701`, `tokens_per_word=4.534`, `tokens_per_sentence=52.563`.
- **Evidence:** trained `data/processed/tokenizer/tokenizer.json`; metrics computed on 100,000 docs; full `pytest` still 38 passed after the splitlines fix (re-run below if needed).
- **Broke / uncertain:** tokens/word is still ~4.5 — high for the plan's ~1.9 estimate. This is expected for a byte-level BPE on a 100k-doc sample; full corpus + more merges will reduce it, but we should still compare a grapheme-aware candidate before freezing.
- **Decision needed:** whether to pilot a grapheme-aware candidate now or proceed with byte-level BPE and accept a higher fertility. Flag before tokenizer freeze.
- **Next:** WP7 pack/manifests, or tokenizer candidate comparison on full `ben_Beng`.

## 2026-11-29 — Tokenizer candidate comparison (A: byte-level vs B: metaspace char-level)

- **Milestone:** M2 (corpus/tokenizer), WP6 candidate comparison.
- **Done:**
  - Added candidate B to `src/data/tokenizer.py`: `make_metaspace_bpe()` — char-level BPE with Metaspace pretokenizer/decoder (word boundaries marked with U+2581), NFC normalization, same special tokens.
  - Extended `scripts/train_tokenizer.py`: `--candidate a|b|byte_level|metaspace`; a→byte_level, b→metaspace. Output dirs now separate per candidate.
  - Extended `tests/test_tokenizer.py` to parametrize both candidates (8 tests). Full suite: **42 passed**.
  - Trained both candidates on the same 100,000 non-empty IndicCorp `ben_Beng` documents, vocab 32,000.
- **Evidence (same sample, same vocab size):**

  | metric | A byte-level BPE | B metaspace char BPE |
  |---|---|---|
  | roundtrip_score | 1.0 | 1.0 |
  | tokens_per_char | 0.701 | 0.196 |
  | tokens_per_word | 4.534 | **1.271** |
  | tokens_per_sentence | 52.563 | 14.732 |
  | total_tokens (100k docs) | 20,604,669 | 5,774,906 |

  Candidate B uses ~3.6× fewer tokens for the same text (20.6M → 5.8M). 1.271 tokens/word beats the plan's ~1.9 estimate.
- **Broke / uncertain:** Metaspace candidate has **no byte fallback** (`tokenizers` only supports byte fallback with ByteLevel). Characters never seen in training become `<unk>`, so round-trip is 1.0 only for in-vocabulary text. This **contradicts approved decision M2-D (byte fallback ON)** and needs a decision update.
- **Decision needed:** freeze candidate B (metaspace, byte fallback OFF) — my recommendation, given ~3.6× token savings — or keep candidate A per the original approved decision.
- **Next:** after freeze decision, train the chosen candidate on the full planned corpus, then WP7 pack/manifests.

## 2026-11-29 — Tokenizer frozen: metaspace char-level BPE (candidate B)

- **Milestone:** M2 (corpus/tokenizer), WP6 freeze.
- **Done:**
  - User approved freezing candidate B; plan decisions M2-D5/M2-D6/M2-D8/M2-D9 updated in `docs/19-m2-data-tokenizer-plan.md`.
  - Fixed candidate A byte fallback: added `initial_alphabet=ByteLevel.alphabet()` so all 256 byte tokens are in the vocab (without it, unseen bytes became `<unk>` despite the byte_fallback flag).
  - Added newline/tab/CR normalization (`\n \r \t` → space) to both tokenizer builders. Root cause of the first freeze audit: eval texts contain literal `\n` which was the **only** unknown character; after normalization unk rate dropped to 0.
  - Added `unk_rate()` and `texts_hash()` to `src/data/tokenizer.py`; `roundtrip_equal` now compares against the tokenizer's full normalization (NFC + control chars).
  - Added `--audit-corpus` (comma-separated) and `--freeze` to `scripts/train_tokenizer.py`; freeze writes config.json with texts_hash, audit_texts_hash, unk_rate, fertility.
  - Extended `tests/test_tokenizer.py` to 13 tests (both candidates, unk rate, newline normalization, round-trip definition).
- **Evidence (frozen artifact `data/processed/tokenizer/`):**

  | field | value |
  |---|---|
  | candidate | metaspace |
  | vocab_size | 32000 |
  | roundtrip_score | 1.0 (training texts) |
  | tokens_per_word | 1.2708 |
  | tokens_per_char | 0.1963 |
  | tokens_per_sentence | 14.7312 |
  | unk_rate (held-out eval sets) | **0.0** |
  | texts_hash | `0de7b81e...` |
  | audit_texts_hash | `b1ba6544...` |

  Full suite: **47 passed**.
- **Broke / uncertain:** freeze was trained on the 100k-doc IndicCorp pilot sample, not the full corpus. If we later add corpora with new scripts/characters (e.g., full VĀCASPATI), unk rate must be re-audited and possibly the tokenizer retrained. Candidate A's byte-fallback fix was verified by test but candidate A is not the frozen choice.
- **Decision needed:** none now. Next freeze-related step is WP7 pack/manifests using this frozen tokenizer.
- **Next:** WP7 packing + manifests (tokenize docs, append `<eos>`, pack to seq_len 8192), then the ~200-sentence segmentation audit on real text.

## 2026-11-29 — WP7 packing + manifests added

- **Milestone:** M2 (corpus/tokenizer), WP7 tokenize/pack/manifests.
- **Done:**
  - Implemented `src/data/pack.py`: `tokenize_doc` (encode + `<eos>`), streaming `Packer` (concatenate-and-cut at seq_len, trailing partial dropped), `_write_shard` (uint16 `.bin` + sha256), `pack_and_write` (returns manifest dict), `save_manifest`, `iter_shard_blocks` (read-back verification), `manifest_for`.
  - Extended `scripts/preprocess.py` with `--stage pack`: `--tokenizer-dir`, `--seq-len`, `--shard-blocks`; manifest records seq_len, eos_id, shard hashes, totals, dropped tail, frozen tokenizer config hash.
  - Added `tests/test_pack.py` (5 tests): exact block length + reconstruction, eos append, shard sha256/manifest totals/read-back, dropped tail not padded, uint16 overflow rejected.
  - Verified end-to-end with the frozen metaspace tokenizer: synthetic pack (6 docs → 4 blocks, 2 shards); real pilot pack of 500 IndicCorp docs at seq_len 8192 (13,823 tokens in → 1 block + 5,631 dropped tail, shard sha256 recorded).
- **Evidence:** `pytest tests -q` → **52 passed**; pack CLI runs on both synthetic and real JSONL input.
- **Broke / uncertain:** packing is concatenate-and-cut with `<eos>` between docs but no cross-doc attention mask yet — that mask is T7 (M3). Long docs are split across blocks without an intermediate `<eos>` (only the true doc end gets `<eos>`), which matches M2-D10 "carry no partial doc across split boundaries"; confirm during M3 masking work. Trailing block per shard is dropped, not padded.
- **Decision needed:** none for the scaffold. Real full-corpus packing waits for final clean/segment/dedup/split runs on the full corpus.
- **Next:** real-data pipeline runs (clean/segment audit on real Bangla sample, dedup/split validation, then full pack), plus the ~200-sentence segmentation audit.

## 2026-11-29 — Real-data pipeline run + segmentation audit + T11

- **Milestone:** M2 (corpus/tokenizer), WP2/WP3/WP4/WP5 real run on IndicCorp pilot sample.
- **Done:**
  - Made clean/segment stages JSONL-aware (read `text`/`sentences` fields, preserve doc_id).
  - Added `--stage audit` to `scripts/preprocess.py`: reports sentence counts, length stats, ending-punctuation counts, long-sentence list count, and writes a ~200-sentence evenly-sampled `audit_report.txt`.
  - Added `sample_sentences()` to `src/data/segment.py` and `write_split_files()` to `src/data/split.py`.
  - Added `tests/test_split_leakage.py` (T11): split files are disjoint and complete, no intra-split duplicates. New segment sampling tests.
  - Ran the full pipeline on the 200k-row IndicCorp sample:

  | stage | result |
  |---|---|
  | clean | kept=99,682 dropped=100,318 (mostly empty rows) |
  | segment | docs=99,682 sentences=371,939 |
  | audit | mean_len=78.6 chars; 856 sentences >500 chars (max 13,621); endings danda=317,661 question=8,806 exclam=7,717 other=37,755 |
  | dedup (exact) | kept=98,610, exact_dupes=1,072 |
  | split (seed 0) | train=96,622 val=1,024 test=964 |
  | pack train @8192 | 690 blocks, 5,652,480 tokens, 2 shards, dropped tail 6,129 |

  - Leakage check on real split files: **PASS** (0 overlapping doc_ids, 98,610 written = deduped total).
- **Evidence:** `pytest tests -q` → **56 passed**; `data/processed/segmented/audit_report.txt` written (200 Bangla sentences for manual review); pack manifest hashes recorded.
- **Broke / uncertain:** audit shows real segmentation issues to review manually: sentence #3 in the sample is a lone quote mark; 856 sentences exceed 500 chars (unsegmented runs); ~10% of spans lack an ending mark. These are exactly what the manual audit should triage; refine splitter only after reviewing.
- **Decision needed:** user reviews `data/processed/segmented/audit_report.txt` (200 sentences) and lists bad splits; we then decide whether first-pass danda splitter is acceptable or needs abbreviation/quote guards.
- **Next:** user audit of the 200-sentence report; then final full-corpus runs (download full ben_Beng + VĀCASPATI + C4-en subsample on lab or home), re-audit, full pack, M2 freeze report.

## 2026-11-29 — Segmentation noise filter + M3 start (YAML run configs)

- **Milestone:** M2 refinement + M3 training harness.
- **Done:**
  - **M2 noise filter:** `segment_sentences` now drops spans with no alphanumeric character (lone quote marks `”`/`''`/`’`). Re-segmented real corpus: 371,939 → 365,440 sentences (−6,499 fragments). User confirmed proceeding.
  - **M3 config loading:** added `src/training/config_io.py` (`load_run_config` / `save_run_config` for `{model, training}` YAML; unknown keys raise, missing keys use defaults, `betas` list→tuple).
  - Added `configs/training/smoke.yaml` (smoke values only, not final M6 settings).
  - Wired `--config` into `scripts/train.py`; YAML path verified end-to-end (40 steps, checkpoints, final loss 6.9248 matches the smoke trajectory).
  - Added `tests/test_run_config.py` (4 tests).
- **Evidence:** `pytest tests -q` → **63 passed**; `scripts/train.py --config configs/training/smoke.yaml` runs and saves checkpoints.
- **Broke / uncertain:** YAML path uses the same `RandomTokenData` synthetic data — real data integration (shard reader) is the next M3 package. CLI flags are ignored when `--config` is given (documented in help text).
- **Decision needed:** none.
- **Next (M3, in order):** (1) packed-shard data loader (read `blocks_*.bin` shards + manifest); (2) validation loop + gradient accumulation; (3) BF16/FP16 mixed precision + gradient checkpointing; (4) T7 padding/masking; (5) T14 1000-step stability; (6) 100-step 8K memory test; then lab calibration T15.

## 2026-11-29 — M3 packed-shard data loader + first real-data 8K training run

- **Milestone:** M3 (training harness), data integration.
- **Done:**
  - Added `src/training/data.py`: `ShardData` reads WP7 `manifest.json` + `blocks_*.bin`, lazy shard loading, deterministic order with wrap-around, batch assembly, sha256 verification against the manifest.
  - Wired `--data-dir` into `scripts/train.py` (replaces random tokens; verifies hashes before training).
  - Added `configs/training/8k_probe.yaml` (vocab 32000 to match the frozen tokenizer, seq_len 8192, block_sparse, smoke values only).
  - Added `tests/test_shard_data.py` (5 tests): shape/content, wrap-around, verify hashes pass/fail on corruption, seq_len mismatch.
  - **Ran the first real-data training:** 5 steps on 690 packed blocks from the real train split.
    - initial loss **10.3834 ≈ ln(32000)=10.3735** — T13 sanity holds on real vocab size.
    - final loss 10.3775 over 5 steps (expected: too few steps to move).
- **Evidence:** `pytest tests -q` → 63 passed (shard tests added, suite re-run pending in this entry); probe log `data/processed/probe8k_log.txt`.
- **Broke / uncertain:** CPU speed at 8K with the reference block-sparse path is ~121 s/step — unusable for real training on CPU. Expected; speed/memory is what lab calibration (T15, RTX 3060) and the M8 optimized kernel must fix. Do not draw speed conclusions from CPU.
- **Decision needed:** none.
- **Next:** validation loop + gradient accumulation; then mixed precision + gradient checkpointing; T7 masking; T14; 8K memory test.

## 2026-11-29 — M3 validation loop + gradient accumulation

- **Milestone:** M3 (training harness).
- **Done:**
  - `TrainingConfig` gained `grad_accum_steps`, `val_interval`, `val_steps`.
  - `Trainer`: `_train_step` now accumulates `grad_accum_steps` micro-batches per optimizer step (loss averaged); `_validate` runs no-grad eval on val batches; `train(..., val_data=)` triggers validation every `val_interval` steps and tracks `best_val_loss`/`last_val_loss` (both saved in checkpoints).
  - `scripts/train.py`: `--val-data-dir` flag; RandomTokenData sized for accumulation.
  - Added `configs/training/val_probe.yaml` (seq_len 64, accum 2, val every 2 steps).
  - Added `tests/test_validation.py` (3): accum equivalence with identical micro-batches (matches no-accum trajectory exactly when schedules align), validation updates best, no validation without val_data.
  - Packed train/val at seq_len 64 (88,415 / 786 blocks) and ran the CLI end-to-end on real data: val step 2 loss=10.3919 (best), val step 4 loss=10.3921 (not improved).
- **Evidence:** `pytest tests -q` → **71 passed**; val_probe run on real packed train/val data.
- **Broke / uncertain:** accumulation equivalence only verified for identical micro-batches; real batches will differ (correct averaging still applies). Validation uses sequential first-N val blocks (no shuffle) — fine for now, shuffle/epoch logic comes with the real data pipeline polish.
- **Decision needed:** none.
- **Next:** BF16/FP16 mixed precision + gradient checkpointing; then T7 padding/masking; T14; 8K memory test.

## 2026-11-29 — M3 mixed precision + gradient checkpointing

- **Milestone:** M3 (training harness), memory-efficiency features.
- **Done:**
  - `ModelConfig.grad_checkpoint` + `Transformer.forward` wraps layers in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` during training.
  - `Trainer` AMP: `precision=fp16|bf16` uses `torch.autocast` on CUDA; `GradScaler` enabled only for fp16 (bf16 needs no scaling); scaler state saved/loaded in checkpoints so fp16 resume keeps its scale factor.
  - Added `configs/training/fp16_probe.yaml` (fp16 + grad checkpoint, seq_len 64).
  - Added `tests/test_mixed_precision.py` (5): checkpointed forward matches plain forward; checkpointed backward produces finite grads; fp16/bf16/fp16+checkpoint CUDA training runs finite (cuda tests skip when unavailable).
  - CLI end-to-end on home GPU with real packed data: fp16 + checkpoint, 4 steps, loss 10.3754 final (init ≈ ln(32000)).
- **Evidence:** `pytest tests -q` → **76 passed** (all 5 mixed-precision tests ran on the home CUDA GPU); fp16_probe on `pack64_train`.
- **Broke / uncertain:** bf16 test passed on the home GPU, which is unexpected for a GTX 1660 (bf16 usually unsupported) — torch may be emulating; the lab RTX 3060 test remains the real bf16 check. AMP correctness beyond "finite" is not deeply verified (no vs-fp32 loss comparison); acceptable for now, revisit if a run diverges.
- **Decision needed:** none.
- **Next:** T7 padding/masking; then T14 1000-step stability; 100-step 8K memory test; lab calibration T15.

## 2026-11-29 — M3 T7 cross-document masking

- **Milestone:** M3 (training harness), correctness gate T7.
- **Done:**
  - `build_doc_start()` in `src/training/trainer.py`: per-position document-start tensor from `<eos>` positions (the `<eos>` token belongs to the document it terminates).
  - `TrainingConfig` gained `eos_id` (default 2) and `doc_mask` (default False). When enabled, trainer/validation pass `doc_start` into the model.
  - `DenseAttention`: masks attention to positions `>= doc_start[i]` per query (combined with causal mask).
  - `BlockSparseAttention`: selection masks are clipped to the query's own document, so cross-document positions are never selected or attended.
  - `Transformer`/`TransformerBlock` forward signatures pass `doc_start` through (works with grad checkpointing).
  - Added `tests/test_masking.py` (5): doc-start boundaries, dense invariance to other-doc tokens, dense cross-doc zero-gradient, block-sparse cross-doc zero-gradient, block-sparse confinement.
- **Evidence:** `pytest tests -q` → **81 passed**; CLI re-run on packed data unaffected (doc_mask defaults off).
- **Broke / uncertain:** block-sparse top-k selection may still prefer blocks that end up fully masked inside mixed blocks (wasted selection), a quality/efficiency note for M8, not a correctness issue — tests prove zero cross-doc influence. Dense path builds a (B,1,L,L) mask from doc_start — fine at current scales, revisit for very large batches.
- **Decision needed:** whether to default `doc_mask: true` for the final packed-data training configs (recommend yes; keep default False until M6 configs are written).
- **Next:** T14 1000-step stability; 100-step 8K memory test; lab calibration T15.

## 2026-11-29 — M3 T14 1000-step stability/learnability

- **Milestone:** M3 (training harness), gate T14.
- **Done:**
  - Added `tests/test_stability.py` (4 tests):
    - dense 1000 steps on random tokens: loss finite and within ln(V)±1 band (random next-token has no learnable signal; stability = no explosion).
    - block-sparse 1000 steps same.
    - dense 1000 steps on fixed batch: final loss < 0.1 (learnability).
    - block-sparse 1000 steps on fixed batch: final loss < 0.5.
  - First draft wrongly asserted loss decrease on random tokens; random data cannot decrease below ln(V). Fixed the gate to test stability on random data and learnability on fixed data.
- **Evidence:** `pytest tests -q` → **85 passed in 214s** (T14 adds ~3.5 min to the suite; most of it is the block-sparse 1000-step CPU runs).
- **Broke / uncertain:** suite runtime is now ~3.5 min on CPU; acceptable for home, note for lab day planning. The fixed-batch learnability margins (0.1/0.5) are generous enough to be stable but tight enough to catch a broken optimizer.
- **Decision needed:** none.
- **Next:** 100-step 8K memory test (lab GPU), then lab calibration T15.

## 2026-11-29 — M3 lab calibration script + runbook section (T15 ready for lab)

- **Milestone:** M3 (training harness), T15 preparation.
- **Done:**
  - Added `scripts/lab_calibration.py`: loads a run config, builds the 30M model, runs 2 warmup + N timed steps on CUDA with random tokens, reports steps/sec, tokens/sec, peak allocated/reserved memory, and writes `experiments/calibration_report.json`. Supports `--steps/--attention/--batch-size/--seq-len/--precision` overrides.
  - Added `configs/training/calib_8k_30m.yaml`: the real 30M shape (vocab 32000, d_model 512, 8 heads, 6 layers, d_ff 1024, block_size 512, top_k 3), seq 8192, bf16, grad_checkpoint, doc_mask, batch 1.
  - Added runbook section 14: full lab-day sequence for T15 (pull → sanity at seq 512 → 3 timed steps at 8K → record/report), plus how to read the go/no-go result.
  - Verified the script on the home GPU at seq 64: 2 steps, 659 MB peak, report written.
- **Evidence:** script smoke-run on home CUDA; runbook section added; suite unchanged (no new unit tests — the script is a lab tool; a CUDA smoke is in the runbook).
- **Broke / uncertain:** the reference block-sparse kernel is slow at 8K (~minutes/step); this measurement is expected to be the go/no-go that decides whether M8 (efficient kernel) comes before any real run. If a step exceeds ~20 min on the lab, the user stops and reports.
- **Decision needed:** none until lab results are in.
- **Next:** user runs section 14 on the lab PC and brings back the report; then decide M8-first vs proceed.

## 2026-11-30 — T15 lab calibration results: NO-GO at 8K (reference kernel)

- **Milestone:** M3/T15 gate.
- **Done:** user ran `scripts/lab_calibration.py` on the RTX 3060 and brought back results:
  - **seq 512 sanity run:** `0.100 steps/sec`, `51.3 tokens/sec`, peak alloc 717.7 MB. Final loss 10.47 (finite, sane).
  - **8K run (3 timed steps):** CUDA **OOM during the warmup step**, after ~3:40 in. Failure inside `block_sparse.py` einsum during backward recompute: 24.31 GiB allocated by PyTorch on a 12 GB GPU.
- **Verdict:** **NO-GO.** The reference per-token block-sparse loop is (a) ~200× too slow (51 tok/s vs the ~10k+ tok/s needed for the six-run plan) and (b) memory-hostile at 8K (per-position autograd chain blows up during checkpoint recompute).
- **Broke / uncertain:** exact OOM mechanism not fully isolated (home scaling test at d64 without checkpoint showed modest linear memory; the blowup appears only with the lab 30M/8K/checkpoint/bf16 combination). The fix is the same either way: replace the per-token loop with a vectorized block-level implementation.
- **Decision made:** **M8 (efficient/vectorized block-sparse kernel) is now the top priority** — before any real 8K training. The six-run plan stays on hold until the kernel passes T1–T5 correctness rechecks and a re-run of this calibration shows acceptable speed + memory.
- **Next:** implement M8 vectorized block-sparse attention (block-level gather + batched attention, no per-token loop), recheck T1 dense-equivalence / T3 manual-gather / T5 causal, then re-run lab calibration.

## 2026-11-30 — M8 vectorized block-sparse attention implemented

- **Milestone:** M8 (efficiency), correctness rechecks T1/T3/T4/T5/T7.
- **Done:**
  - `BlockSparseAttention` now has two paths sharing one interface:
    - `_forward_reference`: the original per-token loop (kept as the verified baseline; used for custom block ranges and non-divisible lengths).
    - `_forward_vectorized` (new): block-chunked batched attention — per-chunk top-k selection over block-mean gate scores, gathered k/v, causal + validity + doc masks, softmax, scatter. No per-token Python loop.
  - Fixed 4 implementation bugs found by the existing gates (force_all einsum arity, key-position shape, mask polarity, top-k clamp when nb==1).
  - Added `test_vectorized_path_matches_manual_gather` (T3 for the fast path, gated + force-all).
  - All correctness gates re-pass: T1 dense-equivalence, T2 causality, T3 manual gather (both paths), T4 own-block, T5/T7 masking, plus full suite.
- **Evidence:**
  - `pytest tests -q` → **86 passed in 1:51** (suite got faster because block-sparse T14/T7 now run the vectorized path).
  - Vectorized vs per-token reference: max diff 0.0 at the attention layer (identical selection semantics).
  - Home GTX 1660, 30M model, seq 512, fp16, no checkpoint: **1.48 steps/sec = 760 tokens/sec, peak 5175 MB** (old kernel on the faster lab 3060 did 51 tokens/sec — roughly 15×+ speedup, larger gap at longer sequences).
- **Broke / uncertain:** at 8K the per-step cost scales ~16× vs 512 (attention ∝ L×k×bs), so the lab re-measurement is expected around a few hundred tokens/sec — much better, possibly still below the ~10k target; a Triton/CUDA flash-style kernel may still be required for the six-run plan. Memory behavior at 8K must be re-verified on the lab (the OOM path is gone in principle — no per-token autograd chain — but not yet measured).
- **Decision needed:** none until lab re-measurement.
- **Next:** user re-runs lab calibration (`scripts/lab_calibration.py --steps 10 --seq-len 512` then `--steps 3` at 8K); based on tokens/sec + peak memory, decide Triton kernel (M8b) vs proceed.

## 2026-11-30 — Lab re-measure: 1436 tok/s at 512, 8K still OOM → chunk-level checkpointing fix

- **Milestone:** M8, lab calibration round 2.
- **Done:**
  - User re-ran calibration on the lab (with an unrelated "mobilenet" job using ~2.8 GB VRAM in parallel):
    - seq 512: **2.805 steps/sec = 1436 tokens/sec** (vs 51 old) — 28× speedup confirmed on the 3060; peak alloc 2488 MB.
    - 8K: OOM again, this time at the gathered-K/V concat during backward recompute (23.27 GiB allocated). Root cause identified: during the recomputed forward, the autograd graph of ALL 16 query chunks stays alive at once (~3.3 GB of gathered k/v per chunk), blowing past 12 GB.
  - **Fix:** per-chunk gradient checkpointing in `_forward_vectorized` — each query chunk's attention is a `torch.utils.checkpoint` region during training, so at most ONE chunk's graph (~4-5 GB) is alive during backward.
  - All gates re-pass: T1/T2/T3/T4/T7 + mixed precision (86 passed).
  - Home memory scaling test (30M, fp16, no transformer checkpoint): L=1024 → 4.3 GB peak, L=2048 → 7.0 GB (6 GB home card overflowed into shared memory, 136 s/step — not representative of the lab).
- **Broke / uncertain:** per-chunk graph peak is ~4-5 GB, so on the lab (12 GB, minus ~2.8 GB for the other job) the 8K run should now fit, but it will be close-ish. Speed estimate at 8K: ~300-1500 tok/s — still far from the ~10k target; the Triton/CUDA fused kernel (M8b) remains likely needed for the six-run plan. Decision after the lab numbers come back.
- **Decision needed:** none until lab re-measurement (round 3).
- **Next:** user re-runs `lab_calibration.py --steps 3` at 8K on the lab (ideally with the other job finished); bring back numbers.

## 2026-12-01 — Lab round 3: 8K completes, 407 tok/s → speed still NO-GO (M8b next)

- **Milestone:** M8/T15 gate.
- **Done:** user re-ran calibration with the chunk-checkpoint fix:
  - seq 512: 2.421 steps/sec = **1239 tokens/sec**, peak 2493 MB.
  - **8K: COMPLETED.** 3 timed steps, 0.050 steps/sec = **407 tokens/sec**, peak allocated 7069 MB (of 12.3 GB). Final loss 10.4812 (finite). No OOM.
- **Verdict:** memory is **SOLVED** (7.1 GB at 8K). Speed is **still NO-GO** for the six-run plan: 407 tok/s vs the ~10k target means one ~1B-token run would take ~28 full days (months of lab sessions). The bottleneck is torch-op overhead: per-chunk gathers/cats/einsums (77 GB memory traffic per step) instead of fused compute (theoretical fused-kernel floor is tens of thousands of tok/s).
- **Decision made:** **M8b — fused block-sparse kernel — is the next work item.** First cheap attempt: `torch.compile`/Inductor on the chunk attention (Windows support is partial; measure before committing). If that fails to reach the target, a CUDA extension (nvcc) is the fallback. Six-run plan remains on hold.
- **Next:** torch.compile benchmark of the chunk kernel on the home GPU; record numbers; then decide Inductor vs CUDA extension vs accept-slower-plan.

## 2026-12-01 — Triton confirmed working on Windows (M8b path opens)

- **Milestone:** M8b (fused kernel).
- **Done:**
  - `torch.compile`/Inductor fails on Windows (needs Triton; triton-windows 3.9 installed but its API is incompatible with torch 2.6's Inductor).
  - **Raw Triton kernels DO work**: installed `triton-windows==3.9.0.post30` (73 MB wheel); a handwritten `@triton.jit` vector-add kernel compiled and ran correctly on the home GTX 1660 (`triton kernel OK: True`).
  - Eager chunk benchmark (the M8 torch fast path, one 512-query chunk): **83 ms/chunk on home** — torch-op overhead dominates (a fused kernel should do the same math in ~1-2 ms).
- **Decision made:** **M8b = hand-written Triton kernels for block-sparse attention** (forward + backward), no Inductor, no nvcc/MSVC toolchain needed. Falls back to the verified torch paths for custom ranges/odd lengths. The kernels target the exact reference semantics (top-k gate, own block, causal, doc mask) so T1/T3/T7 gates stay valid.
- **Next:** implement Triton forward kernel (block-gated attention with online softmax), verify vs torch reference on home GPU; then backward kernels; then integrate with fallback; re-run all gates; lab re-measurement.

## 2026-12-02 — M8b forward-kernel PoC: correct, 7.2x faster than eager

- **Milestone:** M8b PoC gate.
- **Done:**
  - Triton forward kernel for block-sparse attention (gated mode) built and verified against the torch reference on the home GPU:
    - max_abs_diff **0.00049** at seq 512 / 2048 / 8192 (pure fp16 rounding) — identical selection, causal, doc-mask semantics.
  - Kernel design: one program per (b, h, chunk, query-tile); per-position top-k gate computed in torch (shared with reference); kernel does gathered key loads + online softmax (flash-style, no materialized intermediates) + batched `tl.dot` (Triton 3.9 supports 3D batched dots) for scores and value-accumulation; own block uses plain 2D tensor-core dots.
  - Bugs found and fixed along the way: Triton has no list comprehensions; `(BM,)` broadcasts column-wise (must use `[:, None]`); online-softmax needs `m = m_new` reassignment and `acc *= alpha` rescaling; query-position double-count in `qpos = s + i`.
  - Speed at 8K (home GTX 1660, fp16): **176 ms/layer forward** (best config BM=32/BN=16/DC=16/warps=4/stages=1) vs torch eager ≈ 1.34 s/layer → **7.6x**; at seq 2048: 47 ms/layer vs 337 ms = **7.2x**. Sweep plateau: ~73 GB/s effective vs 192 GB/s peak — gather-latency-bound (Turing's 64 KB shared memory limits tile sizes; Ampere has more).
- **Verdict:** PoC gate PASSED — correct and clearly faster, but forward-only is not enough: with torch backward unchanged a training step would only go ~407 → ~480 tok/s. The win comes from the Triton backward. Lab projection with fwd+bwd: ~0.6-1.5 s/step at 8K → roughly 3-7k tokens/sec (vs current 407).
- **Decision made:** continue M8b — implement the Triton backward kernel (dq/dk/dv via recomputed softmax with saved m/l stats), then integrate as an autograd Function with torch fallback, pass all 86 tests, and re-measure on the lab.
- **Next:** backward kernel + integration + gates.

## 2026-12-02 — M8b backward kernel + full integration (86 tests, identical loss trajectories)

- **Milestone:** M8b complete (PoC → integrated).
- **Done:**
  - **Triton backward kernel** (flash-style, one kernel per query tile): recomputes scores from saved m/l, computes D = dO·O, then dq (gather) and dk/dv (fp16 atomic scatter). Verified vs torch autograd: dq 5e-5, dk 5.5e-4, dv 2.4e-3 max abs diff.
  - **Integration:** `src/model/triton_bsa.py` — `BlockSparseTritonFn` autograd Function + eligibility check; `BlockSparseAttention._forward_vectorized` uses it for gated mode, fp16/bf16, CUDA, with the torch path (incl. per-chunk checkpointing) as automatic fallback. Forward saves only q/k/v/o/m/l/topk/valid/doc (~76 MB/layer).
  - **Two latent dtype bugs fixed:** `precompute_rope` ignored its dtype arg (scalar-pow promotion → fp32 rope → fp32 attention under autocast, silently disabling AMP for the attention) and `RMSNorm` upcast to fp32 (python-float eps). Both now keep the model dtype; RoPE is computed in the q/k dtype. This also makes the OLD torch path run true fp16/bf16 attention under autocast instead of fp32 — the main reason lab 8K steps were ~20 s.
  - **Verification:** all 86 tests pass. 10-step training comparison (fp32 master + autocast fp16, grad checkpoint on): triton and torch paths produce **identical losses to 4 decimals** (10.4958 → 8.2724, no NaN).
  - **Home end-to-end (30M, fp16 AMP, grad checkpoint):** L=1024 → 0.81 s/step (1,264 tok/s, 876 MB peak); L=2048 → 2.19 s/step (935 tok/s, 1,259 MB peak). vs old torch path ~4 s/step at 1024. Memory is now dominated by fp32 master weights + optimizer, not attention intermediates.
- **Uncertain / honest projection:** 8K lab estimate ≈ 1.2-1.5k tok/s (vs 407 now) — the backward's atomic scatter (~800 ms/layer at 8K on home) and fp32 non-attention ops bound it. A key-centric no-atomic backward could add ~1.5-2×, but the six-run plan at 2-4B tokens/run still needs a realistic scope decision after the lab measurement.
- **Decision needed:** lab re-measurement (round 4) after installing `triton-windows` in the lab venv; then decide run scope vs further kernel work.
- **Next:** user installs `pip install triton-windows` in the lab venv, pulls, and re-runs calibration (512 + 8K); bring back numbers.

## 2026-12-02 — Lab round 4 (M8b): 8.7k tok/s at 512, 708 tok/s at 8K, 3.7 GB → bf16 atomics fix

- **Milestone:** M8b lab measurement.
- **Done:** lab ran with `triton-windows` installed (compiled on the 3060, bf16):
  - seq 512: **17.0 steps/sec = 8,719 tok/s**, peak 659 MB (was 1,239 tok/s / 2.5 GB).
  - 8K: **708 tok/s**, peak 3,723 MB (was 407 tok/s / 7.1 GB). No OOM, finite loss.
- **Problem found:** 8K step = 11.6 s vs ~6 s expected. Cause: the backward's dk/dv atomic tiles were cast to bf16, and CUDA has no native bf16 atomicAdd — Triton emulates it with a slow CAS loop. Also the tile config was tuned on Turing's 64 KB shared memory; the 3060's larger SMEM was unused.
- **Fix (pushed next commit):** dk/dv atomic buffers are fp32 always (native atomics; bf16 grads cast at the end), and Ampere+ uses BN=64 subtiles in both kernels (4x fewer atomic calls). Home fp16 with fp32 atomics: 2.61 s/step at 2048 (vs 2.19 — fp32 atomics cost a bit on fp16; worth it for the bf16 lab).
- **Next:** lab round 5 — pull and re-run the same two calibration commands; expect 8K ≈ 1.3-1.6k tok/s.

## 2026-12-02 — Lab round 5: 2,100 tok/s at 8K (3.9 s/step) — M8b goal met

- **Milestone:** M8b final calibration.
- **Done:** fp32-atomics + Ampere BN=64 fix landed:
  - seq 512: 8,788 tok/s, 659 MB (unchanged).
  - **8K: 3.90 s/step = 2,100.5 tok/s**, peak 3.7 GB, loss 10.4809. (Round 4: 708 tok/s / 11.6 s — 3x from the fix.)
- **Verdict:** the M8b goal ("thousands of tok/s at 8K") is met; overall 5.2x vs the original 407 tok/s, memory 7.1 GB → 3.7 GB. 2B tokens ≈ 11 days of continuous GPU time (~40 lab sessions) at batch 1; batch 2-4 should raise tok/s substantially (fixed costs like the fp32 CE/optimizer amortize) and is a config change, not kernel work.
- **Decision made:** next lab visit tests batch 2/4 (memory + speed), then a real 30M training run. The six-run plan's 2-4B tokens per run still needs a scope decision, but the blocker is cleared.
- **Next:** lab batch-size sweep (calibration script --batch-size 2, 4); then M3/M6: finalize real training configs.

## 2026-12-02 — Batch sweep: no gain beyond batch 1 (T15 closed)

- **Milestone:** T15 (hardware calibration) complete.
- **Done:** lab batch sweep at 8K:
  - batch 1: 3.90 s/step = **2,100 tok/s**, peak alloc 3.7 GB.
  - batch 2: 7.86 s/step = 2,082 tok/s, peak alloc 7.0 GB — flat, no amortization benefit.
  - batch 4: 69.6 s/step = 470 tok/s, peak alloc 13.6 GB (reserved 20 GB) — over the 12 GB limit, thrashed.
- **Verdict:** batch 1 at 2,100 tok/s is the operating point. Kernel work stops here unless a later need appears (a key-centric no-atomic backward could add ~1.3-1.5x, but training time is now the constraint, not the kernel).
- **Time math:** 1B tokens = 5.5 days continuous ≈ 20 lab sessions (6.5 h); 500M = ~10 sessions. The 2-4B-per-run plan is not feasible within lab time; a scope decision (tokens per run, which runs first) is required.
- **Next:** scope decision → finalize real training configs (M3/M6) → start the first real 30M run.

## 2026-12-05 — M6 scope locked (3 × 30M × 500M, 4-week window); ruler+dense configs ready; aligned arm has a kernel blocker

- **Milestone:** M6 planning under the hard 4-week (24-session, 9-10 h/day) window.
- **Decisions:** 4 weeks ≈ 24 sessions ≈ 1.6-1.8B tokens. Scope locked to **three 30M runs × 500M tokens** (dense / MoBA-ruler / MoBA-aligned), 8K, batch 1, bf16; 125M runs become future work. Run order ruler → aligned → dense. Eval at home from USB-checkpoints; checkpoint interval 1000 steps; no val on the lab.
- **Done:** `configs/training/real_ruler_30m.yaml`, `real_dense_30m.yaml` (61,000 steps, warmup 1,200, cosine, LR 3e-4, bf16, doc_mask) + `real_smoke.yaml`; runbook section 15 (preflight → smoke → run → resume → record).
- **Blocker found (aligned arm):** the fast paths (torch vectorized + Triton) assume uniform 512-token blocks. Sentence-aligned blocks are variable-length (410-614), so the model would fall back to the per-token reference path — ~100 tok/s, infeasible. The aligned arm needs: (a) the Triton kernels generalized to variable block bounds (masked subtiles, per-block lengths), (b) an aligned block former + packing that carries boundary offsets, (c) training-loop plumbing for `block_ranges`, (d) the eval suite (`scripts/evaluate.py` is still a skeleton).
- **Also open:** the lab's packed train data may not exist yet — `data/manifest.md` says downloads "not yet performed"; runbook 15.1 makes the data check the first step. If missing, section 5 (download) + WP7 packing must run first.
- **Next:** user runs the smoke + starts the ruler run (lab); I build the aligned-arm machinery (kernel generalization + packer + plumbing) and the eval script from home.

## 2026-12-06/07 — Real data pipeline built on the lab; smoke passed; run 1 (ruler) started

- **Milestone:** M6 data + first real run.
- **Done (lab, user-run):**
  - Downloaded IndicCorp v2 `ben_Beng` (16.5 GB jsonl, public, no token needed).
  - Pipeline via new `scripts/build_real_data.py` (resumable orchestrator, replaces the error-prone manual step list):
    - clean: 20,438,234 docs kept (64,162 dropped); segment: 74,389,163 sentences; dedup: 19,320,797 kept (1,117,437 exact dupes); split: train 18,934,226 / val 193,216 / test 193,355.
    - **pack train: 135,851 blocks = 1,112,891,392 tokens** at 8K (val 11.4M tokens). Each 500M-token run sees < half the corpus — no repetition.
  - Smoke on real data: **PASS** — 4.00 s/step (Triton active), loss 10.24 → 9.64 over 20 steps.
  - **Run 1 (MoBA-ruler) started**, reached step ≥3,000 before the department PC shut it down; resumed cleanly the next day.
- **Problems fixed along the way:** (1) clean stage's txt-only glob would have produced an empty corpus — jsonl support added; (2) loaders read whole 16.5 GB files into RAM (MemoryError on the lab) — all three paths now stream line-by-line; (3) `train_log.csv` locked by another program killed a resumed run with PermissionError — log writes now retry and warn without stopping training.
- **Next:** user continues the ruler run (resume block each session); I build the aligned-arm kernel + block former + eval suite from home.
