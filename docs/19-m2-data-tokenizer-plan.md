# M2 Plan — Corpus, Tokenizer, and Data Pipeline

**Status:** PROPOSED plan for review (2026-11-28). No M2 implementation has started.  
**Depends on:** M0/M1 home environment (done), M3 core correctness/smoke (done).  
**Blocks:** M3 integration with real data, M5 benchmark haystacks, M6 training.  
**Companions:** `docs/05-datasets.md`, `docs/06-models-and-hyperparameters.md`, `docs/09-decisions-log.md`, `docs/11-roadmap.md`, `data/manifest.md`, `docs/04-experimental-design.md` §3 & §7.

---

## 1. Goal

Build a **frozen, auditable, reproducible** data foundation before any real training:

1. A frozen Bengali tokenizer (hash + config + fertility report).
2. Cleaned, deduped, document-split Bangla pretraining data.
3. A matched English control subsample for Q3.
4. Small eval subsets for sanity checks.
5. Manifests/hashes so home PC and lab PC produce the same inputs.

**Rule:** no real training run uses data that is not pinned in `data/manifest.md` and reproducible from a script/config.

---

## 2. What is already decided (do not reopen without evidence)

| Item | Decision | Source |
|---|---|---|
| Bangla pretraining primary | IndicCorp v2 `ben_Beng` | D-56 |
| Long-document complement | VĀCASPATI (gated, access granted) | D-56, D-57 |
| English control | C4 `en` **matched subsample only**, never full 326 GB | D-56 |
| Short-context eval | `hishab/boolq_bn`, `hishab/commonsenseqa-bn`, `hishab/piqa-bn` | D-56 |
| Drop | SlimPajama, openbookqa-bn, Banglapedia | D-56 |
| bnContextQA | Cite-only, no data reuse | D-56 |
| Wikipedia | Small Bangla/English subsets for haystack/Q3, record dump date | D-56 |
| Architecture vocab slot | `V=32,000` working assumption | D-55, coupled to tokenizer |
| Split rule | Document-based, no doc in two splits | D-46 |
| Preprocessing baseline | NFC, Bangla sentence segmentation, dedup, contamination guards | D-27, D-48 |
| Big files in Git | Never. Data/checkpoints/logs stay ignored | repo rules |

---

## 3. Decisions I propose locking for M2 (pending your review)

These are my recommended choices. I'm making them explicit so we don't drift silently. If you want any changed, we change them before implementation.

| ID | Proposed decision | Why | Status |
|---|---|---|---|
| M2-D1 | **Tokenizer library:** Hugging Face `tokenizers` (Rust-backed) | Fast, already in requirements, easy BPE training, good export/hash, easy integration later. SentencePiece is fine, but `tokenizers` fits our existing stack better. | PROPOSED |
| M2-D2 | **Algorithm:** BPE | Matches D-28/BengaliBPE direction, simple, well understood. Unigram is a possible pilot comparison, but BPE is the default. | PROPOSED |
| M2-D3 | **Vocab size:** 32,000 (including special tokens) | Matches D-55 working assumption; keeps embedding count aligned with 30M/125M configs. We verify actual param count after freeze. | PROPOSED |
| M2-D4 | **Normalization:** NFC before tokenization; keep Bangla punctuation/danda; no aggressive lowercasing | NFC reduces script-form variance; lowercasing/dropping punctuation harms LM quality. | PROPOSED |
| M2-D5 | **Pre-tokenization:** Metaspace (whitespace/word-boundary split, boundaries marked with U+2581) | Chosen after candidate comparison: char-level BPE compresses Bangla ~3.6× better than byte-level. | DECIDED 2026-11-29 |
| M2-D6 | **Byte fallback:** OFF (metaspace has no byte fallback in `tokenizers`); freeze gate = unk-rate audit on held-out eval text must be 0 | Original ON decision revised: byte-level BPE fertility was 4.53 tokens/word vs metaspace 1.27. Unk audit on boolq_bn/commonsenseqa_bn/piqa_bn = 0.0 after newline normalization. | DECIDED 2026-11-29 |
| M2-D7 | **Special tokens:** `<pad>=0, <bos>=1, <eos>=2, <unk>=3` (final IDs confirmed at train time) | Minimal, standard. We only add more if a real need appears. | PROPOSED |
| M2-D8 | **Tokenizer pilot:** train 2 candidates (byte-level BPE; metaspace char-level BPE) on same 100k-doc sample, compare fertility, pick one | Done 2026-11-29: metaspace won (1.27 vs 4.53 tokens/word, both round-trip 1.0). | DECIDED 2026-11-29 |
| M2-D9 | **Freeze artifact:** `data/processed/tokenizer/` contains tokenizer JSON, config JSON, hash, training sample manifest, fertility report | Done 2026-11-29: metaspace 32k frozen; config records texts_hash, audit_texts_hash, unk_rate=0.0, fertility. | DECIDED 2026-11-29 |
| M2-D10 | **Packing:** document-aware packed sequences for training; never cross document boundaries inside attention without an explicit mask/EOS boundary rule. Initial implementation: pack full docs separated by `<eos>`, cut at `seq_len`, carry no partial doc across split boundaries in a leaky way | Simple, avoids cross-doc leakage; exact mask behavior gets T7 later. | PROPOSED |
| M2-D11 | **Split ratios:** by document count/tokens target roughly 98% train / 1% val / 1% test, but final decision uses absolute token counts after measurement | Percentages alone are misleading; we need enough val/test tokens for stable loss. | PROPOSED |
| M2-D12 | **Dedup:** exact doc-hash dedup first; MinHash near-dedup second with recorded params; conservative threshold, audit sample before full apply | Exact dedup is cheap/safe; MinHash params need measurement (Q-26 still open). | PROPOSED |

**I am not silently locking these.** They are the default plan I'll implement unless you redirect me.

---

## 4. M2 work packages

### WP1 — Manifest & download plumbing (no big download yet)

**Purpose:** make data acquisition deterministic and subset-only.

**Files/scripts to add:**
- `src/data/download.py` — HF dataset/dump download helpers, subset pinning, revision/date recording.
- `scripts/download_data.py` — CLI: reads manifest/config, downloads only selected subsets, writes checksums and a local download log.
- `configs/data/` — small YAML/JSON configs for dataset subsets (not the data itself).

**Run commands (when implemented):**
```powershell
cd "H:\New folder\BN_blocksp"

# Dry run: show what would be downloaded, no network writes except maybe metadata
.\.venv\Scripts\python.exe scripts\download_data.py --dry-run

# Download only eval sets first (small, safe)
.\.venv\Scripts\python.exe scripts\download_data.py --subset eval

# Download Bangla pretraining subset (after manifest pinned)
.\.venv\Scripts\python.exe scripts\download_data.py --subset bangla_pretrain

# Download English control subsample (matched, small)
.\.venv\Scripts\python.exe scripts\download_data.py --subset english_control
```

**Safety checks:**
- refuse full C4 `en` / full multilingual IndicCorp;
- log exact HF revision/commit, download date, file sizes, SHA-256;
- write to `data/raw/...`; never stage raw data in git.

**Acceptance:** dry-run works; small eval download works; manifest updated with revision/date/checksum.

### WP2 — Cleaning & normalization

**Purpose:** produce clean Bangla/English text with auditable rules.

**Files:**
- `src/data/clean.py` — NFC, whitespace cleanup, script filter, boilerplate removal, length/doc filters, language-tag checks where available.
- `scripts/preprocess.py` (or split into smaller scripts) — orchestrates clean/segment/dedup/split.

**Run commands (when implemented):**
```powershell
# Clean a small sample first
.\.venv\Scripts\python.exe scripts\preprocess.py --stage clean --limit-docs 1000

# Full clean (after sample audit)
.\.venv\Scripts\python.exe scripts\preprocess.py --stage clean
```

**Audit artifact:** `data/processed/audits/clean_sample.jsonl` with before/after examples.

### WP3 — Bangla sentence segmentation

**Purpose:** Q1 depends on sentence boundaries. Bad segmentation poisons the aligned arm.

**Files:**
- `src/data/segment.py` — danda-aware rules (`।`, `?`, `!`, quotes/brackets handling), plus optional BNLP/tool pass; preserve offsets.

**Run commands (when implemented):**
```powershell
# Segment a sample for manual audit
.\.venv\Scripts\python.exe scripts\preprocess.py --stage segment --audit-sample 200

# Full segmentation
.\.venv\Scripts\python.exe scripts\preprocess.py --stage segment
```

**Gate:** manual audit of ~200 sentences before freeze. Record error rate and failure types in an audit note.

### WP4 — Dedup & contamination guards

**Purpose:** prevent leakage/memorization and reduce wasted training tokens.

**Files:**
- `src/data/dedup.py` — exact hash dedup, MinHash near-dedup, cross-split checks.
- contamination scan hooks for eval/benchmark sources.

**Run commands (when implemented):**
```powershell
.\.venv\Scripts\python.exe scripts\preprocess.py --stage dedup --dry-run
.\.venv\Scripts\python.exe scripts\preprocess.py --stage dedup
.\.venv\Scripts\python.exe scripts\preprocess.py --stage contamination-scan
```

**Audit artifact:** duplicate-rate report, near-dup examples, contamination report.

### WP5 — Document split & long-doc pool

**Purpose:** clean train/val/test separation and long-context eval material.

**Files:**
- `src/data/split.py` — document-based split, deterministic seed, no doc leakage.

**Run commands (when implemented):**
```powershell
.\.venv\Scripts\python.exe scripts\preprocess.py --stage split --seed 0
```

**Acceptance:** no `doc_id` in two splits; split manifest has counts/tokens/hashes; long-doc pool (>=32K tokens) identified and reported.

### WP6 — Tokenizer pilot & freeze (T10)

**Purpose:** pick and freeze the tokenizer before any tokenized training corpus is finalized.

**Files:**
- `src/data/tokenizer.py` — train/load tokenizer, encode/decode helpers, fertility measurement.
- `scripts/train_tokenizer.py` (new) — train candidate(s), run round-trip/fertility audit, emit report.
- `tests/test_tokenizer.py` — replace placeholder with real T10 tests.

**Run commands (when implemented):**
```powershell
# Train candidate A on a small sample (fast pilot)
.\.venv\Scripts\python.exe scripts\train_tokenizer.py --candidate a --sample-docs 200000

# Train candidate B
.\.venv\Scripts\python.exe scripts\train_tokenizer.py --candidate b --sample-docs 200000

# Compare fertility reports
.\.venv\Scripts\python.exe scripts\train_tokenizer.py --compare

# Freeze chosen tokenizer
.\.venv\Scripts\python.exe scripts\train_tokenizer.py --freeze --candidate a
```

**T10 tests (pytest):**
```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_tokenizer.py -v
```

**Acceptance:** round-trip passes on normalized text; special tokens behave; fertility reported for Bangla/English/sample splits; frozen hash recorded.

### WP7 — Tokenize, pack, and final manifest

**Purpose:** turn frozen text splits into training-ready contiguous files.

**Files:**
- `src/data/pack.py` (new) or extend preprocess — tokenize docs, append `<eos>`, pack to seq length, write `.bin`/`.npy`/`.parquet` shards + index.
- `scripts/preprocess.py --stage pack`

**Run commands (when implemented):**
```powershell
.\.venv\Scripts\python.exe scripts\preprocess.py --stage pack --seq-len 8192 --tokenizer data/processed/tokenizer
```

**Acceptance:** deterministic output, manifest with shard hashes/counts/token totals, no split leakage.

---

## 5. Test / gate map for M2

| Gate | What it checks | Where | When |
|---|---|---|---|
| T10 | Tokenizer round-trip, special tokens, fertility report generated | `tests/test_tokenizer.py` | before tokenizer freeze |
| T11 | No doc/split leakage; near-dup checks across splits | `tests/test_split_leakage.py` (new) | before training on data |
| T8 data audit | Aligned-block invariants on real segmented text | extend `tests/test_blocks.py` or add data audit test | before Q1 data freeze |
| T7 (later) | Padding/packing mask correctness in training batches | training integration | before M6 |
| T12 (later) | Benchmark decontamination | M5 | before benchmark release/use |

I’ll also add small unit tests for cleaning/segmentation edge cases (danda, quotes, abbreviations, numbers) as we implement them — cheap regression protection.

---

## 6. Proposed directory outputs (all gitignored except small manifests/reports we choose to track)

```text
data/
  raw/                          # gitignored
    indiccorp/
    vacaspati/
    c4_en_subsample/
    eval/
  processed/                    # gitignored (large), small reports may be tracked selectively
    clean/
    segmented/
    dedup/
    splits/
    tokenizer/                  # tokenizer json/config/hash/fertility report (small, can track)
    packed/
  manifest.md                   # tracked
  README.md                     # tracked

configs/
  data/                         # tracked (small configs)
  tokenizer/                    # tracked
  training/                     # tracked

docs/
  19-m2-data-tokenizer-plan.md  # this plan
  (later) 20-tokenizer-report.md
  (later) 21-data-audit-report.md
```

**Rule:** if a file is big or reproducible from raw+code, keep it out of Git. If it's a small report/manifest/hash that explains what happened, track it.

---

## 7. Execution order (recommended)

1. **Plan review** (this doc) — you approve/adjust decisions M2-D1..D12.
2. **WP1 minimal download plumbing** — start with eval sets / tiny dry-run support; no massive downloads.
3. **WP6 tokenizer pilot on a small local/sample corpus** — can start before full corpus download by using a small streamed sample; produces T10 and fertility evidence.
4. **WP2–WP5 cleaning/segmentation/dedup/split** — on real Bangla subset once download is pinned.
5. **WP7 packing + manifests** — only after tokenizer freeze and split freeze.
6. **M2 freeze report** — hashes, counts, fertility, audits, open risks.

I’m deliberately putting tokenizer pilot early because it de-risks Q-33/D-55’s vocab assumption before we spend time downloading/packing huge data.

---

## 8. Compute / disk / safety notes

- **Home PC (H:, ~110 GB free):** enough for pinned subsets, not for full C4/multilingual dumps. We will pin subset sizes in configs before downloading.
- **No full C4 download.** Ever. The script must hard-refuse it unless an explicit `--i-know-what-im-doing-full-corpus` flag is passed (and we won't use it).
- **VĀCASPATI is gated:** needs HF token in `.env` (gitignored) or `huggingface-cli login`. Never commit tokens.
- **Network/downloads:** only when you ask me to run them; I'll report size before starting large pulls.
- **Push discipline:** after each WP checkpoint (code + tests + docs), I’ll tell you what changed and propose a commit/push.

---

## 9. Risks / things to watch

| Risk | Impact | Mitigation |
|---|---|---|
| Bad Bangla sentence segmentation | Q1 confounded | 200-sentence manual audit, failure taxonomy, rule fixes before freeze |
| Tokenizer fertility too high | 8K context becomes linguistically short | measure early in pilot; compare candidates; report tokens/word and chars/token |
| Vocab mismatch with D-55 | param counts shift | freeze tokenizer first, then record actual config hash/param count |
| Dedup too aggressive / too weak | lose data or leak data | exact first, conservative MinHash, audit samples, record params |
| C4 subset not matched well | Q3 comparison noisy | pin matching rule (token count/domain/date/length) in manifest |
| Download size surprise | disk fills up | dry-run size estimate, subset caps, no full corpora |

---

## 10. What I need from you

No blocking input before I start WP1/WP6 planning in code — I can draft the implementation. I **do** need you to review these proposed decisions:

1. **M2-D1..D12 above** — especially tokenizer library/BPE/32K/byte-fallback/special tokens/pilot approach.
2. **Download timing:** do you want me to start with *code + tiny eval-set download plumbing* first, or *tokenizer pilot on a small streamed sample* first? (I recommend tokenizer pilot early, but either is reasonable.)
3. **HF auth:** VĀCASPATI needs HF login/token on the machine that downloads it. If/when we get there, confirm you're comfortable doing `huggingface-cli login` locally (token stays in your env, not in git).

If you say “looks good, proceed”, I’ll start with WP1 scaffolding + WP6 tokenizer pilot design, and I’ll keep every script runnable with explicit commands. I'll also tell you before any large download.