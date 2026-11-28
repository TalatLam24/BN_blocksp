# Dataset Decision Record

**Status:** FINAL (approved by the student 2026-11-28). Not supervisor-approved, but the project's dataset selection is now frozen.
**Companions:** `04-experimental-design.md` §3 · `09-decisions-log.md` D-22 to D-26, D-35, D-56, D-57 · `14-compute-and-hardware.md` (disk budget)

---

## 1. Verification scope

What was verified: **publicly visible metadata** from Hugging Face pages/APIs and GitHub repositories — access status, license/terms shown, size, configs/splits, format, and visible version/date.

What was **not** verified: full-file downloads, local checksums, full-scale content quality, PII/toxicity/leakage audits, or legal clearance where a license is unclear.

---

## 2. Final decisions by role

### Pretraining (Bangla)

| Dataset | Decision | License / access | Public-size evidence | Notes |
|---|---|---|---|---|
| **IndicCorp v2 `ben_Beng`** | ✅ KEEP (primary) | CC-0 (README statement); public, not gated | ~2.06 GB parquet, ~29.6M rows estimated | Save the README/CC-0 statement you already found, plus HF revision/date. |
| **VĀCASPATI** | ✅ KEEP (long-document complement) | MIT on card; **gated `auto`** — **access granted 2026-11-28** | ~0.99 GB | Record acceptance date, HF account, terms shown, revision at download. |
| OSCAR / mC4 Bengali | ❌ AVOID for core | — | — | Noisy web duplication would confound the controlled ablation (D-25). |

### English control (Q3)

| Dataset | Decision | License / access | Notes |
|---|---|---|---|
| **C4 `en`** | ✅ KEEP (matched **subsample**, never full) | ODC-BY | Full `en` is ~326 GB — do **not** download it. Pin a matched token-count subsample and record attribution. |
| SlimPajama-627B (original + reupload) | ❌ DROP | license unclear; original page not publicly accessible in checks | Reupload has no clear license; original Cerebras source returned 401/404. Replace with C4-en. |
| FineWeb-Edu | Optional alternative | ODC-BY | Clear license if you prefer it over C4-en; pick one and document it. |

### Short-context evaluation (sanity suite)

| Dataset | Decision | License | Notes |
|---|---|---|---|
| **hishab/boolq_bn** | ✅ KEEP | MIT | 1,976 rows; parquet; arXiv:2502.11187. |
| **hishab/commonsenseqa-bn** | ✅ KEEP | MIT | 10,962 rows; parquet. |
| **hishab/piqa-bn** | ✅ KEEP | MIT | 17,177 rows; JSON. |
| **hishab/openbookqa-bn** | ❌ DROP (until clarified) | **license: unknown** on HF | The GitHub repo you found (verbex-ai/lm-evaluation-harness) is an MIT **evaluation framework**, not a dataset license. |

### Long-context / benchmark sources

| Dataset | Decision | License / access | Notes |
|---|---|---|---|
| **Bangla Wikipedia + English Wikipedia** | ✅ KEEP for RULER-Bn haystack/Q3 | CC BY-SA + GFDL | Use official dumps; record dump date and attribution; use small subsets. |
| **Banglapedia** | ❌ DO NOT INCLUDE until terms verified | not confirmed | No clear reusable license found. |
| **bnContextQA** | ⚠️ CITE-ONLY anchor | no LICENSE file visible | Use as prior-work comparison; do **not** copy/reuse/redistribute data without written permission. |

---

## 3. Data-manifest rule

Every dataset actually used must be recorded in `data/manifest.md` with:

- exact source URL and (for HF) revision/commit SHA or download date,
- exact subset/config/split,
- license/terms as shown,
- access status (public / gated-accepted / not used),
- intended role (pretrain / eval / benchmark haystack / forensics),
- the subset size actually downloaded.

Large files are **never** committed to Git. They are downloaded on each PC via `scripts/download_data.py` following `data/manifest.md`.

## 4. Disk budget reminder

The numbers that look large are whole-corpus sizes. Actual needs:

- IndicCorp `ben_Beng` ≈ 2.06 GB
- VĀCASPATI ≈ 0.99 GB
- C4 English subsample ≈ a few GB (not 326 GB)
- eval sets < 100 MB
- Wikipedia haystacks = small subsets

Home PC (110 GB free) and lab PC (400 GB free) are both sufficient as long as the download script pins subsets, never full corpora. See `14-compute-and-hardware.md`.
