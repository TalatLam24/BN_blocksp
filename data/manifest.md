# Data Manifest

**Status:** FINAL dataset set approved 2026-11-28 (D-56). Download is not yet performed.

Every dataset actually used must be recorded here with its exact source, license, access status, and role. Add the `downloaded_revision` and `checksum` once you download.

## Pretraining (Bangla)

| Field | IndicCorp v2 `ben_Beng` | VĀCASPATI |
|---|---|---|
| Source URL | `https://huggingface.co/datasets/ai4bharat/IndicCorpV2` | `https://huggingface.co/datasets/Vacaspati/Vacaspati` |
| Subset/config | config `indiccorp_v2`, split `ben_Beng` | (default) |
| License | CC-0 (README statement) | MIT |
| Access | public, not gated | gated `auto` — access granted 2026-11-28 |
| Role | primary pretraining | long-document complement |
| Approx size | ~2.06 GB parquet | ~0.99 GB |
| Downloaded revision | TBD | TBD |
| Checksum | TBD | TBD |

## English control (Q3)

| Field | C4 `en` subsample |
|---|---|
| Source URL | `https://huggingface.co/datasets/allenai/c4` |
| Subset/config | `en` — matched **subsample only** (never full) |
| License | ODC-BY |
| Access | public |
| Role | matched English control |
| Approx size | a few GB (pin exact count) |
| Downloaded revision | TBD |
| Checksum | TBD |

## Short-context evaluation

| Dataset | License | Role | Status |
|---|---|---|---|
| `hishab/boolq_bn` | MIT | eval | KEEP |
| `hishab/commonsenseqa-bn` | MIT | eval | KEEP |
| `hishab/piqa-bn` | MIT | eval | KEEP |
| `hishab/openbookqa-bn` | unknown | — | **DROP until license clarified** |

## Benchmark / long-context sources

| Dataset | License | Role | Status |
|---|---|---|---|
| Bangla Wikipedia (official dump) | CC BY-SA + GFDL | RULER-Bn haystack | KEEP (subset, record dump date) |
| English Wikipedia (official dump) | CC BY-SA + GFDL | Q3 forensics | KEEP (subset, record dump date) |
| Banglapedia | not confirmed | — | **DO NOT INCLUDE until terms verified** |
| bnContextQA | no license file | cite-only anchor | **do not reuse data** |

## Disk budget reminder

Home `H:` ≈ 110 GB free; lab ≈ 400 GB free. Both are sufficient because the actual downloads are the small subsets above, not the whole corpora.
