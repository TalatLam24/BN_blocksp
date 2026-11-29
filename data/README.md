# Data Directory

Datasets live here. **Nothing in this directory (except `README.md` and `manifest.md`) is committed to Git.**

## Layout

- `raw/` — downloaded unchanged, one subfolder per source.
- `processed/` — cleaned, deduplicated, tokenized, document-split, and packed into contiguous files.

## The manifest

`manifest.md` is the source of truth for exactly what to download: source URL, revision/commit, split, license, and intended role. Every dataset decision is also documented in `../docs/05-datasets.md`.

## Downloading

Run the deterministic downloader from the repo root:

```powershell
python scripts\download_data.py
```

It reads `manifest.md` and downloads only the pinned subsets — never full corpora. This is how the home and lab PCs stay consistent without committing large files.

## Rules

- Never download full C4 `en` (~326 GB) or full multilingual IndicCorp (~301 GB). Pin the `ben_Beng` split and a matched English subsample.
- Pre-tokenize and pack into a few large contiguous files (`.bin`/`.parquet`) for the HDD.
- Record a checksum and the exact download date/revision for every dataset you actually use.
