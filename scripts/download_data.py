"""Subset-only dataset downloader.

Default mode is a dry-run (metadata only, no row data). To actually download,
pass --download. This protects against accidental full-corpus pulls.

On Windows PowerShell, set UTF-8 mode before running (datasets needs it):
    $env:PYTHONUTF8='1'

Usage:
    # Dry-run: show metadata/splits/sizes for the eval subsets
    $env:PYTHONUTF8='1'
    .\\.venv\\Scripts\\python.exe scripts\\download_data.py --subset eval

    # Actual download of a small subset
    .\\.venv\\Scripts\\python.exe scripts\\download_data.py --subset eval --download

    # Bangla pretraining subset (dry-run first, then download)
    .\\.venv\\Scripts\\python.exe scripts\\download_data.py --subset bangla_pretrain
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.download import download_hf_subset, dry_run, load_specs


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", required=True, help="which group in configs/data/datasets.json to process")
    parser.add_argument("--config", default="configs/data/datasets.json", help="path to dataset spec JSON")
    parser.add_argument("--download", action="store_true", help="actually download rows (default is dry-run)")
    parser.add_argument("--max-rows", type=int, default=None, help="override per-spec row cap")
    parser.add_argument("--output-dir", default="data/raw", help="output directory for downloads")
    parser.add_argument("--token-env", default="HF_TOKEN", help="environment variable holding the HF token")
    args = parser.parse_args()

    groups = load_specs(args.config)
    specs = groups.get(args.subset, [])
    if not specs:
        available = ", ".join(groups)
        parser.error(f"unknown subset '{args.subset}'. Available: {available}")

    if args.max_rows is not None:
        for spec in specs:
            spec.max_rows = args.max_rows

    token = os.environ.get(args.token_env)

    if not args.download:
        print(f"DRY RUN subset={args.subset} ({len(specs)} spec(s))\n")
        for entry in dry_run(specs, token=token):
            print(f"key={entry['key']}")
            print(f"  repo={entry['repo']} config={entry['config']}")
            print(f"  configured_split={entry['configured_split']} available_splits={entry['available_splits']}")
            print(f"  role={entry['role']}")
            print(f"  license_spec={entry['license_spec']} license_card={entry['license_card']}")
            print(
                f"  gated={entry['gated']} "
                f"repo_total_gib={entry['repo_total_gib']} "
                f"config_download_gib={entry['config_download_gib']} "
                f"config_dataset_gib={entry['config_dataset_gib']} "
                f"max_rows={entry['max_rows']}"
            )
            print()
        return

    print(f"DOWNLOAD subset={args.subset} ({len(specs)} spec(s))")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for spec in specs:
        print(f"downloading {spec.key} -> {out_dir / spec.key}")
        result = download_hf_subset(spec, out_dir, token=token)
        results.append(result)

    log_path = out_dir / "download_log.json"
    log_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote download log -> {log_path}")


if __name__ == "__main__":
    main()
