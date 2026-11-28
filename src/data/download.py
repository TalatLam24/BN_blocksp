"""Subset-only dataset download helpers.

The two rules that matter here:
1. Never download full C4 ``en`` (~326 GB) or full multilingual IndicCorp.
2. Record revision, date, file size, and checksum for every real download.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import datasets
from huggingface_hub import HfApi


@dataclass
class DatasetSpec:
    key: str
    repo: str
    config: str | None
    split: str | None
    role: str
    license: str
    max_rows: int | None = None
    notes: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "DatasetSpec":
        return cls(**d)


def load_specs(path: str | Path) -> dict[str, list[DatasetSpec]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {group: [DatasetSpec.from_dict(s) for s in specs] for group, specs in data.items()}


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_filename(s: str) -> str:
    return s.replace("/", "__").replace("\\", "__").replace(":", "_")


def repo_info(repo: str, token: str | None = None) -> dict[str, Any]:
    """Fetch metadata (gated, license, total sibling size) without downloading data."""
    api = HfApi()
    info = api.dataset_info(repo, token=token, files_metadata=True)
    total_bytes = sum(s.size or 0 for s in info.siblings)
    return {
        "repo": repo,
        "gated": bool(info.gated),
        "license": (info.card_data or {}).get("license"),
        "total_bytes": total_bytes,
    }


def list_splits(repo: str, config: str | None, token: str | None = None) -> list[str]:
    """Fetch split names from the dataset card (no row data downloaded)."""
    return datasets.get_dataset_split_names(repo, config, token=token)


def config_size(repo: str, config: str | None, token: str | None = None) -> dict[str, int | None]:
    """Best-effort per-config download/dataset size, without downloading rows."""
    try:
        info = datasets.get_dataset_config_info(repo, config, token=token)
        return {
            "download_size": getattr(info, "download_size", None),
            "dataset_size": getattr(info, "dataset_size", None),
        }
    except Exception:
        return {"download_size": None, "dataset_size": None}


def dry_run(specs: Iterable[DatasetSpec], token: str | None = None) -> list[dict[str, Any]]:
    report = []
    for spec in specs:
        info = repo_info(spec.repo, token=token)
        sizes = config_size(spec.repo, spec.config, token=token)
        try:
            splits = list_splits(spec.repo, spec.config, token=token)
        except Exception as exc:  # metadata is best-effort; do not block a dry-run
            splits = [f"<split listing failed: {exc}>"]

        repo_total_gib = round(info["total_bytes"] / (1024**3), 2) if info["total_bytes"] else 0.0
        download_gib = round(sizes["download_size"] / (1024**3), 2) if sizes["download_size"] else None
        dataset_gib = round(sizes["dataset_size"] / (1024**3), 2) if sizes["dataset_size"] else None

        entry = {
            "key": spec.key,
            "repo": spec.repo,
            "config": spec.config,
            "configured_split": spec.split,
            "available_splits": splits,
            "role": spec.role,
            "license_spec": spec.license,
            "license_card": info["license"],
            "gated": info["gated"],
            "repo_total_gib": repo_total_gib,
            "config_download_gib": download_gib,
            "config_dataset_gib": dataset_gib,
            "max_rows": spec.max_rows,
        }
        report.append(entry)
    return report


def download_hf_subset(
    spec: DatasetSpec,
    output_dir: str | Path,
    token: str | None = None,
) -> dict[str, Any]:
    """Stream a single split to JSONL and record a checksum.

    This is intentionally simple: one split per call, capped by ``max_rows``.
    """
    if not spec.split:
        raise ValueError(f"{spec.key}: a concrete split is required for download")

    out_dir = Path(output_dir) / _safe_filename(spec.key)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "data.jsonl"

    ds = datasets.load_dataset(
        spec.repo,
        name=spec.config,
        split=spec.split,
        streaming=True,
        token=token,
    )

    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for example in ds:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
            count += 1
            if spec.max_rows is not None and count >= spec.max_rows:
                break

    return {
        "key": spec.key,
        "repo": spec.repo,
        "config": spec.config,
        "split": spec.split,
        "rows_written": count,
        "output_file": str(out_path),
        "sha256": _sha256(out_path),
        "downloaded_at": _now_utc(),
    }
