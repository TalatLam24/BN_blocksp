"""WP1: dataset spec loading and checksum helpers."""

from __future__ import annotations

from pathlib import Path

from src.data.download import DatasetSpec, load_specs


def test_load_specs_has_expected_groups():
    groups = load_specs("configs/data/datasets.json")
    assert set(groups) == {"eval", "bangla_pretrain", "long_docs", "english_control"}
    assert len(groups["eval"]) == 3
    assert groups["bangla_pretrain"][0].config == "indiccorp_v2"
    assert groups["bangla_pretrain"][0].split == "ben_Beng"


def test_dataset_spec_from_dict_applies_defaults():
    spec = DatasetSpec.from_dict(
        {"key": "x", "repo": "a/b", "config": None, "split": "train", "role": "r", "license": "MIT"}
    )
    assert spec.max_rows is None
    assert spec.notes == ""
    assert spec.key == "x"
