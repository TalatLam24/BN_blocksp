"""T11: no document leaks between train/val/test split files."""

from __future__ import annotations

import json

from src.data.split import split_documents, write_split_files


def _read_doc_ids(path):
    ids = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        line = line.strip()
        if line:
            ids.append(json.loads(line)["doc_id"])
    return ids


def test_split_files_are_disjoint_and_complete(tmp_path):
    docs = [(f"doc-{i}", f"text {i}") for i in range(200)]
    assignment = split_documents([d for d, _ in docs], seed=0)
    counts = write_split_files(docs, assignment, tmp_path)

    train_ids = _read_doc_ids(tmp_path / "train.jsonl")
    val_ids = _read_doc_ids(tmp_path / "val.jsonl")
    test_ids = _read_doc_ids(tmp_path / "test.jsonl")

    assert len(train_ids) == counts["train"]
    assert len(val_ids) == counts["val"]
    assert len(test_ids) == counts["test"]

    # No doc in two splits, every doc in exactly one.
    assert set(train_ids) & set(val_ids) == set()
    assert set(val_ids) & set(test_ids) == set()
    assert set(train_ids) & set(test_ids) == set()
    assert set(train_ids + val_ids + test_ids) == {d for d, _ in docs}
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(docs)


def test_split_files_do_not_duplicate_within_a_split(tmp_path):
    docs = [(f"doc-{i}", f"text {i}") for i in range(100)]
    assignment = split_documents([d for d, _ in docs], seed=1)
    write_split_files(docs, assignment, tmp_path)

    train_ids = _read_doc_ids(tmp_path / "train.jsonl")
    assert len(train_ids) == len(set(train_ids))
