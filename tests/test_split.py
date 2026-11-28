"""WP4/T11: document split invariants and no leakage."""

from __future__ import annotations

from src.data.split import assert_no_leakage, split_documents


def test_every_doc_assigned_exactly_one_split():
    doc_ids = [f"doc-{i}" for i in range(100)]
    assignment = split_documents(doc_ids, seed=0)
    assert set(assignment) == set(doc_ids)
    assert set(assignment.values()) <= {"train", "val", "test"}
    assert assert_no_leakage(assignment)


def test_large_sample_covers_all_three_splits():
    doc_ids = [f"doc-{i}" for i in range(1000)]
    assignment = split_documents(doc_ids, seed=0, val_frac=0.1, test_frac=0.1)
    assert set(assignment.values()) == {"train", "val", "test"}


def test_split_is_deterministic_across_calls():
    doc_ids = [f"doc-{i}" for i in range(50)]
    assert split_documents(doc_ids, seed=7) == split_documents(doc_ids, seed=7)


def test_different_seed_changes_some_assignments():
    doc_ids = [f"doc-{i}" for i in range(50)]
    a = split_documents(doc_ids, seed=0)
    b = split_documents(doc_ids, seed=1)
    assert a != b
