"""WP4: exact + MinHash dedup."""

from __future__ import annotations

from src.data.dedup import dedup_documents, jaccard_estimate, minhash_signature


def test_exact_dedup_removes_duplicate_texts():
    docs = [("a", "আমি বাংলা ভালোবাসি।"), ("b", "আমি বাংলা ভালোবাসি।"), ("c", "অন্য একটি বাক্য।")]
    kept, stats = dedup_documents(docs, method="exact")
    assert [doc_id for doc_id, _ in kept] == ["a", "c"]
    assert stats["exact_dupes"] == 1
    assert stats["kept"] == 2


def test_minhash_identical_text_has_jaccard_one():
    sig_a = minhash_signature("আমি বাংলা ভালোবাসি।")
    sig_b = minhash_signature("আমি বাংলা ভালোবাসি।")
    assert jaccard_estimate(sig_a, sig_b) == 1.0


def test_minhash_dedup_removes_near_duplicates():
    docs = [
        ("a", "আমি বাংলা ভাষা ভালোবাসি।"),
        ("b", "আমি বাংলা ভাষা ভালোবাসি!"),
        ("c", "সম্পূর্ণ ভিন্ন একটি ইংরেজি line এখানে।"),
    ]
    kept, stats = dedup_documents(docs, method="minhash", near_dup_threshold=0.8)
    assert stats["near_dupes"] >= 1
    assert len(kept) == 2
