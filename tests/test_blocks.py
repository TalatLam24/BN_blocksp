"""T8/T9: aligned-block and ruler-cut invariants, plus exact parameter counts."""

from __future__ import annotations

from src.model.blocks import aligned_blocks, ruler_cut
from src.model.config import ModelConfig
from src.model.transformer import Transformer


def test_ruler_blocks_are_exact_except_final():
    blocks = ruler_cut(seq_len=2050, block_size=512)
    assert [e - s for s, e in blocks] == [512, 512, 512, 512, 2]
    # Concatenation reproduces every token position exactly once.
    tokens = []
    for s, e in blocks:
        tokens.extend(range(s, e))
    assert tokens == list(range(2050))


def test_aligned_blocks_preserve_order_and_total():
    sentences = [300] * 10  # packs into 600-token blocks within [410, 614]
    ranges, oversized = aligned_blocks(sentences, target=512, min_size=410, max_size=614)

    assert not any(oversized)
    sizes = [e - s for s, e in ranges]
    assert all(410 <= sz <= 614 for sz in sizes), sizes
    assert sum(sizes) == 3000
    # Ranges are contiguous and ordered.
    assert ranges[0][0] == 0
    for (s0, e0), (s1, _) in zip(ranges, ranges[1:]):
        assert e0 == s1
    assert ranges[-1][1] == 3000


def test_aligned_blocks_flag_oversized_sentence():
    sentences = [100, 700, 100]
    ranges, oversized = aligned_blocks(sentences, target=512, min_size=410, max_size=614)
    assert oversized == [False, True, False]
    sizes = [e - s for s, e in ranges]
    assert sizes == [100, 700, 100]


def test_parameter_counts_match_decided_config():
    assert ModelConfig.m30().param_count() == 32119296
    assert ModelConfig.m125().param_count() == 123688704

    # Instantiating the model must reproduce the formula exactly.
    for cfg in (ModelConfig.m30(), ModelConfig.m125()):
        model = Transformer(cfg)
        assert model.num_params() == cfg.param_count()
