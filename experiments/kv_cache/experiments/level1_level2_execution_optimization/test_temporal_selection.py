import numpy as np

from experiments.kv_cache.experiments.level1_level2_execution_optimization.temporal_selection import (
    budget_matched_refresh, nested_removal_order, rank_normalize,
)


def test_alpha_one_reproduces_original_unique_attention_budget():
    semantic = np.zeros(256, bool); semantic[[0, 1, 2]] = True
    grip = np.zeros(256, bool); grip[[2, 3]] = True
    due = np.zeros(256, bool); due[[4, 5]] = True
    attention = np.zeros(256, bool); attention[[6, 7, 8, 4]] = True
    rel = np.arange(256, dtype=np.float32)
    drift = rel[::-1].copy()
    result = budget_matched_refresh(semantic, grip, due, attention, rel, drift, 1.0)
    expected = attention & ~(semantic | grip | due)
    assert np.array_equal(result["optional"], expected)
    assert result["budget"] == 3
    assert result["fresh"].sum() == (semantic | grip | due | expected).sum()


def test_all_alphas_keep_mandatory_set_and_exact_budget():
    semantic = np.zeros(256, bool); semantic[:20] = True
    grip = np.zeros(256, bool); grip[10:25] = True
    due = np.zeros(256, bool); due[30:40] = True
    attention = np.zeros(256, bool); attention[50:80] = True
    relevance = np.linspace(0, 1, 256, dtype=np.float32)
    drift = relevance[::-1].copy()
    for alpha in (1.0, .75, .5, .25, 0.0):
        result = budget_matched_refresh(semantic, grip, due, attention, relevance, drift, alpha)
        assert np.all(result["fresh"][semantic | grip | due])
        assert int(result["optional"].sum()) == 30
        assert not np.any(result["optional"] & (semantic | grip | due))
        assert np.array_equal(result["fresh"] | result["reused"], np.ones(256, bool))


def test_temporal_order_removes_stable_patches_first_and_sets_are_nested():
    eligible = np.zeros(256, bool); eligible[:8] = True
    relevance = np.arange(256, dtype=np.float32)
    drift = relevance[::-1].copy()
    drift_order = nested_removal_order(eligible, relevance, drift, kind="drift_only")
    assert list(drift_order) == [7, 6, 5, 4, 3, 2, 1, 0]
    attention_order = nested_removal_order(eligible, relevance, drift, kind="attention_only")
    assert list(attention_order) == [0, 1, 2, 3, 4, 5, 6, 7]
    combined = nested_removal_order(eligible, relevance, drift, kind="combined", alpha=.5)
    assert len(combined) == 8 and set(combined) == set(np.flatnonzero(eligible))


def test_rank_normalization_is_bounded_and_ignores_ineligible_scores():
    values = np.arange(256, dtype=np.float32)
    eligible = np.zeros(256, bool); eligible[[2, 7, 9]] = True
    ranks = rank_normalize(values, eligible)
    assert np.allclose(ranks[[2, 7, 9]], [0.0, .5, 1.0])
    assert not ranks[~eligible].any()
