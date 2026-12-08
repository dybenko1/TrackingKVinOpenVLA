"""CPU-only invariant tests for rectangular attention and nested pruning."""
import numpy as np
import torch

from experiments.kv_cache.experiments.level1_level2_execution_optimization.hidden_state_skip import (
    active_attention_relevance,
    NestedHiddenStateSchedule,
    make_rectangular_causal_mask,
    RectangularCausalMaskCache,
)


def test_rectangular_mask_uses_absolute_query_positions():
    active = torch.tensor([0, 2, 5])
    mask = make_rectangular_causal_mask(None, active, 6, dtype=torch.float32, device=torch.device("cpu"))
    allowed = mask[0, 0] == 0
    expected = torch.tensor([
        [True, False, False, False, False, False],
        [True, True, True, False, False, False],
        [True, True, True, True, True, True],
    ])
    assert torch.equal(allowed, expected)


def test_rectangular_mask_respects_integer_key_padding_mask():
    active = torch.tensor([0, 2, 4])
    padding = torch.tensor([[1, 1, 0, 1, 1]], dtype=torch.long)
    mask = make_rectangular_causal_mask(padding, active, 5, dtype=torch.float32, device=torch.device("cpu"))
    allowed = mask[0, 0] == 0
    expected = torch.tensor([
        [True, False, False, False, False],
        [True, True, False, False, False],
        [True, True, False, True, True],
    ])
    assert torch.equal(allowed, expected)


def test_rectangular_mask_respects_boolean_and_additive_padding_masks():
    active = torch.tensor([1, 3])
    kwargs = {"dtype": torch.float32, "device": torch.device("cpu")}

    boolean_keep = torch.tensor([[True, True, False, True]])
    bool_mask = make_rectangular_causal_mask(boolean_keep, active, 4, **kwargs)
    bool_allowed = bool_mask[0, 0] == 0
    assert torch.equal(bool_allowed, torch.tensor([
        [True, True, False, False],
        [True, True, False, True],
    ]))

    # A floating mask outside [0, 1] is interpreted as additive bias.
    additive = torch.tensor([[0.0, 0.0, -torch.inf, 0.0]])
    additive_mask = make_rectangular_causal_mask(additive, active, 4, **kwargs)
    min_value = torch.finfo(torch.float32).min
    expected_additive = torch.tensor([
        [0.0, 0.0, min_value, min_value],
        [0.0, 0.0, -torch.inf, 0.0],
    ])
    assert torch.equal(additive_mask[0, 0], expected_additive)


def test_rectangular_mask_respects_boolean_broadcast_and_full_masks():
    active = torch.tensor([0, 2, 3])
    kwargs = {"dtype": torch.float32, "device": torch.device("cpu")}
    broadcast = torch.tensor([[[[True, False, True, True]]]])
    got = make_rectangular_causal_mask(broadcast, active, 4, **kwargs)
    allowed = got[0, 0] == 0
    assert torch.equal(allowed, torch.tensor([
        [True, False, False, False],
        [True, False, True, False],
        [True, False, True, True],
    ]))

    full = torch.ones((1, 1, 4, 4), dtype=torch.bool)
    full[:, :, :, 1] = False
    got_full = make_rectangular_causal_mask(full, active, 4, **kwargs)
    allowed_full = got_full[0, 0] == 0
    assert torch.equal(allowed_full, allowed)


def test_active_attention_relevance_maps_original_language_and_visual_positions():
    torch.manual_seed(13)
    full_length = 260
    active = torch.tensor([0, 1, 2, 257, 258, 259])
    q = torch.randn(1, 2, active.numel(), 4)
    k = torch.randn(1, 1, full_length, 4)
    keep = torch.ones(1, full_length, dtype=torch.long)
    keep[:, 9] = 0
    class Attention:
        scaling = 0.5
    got, row_error = active_attention_relevance(Attention(), q, k, keep, active, full_length)
    lang_q = q[:, :, 3:, :].float()
    logits = torch.matmul(lang_q, k.float().transpose(-1, -2)) * 0.5
    query_abs = torch.tensor([257, 258, 259])
    key_abs = torch.arange(full_length)
    allowed = (key_abs[None, :] <= query_abs[:, None]) & keep[0].bool()[None, :]
    probs = torch.softmax(logits.masked_fill(~allowed[None, None], torch.finfo(logits.dtype).min), dim=-1)
    expected = probs[..., 1:257].mean(dim=(0, 1, 2)).numpy()
    assert np.allclose(got, expected, atol=1e-7, rtol=1e-6)
    assert row_error < 1e-6


def test_rectangular_sdpa_matches_explicit_attention_reference():
    torch.manual_seed(4)
    q = torch.randn(1, 2, 3, 4)
    k = torch.randn(1, 2, 6, 4)
    v = torch.randn(1, 2, 6, 4)
    active = torch.tensor([0, 2, 5])
    mask = make_rectangular_causal_mask(None, active, 6, dtype=q.dtype, device=q.device)
    sdpa = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
    logits = q @ k.transpose(-1, -2) / (q.shape[-1] ** 0.5)
    explicit = torch.softmax(logits + mask, dim=-1) @ v
    assert torch.allclose(sdpa, explicit, atol=1e-6, rtol=1e-6)


def test_full_square_mask_preserves_input_restrictions_and_slices_queries():
    active = torch.tensor([0, 3])
    full = torch.zeros(1, 1, 4, 4)
    full[:, :, :, 1] = -torch.inf  # an arbitrary key exclusion to preserve
    out = make_rectangular_causal_mask(full, active, 4, dtype=torch.float32, device=torch.device("cpu"))
    allowed = out[0, 0] == 0
    assert allowed.shape == (2, 4)
    assert not allowed[:, 1].any()
    assert torch.equal(allowed[0], torch.tensor([True, False, False, False]))
    assert torch.equal(allowed[1], torch.tensor([True, False, True, True]))


def test_rectangular_mask_cache_reuses_only_same_unmodified_tensors():
    cache = RectangularCausalMaskCache()
    active = torch.tensor([0, 2, 5])
    keep = torch.ones((1, 6), dtype=torch.long)
    kwargs = {"dtype": torch.float32, "device": torch.device("cpu")}

    first = cache.get(keep, active, 6, **kwargs)
    repeated = cache.get(keep, active, 6, **kwargs)
    assert repeated is first
    assert (cache.hits, cache.misses) == (1, 1)

    # An in-place padding change increments the tensor version and must not
    # return a stale causal/padding mask.
    keep[0, 1] = 0
    after_mask_change = cache.get(keep, active, 6, **kwargs)
    expected = make_rectangular_causal_mask(keep, active, 6, **kwargs)
    assert torch.equal(after_mask_change, expected)
    assert after_mask_change[0, 0, 1, 1] != 0
    assert cache.misses == 2

    # A new active-position tensor represents a new pruning stage, even if
    # some positions overlap with the previous stage.
    pruned = torch.tensor([0, 5])
    after_prune = cache.get(keep, pruned, 6, **kwargs)
    assert torch.equal(after_prune, make_rectangular_causal_mask(keep, pruned, 6, **kwargs))
    assert after_prune.shape == (1, 1, 2, 6)
    assert cache.misses == 3


def test_rectangular_mask_cache_invalidates_in_place_boolean_mask_changes():
    cache = RectangularCausalMaskCache()
    active = torch.tensor([0, 2, 4])
    keep = torch.ones((1, 5), dtype=torch.bool)
    kwargs = {"dtype": torch.float32, "device": torch.device("cpu")}

    first = cache.get(keep, active, 5, **kwargs)
    keep[0, 3] = False
    changed = cache.get(keep, active, 5, **kwargs)
    assert changed is not first
    assert torch.equal(changed, make_rectangular_causal_mask(keep, active, 5, **kwargs))
    assert changed[0, 0, 2, 3] != 0
    assert (cache.hits, cache.misses) == (0, 2)


def test_rectangular_mask_cache_supports_read_only_inference_masks():
    cache = RectangularCausalMaskCache()
    with torch.inference_mode():
        active = torch.tensor([0, 3, 5])
        keep = torch.ones((1, 6), dtype=torch.long)
        first = cache.get(keep, active, 6, dtype=torch.float32, device=torch.device("cpu"))
        repeated = cache.get(keep, active, 6, dtype=torch.float32, device=torch.device("cpu"))
        assert repeated is first
        assert (cache.hits, cache.misses) == (1, 1)


def test_progressive_removal_is_nested_and_never_removes_mandatory_rows():
    full_length = 300
    eligible = torch.zeros(256, dtype=torch.bool).numpy()
    eligible[[1, 3, 5, 7, 9, 11, 13, 15]] = True
    relevance = torch.arange(256, dtype=torch.float32).numpy()
    schedule = NestedHiddenStateSchedule(full_length, eligible, relevance,
        schedule=((2, 0.25), (6, 0.50), (9, 0.75), (11, 1.0)))
    hidden = torch.randn(1, full_length, 12)
    prior_sets = []
    for layer in range(12):
        hidden = schedule.prune_after_layer(layer, hidden)
        prior_sets.append(set(schedule.active.tolist()))
        assert hidden.shape[1] == schedule.active.numel()
    assert [r.removed_count for r in schedule.records] == [2, 2, 2, 2]
    assert len(schedule.active) == full_length - 8
    assert set(range(0, full_length)) - set(schedule.active.tolist()) == set((np.where(eligible)[0] + 1).tolist())


def test_schedule_preserves_nonvisual_rows_and_original_positions_with_nondefault_start():
    visual_start = 4
    full_length = 270
    eligible = np.zeros(256, dtype=bool)
    eligible[[0, 2, 255]] = True
    relevance = np.arange(256, dtype=np.float32)
    schedule = NestedHiddenStateSchedule(
        full_length,
        eligible,
        relevance,
        visual_start=visual_start,
        schedule=((0, 1.0),),
    )
    # Encode each source position in its hidden row so the retained sequence
    # proves that CLS/register and post-visual text rows were not compacted out.
    hidden = torch.arange(full_length, dtype=torch.float32).reshape(1, full_length, 1)
    compacted = schedule.prune_after_layer(0, hidden)
    removed = {visual_start + i for i in np.flatnonzero(eligible)}
    expected_active = [i for i in range(full_length) if i not in removed]
    assert schedule.active.tolist() == expected_active
    assert compacted[0, :, 0].tolist() == expected_active
    assert schedule.active[:visual_start].tolist() == list(range(visual_start))
    assert schedule.active[-(full_length - visual_start - 256):].tolist() == list(
        range(visual_start + 256, full_length)
    )
    assert schedule.records[0].removed_positions == sorted(removed)


def test_schedule_rounding_boundaries_are_incremental_and_empty_safe():
    eligible = np.ones(5, dtype=bool)
    eligible = np.pad(eligible, (0, 251))
    relevance = np.arange(256, dtype=np.float32)
    schedule = NestedHiddenStateSchedule(
        263,
        eligible,
        relevance,
        visual_start=2,
        schedule=((0, 0.25), (1, 0.50), (2, 0.75), (3, 1.0)),
    )
    hidden = torch.arange(263, dtype=torch.float32).reshape(1, 263, 1)
    expected_incremental = [1, 2, 1, 1]  # round-half-up over five candidates
    for layer, expected_removed in enumerate(expected_incremental):
        previous_count = int(schedule.removed.sum())
        hidden = schedule.prune_after_layer(layer, hidden)
        assert int(schedule.removed.sum()) - previous_count == expected_removed
        assert schedule.records[-1].removed_count == expected_removed
        assert hidden.shape[1] == schedule.active.numel()
    assert schedule.active.numel() == 258

    empty = NestedHiddenStateSchedule(
        263,
        np.zeros(256, dtype=bool),
        relevance,
        visual_start=2,
        schedule=((0, 0.25), (2, 1.0)),
    )
    original = torch.randn(1, 263, 3)
    unchanged = original
    for layer in range(4):
        unchanged = empty.prune_after_layer(layer, unchanged)
    assert unchanged is original
    assert empty.active.tolist() == list(range(263))
    assert [record.removed_count for record in empty.records] == [0, 0]
    assert all(record.active_count == 263 for record in empty.records)

