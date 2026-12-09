"""CPU-only equivalence tests for opt-in CEO-V2 Level-2 index helpers."""
import pytest
import torch
import numpy as np

from experiments.kv_cache.experiments.level1_level2_execution_optimization.ceo_v2_level2_execution import (
    ActivePositionIndexPlan,
    PositionEmbeddingIndexCache,
)
from experiments.kv_cache.experiments.level1_level2_execution_optimization.hidden_state_skip import (
    NestedHiddenStateSchedule,
    HiddenStateSkipContext,
)


def test_active_index_plan_matches_isin_reference_before_and_after_pruning():
    plan = ActivePositionIndexPlan()
    mandatory = torch.tensor([0, 3, 4, 11, 15])
    active = torch.arange(20)
    expected = torch.nonzero(torch.isin(active, mandatory), as_tuple=False).flatten()
    rows = plan.get(active, mandatory)
    assert torch.equal(rows.local_rows, expected)
    assert torch.equal(rows.absolute_positions, active[expected])
    assert (plan.hits, plan.misses) == (0, 1)

    # Repeated layers in the same pruning stage should reuse the exact plan.
    assert plan.get(active, mandatory) is rows
    assert (plan.hits, plan.misses) == (1, 1)

    active = torch.tensor([0, 1, 3, 4, 8, 11, 15, 19])
    expected = torch.nonzero(torch.isin(active, mandatory), as_tuple=False).flatten()
    after_prune = plan.get(active, mandatory)
    assert torch.equal(after_prune.local_rows, expected)
    assert torch.equal(after_prune.absolute_positions, active[expected])
    assert (plan.hits, plan.misses) == (1, 2)


def test_active_index_plan_matches_isin_for_absent_and_unsorted_positions():
    plan = ActivePositionIndexPlan()
    active = torch.tensor([0, 2, 5])
    mandatory = torch.tensor([0, 3, 6])
    rows = plan.get(active, mandatory)
    expected = torch.nonzero(torch.isin(active, mandatory), as_tuple=False).flatten()
    assert torch.equal(rows.local_rows, expected)
    assert torch.equal(rows.absolute_positions, active[expected])

    with pytest.raises(ValueError, match="strictly increasing"):
        plan.get(torch.tensor([0, 3, 2]), torch.tensor([0, 2]))
    with pytest.raises(ValueError, match="strictly increasing"):
        plan.get(torch.tensor([0, 1]), torch.tensor([1, 0]))


def test_active_index_plan_matches_isin_for_empty_and_subset_inputs():
    plan = ActivePositionIndexPlan()
    cases = [
        (torch.empty(0, dtype=torch.long), torch.tensor([0, 2])),
        (torch.tensor([1, 4]), torch.empty(0, dtype=torch.long)),
        (torch.tensor([0, 2, 4, 8]), torch.tensor([0, 1, 4, 9])),
    ]
    for active, mandatory in cases:
        rows = plan.get(active, mandatory)
        expected = torch.nonzero(torch.isin(active, mandatory), as_tuple=False).flatten()
        assert torch.equal(rows.local_rows, expected)
        assert torch.equal(rows.absolute_positions, active[expected])


def test_active_index_plan_matches_isin_across_c2_prune_boundaries_in_inference_mode():
    # Mirror the actual decoder callback: query rows are inference tensors,
    # active positions change only at C2 block boundaries, and K/V refresh
    # positions are recomputed at every layer.
    generator = np.random.default_rng(20261209)
    fresh_visual = generator.random(256) < 0.28
    eligible = ~fresh_visual
    relevance = generator.random(256).astype(np.float32)
    full_length, visual_start = 292, 1
    schedule = NestedHiddenStateSchedule(
        full_length, eligible, relevance, visual_start=visual_start,
        schedule=((2, 0.25), (6, 0.50), (9, 0.75), (11, 1.0)),
    )
    mandatory_np = np.concatenate((np.array([0], np.int64),
        np.flatnonzero(fresh_visual).astype(np.int64) + visual_start,
        np.arange(257, 292, dtype=np.int64)))
    plan = ActivePositionIndexPlan()
    with torch.inference_mode():
        schedule.reset(torch.device("cpu"))
        mandatory = torch.as_tensor(mandatory_np, dtype=torch.long)
        hidden = torch.randn(1, full_length, 4)
        layer_counts = []
        transaction_positions = None
        for layer in range(12):
            active = schedule.active
            optimized = plan.get(active, mandatory)
            reference_local = torch.nonzero(torch.isin(active, mandatory), as_tuple=False).flatten()
            reference_positions = active.index_select(0, reference_local)
            assert torch.equal(optimized.local_rows, reference_local), f"layer={layer} local rows"
            assert torch.equal(optimized.absolute_positions, reference_positions), f"layer={layer} positions"
            positions_tuple = tuple(int(x) for x in optimized.absolute_positions.tolist())
            if transaction_positions is None:
                transaction_positions = positions_tuple
            assert positions_tuple == transaction_positions, f"layer={layer} changed cache-write positions"
            layer_counts.append(reference_positions.numel())
            hidden = schedule.prune_after_layer(layer, hidden)
        assert schedule.records[-1].active_count == hidden.shape[1]
        # The final C2 boundary occurs after the last row lookup, so only the
        # initial active set and the first three changed active sets are used.
        assert plan.hits > 0 and plan.misses == 4
        assert len(set(layer_counts[:3])) == 1
        assert layer_counts[3] <= layer_counts[2]


def test_set_mask_rebuilds_c2_eligibility_before_context_entry():
    full_length = 292
    relevance = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    initial = NestedHiddenStateSchedule(full_length, np.zeros(256, bool), relevance,
        visual_start=1, schedule=((2, 0.25), (6, 0.50), (9, 0.75), (11, 1.0)))
    manager = HiddenStateSkipContext(
        model=object(), source_cache=object(),
        layout={"prefill_length": full_length, "visual": (1, 257), "language": (257, 291)},
        fresh_visual_mask=np.ones(256, bool), schedule=initial, storage=None,
        use_index_plan=True, diagnostic_snapshot=True,
    )
    active_object = manager.schedule.active
    assert int(manager.schedule.eligible.sum()) == 0

    fresh = np.zeros(256, bool)
    fresh[[1, 3, 9, 17, 128, 255]] = True
    manager.set_mask(fresh)
    assert manager.schedule.active is active_object
    assert manager.fresh_visual.sum() == 6
    assert np.array_equal(manager.schedule.eligible, ~fresh)
    assert manager.schedule.order.size == 250
    assert manager._candidate_mask_history[-1] == {
        "event": "set_mask_after_rebuild",
        "fresh_visual_count": 6,
        "schedule_eligible_count": 250,
        "schedule_order_count": 250,
        "active_tensor_id": id(active_object),
    }


def test_live_set_mask_rebuilds_mandatory_rows_and_keeps_c2_cache_tuple_stable():
    """The live DINO callback replaces the factory's all-true mask after enter."""
    full_length = 292
    visual_start = 1
    relevance = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    initial = NestedHiddenStateSchedule(full_length, np.zeros(256, bool), relevance,
        visual_start=visual_start, schedule=((2, 0.25), (6, 0.50), (9, 0.75), (11, 1.0)))
    manager = HiddenStateSkipContext(
        model=object(), source_cache=object(),
        layout={"prefill_length": full_length, "visual": (1, 257), "language": (257, 291)},
        fresh_visual_mask=np.ones(256, bool), schedule=initial, storage=None,
        use_index_plan=True,
    )

    # This is the actual order: __enter__ builds positions from the all-true
    # constructor placeholder; the DINO callback then calls set_mask before
    # decoder layer 0.
    manager._started = True
    manager._refresh_mandatory_absolute_positions()
    assert manager._mandatory_absolute_positions.numel() == 292
    fresh = np.zeros(256, bool)
    fresh[[1, 3, 9, 17, 128, 255]] = True
    manager.set_mask(fresh)
    expected_mandatory = torch.tensor(
        [0, *(int(x) + visual_start for x in np.flatnonzero(fresh)), *range(257, 292)],
        dtype=torch.long,
    )
    assert torch.equal(manager._mandatory_absolute_positions, expected_mandatory)
    assert manager._mandatory_absolute_positions.numel() == 42

    plan = ActivePositionIndexPlan()
    manager.schedule.reset(torch.device("cpu"))
    hidden = torch.zeros((1, full_length, 2))
    cache_write_tuple = None
    for layer in range(12):
        active = manager.schedule.active
        planned = plan.get(active, manager._mandatory_absolute_positions)
        reference_local = torch.nonzero(
            torch.isin(active, manager._mandatory_absolute_positions), as_tuple=False
        ).flatten()
        reference_positions = active.index_select(0, reference_local)
        assert torch.equal(planned.local_rows, reference_local), f"layer={layer} local rows"
        assert torch.equal(planned.absolute_positions, reference_positions), f"layer={layer} positions"
        current = tuple(int(x) for x in planned.absolute_positions.tolist())
        if cache_write_tuple is None:
            cache_write_tuple = current
        assert current == cache_write_tuple, f"layer={layer} changed cache-write positions"
        hidden = manager.schedule.prune_after_layer(layer, hidden)
    assert plan.misses == 4
    assert plan.hits > 0


def test_active_index_plan_invalidates_after_in_place_index_mutation():
    plan = ActivePositionIndexPlan()
    active = torch.tensor([0, 2, 3, 4, 7, 8])
    mandatory = torch.tensor([0, 3, 7])
    first = plan.get(active, mandatory)
    active[1] = 1
    changed = plan.get(active, mandatory)
    assert changed is not first
    assert torch.equal(changed.absolute_positions, mandatory)
    assert (plan.hits, plan.misses) == (0, 2)


def test_position_embedding_cache_is_value_exact_and_hits_for_same_inputs():
    torch.manual_seed(2)
    cos = torch.randn(1, 24, 8)
    sin = torch.randn(1, 24, 8)
    positions = torch.tensor([0, 3, 7, 23])
    cache = PositionEmbeddingIndexCache()
    got_cos, got_sin = cache.select(cos, sin, positions)
    assert torch.equal(got_cos, cos.index_select(1, positions))
    assert torch.equal(got_sin, sin.index_select(1, positions))
    again_cos, again_sin = cache.select(cos, sin, positions)
    assert again_cos is got_cos and again_sin is got_sin
    assert (cache.hits, cache.misses, cache.bypasses) == (1, 1, 0)


def test_position_embedding_cache_invalidates_table_or_index_mutations():
    cos = torch.arange(40, dtype=torch.float32).reshape(1, 10, 4)
    sin = -cos
    positions = torch.tensor([1, 4, 9])
    cache = PositionEmbeddingIndexCache()
    old, _ = cache.select(cos, sin, positions)
    cos[0, 4, 0] += 1
    updated, _ = cache.select(cos, sin, positions)
    assert updated is not old
    assert torch.equal(updated, cos.index_select(1, positions))
    positions[1] = 5
    changed_positions, _ = cache.select(cos, sin, positions)
    assert torch.equal(changed_positions, cos.index_select(1, positions))
    assert cache.misses == 3


def test_position_embedding_cache_supports_read_only_inference_tensors():
    cache = PositionEmbeddingIndexCache()
    with torch.inference_mode():
        cos = torch.arange(48, dtype=torch.float32).reshape(1, 12, 4)
        sin = -cos
        positions = torch.tensor([0, 2, 8])
        first = cache.select(cos, sin, positions)
        second = cache.select(cos, sin, positions)
        assert first[0] is second[0] and first[1] is second[1]
        assert (cache.hits, cache.misses, cache.bypasses) == (1, 1, 0)


def test_position_embedding_cache_rejects_out_of_range_indices():
    cache = PositionEmbeddingIndexCache()
    cos = torch.zeros(1, 4, 2)
    with pytest.raises(ValueError, match="exceeds"):
        cache.select(cos, cos, torch.tensor([4]))
