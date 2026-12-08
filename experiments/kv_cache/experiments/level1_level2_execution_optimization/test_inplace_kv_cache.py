"""CPU ownership and transaction tests for the opt-in in-place cache helper."""
from types import SimpleNamespace

import pytest
import torch

from experiments.kv_cache.experiments.level1_level2_execution_optimization.inplace_kv_cache import (
    InPlaceRollingKVCache,
)
from experiments.kv_cache.experiments.level1_level2_execution_optimization.fast_inference import (
    shallow_prefill_cache,
)


def make_cache(layers=2, length=6):
    cache = SimpleNamespace(key_cache=[], value_cache=[])
    for layer in range(layers):
        cache.key_cache.append(torch.full((1, 2, length, 3), float(layer)))
        cache.value_cache.append(torch.full((1, 2, length, 3), float(layer + 10)))
    return cache


def test_updates_in_owned_storage_and_preserves_unselected_rows():
    cache = make_cache()
    original_ptrs = [(k.data_ptr(), v.data_ptr()) for k, v in zip(cache.key_cache, cache.value_cache)]
    before = [(k.clone(), v.clone()) for k, v in zip(cache.key_cache, cache.value_cache)]
    store = InPlaceRollingKVCache(expected_layers=2)
    store.initialize_from_full_refresh(cache)
    store.begin(cache)
    indices = torch.tensor([1, 4])
    for layer, (key, value) in enumerate(zip(cache.key_cache, cache.value_cache)):
        store.update(layer, "key", key, torch.full((1, 2, 2, 3), 100.0 + layer), indices)
        store.update(layer, "value", value, torch.full((1, 2, 2, 3), 200.0 + layer), indices)
    store.finish(successful=True)
    assert store.pending_commit and store.valid
    store.commit()
    assert [(k.data_ptr(), v.data_ptr()) for k, v in zip(cache.key_cache, cache.value_cache)] == original_ptrs
    assert store.last_summary["layers_written"] == 2
    for layer, (key, value) in enumerate(zip(cache.key_cache, cache.value_cache)):
        retained = torch.tensor([0, 2, 3, 5])
        assert torch.equal(key.index_select(2, retained), before[layer][0].index_select(2, retained))
        assert torch.equal(value.index_select(2, retained), before[layer][1].index_select(2, retained))
        assert torch.equal(key.index_select(2, indices), torch.full((1, 2, 2, 3), 100.0 + layer))
        assert torch.equal(value.index_select(2, indices), torch.full((1, 2, 2, 3), 200.0 + layer))


def test_cached_layer_references_match_live_cache_and_write_results():
    cache = make_cache()
    store = InPlaceRollingKVCache(expected_layers=2)
    store.initialize_from_full_refresh(cache)
    assert all(
        cached_key is live_key and cached_value is live_value
        for (cached_key, cached_value), (live_key, live_value)
        in zip(store.layer_tensors, zip(cache.key_cache, cache.value_cache))
    )

    store.begin(cache)
    positions = torch.tensor([0, 5])
    for layer, (key, value) in enumerate(zip(cache.key_cache, cache.value_cache)):
        store.update(layer, "key", key, torch.full((1, 2, 2, 3), 20.0 + layer), positions)
        store.update(layer, "value", value, torch.full((1, 2, 2, 3), 30.0 + layer), positions)
    store.finish(successful=True)
    store.commit()

    for layer, (key, value) in enumerate(zip(cache.key_cache, cache.value_cache)):
        expected_key = torch.full_like(key, float(layer))
        expected_value = torch.full_like(value, float(layer + 10))
        expected_key.index_copy_(2, positions, torch.full((1, 2, 2, 3), 20.0 + layer))
        expected_value.index_copy_(2, positions, torch.full((1, 2, 2, 3), 30.0 + layer))
        assert torch.equal(key, expected_key)
        assert torch.equal(value, expected_value)


def test_cache_list_replacement_during_update_fails_closed():
    cache = make_cache(layers=1)
    store = InPlaceRollingKVCache(expected_layers=1)
    store.initialize_from_full_refresh(cache)
    original_key = cache.key_cache[0].clone()
    original_value = cache.value_cache[0].clone()
    store.begin(cache)

    # Inject an external cache-storage replacement after the transaction starts.
    cache.key_cache[0] = cache.key_cache[0].clone()
    cache.value_cache[0] = cache.value_cache[0].clone()
    store.update(0, "key", store.layer_tensors[0][0], torch.full((1, 2, 1, 3), 77.0), torch.tensor([2]))
    store.update(0, "value", store.layer_tensors[0][1], torch.full((1, 2, 1, 3), 88.0), torch.tensor([2]))
    store.finish(successful=True)

    assert not store.valid
    assert not store.pending_commit
    assert store.layer_tensors is None
    assert torch.equal(cache.key_cache[0], original_key)
    assert torch.equal(cache.value_cache[0], original_value)


def test_duplicate_layer_write_fails_before_mutating_cache():
    cache = make_cache(layers=1)
    store = InPlaceRollingKVCache(expected_layers=1)
    store.initialize_from_full_refresh(cache)
    store.begin(cache)
    key = cache.key_cache[0]
    store.update(0, "key", key, torch.full((1, 2, 1, 3), 11.0), torch.tensor([2]))
    before_duplicate = key.clone()

    with pytest.raises(RuntimeError, match="written more than once"):
        store.update(0, "key", key, torch.full((1, 2, 1, 3), 99.0), torch.tensor([2]))

    assert torch.equal(key, before_duplicate)
    assert not store.valid
    assert not store.in_transaction
    assert "written more than once" in store.failure_reason


def test_replacement_live_source_mismatch_invalidates_without_mutation():
    cache = make_cache(layers=1)
    store = InPlaceRollingKVCache(expected_layers=1)
    store.initialize_from_full_refresh(cache)
    store.begin(cache)
    detached_source = cache.key_cache[0]
    detached_before = detached_source.clone()
    replacement = detached_source.clone()
    replacement_before = replacement.clone()
    cache.key_cache[0] = replacement

    with pytest.raises(RuntimeError, match="not the cache-owned tensor"):
        store.update(0, "key", cache.key_cache[0], torch.full((1, 2, 1, 3), 99.0), torch.tensor([2]))

    assert torch.equal(detached_source, detached_before)
    assert torch.equal(replacement, replacement_before)
    assert not store.valid
    assert not store.in_transaction
    assert store.layer_tensors is None
    assert "not the cache-owned tensor" in store.failure_reason


def test_row_write_exception_invalidates_even_after_partial_mutation(monkeypatch):
    cache = make_cache(layers=1)
    store = InPlaceRollingKVCache(expected_layers=1)
    store.initialize_from_full_refresh(cache)
    store.begin(cache)
    original_index_copy = torch.Tensor.index_copy_

    def mutate_then_fail(tensor, axis, index, source):
        original_index_copy(tensor, axis, index, source)
        raise RuntimeError("injected row-write failure")

    monkeypatch.setattr(torch.Tensor, "index_copy_", mutate_then_fail)
    with pytest.raises(RuntimeError, match="injected row-write failure"):
        store.update(0, "key", cache.key_cache[0], torch.full((1, 2, 1, 3), 55.0), torch.tensor([2]))

    assert not store.valid
    assert not store.in_transaction
    assert not store.pending_commit
    assert "row write failed" in store.failure_reason
    assert torch.equal(cache.key_cache[0][:, :, 2, :], torch.full((1, 2, 3), 55.0))


def test_partial_transaction_invalidates_cache_for_full_refresh():
    cache = make_cache()
    store = InPlaceRollingKVCache(expected_layers=2)
    store.initialize_from_full_refresh(cache)
    store.begin(cache)
    store.update(0, "key", cache.key_cache[0], torch.ones((1, 2, 1, 3)), torch.tensor([2]))
    store.finish(successful=True)
    assert not store.valid
    assert "partial" in store.failure_reason
    with pytest.raises(RuntimeError, match="full refresh required"):
        store.require_valid()


def test_failure_after_mutation_invalidates_and_full_refresh_recovers():
    cache = make_cache()
    store = InPlaceRollingKVCache(expected_layers=2)
    store.initialize_from_full_refresh(cache)
    store.begin(cache)
    store.update(0, "key", cache.key_cache[0], torch.ones((1, 2, 1, 3)), torch.tensor([2]))
    store.finish(successful=False, reason="injected failure")
    assert not store.valid and store.failure_reason == "injected failure"
    replacement = make_cache()
    store.initialize_from_full_refresh(replacement)
    assert store.require_valid() is replacement


def test_rejects_non_owned_source_and_bad_shapes():
    cache = make_cache()
    store = InPlaceRollingKVCache(expected_layers=2)
    store.initialize_from_full_refresh(cache)
    store.begin(cache)
    with pytest.raises(RuntimeError, match="cache-owned"):
        store.update(0, "key", cache.key_cache[0].clone(), torch.ones((1, 2, 1, 3)), torch.tensor([2]))
    assert not store.valid
    assert not store.in_transaction

    # A fresh full-refresh transaction is required after every rejected update.
    store.initialize_from_full_refresh(cache)
    store.begin(cache)
    with pytest.raises(ValueError, match="incompatible"):
        store.update(0, "key", cache.key_cache[0], torch.ones((1, 2, 1, 4)), torch.tensor([2]))
    assert not store.valid
    assert not store.in_transaction


def test_invalid_index_fails_closed_without_cache_mutation():
    cache = make_cache(layers=1)
    store = InPlaceRollingKVCache(expected_layers=1)
    store.initialize_from_full_refresh(cache)
    store.begin(cache)
    key = cache.key_cache[0]
    before = key.clone()

    with pytest.raises(IndexError, match="out of bounds"):
        store.update(0, "key", key, torch.ones((1, 2, 1, 3)), torch.tensor([key.shape[2]]))

    assert torch.equal(key, before)
    assert not store.valid
    assert not store.in_transaction
    assert "update failed" in store.failure_reason


def test_signature_change_invalidates_owned_storage():
    cache = make_cache()
    store = InPlaceRollingKVCache(expected_layers=2)
    store.initialize_from_full_refresh(cache)
    cache.key_cache[1] = cache.key_cache[1].clone()
    with pytest.raises(RuntimeError, match="storage signature changed"):
        store.require_valid()
    assert not store.valid


def test_shallow_dynamic_cache_snapshot_survives_decode_list_replacement():
    from transformers.cache_utils import DynamicCache

    working = DynamicCache()
    working.key_cache = [torch.zeros((1, 2, 4, 3))]
    working.value_cache = [torch.ones((1, 2, 4, 3))]
    working._seen_tokens = 4
    snapshot = shallow_prefill_cache(working)
    before_key_ptr = snapshot.key_cache[0].data_ptr()
    before_value_ptr = snapshot.value_cache[0].data_ptr()
    # DynamicCache's regular decode path concatenates and replaces list entries.
    working.key_cache[0] = torch.cat((working.key_cache[0], torch.full((1, 2, 1, 3), 2.0)), dim=2)
    working.value_cache[0] = torch.cat((working.value_cache[0], torch.full((1, 2, 1, 3), 3.0)), dim=2)
    assert snapshot.key_cache[0].shape[-2] == 4
    assert snapshot.value_cache[0].shape[-2] == 4
    assert snapshot.key_cache[0].data_ptr() == before_key_ptr
    assert snapshot.value_cache[0].data_ptr() == before_value_ptr
    assert torch.equal(snapshot.key_cache[0], torch.zeros((1, 2, 4, 3)))
    assert torch.equal(snapshot.value_cache[0], torch.ones((1, 2, 4, 3)))
