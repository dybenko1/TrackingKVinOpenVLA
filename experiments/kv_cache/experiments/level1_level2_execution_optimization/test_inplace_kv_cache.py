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
    with pytest.raises(ValueError, match="incompatible"):
        store.update(0, "key", cache.key_cache[0], torch.ones((1, 2, 1, 4)), torch.tensor([2]))
    store.finish(successful=False, reason="test aborted after validation error")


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
