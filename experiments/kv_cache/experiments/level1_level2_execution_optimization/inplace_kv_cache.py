"""Transactional dense-cache row updates for the Level-1 true-in-place arm.

This helper deliberately has no connection to OpenVLA defaults. A cache stays
invalid until the caller confirms the whole policy decision and validates it.
No tensor snapshots are made in the production update path.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


def _cache_layers(cache: Any):
    keys = getattr(cache, "key_cache", None)
    vals = getattr(cache, "value_cache", None)
    if not isinstance(keys, list) or not isinstance(vals, list) or len(keys) != len(vals):
        raise TypeError("Expected a Transformers-like cache with parallel key_cache/value_cache lists")
    return list(zip(keys, vals))


@dataclass
class _LayerWrite:
    key: bool = False
    value: bool = False


@dataclass(frozen=True)
class RowWritePlan:
    """Immutable, validated description of one layer's selected K/V write.

    The integer positions are snapshotted as a tuple so callers cannot mutate a
    device index tensor after validation. Device indices are cached once per
    unique position tuple and transaction, then shared by all layers and K/V.
    """

    transaction_id: int
    layer: int
    kind: str
    source_data_ptr: int
    source_shape: tuple[int, ...]
    fresh_shape: tuple[int, ...]
    dtype: str
    device: str
    fresh_dtype: str
    fresh_device: str
    positions: tuple[int, ...]
    axis: int = 2


class InPlaceRollingKVCache:
    """Update selected K/V rows in their existing layer tensors.

    The cache contains prefill-only rows. The generation DynamicCache must be a
    separate object whose decode updates append by replacing its list entries;
    callers validate that ownership before using this helper in live inference.
    """

    def __init__(self, expected_layers: int = 32):
        if expected_layers < 1: raise ValueError("expected_layers must be positive")
        self.expected_layers = int(expected_layers)
        self.cache = None
        self.layer_tensors = None
        self.signature = None
        self.valid = False
        self.in_transaction = False
        self.pending_commit = False
        self.writes: dict[int, _LayerWrite] = {}
        self.failure_reason = None
        self.transaction_count = 0
        self.last_summary = {}
        self._index_cache: dict[tuple[int, str, tuple[int, ...]], torch.Tensor] = {}
        # Keep each source tensor alive for the transaction. Inference tensors
        # have no version counter, and their data_ptr may be recycled after a
        # short-lived tensor dies; key snapshots by object identity instead.
        self._position_snapshot_cache: dict[
            tuple[int, int | None, str], tuple[torch.Tensor, tuple[int, ...]]
        ] = {}
        self._transaction_positions: tuple[int, ...] | None = None

    @staticmethod
    def _signature(cache):
        result = []
        for li, (k, v) in enumerate(_cache_layers(cache)):
            if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
                raise TypeError(f"Cache layer {li} has no tensor K/V")
            if k.ndim != 4 or v.ndim != 4 or k.shape != v.shape:
                raise ValueError(f"Cache layer {li} has incompatible K/V shapes")
            result.append((k.data_ptr(), v.data_ptr(), tuple(k.shape), tuple(v.shape), k.dtype, v.dtype, k.device))
        return tuple(result)

    def initialize_from_full_refresh(self, cache):
        """Install a validated independent full-prefill snapshot at an episode start."""
        sig = self._signature(cache)
        if len(sig) != self.expected_layers: raise ValueError("Full-refresh cache layer count mismatch")
        lengths = {item[2][2] for item in sig}
        if len(lengths) != 1: raise ValueError("Full-refresh cache layers have inconsistent sequence lengths")
        self.cache = cache; self.signature = sig; self.valid = True
        # Cache the validated layer pairs so each K/V write does not rebuild a
        # 32-element Python list. require_valid() checks the live list's storage
        # signature before every transaction, and finish() checks it again.
        self.layer_tensors = tuple(_cache_layers(cache))
        self.in_transaction = False; self.pending_commit = False; self.failure_reason = None
        self._index_cache.clear(); self._position_snapshot_cache.clear()
        self.writes.clear(); self.last_summary = {"kind": "full_refresh", "layers": len(sig), "sequence_length": lengths.pop()}
        return self.cache

    def require_valid(self):
        if not self.valid or self.cache is None:
            raise RuntimeError(f"Rolling cache invalid; full refresh required ({self.failure_reason})")
        if self._signature(self.cache) != self.signature:
            self.invalidate("cache tensor ownership, shape, dtype, or device changed")
            raise RuntimeError("Rolling cache storage signature changed; full refresh required")
        return self.cache

    def begin(self, cache):
        self.require_valid()
        if self.in_transaction or self.pending_commit: raise RuntimeError("Previous in-place transaction is unfinished")
        if cache is not self.cache: raise RuntimeError("In-place update must target the owned cache object")
        if self._signature(cache) != self.signature: raise RuntimeError("Cache storage changed before transaction")
        self.writes = {}; self.in_transaction = True; self.transaction_count += 1
        self._index_cache.clear()
        self._position_snapshot_cache.clear()
        self._transaction_positions = None

    def update(self, layer: int, kind: str, source: torch.Tensor, fresh_rows: torch.Tensor,
               positions: torch.Tensor, *, axis: int = 2):
        if not self.in_transaction or not self.valid: raise RuntimeError("No valid active in-place transaction")
        try:
            plan = self.prepare_write_plan(layer, kind, source, fresh_rows, positions, axis=axis)
            return self.apply_write_plan(plan, source, fresh_rows)
        except BaseException as exc:
            if self.in_transaction or self.pending_commit:
                self.invalidate(f"Layer {layer} {str(kind).upper()} update failed: {exc!r}")
            raise

    def prepare_write_plan(self, layer: int, kind: str, source: torch.Tensor,
                           fresh_rows: torch.Tensor, positions: torch.Tensor,
                           *, axis: int = 2) -> RowWritePlan:
        """Validate all update metadata before any target tensor is mutated."""
        if not self.in_transaction or not self.valid:
            raise RuntimeError("No valid active in-place transaction")
        if kind not in ("key", "value"): raise ValueError("kind must be key or value")
        if not 0 <= int(layer) < self.expected_layers: raise IndexError("layer index outside cache")
        if axis != 2: raise ValueError("OpenVLA cache row axis must be 2")
        if self.layer_tensors is None:
            raise RuntimeError("No validated cache layer references are installed")
        expected = self.layer_tensors[int(layer)][0 if kind == "key" else 1]
        if source is not expected:
            reason = "Caller source is not the cache-owned tensor"
            self.invalidate(reason)
            raise RuntimeError(reason)
        if fresh_rows.ndim != source.ndim or fresh_rows.shape[:2] != source.shape[:2] or fresh_rows.shape[3:] != source.shape[3:]:
            raise ValueError("Fresh row tensor is incompatible with source cache layout")
        idx = torch.as_tensor(positions, dtype=torch.long, device=source.device)
        if idx.ndim != 1 or idx.numel() != fresh_rows.shape[axis]:
            raise ValueError("Projection rows and indices differ")
        # Inference-mode tensors intentionally have no version counter. Use
        # Python object identity (and retain the tensor below) rather than its
        # recyclable data_ptr; execution uses a separate tensor built from the
        # tuple, so caller-owned storage cannot redirect a validated write.
        try:
            version = int(idx._version)
        except RuntimeError as exc:
            if "version counter" not in str(exc).lower():
                raise
            version = None
        snapshot_key = (id(idx), version, str(idx.device))
        cached_snapshot = self._position_snapshot_cache.get(snapshot_key)
        if cached_snapshot is not None and cached_snapshot[0] is idx:
            position_tuple = cached_snapshot[1]
        else:
            position_tuple = tuple(int(x) for x in idx.detach().cpu().tolist())
            self._position_snapshot_cache[snapshot_key] = (idx, position_tuple)
        if self._transaction_positions is not None and position_tuple != self._transaction_positions:
            raise ValueError("All layer K/V writes in a cache transaction must share identical positions")
        state = self.writes.get(int(layer))
        if state is not None and (state.key if kind == "key" else state.value):
            reason = f"Layer {layer} {kind.upper()} was written more than once"
            self.invalidate(reason)
            raise RuntimeError(reason)
        if position_tuple:
            if min(position_tuple) < 0 or max(position_tuple) >= source.shape[axis]:
                raise IndexError("Cache write index out of bounds")
            if len(set(position_tuple)) != len(position_tuple):
                raise ValueError("Duplicate cache update positions")
        self._transaction_positions = position_tuple
        # In the validated runner all layers share one position tuple. Build
        # the cached device tensor from the immutable tuple, never from `idx`:
        # `idx` may alias caller-owned storage that can be mutated after this
        # plan is validated.
        index_key = (self.transaction_count, str(source.device), position_tuple)
        if index_key not in self._index_cache:
            self._index_cache[index_key] = torch.tensor(
                position_tuple, dtype=torch.long, device=source.device
            )
        return RowWritePlan(
            transaction_id=self.transaction_count,
            layer=int(layer), kind=kind, source_data_ptr=int(source.data_ptr()),
            source_shape=tuple(source.shape), fresh_shape=tuple(fresh_rows.shape),
            dtype=str(source.dtype), device=str(source.device),
            fresh_dtype=str(fresh_rows.dtype), fresh_device=str(fresh_rows.device),
            positions=position_tuple,
            axis=int(axis),
        )

    def _device_indices(self, plan: RowWritePlan, device: torch.device) -> torch.Tensor:
        key = (plan.transaction_id, str(device), plan.positions)
        idx = self._index_cache.get(key)
        if idx is None:
            idx = torch.tensor(plan.positions, dtype=torch.long, device=device)
            self._index_cache[key] = idx
        return idx

    def apply_write_plan(self, plan: RowWritePlan, source: torch.Tensor,
                         fresh_rows: torch.Tensor) -> torch.Tensor:
        """Apply a previously validated plan to its exact owned tensor."""
        if not isinstance(plan, RowWritePlan): raise TypeError("Expected a RowWritePlan")
        if not self.in_transaction or not self.valid:
            raise RuntimeError("No valid active in-place transaction")
        if plan.transaction_id != self.transaction_count:
            raise RuntimeError("Write plan belongs to a stale cache transaction")
        if self._transaction_positions is not None and plan.positions != self._transaction_positions:
            raise RuntimeError("Write plan positions differ from this cache transaction")
        if not 0 <= plan.layer < self.expected_layers or plan.kind not in ("key", "value"):
            raise ValueError("Write plan layer/kind is invalid")
        expected = self.layer_tensors[plan.layer][0 if plan.kind == "key" else 1]
        if source is not expected or int(source.data_ptr()) != plan.source_data_ptr:
            reason = "Write plan source is no longer the cache-owned tensor"
            self.invalidate(reason)
            raise RuntimeError(reason)
        if (tuple(source.shape) != plan.source_shape or str(source.dtype) != plan.dtype or
                str(source.device) != plan.device or tuple(fresh_rows.shape) != plan.fresh_shape or
                str(fresh_rows.dtype) != plan.fresh_dtype or str(fresh_rows.device) != plan.fresh_device):
            reason = "Write plan tensor metadata changed before mutation"
            self.invalidate(reason)
            raise RuntimeError(reason)
        state = self.writes.get(plan.layer)
        if state is not None and (state.key if plan.kind == "key" else state.value):
            reason = f"Layer {plan.layer} {plan.kind.upper()} was written more than once"
            self.invalidate(reason)
            raise RuntimeError(reason)
        idx = self._device_indices(plan, source.device)
        try:
            source.index_copy_(plan.axis, idx, fresh_rows.to(device=source.device, dtype=source.dtype))
        except BaseException as exc:
            self.invalidate(f"Layer {plan.layer} {plan.kind.upper()} row write failed: {exc!r}")
            raise
        state = self.writes.setdefault(plan.layer, _LayerWrite())
        if plan.kind == "key":
            state.key = True
        else:
            state.value = True
        return source

    def finish(self, *, successful: bool, reason: str | None = None):
        if not self.in_transaction:
            if not successful: self.invalidate(reason or "failed decision")
            return
        self.in_transaction = False
        complete = (len(self.writes) == self.expected_layers and
                    all(w.key and w.value for w in self.writes.values()))
        if not successful or not complete:
            self.invalidate(reason or f"partial cache update ({len(self.writes)}/{self.expected_layers} layers)")
            return
        if self._signature(self.cache) != self.signature:
            self.invalidate("tensor storage changed during in-place row updates")
            return
        self.pending_commit = True
        self.last_summary = {"kind": "selective_in_place", "layers_written": len(self.writes),
                             "k_rows_updated": sum(int(w.key) for w in self.writes.values()),
                             "v_rows_updated": sum(int(w.value) for w in self.writes.values())}

    def commit(self):
        if not self.pending_commit or not self.valid: raise RuntimeError("No successful in-place transaction to commit")
        self.pending_commit = False

    def invalidate(self, reason: str):
        self.valid = False; self.in_transaction = False; self.pending_commit = False
        self.layer_tensors = None
        self._index_cache.clear(); self._position_snapshot_cache.clear()
        self._transaction_positions = None
        self.failure_reason = str(reason)

