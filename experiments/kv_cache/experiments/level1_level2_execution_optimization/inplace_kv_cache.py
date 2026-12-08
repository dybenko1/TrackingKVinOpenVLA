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

    def update(self, layer: int, kind: str, source: torch.Tensor, fresh_rows: torch.Tensor,
               positions: torch.Tensor, *, axis: int = 2):
        if not self.in_transaction or not self.valid: raise RuntimeError("No valid active in-place transaction")
        try:
            return self._update_active(layer, kind, source, fresh_rows, positions, axis=axis)
        except BaseException as exc:
            if self.in_transaction or self.pending_commit:
                self.invalidate(f"Layer {layer} {str(kind).upper()} update failed: {exc!r}")
            raise

    def _update_active(self, layer: int, kind: str, source: torch.Tensor, fresh_rows: torch.Tensor,
                       positions: torch.Tensor, *, axis: int):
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
        if idx.ndim != 1 or idx.numel() != fresh_rows.shape[axis]: raise ValueError("Projection rows and indices differ")
        state = self.writes.get(int(layer))
        if state is not None and (state.key if kind == "key" else state.value):
            reason = f"Layer {layer} {kind.upper()} was written more than once"
            self.invalidate(reason)
            raise RuntimeError(reason)
        if idx.numel():
            if int(idx.min()) < 0 or int(idx.max()) >= source.shape[axis]: raise IndexError("Cache write index out of bounds")
            if torch.unique(idx).numel() != idx.numel(): raise ValueError("Duplicate cache update positions")
        try:
            source.index_copy_(axis, idx, fresh_rows.to(device=source.device, dtype=source.dtype))
        except BaseException as exc:
            self.invalidate(f"Layer {layer} {kind.upper()} row write failed: {exc!r}")
            raise
        state = self.writes.setdefault(int(layer), _LayerWrite())
        if kind == "key":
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
        self.failure_reason = str(reason)

