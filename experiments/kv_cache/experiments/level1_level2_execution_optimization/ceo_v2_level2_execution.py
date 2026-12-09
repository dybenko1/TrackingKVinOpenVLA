"""Opt-in Level-2 execution helpers for CEO-V2 candidate measurements.

These helpers are deliberately not wired into the default OpenVLA path. They
preserve original absolute token positions and return exact indexed views of
the same RoPE tables. A run must explicitly opt in so the validated baseline
remains unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class ActiveIndexRows:
    """Local query-row indices and absolute prefill positions for fresh K/V."""

    local_rows: torch.Tensor
    absolute_positions: torch.Tensor


class ActivePositionIndexPlan:
    """Memoize mandatory-row lookup while an active-position tensor is stable.

    The active tensor is owned by one `NestedHiddenStateSchedule` and replaced,
    rather than modified in place, when pruning occurs. Strong tensor references
    prevent Python object-ID reuse from returning stale positions.
    """

    def __init__(self) -> None:
        self._entries: dict[int, tuple[torch.Tensor, int | str, torch.Tensor, ActiveIndexRows]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _version(tensor: torch.Tensor) -> int | str | None:
        try:
            return int(tensor._version)
        except (AttributeError, RuntimeError):
            try:
                if torch.is_inference(tensor):
                    return "inference"
            except (AttributeError, RuntimeError):
                pass
            return None

    @staticmethod
    def _validate_sorted_unique(values: torch.Tensor, name: str) -> None:
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if values.numel() > 1 and not bool((values[1:] > values[:-1]).all()):
            raise ValueError(f"{name} must be strictly increasing and unique")

    def get(self, active_positions: torch.Tensor,
            mandatory_positions: torch.Tensor) -> ActiveIndexRows:
        active = torch.as_tensor(active_positions, dtype=torch.long, device=active_positions.device)
        mandatory = torch.as_tensor(mandatory_positions, dtype=torch.long, device=active.device)
        self._validate_sorted_unique(active, "active_positions")
        self._validate_sorted_unique(mandatory, "mandatory_positions")
        version = self._version(active)
        if version is None:
            self.misses += 1
            return self._build(active, mandatory)
        key = id(active_positions)
        entry = self._entries.get(key)
        if entry is not None and entry[0] is active_positions and entry[1] == version:
            if entry[2] is mandatory_positions:
                self.hits += 1
                return entry[3]
        rows = self._build(active, mandatory)
        self._entries[key] = (active_positions, version, mandatory_positions, rows)
        self.misses += 1
        return rows

    def _build(self, active: torch.Tensor, mandatory: torch.Tensor) -> ActiveIndexRows:
        if mandatory.numel() == 0 or active.numel() == 0:
            empty = torch.empty((0,), dtype=torch.long, device=active.device)
            return ActiveIndexRows(empty, empty)
        local = torch.searchsorted(active, mandatory)
        in_range = local < active.numel()
        # Match the established `nonzero(isin(active, mandatory))` behavior:
        # only active rows that are also mandatory are returned. Some
        # schedules can already have removed positions from the mandatory set.
        present = torch.zeros_like(in_range)
        valid_local = local[in_range]
        present[in_range] = active.index_select(0, valid_local) == mandatory[in_range]
        matched_local = local[present]
        actual = active.index_select(0, matched_local)
        # `torch.isin` emits indices in active-sequence order; both inputs are
        # sorted, so matched_local is already increasing.
        return ActiveIndexRows(local_rows=matched_local, absolute_positions=actual)

    def clear(self) -> None:
        self._entries.clear()
        self.hits = 0
        self.misses = 0


class PositionEmbeddingIndexCache:
    """Cache exact RoPE `index_select` results within one prefill.

    The key includes identities and versions for cosine, sine, and position
    indices. Inference tensors have no version counter but are immutable under
    `torch.inference_mode`; all other unversioned tensors bypass caching.
    """

    def __init__(self) -> None:
        self._entries: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
        self.hits = 0
        self.misses = 0
        self.bypasses = 0

    @staticmethod
    def _version(tensor: torch.Tensor) -> int | str | None:
        try:
            return int(tensor._version)
        except (AttributeError, RuntimeError):
            try:
                if torch.is_inference(tensor):
                    return "inference"
            except (AttributeError, RuntimeError):
                pass
            return None

    def select(self, cos: torch.Tensor, sin: torch.Tensor,
               positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if cos.ndim < 2 or sin.shape != cos.shape or positions.ndim != 1:
            raise ValueError("Expected matching RoPE tables and a 1-D position vector")
        if cos.shape[1] <= (int(positions.max()) if positions.numel() else -1):
            raise ValueError("Position index exceeds RoPE table length")
        versions = (self._version(cos), self._version(sin), self._version(positions))
        if any(v is None for v in versions):
            self.bypasses += 1
            self.misses += 1
            return cos.index_select(1, positions), sin.index_select(1, positions)
        key = (id(cos), versions[0], id(sin), versions[1],
               id(positions), versions[2], tuple(cos.shape), cos.dtype, str(cos.device))
        entry = self._entries.get(key)
        if entry is not None and entry[0] is cos and entry[1] is sin and entry[2] is positions:
            self.hits += 1
            return entry[3], entry[4]
        selected_cos = cos.index_select(1, positions)
        selected_sin = sin.index_select(1, positions)
        self._entries[key] = (cos, sin, positions, selected_cos, selected_sin)
        self.misses += 1
        return selected_cos, selected_sin

    def clear(self) -> None:
        self._entries.clear()
        self.hits = self.misses = self.bypasses = 0
