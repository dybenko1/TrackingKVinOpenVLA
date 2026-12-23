"""KEEP-A persistence ordering over the unchanged V2 reusable-token budget.

This module is policy independent. It receives the final V2 reusable absolute
LM positions after semantic, gripper, and task-relevance filtering. The pinned
VLA-Cache consumer takes prefixes of this list at its existing pruning
boundaries, so ordering changes membership while list length and all budgets
remain unchanged.
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import numpy as np

NUM_PATCHES = 256
LM_VISUAL_OFFSET = 1  # position zero is BOS; patch p is LM position p+1
_ACTIVE: ContextVar["PersistenceOrdering | None"] = ContextVar("keep_a_state", default=None)


@dataclass
class OrderingSnapshot:
    threshold: int
    eligible_mask: np.ndarray
    streak_before: np.ndarray
    streak_after: np.ndarray
    persistent_mask: np.ndarray
    v2_positions: np.ndarray
    ordered_positions: np.ndarray

    def compact(self) -> dict[str, Any]:
        return {
            "threshold": int(self.threshold),
            "eligible_count": int(self.eligible_mask.sum()),
            "persistent_count": int(self.persistent_mask.sum()),
            "v2_positions": self.v2_positions.tolist(),
            "ordered_positions": self.ordered_positions.tolist(),
            "persistent_positions": (np.flatnonzero(self.persistent_mask) + LM_VISUAL_OFFSET).tolist(),
            "eligible_mask": self.eligible_mask.astype(np.uint8),
            "streak_before": self.streak_before.astype(np.uint16),
            "streak_after": self.streak_after.astype(np.uint16),
            "persistent_mask": self.persistent_mask.astype(np.uint8),
        }


class PersistenceOrdering:
    """Episode-local consecutive eligible-background streaks for S=1 or S=3."""

    def __init__(self, threshold: int):
        if threshold not in (1, 3):
            raise ValueError("KEEP-A threshold must be exactly 1 or 3")
        self.threshold = int(threshold)
        self.streak = np.zeros(NUM_PATCHES, dtype=np.uint16)
        self.decisions = 0
        self.last: OrderingSnapshot | None = None

    def reset_episode(self) -> None:
        self.streak.fill(0)
        self.decisions = 0
        self.last = None

    def snapshot_state(self) -> tuple[np.ndarray, int, OrderingSnapshot | None]:
        """Copy mutable state for a parity replay from an independently restored cache."""
        return self.streak.copy(), int(self.decisions), self.last

    def restore_state(self, snapshot: tuple[np.ndarray, int, OrderingSnapshot | None]) -> None:
        streak, decisions, last = snapshot
        if np.asarray(streak).shape != (NUM_PATCHES,):
            raise ValueError("invalid KEEP-A state snapshot")
        self.streak[:] = np.asarray(streak, dtype=np.uint16)
        self.decisions = int(decisions)
        self.last = last

    def order(self, v2_positions: Any) -> np.ndarray:
        """Observe this step's eligible set and return the same set in priority order.

        V2 positions are absolute LM positions. Persistent entries are sorted by
        longer streak, then row-major patch position. All other eligible entries
        retain V2's inherited order exactly.
        """
        positions = np.asarray(list(v2_positions), dtype=np.int64)
        if positions.ndim != 1:
            raise ValueError("V2 reusable positions must be a vector")
        if positions.size and (positions.min() < LM_VISUAL_OFFSET or positions.max() >= NUM_PATCHES + LM_VISUAL_OFFSET):
            raise ValueError("V2 position outside the 256 visual-token range")
        if len(np.unique(positions)) != len(positions):
            raise ValueError("V2 reusable positions contain duplicates")

        eligible = np.zeros(NUM_PATCHES, dtype=bool)
        if positions.size:
            eligible[positions - LM_VISUAL_OFFSET] = True
        before = self.streak.copy()
        self.streak[eligible] = np.minimum(self.streak[eligible].astype(np.uint32) + 1, 65535).astype(np.uint16)
        self.streak[~eligible] = 0
        persistent = eligible & (self.streak >= self.threshold)
        persistent_patch_ids = np.flatnonzero(persistent)
        if persistent_patch_ids.size:
            persistent_patch_ids = persistent_patch_ids[np.lexsort((persistent_patch_ids, -self.streak[persistent_patch_ids].astype(np.int64)))]
        persistent_positions = persistent_patch_ids + LM_VISUAL_OFFSET
        persistent_set = set(int(x) for x in persistent_positions)
        fallback_positions = [int(x) for x in positions.tolist() if int(x) not in persistent_set]
        ordered = np.asarray([*persistent_positions.tolist(), *fallback_positions], dtype=np.int64)
        if len(ordered) != len(positions) or set(ordered.tolist()) != set(positions.tolist()):
            raise RuntimeError("KEEP-A changed the V2 reusable-token population")
        self.decisions += 1
        self.last = OrderingSnapshot(
            threshold=self.threshold,
            eligible_mask=eligible,
            streak_before=before,
            streak_after=self.streak.copy(),
            persistent_mask=persistent.copy(),
            v2_positions=positions.copy(),
            ordered_positions=ordered.copy(),
        )
        return ordered


def set_active_state(state: PersistenceOrdering | None):
    """Set the process-local selector used by the existing passive V2 hook."""
    return _ACTIVE.set(state)


def reset_active_state(token) -> None:
    _ACTIVE.reset(token)


def get_active_state() -> PersistenceOrdering | None:
    return _ACTIVE.get()


def boundary_prefixes(ordered_positions: Any, schedule: Any,
                      boundaries: tuple[int, ...] = (2, 6, 9, 11)) -> dict[str, list[int]]:
    """Replay the pinned Llama top-k prefix arithmetic and monotone growth.

    Keep multiplication in the schedule tensor's native scalar dtype (normally
    float32) before Python's ``int`` truncation, matching the runtime exactly.
    """
    positions = [int(x) for x in ordered_positions]
    result: dict[str, list[int]] = {}
    cumulative = 0
    for layer_idx in boundaries:
        if layer_idx >= len(schedule):
            raise ValueError(f"schedule has no layer index {layer_idx}")
        raw_top_k = max(1, int(schedule[layer_idx] * len(positions)))
        if cumulative <= raw_top_k:
            cumulative = raw_top_k
        result[str(layer_idx)] = positions[:cumulative]
    return result
