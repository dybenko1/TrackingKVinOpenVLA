"""Budget-matched temporal/relevance selection utilities for Phase D.

These CPU-only helpers keep the original mandatory refresh set intact and
replace only the optional attention ranking. They do not modify any cache or
policy implementation.
"""
from __future__ import annotations

import numpy as np


def rank_normalize(values: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Map eligible scores to deterministic [0,1] ordinal ranks.

    Higher source scores receive higher rank. Equal scores are ordered by the
    ascending original visual-token index, matching deterministic token order.
    Noneligible entries remain zero and never participate in selection.
    """
    x = np.asarray(values, dtype=np.float64)
    mask = np.asarray(eligible, dtype=bool)
    if x.shape != (256,) or mask.shape != (256,):
        raise ValueError("values and eligible must have length 256")
    if not np.isfinite(x).all():
        raise ValueError("ranking input contains nonfinite values")
    ids = np.flatnonzero(mask)
    out = np.zeros(256, dtype=np.float64)
    if ids.size <= 1:
        if ids.size: out[ids] = 1.0
        return out
    order = ids[np.lexsort((ids, x[ids]))]
    out[order] = np.arange(ids.size, dtype=np.float64) / float(ids.size - 1)
    return out


def budget_matched_refresh(semantic_fg: np.ndarray, gripper: np.ndarray,
                           streak_due: np.ndarray, original_attention: np.ndarray,
                           relevance: np.ndarray, drift: np.ndarray,
                           alpha: float) -> dict:
    """Select exactly the original unique optional-refresh budget.

    Alpha=1 returns the saved original attention mask minus overlaps with the
    mandatory set, establishing an exact control. Other alpha values rank all
    eligible nonmandatory tokens by rank-normalized attention relevance and
    source-aligned feature drift.
    """
    sem, grip, due, old = [np.asarray(x, dtype=bool) for x in
                           (semantic_fg, gripper, streak_due, original_attention)]
    if any(x.shape != (256,) for x in (sem, grip, due, old)):
        raise ValueError("all masks must have length 256")
    if not np.isfinite(float(alpha)) or not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be in [0,1]")
    mandatory = sem | grip | due
    eligible = ~mandatory
    baseline_optional = old & eligible
    budget = int(baseline_optional.sum())
    if np.any(old & sem) or np.any(old & grip):
        raise ValueError("saved attention mask overlaps semantic/gripper mandatory refresh")
    if alpha == 1.0:
        optional = baseline_optional.copy()
        relevance_rank = rank_normalize(relevance, eligible)
        drift_rank = rank_normalize(drift, eligible)
    else:
        relevance_rank = rank_normalize(relevance, eligible)
        drift_rank = rank_normalize(drift, eligible)
        risk = float(alpha) * relevance_rank + (1.0 - float(alpha)) * drift_rank
        ids = np.flatnonzero(eligible)
        ordered = ids[np.lexsort((ids, -risk[ids]))]
        optional = np.zeros(256, dtype=bool)
        optional[ordered[:budget]] = True
    if int(optional.sum()) != budget or np.any(optional & mandatory):
        raise RuntimeError("Budget-matched optional refresh violated its count or mask partition")
    fresh = mandatory | optional
    return {"mandatory": mandatory, "eligible": eligible, "optional": optional,
            "fresh": fresh, "reused": ~fresh, "budget": budget,
            "original_optional": baseline_optional, "relevance_rank": relevance_rank,
            "drift_rank": drift_rank,
            "overlap_original_optional": int((optional & baseline_optional).sum()),
            "additional_unique_refreshes": int(optional.sum())}


def nested_removal_order(eligible: np.ndarray, relevance: np.ndarray,
                         drift: np.ndarray, *, kind: str,
                         alpha: float = 0.5) -> np.ndarray:
    """Order candidates for removal, least relevant/stable first."""
    mask = np.asarray(eligible, dtype=bool)
    if mask.shape != (256,):
        raise ValueError("eligible must have length 256")
    ids = np.flatnonzero(mask)
    rel = rank_normalize(relevance, mask)
    drf = rank_normalize(drift, mask)
    if kind == "attention_only":
        priority = rel
    elif kind == "drift_only":
        priority = drf
    elif kind == "combined":
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError("alpha must be in [0,1]")
        priority = float(alpha) * rel + (1.0 - float(alpha)) * drf
    else:
        raise ValueError(f"unknown order kind: {kind}")
    # Low priority (less important / more stable) is removed first; tie by
    # ascending patch index so schedules are reproducible.
    return ids[np.lexsort((ids, priority[ids]))].astype(np.int64)
