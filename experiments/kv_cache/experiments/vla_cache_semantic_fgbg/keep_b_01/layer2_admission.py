"""Pure definition of KEEP-B's additional layer-2 reusable prefix."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Layer2Admission:
    candidate_count: int
    native_target: object
    expanded_target: object
    added_count: object
    native_proportion: object
    expanded_proportion: object


def layer2_admission(candidate_count: int, native_proportion: float,
                     extra_fraction: float) -> Layer2Admission:
    """Match pinned VLA-Cache `max(1, int(p*n))`, then append floor(f*A2).

    C is already ordered by V2. The upstream layer selects `C[:top_k]`, so the
    schedule increase preserves the exact V2 prefix and its tie/order rules.
    """
    n = int(candidate_count)
    p = float(native_proportion)
    f = float(extra_fraction)
    if n < 0 or not 0.0 <= f <= 1.0 or not math.isfinite(p):
        raise ValueError("invalid candidate count, schedule proportion, or admission fraction")
    if n == 0:
        return Layer2Admission(0, 0, 0, 0, p, p)
    native = max(1, min(n, int(p * n)))
    additional = math.floor(f * (n - native))
    expanded = native + additional
    # A half-row margin ensures float32 rounding cannot make upstream int(p*n)
    # fall one row short. Full selection is represented by exactly 1.0.
    expanded_p = 1.0 if expanded == n else min(1.0, (expanded + 0.5) / n)
    return Layer2Admission(n, native, expanded, additional, p, expanded_p)


def expanded_schedule(schedule, candidate_count: int, extra_fraction: float):
    """Return a clone with only element 2 modified; preserve B0 byte-for-byte."""
    if len(schedule) <= 2:
        raise ValueError(f"VLA-Cache schedule lacks layer index 2: length={len(schedule)}")
    if extra_fraction == 0.0 or candidate_count == 0:
        native_p = float(schedule[2].item() if hasattr(schedule[2], "item") else schedule[2])
        return schedule, layer2_admission(candidate_count, native_p, extra_fraction)
    if hasattr(schedule, "clone"):
        import torch
        n = int(candidate_count)
        clone = schedule.clone()
        # Keep arithmetic on the schedule's device. The inherited Llama code
        # already synchronizes once to convert its layer-2 top-k to Python int.
        # Do not add an earlier device->host sync to the policy path.
        native_target = torch.floor(schedule[2] * n).to(torch.int64).clamp(1, n)
        added = torch.floor((n - native_target).to(schedule.dtype) * float(extra_fraction)).to(torch.int64)
        expanded = native_target + added
        proportion = torch.where(expanded >= n, torch.ones_like(schedule[2]),
                                 (expanded.to(schedule.dtype) + 0.5) / n)
        clone[2] = proportion
        result = Layer2Admission(n, native_target, expanded, added, schedule[2], proportion)
        return clone, result
    native_p = float(schedule[2])
    result = layer2_admission(candidate_count, native_p, extra_fraction)
    if result.added_count == 0:
        return schedule, result
    clone = list(schedule)
    clone[2] = result.expanded_proportion
    return clone, result
