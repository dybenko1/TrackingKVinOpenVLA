"""Opt-in cache-buffer utilities for P4; no policy defaults are changed."""
from __future__ import annotations

import torch


class PersistentRollingBufferPool:
    """Two-buffer ping-pong storage for per-layer rolling K/V updates.

    The source tensor is never written. A destination buffer is selected whose
    storage does not alias the current source, populated with the full source,
    then updated at selected rows. Repeated calls alternate buffers, avoiding
    per-decision full-tensor allocation while retaining copy-on-write semantics.
    """

    def __init__(self):
        self.buffers: dict[tuple[int, str], list[torch.Tensor]] = {}
        self.next_slot: dict[tuple[int, str], int] = {}
        self.allocated_bytes = 0
        self.merge_calls = 0

    @staticmethod
    def _identity(tensor: torch.Tensor) -> tuple:
        return (int(tensor.data_ptr()), tuple(tensor.shape), tensor.dtype, tensor.device)

    def merge(self, layer: int, kind: str, source: torch.Tensor,
              fresh_rows: torch.Tensor, positions: torch.Tensor, *, axis: int = 2,
              validate_bounds: bool = True) -> torch.Tensor:
        if kind not in ("key", "value"):
            raise ValueError(f"Unexpected cache tensor kind: {kind}")
        if source.ndim != fresh_rows.ndim or source.ndim < axis + 1:
            raise ValueError("source and fresh_rows ranks are incompatible")
        idx = torch.as_tensor(positions, dtype=torch.long, device=source.device)
        if idx.ndim != 1 or fresh_rows.shape[axis] != idx.numel():
            raise ValueError("positions must match the fresh row count")
        if validate_bounds and idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= source.shape[axis]):
            raise ValueError("rolling update position is out of bounds")
        key = (int(layer), kind)
        if key not in self.buffers:
            a, b = torch.empty_like(source), torch.empty_like(source)
            self.buffers[key] = [a, b]
            self.next_slot[key] = 0
            self.allocated_bytes += a.numel() * a.element_size() + b.numel() * b.element_size()
        pair = self.buffers[key]
        source_id = self._identity(source)
        candidates = [i for i, buffer in enumerate(pair) if self._identity(buffer) != source_id]
        if not candidates:
            raise RuntimeError("No persistent destination buffer is independent of the source")
        slot = self.next_slot[key]
        if slot not in candidates:
            slot = candidates[0]
        destination = pair[slot]
        if destination.shape != source.shape or destination.dtype != source.dtype or destination.device != source.device:
            raise RuntimeError("Persistent buffer no longer matches source cache layout")
        destination.copy_(source)
        destination.index_copy_(axis, idx, fresh_rows.to(device=source.device, dtype=source.dtype))
        self.next_slot[key] = 1 - slot
        self.merge_calls += 1
        return destination
