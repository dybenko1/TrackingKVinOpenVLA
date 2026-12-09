"""VLA-Cache-inspired hidden-state skipping over a full cached K/V context.

The module is opt-in and does not alter OpenVLA or Transformers globally. It
patches only the decoder layers during one prefill/generation call. Original
position IDs are retained, all visual K/V positions remain in the attention
context, and only the active query hidden states are progressively reduced.
"""
from __future__ import annotations

import math
import time
import types
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import torch

from experiments.kv_cache.experiments.level1_level2_execution_optimization.ceo_v2_level2_execution import (
    ActivePositionIndexPlan,
    PositionEmbeddingIndexCache,
)


def nested_removal_schedule(candidate_count: int, *, kind: str) -> tuple[tuple[int, float], ...]:
    """Return declared (zero-based block, cumulative fraction) pruning points."""
    if candidate_count < 0:
        raise ValueError("candidate_count must be nonnegative")
    if kind == "c0":
        return ()
    if kind == "c1":
        return ((5, 1.0),)  # all candidates removed after blocks 0..5
    if kind == "c2":
        return ((2, 0.25), (6, 0.50), (9, 0.75), (11, 1.0))
    raise ValueError(f"unknown hidden-state schedule: {kind}")


def make_rectangular_causal_mask(full_mask: torch.Tensor | None,
                                 active_positions: torch.Tensor,
                                 full_length: int, *,
                                 dtype: torch.dtype,
                                 device: torch.device) -> torch.Tensor:
    """Slice/construct additive causal mask [B,1,M,N] using absolute queries.

    A rectangular SDPA mask cannot use a generic lower triangle: query row 0
    may correspond to original position 17, for example. This function keeps
    the original key positions and applies causal visibility to absolute
    positions. Existing padding/additive restrictions are preserved.
    """
    pos = torch.as_tensor(active_positions, dtype=torch.long, device=device)
    if pos.ndim != 1 or (pos.numel() and (int(pos.min()) < 0 or int(pos.max()) >= full_length)):
        raise ValueError("active_positions must be valid absolute sequence indices")
    key_pos = torch.arange(full_length, dtype=torch.long, device=device)
    causal = key_pos[None, :] <= pos[:, None]
    if full_mask is None:
        out = torch.zeros((1, 1, pos.numel(), full_length), dtype=dtype, device=device)
        return out.masked_fill(~causal[None, None], torch.finfo(dtype).min)

    mask = full_mask.to(device=device)
    if mask.ndim == 2:
        if mask.shape[-1] != full_length:
            raise ValueError(f"key padding mask has length {mask.shape[-1]}, expected {full_length}")
        # Tokenizer masks are commonly integer 0/1. Treat those as keep masks;
        # converting them to additive attention bias would incorrectly unmask
        # padding positions whose value is zero.
        binary_keep = (mask.dtype == torch.bool or not mask.is_floating_point() or
                       (mask.numel() == 0 or (float(mask.min()) >= 0.0 and float(mask.max()) <= 1.0)))
        if binary_keep:
            allowed = (mask > 0)[:, None, None, :] & causal[None, None]
            out = torch.zeros(allowed.shape, dtype=dtype, device=device)
            return out.masked_fill(~allowed, torch.finfo(dtype).min)
        additive = mask[:, None, None, :].to(dtype=dtype)
        out = additive.expand(-1, 1, pos.numel(), -1).clone()
        return out.masked_fill(~causal[None, None], torch.finfo(dtype).min)
    if mask.ndim != 4:
        raise ValueError(f"Unsupported attention mask rank {mask.ndim}")
    if mask.shape[-1] != full_length:
        raise ValueError(f"attention mask key length {mask.shape[-1]} != {full_length}")
    # Full [B,1,N,N] causal masks retain their query rows. A broadcast [B,1,1,N]
    # mask represents only key/padding restrictions and is expanded instead.
    if mask.shape[-2] == full_length:
        sliced = mask.index_select(-2, pos)
    elif mask.shape[-2] == 1:
        sliced = mask.expand(-1, -1, pos.numel(), -1)
    else:
        raise ValueError(f"Unsupported attention mask query length {mask.shape[-2]}")
    if sliced.dtype == torch.bool:
        allowed = sliced & causal[None, None]
        out = torch.zeros(allowed.shape, dtype=dtype, device=device)
        return out.masked_fill(~allowed, torch.finfo(dtype).min)
    out = sliced.to(dtype=dtype).clone()
    return out.masked_fill(~causal[None, None], torch.finfo(dtype).min)


class RectangularCausalMaskCache:
    """Per-prefill memoization keyed by the exact mask and active-position tensors.

    C2 keeps active positions unchanged between its declared pruning boundaries.
    The input attention mask is also read-only during one decoder prefill. Cache
    entries retain strong references to both key tensors, and tensor version
    counters invalidate entries after in-place changes. A new active-position
    tensor after pruning naturally selects a different entry.
    """
    def __init__(self):
        self._entries: dict[tuple[Any, ...], tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _version(tensor: torch.Tensor | None):
        if tensor is None:
            return None
        try:
            return int(tensor._version)
        except (AttributeError, RuntimeError):
            # Inference tensors intentionally omit a version counter. The
            # attention mask is read-only within a single model prefill, so
            # identity is still a valid per-prefill key for that tensor.
            try:
                if torch.is_inference(tensor):
                    return "inference"
            except (AttributeError, RuntimeError):
                pass
            return None

    def get(self, full_mask: torch.Tensor | None,
            active_positions: torch.Tensor,
            full_length: int, *, dtype: torch.dtype,
            device: torch.device) -> torch.Tensor:
        # If version tracking is unavailable for either tensor, bypass reuse.
        mask_version = self._version(full_mask)
        position_version = self._version(active_positions)
        if position_version is None or (full_mask is not None and mask_version is None):
            self.misses += 1
            return make_rectangular_causal_mask(full_mask, active_positions, full_length,
                dtype=dtype, device=device)
        key = (id(full_mask), mask_version, id(active_positions), position_version,
               int(full_length), dtype, str(device))
        entry = self._entries.get(key)
        if entry is not None and entry[0] is full_mask and entry[1] is active_positions:
            self.hits += 1
            return entry[2]
        mask = make_rectangular_causal_mask(full_mask, active_positions, full_length,
            dtype=dtype, device=device)
        self._entries[key] = (full_mask, active_positions, mask)
        self.misses += 1
        return mask

    def clear(self):
        self._entries.clear()
        self.hits = 0
        self.misses = 0


def active_attention_relevance(module: Any, q_rot: torch.Tensor, full_k: torch.Tensor,
                               full_mask: torch.Tensor | None,
                               active_positions: torch.Tensor,
                               full_length: int) -> tuple[np.ndarray, float]:
    """Stage-3C style language-query→visual-key relevance for reduced Q rows."""
    if q_rot.ndim != 4 or q_rot.shape[0] != 1 or full_k.ndim != 4:
        raise ValueError("Expected batch-one [B,H,S,D] query and key tensors")
    if full_k.shape[-2] != full_length:
        raise ValueError("K/V context must retain the complete original sequence")
    q_positions = torch.as_tensor(active_positions, dtype=torch.long, device=q_rot.device)
    lang = q_positions[q_positions >= 257]
    if not lang.numel():
        raise ValueError("No language query rows remain for task relevance")
    if q_rot.shape[-2] != q_positions.numel():
        raise ValueError("Active Q rows do not map to active original positions")
    q_local = torch.searchsorted(q_positions, lang)
    q = q_rot.index_select(-2, q_local).float()
    groups = q.shape[1] // full_k.shape[1]
    if groups < 1 or q.shape[1] % full_k.shape[1]:
        raise ValueError("Unsupported query/key head grouping")
    from transformers.models.llama.modeling_llama import repeat_kv
    k = repeat_kv(full_k, groups).float()
    logits = torch.matmul(q, k.transpose(-1, -2)) * float(module.scaling)
    key_pos = torch.arange(full_length, device=q.device)
    allowed = key_pos[None, :] <= lang[:, None]
    if full_mask is not None:
        mask = full_mask.to(q.device)
        if mask.ndim == 4 and mask.shape[-2] == full_length:
            mask = mask.index_select(-2, lang)
        elif mask.ndim == 4 and mask.shape[-2] == 1:
            mask = mask.expand(-1, -1, lang.numel(), -1)
        elif mask.ndim == 2:
            binary_keep = (mask.dtype == torch.bool or not mask.is_floating_point() or
                           (mask.numel() == 0 or (float(mask.min()) >= 0.0 and float(mask.max()) <= 1.0)))
            if binary_keep:
                allowed = allowed[None, None] & (mask > 0)[:, None, None, :]
                mask = None
            else:
                mask = mask[:, None, None, :]
        if mask is None:
            pass
        elif mask.dtype == torch.bool:
            allowed = allowed[None, None] & mask
        elif mask.ndim == 4:
            cutoff = torch.finfo(mask.dtype).min / 2 if mask.is_floating_point() else 0
            allowed = allowed[None, None] & (mask > cutoff)
        else:
            raise ValueError(f"Unsupported attention mask shape {tuple(mask.shape)}")
    else:
        allowed = allowed[None, None]
    probs = torch.softmax(logits.masked_fill(~allowed, torch.finfo(logits.dtype).min), dim=-1)
    score = probs[..., 1:257].mean(dim=(0, 1, 2))
    if tuple(score.shape) != (256,) or not torch.isfinite(score).all():
        raise RuntimeError("Task relevance must map to 256 finite visual patch positions")
    return score.detach().cpu().numpy().astype(np.float32), float((probs.sum(-1) - 1).abs().max())


@dataclass
class BoundaryRecord:
    layer: int
    target_fraction: float
    removed_count: int
    active_count: int
    removed_positions: list[int]


class NestedHiddenStateSchedule:
    """Monotonically remove low-relevance eligible BG rows at fixed boundaries."""
    def __init__(self, full_length: int, eligible_visual_mask: np.ndarray,
                 relevance: np.ndarray, *, visual_start: int = 1,
                 schedule: Iterable[tuple[int, float]] = (),
                 ordering: str = "lowest_relevance"):
        eligible = np.asarray(eligible_visual_mask, dtype=bool)
        rel = np.asarray(relevance, dtype=np.float32)
        if eligible.shape != (256,) or rel.shape != (256,) or not np.isfinite(rel).all():
            raise ValueError("Schedule inputs must be eligible/relevance vectors of length 256")
        if full_length < visual_start + 256:
            raise ValueError("Full sequence is shorter than the 256-token visual span")
        if ordering not in ("lowest_relevance", "lowest_drift", "combined"):
            raise ValueError(f"Unknown candidate ordering {ordering}")
        self.full_length = int(full_length)
        self.visual_start = int(visual_start)
        self.schedule = tuple((int(layer), float(frac)) for layer, frac in schedule)
        if any(not 0 <= frac <= 1 for _, frac in self.schedule):
            raise ValueError("Removal fractions must be within [0,1]")
        if list(x[0] for x in self.schedule) != sorted(set(x[0] for x in self.schedule)):
            raise ValueError("Pruning boundaries must be unique and ascending")
        if any(self.schedule[i][1] > self.schedule[i + 1][1] for i in range(len(self.schedule)-1)):
            raise ValueError("Cumulative removal fractions must be nested")
        self.eligible = eligible.copy()
        self.relevance = rel.copy()
        self.candidates = np.flatnonzero(eligible).astype(np.int64)
        # Rank is deterministic. Equal scores use original row-major patch ID.
        self.order = self.candidates[np.lexsort((self.candidates, self.relevance[self.candidates]))]
        self.removed = np.zeros(256, dtype=bool)
        self.active = torch.arange(self.full_length, dtype=torch.long)
        self.records: list[BoundaryRecord] = []
        self._boundary_map = dict(self.schedule)

    def reset(self, device: torch.device):
        self.active = torch.arange(self.full_length, dtype=torch.long, device=device)
        self.removed[:] = False
        self.records.clear()

    def prune_after_layer(self, layer: int, hidden_states: torch.Tensor) -> torch.Tensor:
        if layer not in self._boundary_map:
            if hidden_states.shape[-2] != self.active.numel():
                raise RuntimeError("Hidden rows no longer match active absolute positions")
            return hidden_states
        target_fraction = self._boundary_map[layer]
        target = int(math.floor(len(self.order) * target_fraction + 0.5))
        already = int(self.removed.sum())
        remove = self.order[already:target]
        if remove.size:
            self.removed[remove] = True
            absolute = torch.as_tensor(remove + self.visual_start, dtype=torch.long, device=self.active.device)
            keep = ~torch.isin(self.active, absolute)
            if not bool(keep.all()):
                hidden_states = hidden_states.index_select(1, torch.nonzero(keep, as_tuple=False).flatten())
                self.active = self.active[keep]
        if hidden_states.shape[-2] != self.active.numel():
            raise RuntimeError("Pruned hidden-state rows do not match active positions")
        self.records.append(BoundaryRecord(layer, target_fraction, int(remove.size),
            int(self.active.numel()), (remove + self.visual_start).astype(int).tolist()))
        return hidden_states


class HiddenStateSkipContext:
    """Patch the existing 32 Llama blocks for one reduced-query prefill.

    ``fresh_visual_mask`` is exactly the S1 hybrid refresh mask. All nonvisual
    positions and selected visual positions get current K/V; omitted candidate
    rows remain in the complete cached K/V context. Hidden-state removal is
    nested and only affects query, output-projection and MLP rows.
    """
    hidden_state_skip = True

    def __init__(self, model: Any, source_cache: Any, layout: dict[str, Any],
                 fresh_visual_mask: np.ndarray, schedule: NestedHiddenStateSchedule,
                 storage: Any, *, capture_attention: bool = True,
                 diagnostic_snapshot: bool = False, relevance_provider=None,
                 expected_decode_calls: int | None = None,
                 use_index_plan: bool = False, use_rope_index_cache: bool = False):
        self.model = model
        self.source = source_cache
        self.layout = dict(layout)
        self.full_length = int(layout["prefill_length"])
        self.fresh_visual = np.asarray(fresh_visual_mask, dtype=bool)
        if self.fresh_visual.shape != (256,):
            raise ValueError("fresh_visual_mask must have 256 entries")
        if schedule.full_length != self.full_length:
            raise ValueError("Hidden-state schedule and cache lengths differ")
        self.schedule = schedule
        self.schedule_template = tuple(schedule.schedule)
        self.rank_relevance = schedule.relevance.copy()
        self.ordering = "lowest_relevance"
        self.relevance_provider = relevance_provider
        self.expected_decode_calls = (None if expected_decode_calls is None
                                      else int(expected_decode_calls))
        if self.expected_decode_calls is not None and self.expected_decode_calls < 0:
            raise ValueError("expected_decode_calls must be nonnegative")
        self.storage = storage
        # fast_policy_call_with_ids uses this protocol name for transaction
        # completion; the storage strategy remains explicit in `storage`.
        self.inplace_storage = storage
        self.capture_attention = bool(capture_attention)
        self.diagnostic_snapshot = bool(diagnostic_snapshot)
        self._rectangular_mask_cache = RectangularCausalMaskCache()
        # Opt-in CEO-V2 Level-2 execution-only candidates. Defaults preserve
        # every existing Level-2 run and its output fingerprint.
        self.use_index_plan = bool(use_index_plan)
        self.use_rope_index_cache = bool(use_rope_index_cache)
        self._active_index_plan = ActivePositionIndexPlan() if self.use_index_plan else None
        self._position_embedding_cache = (
            PositionEmbeddingIndexCache() if self.use_rope_index_cache else None)
        self._mandatory_absolute_positions = None
        self._candidate_transaction_positions: tuple[int, ...] | None = None
        self._candidate_mask_history = []
        if self.use_index_plan and self.diagnostic_snapshot:
            self._candidate_mask_history.append({
                "event": "constructor",
                "fresh_visual_count": int(self.fresh_visual.sum()),
                "schedule_eligible_count": int(self.schedule.eligible.sum()),
                "schedule_order_count": int(self.schedule.order.size),
                "active_tensor_id": id(self.schedule.active),
            })
        self.source_snapshot = None
        self.original_forwards: dict[int, Any] = {}
        self.scores = None
        self.row_sum_max_error = None
        self.capture_ms = 0.0
        self.diag = {"layers": [], "rows_by_layer": [], "active_rows_by_layer": [],
                     "unexpected": [], "decode_rows_by_layer": []}
        self.mask = self.fresh_visual.copy()
        self._started = False

    def set_mask(self, mask: np.ndarray):
        value = np.asarray(mask, dtype=bool)
        if value.shape != (256,):
            raise ValueError("Need one 256-position refresh mask")
        if self.use_index_plan and self.diagnostic_snapshot:
            self._candidate_mask_history.append({
                "event": "set_mask_before_rebuild",
                "fresh_visual_count": int(value.sum()),
                "schedule_eligible_count": int(self.schedule.eligible.sum()),
                "schedule_order_count": int(self.schedule.order.size),
                "active_tensor_id": id(self.schedule.active),
            })
        self.mask = value.copy()
        self.fresh_visual = value.copy()
        # In the live path this callback runs inside the model forward: the
        # manager context has already entered, but the DINO tap runs before
        # the first Llama decoder layer. Rebuild the index-plan's mandatory
        # absolute positions together with the schedule so the first decoder
        # layer sees the selected mask rather than the factory's all-true
        # placeholder.
        if self.use_index_plan and self._started:
            self._refresh_mandatory_absolute_positions()
        if self.relevance_provider is not None:
            relevance = np.asarray(self.relevance_provider(), dtype=np.float32)
            if relevance.shape != (256,) or not np.isfinite(relevance).all():
                raise RuntimeError("Previous-step relevance provider returned an invalid 256-vector")
            self.rank_relevance = relevance.copy()
        # The live S1 selector supplies the exact same refresh mask to every
        # Level-2 schedule. Rebuild only the eligible ordering after selection.
        active_positions = self.schedule.active
        self.schedule = NestedHiddenStateSchedule(
            self.full_length, ~self.fresh_visual, self.rank_relevance,
            visual_start=self.schedule.visual_start,
            schedule=self.schedule_template, ordering=self.ordering)
        self.schedule.active = active_positions
        if self.use_index_plan and self.diagnostic_snapshot:
            self._candidate_mask_history.append({
                "event": "set_mask_after_rebuild",
                "fresh_visual_count": int(self.fresh_visual.sum()),
                "schedule_eligible_count": int(self.schedule.eligible.sum()),
                "schedule_order_count": int(self.schedule.order.size),
                "active_tensor_id": id(self.schedule.active),
            })
        self._candidate_transaction_positions = None
        if self._active_index_plan is not None:
            self._active_index_plan.clear()
        if self._position_embedding_cache is not None:
            self._position_embedding_cache.clear()

    def _refresh_mandatory_absolute_positions(self):
        """Refresh sorted CLS, selected visual, and language cache-write rows."""
        visual_start = int(self.layout["visual"][0])
        language_start, language_end = map(int, self.layout["language"])
        mandatory = np.concatenate((np.array([0], np.int64),
            np.flatnonzero(self.fresh_visual).astype(np.int64) + visual_start,
            np.arange(language_start, language_end + 1, dtype=np.int64)))
        if mandatory.size > 1 and np.any(mandatory[1:] <= mandatory[:-1]):
            raise RuntimeError("Mandatory token positions are not sorted and unique")
        device = self.schedule.active.device
        self._mandatory_absolute_positions = torch.as_tensor(
            mandatory, dtype=torch.long, device=device)

    def __enter__(self):
        from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import cache_identity_signature, cache_layers
        layers = self.model.language_model.model.layers
        if len(layers) != 32:
            raise RuntimeError(f"Expected 32 Llama layers, got {len(layers)}")
        if len(cache_layers(self.source)) != 32:
            raise RuntimeError("Rolling source must contain 32 full K/V layers")
        for li, (key, value) in enumerate(cache_layers(self.source)):
            if key.shape[-2] != self.full_length or value.shape[-2] != self.full_length:
                raise RuntimeError(f"Layer {li} cache context length is not the original prefill length")
        self.source_versions = cache_identity_signature(self.source)
        self.schedule.reset(cache_layers(self.source)[0][0].device)
        self._candidate_transaction_positions = None
        if self.use_index_plan and self.diagnostic_snapshot:
            self.diag["selection_mask_state_before_context_entry"] = {
                "mask_set_calls": sum(1 for x in self._candidate_mask_history
                                       if x["event"] == "set_mask_after_rebuild"),
                "history": list(self._candidate_mask_history),
                "fresh_visual_count": int(self.fresh_visual.sum()),
                "schedule_eligible_count": int(self.schedule.eligible.sum()),
                "schedule_order_count": int(self.schedule.order.size),
                "active_tensor_id": id(self.schedule.active),
            }
        if self.use_index_plan:
            self._refresh_mandatory_absolute_positions()
        if self.diagnostic_snapshot:
            self.source_snapshot = [(k.detach().clone(), v.detach().clone())
                                    for k, v in cache_layers(self.source)]
        if self.storage is not None:
            self.storage.begin(self.source)
        for li, layer in enumerate(layers):
            original = layer.forward
            self.original_forwards[li] = original

            def forward(module, hidden_states, attention_mask=None, position_ids=None,
                        past_key_value=None, output_attentions=False, use_cache=False,
                        cache_position=None, position_embeddings=None, _li=li, **kwargs):
                if hidden_states.shape[-2] == 1:
                    self.diag["decode_rows_by_layer"].append({"layer": _li, "rows": 1})
                    return self.original_forwards[_li](hidden_states,
                        attention_mask=attention_mask, position_ids=position_ids,
                        past_key_value=past_key_value, output_attentions=output_attentions,
                        use_cache=use_cache, cache_position=cache_position,
                        position_embeddings=position_embeddings, **kwargs)
                if hidden_states.shape[0] != 1 or past_key_value is None or position_embeddings is None:
                    raise RuntimeError("Hidden-state skip requires batch-one cached Llama prefill")
                active = self.schedule.active
                if hidden_states.shape[-2] != active.numel():
                    raise RuntimeError(f"Layer {_li} has {hidden_states.shape[-2]} hidden rows for {active.numel()} active IDs")
                if hasattr(past_key_value, "get_seq_length") and int(past_key_value.get_seq_length(_li)) != 0:
                    raise RuntimeError("Prefill cache unexpectedly contains stale tokens before rectangular attention")
                attn = module.self_attn
                residual = hidden_states
                normed = module.input_layernorm(hidden_states)
                b, active_len, _ = normed.shape
                q_heads = attn.q_proj.out_features // attn.head_dim
                kv_heads = attn.k_proj.out_features // attn.head_dim
                q_raw = attn.q_proj(normed).view(b, active_len, q_heads, attn.head_dim).transpose(1, 2)
                cos, sin = position_embeddings
                if self._position_embedding_cache is not None:
                    q_cos, q_sin = self._position_embedding_cache.select(cos, sin, active)
                else:
                    q_cos = cos.index_select(1, active)
                    q_sin = sin.index_select(1, active)
                from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv
                q_rot, _ = apply_rotary_pos_emb(q_raw, q_raw, q_cos, q_sin)

                visual_start, visual_end = self.layout["visual"]
                if self._active_index_plan is not None:
                    # Cache exact row mapping across layers until pruning
                    # replaces the active-position tensor.
                    fresh_rows = self._active_index_plan.get(
                        active, self._mandatory_absolute_positions)
                    fresh_local = fresh_rows.local_rows
                    fresh_positions = fresh_rows.absolute_positions
                else:
                    fresh_abs = np.flatnonzero(self.fresh_visual).astype(np.int64) + int(visual_start)
                    mandatory_abs_np = np.concatenate((np.array([0], np.int64), fresh_abs,
                        np.arange(int(self.layout["language"][0]), int(self.layout["language"][1]) + 1, dtype=np.int64)))
                    mandatory_abs = torch.as_tensor(mandatory_abs_np, dtype=torch.long, device=active.device)
                    # Every mandatory row must remain active at every selected layer boundary.
                    local_fresh_mask = torch.isin(active, mandatory_abs)
                    fresh_local = torch.nonzero(local_fresh_mask, as_tuple=False).flatten()
                    fresh_positions = active.index_select(0, fresh_local)
                if self.use_index_plan and self.diagnostic_snapshot:
                    current_tuple = tuple(int(x) for x in fresh_positions.detach().cpu().tolist())
                    previous_tuple = self._candidate_transaction_positions
                    if previous_tuple is None:
                        self._candidate_transaction_positions = current_tuple
                    elif current_tuple != previous_tuple:
                        reference_local = torch.nonzero(
                            torch.isin(active, self._mandatory_absolute_positions),
                            as_tuple=False).flatten()
                        reference_positions = active.index_select(0, reference_local)
                        reference_tuple = tuple(int(x) for x in reference_positions.detach().cpu().tolist())
                        n = min(len(previous_tuple), len(current_tuple))
                        first_difference = next((i for i in range(n)
                            if previous_tuple[i] != current_tuple[i]), None)
                        previous_value = (previous_tuple[first_difference]
                            if first_difference is not None else None)
                        current_value = (current_tuple[first_difference]
                            if first_difference is not None else None)
                        missing_from_current = sorted(set(previous_tuple) - set(current_tuple))[:12]
                        added_in_current = sorted(set(current_tuple) - set(previous_tuple))[:12]
                        matches_reference = current_tuple == reference_tuple
                        raise RuntimeError(
                            "Level-2 candidate changes cache-write positions across decoder layers: "
                            f"layer={_li}, prior_len={len(previous_tuple)}, current_len={len(current_tuple)}, "
                            f"first_difference_index={first_difference}, prior_value={previous_value}, "
                            f"current_value={current_value}, missing={missing_from_current}, "
                            f"added={added_in_current}, active_len={active.numel()}, "
                            f"active_id={id(active)}, plan_hits={self._active_index_plan.hits}, "
                            f"plan_misses={self._active_index_plan.misses}, "
                            f"candidate_matches_torch_isin={matches_reference}, "
                            f"current_equals_previous={current_tuple == previous_tuple}, "
                            f"mask_set_history={self._candidate_mask_history}"
                        )
                fresh_hidden = normed.index_select(1, fresh_local)
                k_heads = attn.k_proj.out_features // attn.head_dim
                fresh_k_raw = attn.k_proj(fresh_hidden).view(b, fresh_hidden.shape[1], k_heads, attn.head_dim).transpose(1, 2)
                fresh_v = attn.v_proj(fresh_hidden).view(b, fresh_hidden.shape[1], kv_heads, attn.head_dim).transpose(1, 2)
                if self._position_embedding_cache is not None:
                    fk_cos, fk_sin = self._position_embedding_cache.select(cos, sin, fresh_positions)
                else:
                    fk_cos, fk_sin = cos.index_select(1, fresh_positions), sin.index_select(1, fresh_positions)
                _, fresh_k = apply_rotary_pos_emb(fresh_k_raw, fresh_k_raw, fk_cos, fk_sin)
                old_k = self.source.key_cache[_li]
                old_v = self.source.value_cache[_li]
                if self.storage is not None:
                    key = self.storage.update(_li, "key", old_k, fresh_k, fresh_positions, axis=2)
                    value = self.storage.update(_li, "value", old_v, fresh_v, fresh_positions, axis=2)
                else:
                    key, value = old_k.clone(), old_v.clone()
                    key.index_copy_(2, fresh_positions, fresh_k.to(key.dtype))
                    value.index_copy_(2, fresh_positions, fresh_v.to(value.dtype))
                causal_mask = self._rectangular_mask_cache.get(attention_mask, active,
                    self.full_length, dtype=q_rot.dtype, device=q_rot.device)
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                key_context, value_context = past_key_value.update(key, value, _li, cache_kwargs)
                if int(key_context.shape[-2]) != self.full_length or int(value_context.shape[-2]) != self.full_length:
                    raise RuntimeError("Rectangular attention lost full original K/V context")
                backend = getattr(attn.config, "_attn_implementation", None)
                if backend != "sdpa":
                    raise RuntimeError(f"Expected validated SDPA attention, got {backend!r}")
                from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
                interface = ALL_ATTENTION_FUNCTIONS[backend]
                attn_output, attn_weights = interface(attn, q_rot, key_context, value_context,
                    causal_mask, dropout=0.0, scaling=attn.scaling, **kwargs)
                attn_output = attn_output.reshape(b, active_len, -1).contiguous()
                attn_output = attn.o_proj(attn_output)
                hidden = residual + attn_output
                residual = hidden
                hidden = module.post_attention_layernorm(hidden)
                # Explicitly record actual MLP projection row counts.
                gate = module.mlp.gate_proj(hidden)
                up = module.mlp.up_proj(hidden)
                mlp_hidden = module.mlp.act_fn(gate) * up
                hidden = residual + module.mlp.down_proj(mlp_hidden)

                if _li == 15 and self.capture_attention:
                    start = time.perf_counter()
                    self.scores, self.row_sum_max_error = active_attention_relevance(
                        attn, q_rot, key_context, attention_mask, active, self.full_length)
                    self.capture_ms += (time.perf_counter() - start) * 1000.0
                self.diag["layers"].append(_li)
                self.diag["active_rows_by_layer"].append({"layer": _li,
                    "query_rows": int(active_len), "output_rows": int(active_len),
                    "mlp_gate_rows": int(active_len), "mlp_up_rows": int(active_len),
                    "mlp_down_rows": int(active_len),
                    "full_kv_context_length": int(key_context.shape[-2]),
                    "fresh_kv_rows": int(fresh_positions.numel()),
                    "reused_kv_rows": int(self.full_length - fresh_positions.numel()),
                    "active_original_positions": active.detach().cpu().tolist()})
                self.diag["rows_by_layer"].append({"layer": _li,
                    "q_projected_rows": int(active_len),
                    "k_projected_rows": int(fresh_positions.numel()),
                    "v_projected_rows": int(fresh_positions.numel()),
                    "full_kv_context_rows": self.full_length})
                return (self.schedule.prune_after_layer(_li, hidden), attn_weights if output_attentions else None)

            layer.forward = types.MethodType(forward, layer)
        self._started = True
        return self

    def __exit__(self, exc_type, exc, tb):
        for li, layer in enumerate(self.model.language_model.model.layers):
            if li in self.original_forwards:
                layer.forward = self.original_forwards[li]
        if self._active_index_plan is not None:
            self.diag["active_index_plan_cache"] = {
                "enabled": True,
                "hits": self._active_index_plan.hits,
                "misses": self._active_index_plan.misses,
            }
            self._active_index_plan.clear()
        else:
            self.diag["active_index_plan_cache"] = {"enabled": False, "hits": 0, "misses": 0}
        if self._position_embedding_cache is not None:
            self.diag["position_embedding_index_cache"] = {
                "enabled": True,
                "hits": self._position_embedding_cache.hits,
                "misses": self._position_embedding_cache.misses,
                "bypasses": self._position_embedding_cache.bypasses,
            }
            self._position_embedding_cache.clear()
        else:
            self.diag["position_embedding_index_cache"] = {
                "enabled": False, "hits": 0, "misses": 0, "bypasses": 0}
        if self.storage is not None and exc_type is not None:
            self.storage.finish(successful=False, reason=repr(exc))
            self.storage.invalidate(f"hidden-state execution failed: {exc!r}")

    def finish_inplace_forward(self, successful: bool):
        """Close the storage transaction after generation exits the layer hooks."""
        if self.storage is not None:
            self.storage.finish(successful=successful)

    def validate(self, cache: Any):
        try:
            if sorted(self.diag["layers"]) != list(range(32)):
                raise AssertionError("Hidden-state prefill did not execute all 32 layers once")
            decode_counts = [sum(1 for row in self.diag["decode_rows_by_layer"] if row["layer"] == li)
                             for li in range(32)]
            if not decode_counts or len(set(decode_counts)) != 1 or decode_counts[0] < 1:
                raise AssertionError("Autoregressive decode did not visit all 32 layers equally")
            if (self.expected_decode_calls is not None and
                    decode_counts[0] != self.expected_decode_calls):
                raise AssertionError(
                    f"Expected {self.expected_decode_calls} autoregressive decode calls per layer, got {decode_counts[0]}"
                )
            if len(self.diag["rows_by_layer"]) != 32:
                raise AssertionError("Missing layerwise Q/K/V row accounting")
            expected_fresh_kv_rows = (1 + int(self.fresh_visual.sum()) +
                int(self.layout["language"][1]) - int(self.layout["language"][0]) + 1)
            if any(r["q_projected_rows"] != self.diag["active_rows_by_layer"][i]["query_rows"]
                   or r["q_projected_rows"] != self.diag["active_rows_by_layer"][i]["output_rows"]
                   or r["k_projected_rows"] != r["v_projected_rows"]
                   or r["k_projected_rows"] != expected_fresh_kv_rows
                   or r["full_kv_context_rows"] != self.full_length
                   or self.diag["active_rows_by_layer"][i]["fresh_kv_rows"] != expected_fresh_kv_rows
                   for i, r in enumerate(self.diag["rows_by_layer"])):
                raise AssertionError("Projection accounting differs from executed layer shapes")
            if len(self.schedule.records) != len(self.schedule.schedule):
                raise AssertionError("Not all declared hidden-state reduction boundaries executed")
            if self.capture_attention and (self.scores is None or self.scores.shape != (256,)):
                raise AssertionError("Layer-15 task relevance was not captured from active Q/full K")
            for keys, values in ((cache.key_cache, cache.value_cache),
                                 (self.source.key_cache, self.source.value_cache)):
                if len(keys) != 32 or any(k.shape[-2] != self.full_length or v.shape[-2] != self.full_length
                                          for k, v in zip(keys, values)):
                    raise AssertionError("Returned cache does not retain the full prefill context length")
            if self.storage is not None:
                self.storage.require_valid()
            from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import cache_identity_signature
            if cache_identity_signature(self.source) != self.source_versions:
                raise AssertionError("Rolling cache tensor ownership changed during hidden-state prefill")
            if self.source_snapshot is not None:
                retained = torch.as_tensor(np.flatnonzero(~self.fresh_visual) + self.layout["visual"][0],
                    dtype=torch.long, device=cache.key_cache[0].device)
                for li, ((k, v), (old_k, old_v)) in enumerate(zip(zip(cache.key_cache, cache.value_cache), self.source_snapshot)):
                    if not torch.equal(k.index_select(2, retained), old_k.index_select(2, retained)):
                        raise AssertionError(f"Diagnostic retained K values changed in layer {li}")
                    if not torch.equal(v.index_select(2, retained), old_v.index_select(2, retained)):
                        raise AssertionError(f"Diagnostic retained V values changed in layer {li}")
        except BaseException:
            if self.storage is not None:
                self.storage.invalidate("hidden-state post-forward validation failed")
            raise

