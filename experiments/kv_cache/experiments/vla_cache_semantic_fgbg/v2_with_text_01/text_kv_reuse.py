"""Actual projection-skipping reuse of prompt-text K/V in selected V2 layers.

The pinned Prismatic forward inserts 256 projected DINO patches immediately
%after% the initial BOS embedding. The multimodal decoder layout is therefore
[BOS, patch_0..patch_255, input_ids[1:]]. This module validates that layout at
the actual model.forward boundary and only reuses the suffix text rows.

K/V module wrappers project the non-text rows only. Cached pre-RoPE text K/V
are assembled into the output expected by the unchanged pinned attention
forward, which applies the original RoPE, cache update, attention backend and
output projection. Q, attention probabilities/context, MLP and action decode
are untouched. Generated single-token calls bypass the wrappers.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator
import hashlib
import time


@dataclass
class LayerDecisionMetrics:
    active_rows: int = 0
    text_rows: int = 0
    k_rows_projected: int = 0
    v_rows_projected: int = 0
    k_rows_skipped: int = 0
    v_rows_skipped: int = 0
    k_projection_calls: int = 0
    v_projection_calls: int = 0
    source_decision: int | None = None
    source_age: int | None = None
    cache_mode: str = "bypass"
    position_rows_verified: bool = False
    position_ids_tail: list[int] | None = None
    host_projection_wrapper_elapsed_ms: float = 0.0


@dataclass
class DecisionMetrics:
    decision: int
    scheduled_refresh: bool
    effective_refresh: bool
    fallback_reason: str | None = None
    next_refresh_decision: int | None = None
    prompt_identity_verified: bool = False
    text_start_position: int | None = None
    text_token_count: int | None = None
    layer: dict[int, LayerDecisionMetrics] = field(default_factory=dict)
    controller_host_nonpolicy_ms: float = 0.0


class TextKVReuseController:
    """Episode-local fixed-interval prompt-text K/V projection reuse state."""

    def __init__(self, model: Any, reuse_layers: int, refresh_interval: int = 5):
        if reuse_layers not in (0, 5, 10, 20):
            raise ValueError("reuse_layers must be one of 0, 5, 10, or 20")
        if refresh_interval != 5:
            raise ValueError("This experiment freezes a five-decision text refresh interval")
        self.model = model
        self.reuse_layers = tuple(range(reuse_layers))
        self.refresh_interval = refresh_interval
        self.layer_cache: dict[int, dict[str, Any]] = {}
        self.source_decision: int | None = None
        self.next_refresh_decision: int | None = None
        self.prompt_ids = None
        self.prompt_identity: str | None = None
        self.text_start: int | None = None
        self.text_count: int | None = None
        self.active: DecisionMetrics | None = None
        self.pending: dict[int, dict[str, Any]] = {}
        self.force_full_refresh_next = False
        self.capture_diagnostic = False
        self.diagnostic_hidden: dict[int, Any] = {}
        self._module_originals: dict[tuple[int, str], Callable[..., Any]] = {}
        self._language_forward_original: Callable[..., Any] | None = None
        self._attention_pre_handles: list[Any] = []
        self._model_forward_original: Callable[..., Any] | None = None
        self._bound = False
        self.events: list[dict[str, Any]] = []

    @staticmethod
    def _hash_ids(ids: Any) -> str:
        arr = ids.detach().to(device="cpu").contiguous().numpy()
        return hashlib.sha256(arr.tobytes()).hexdigest()

    def _actual_model_forward(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        # Pinned Prismatic forward takes input_ids first, pixel_values third.
        ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
        pixels = kwargs.get("pixel_values", args[2] if len(args) > 2 else None)
        if ids is None or pixels is None or ids.ndim != 2 or ids.shape[1] <= 1:
            return
        if int(ids.shape[0]) != 1 or int(pixels.shape[0]) != 1:
            raise RuntimeError("Text K/V reuse requires the V2 batch-size-one multimodal prefill")
        # Pinned Prismatic concatenates input_embeddings[:,:1], 256 patches,
        # and input_embeddings[:,1:]. Fail closed on changed visual geometry.
        if int(getattr(self.model.config, "image_seq_length", 256) or 256) not in (256,):
            raise RuntimeError("Unexpected OpenVLA visual token count")
        identity = self._hash_ids(ids)
        if self.prompt_ids is None:
            self.prompt_ids = ids.detach().clone()
            self.prompt_identity = identity
            self.text_start = 257
            self.text_count = int(ids.shape[1]) - 1
            if self.text_count <= 0:
                raise RuntimeError("Multimodal prefill has no text-token suffix")
            if self.active is not None:
                self.active.prompt_identity_verified = True
                self.active.text_start_position = self.text_start
                self.active.text_token_count = self.text_count
        else:
            same = tuple(ids.shape) == tuple(self.prompt_ids.shape) and bool((ids == self.prompt_ids).all().item())
            if not same:
                # A changed prompt invalidates only our text source. The V2
                # policy's own cache/fallback behavior remains untouched.
                self.layer_cache.clear()
                self.source_decision = None
                self.prompt_ids = ids.detach().clone()
                self.prompt_identity = identity
                self.text_start = 257
                self.text_count = int(ids.shape[1]) - 1
                if self.active is not None:
                    self.active.effective_refresh = True
                    self.active.fallback_reason = "instruction_token_ids_changed"
                    self.active.prompt_identity_verified = False
                    self.active.text_start_position = self.text_start
                    self.active.text_token_count = self.text_count
            elif self.active is not None:
                self.active.prompt_identity_verified = True
        if self.active is not None and not self.active.effective_refresh:
            bad = [i for i in self.reuse_layers
                   if i not in self.layer_cache or any(k not in self.layer_cache[i] for k in ("k", "v"))
                   or int(self.layer_cache[i].get("k", ids).shape[1]) != self.text_count
                   or int(self.layer_cache[i].get("v", ids).shape[1]) != self.text_count]
            if bad:
                self._force_refresh("text_source_missing_or_shape_mismatch_layers_" + ",".join(map(str, bad)))

    def _install(self) -> None:
        if not self.reuse_layers:
            return
        layers = self.model.language_model.model.layers
        if len(layers) < max(self.reuse_layers) + 1:
            raise RuntimeError("Loaded decoder has fewer layers than the requested treatment")
        if int(getattr(self.model.language_model.config, "pretraining_tp", 1)) != 1:
            raise RuntimeError("Projection-row skipping implementation requires pretraining_tp=1")
        # Capture the actual token IDs/expanded layout at the model boundary.
        self._model_forward_original = self.model.forward
        original_model_forward = self._model_forward_original
        def model_forward_wrapper(*args: Any, **kwargs: Any):
            self._actual_model_forward(args, kwargs)
            return original_model_forward(*args, **kwargs)
        self.model.forward = model_forward_wrapper

        # Validate inherited V2 cache state after Prismatic has performed its
        # E3 hook and any full-refresh fallback, but before Llama runs. Wrapping
        # the decoder entry leaves every original attention call untouched.
        self._language_forward_original = self.model.language_model.forward
        original_language_forward = self._language_forward_original
        def language_forward_wrapper(*args: Any, **kwargs: Any):
            if self.active is not None:
                embeds = kwargs.get("inputs_embeds", args[0] if args else None)
                past = kwargs.get("past_key_values", kwargs.get("past_key_value"))
                if embeds is not None and int(embeds.shape[-2]) > 1:
                    if past is None:
                        self._force_refresh("v2_full_refresh_or_missing_incoming_cache")
                    else:
                        if self.text_start is None or self.text_count is None:
                            raise RuntimeError("Text layout was not observed at the multimodal model.forward boundary")
                        layer_lengths = {}
                        for layer in self.reuse_layers:
                            try:
                                layer_lengths[layer] = int(past.get_seq_length(layer))
                            except (AttributeError, TypeError):
                                layer_lengths[layer] = 0
                        target_length = self.text_start + self.text_count
                        bad = [layer for layer, length in layer_lengths.items() if length < target_length]
                        if bad:
                            self._force_refresh("incoming_v2_cache_invalid_or_short_layers_" + ",".join(map(str, bad)))
            return original_language_forward(*args, **kwargs)
        self.model.language_model.forward = language_forward_wrapper

        for layer_idx in self.reuse_layers:
            attention = layers[layer_idx].self_attn
            def validate_attention_positions(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], _idx: int = layer_idx):
                if self.active is None:
                    return
                hidden = kwargs.get("hidden_states", args[0] if args else None)
                position_ids = kwargs.get("position_ids", args[2] if len(args) > 2 else None)
                if hidden is None or int(hidden.shape[-2]) <= 1:
                    return
                if position_ids is None or int(position_ids.shape[-1]) != int(hidden.shape[-2]):
                    raise RuntimeError("RoPE position_ids rows do not align with selected-layer hidden rows")
                if (self.text_start is not None and self.text_count is not None
                        and __import__("os").environ.get("V2_TEXT_VALIDATE_POSITION_VALUES") == "1"
                        and _idx not in self.active.layer):
                    tail = position_ids[0, -self.text_count:].detach().to("cpu", dtype=__import__("torch").int64).tolist()
                    expected = list(range(self.text_start, self.text_start + self.text_count))
                    if tail != expected:
                        raise RuntimeError(f"Text RoPE absolute positions mismatch at layer {_idx}: {tail} != {expected}")
                    self.active.layer.setdefault(_idx, LayerDecisionMetrics()).position_ids_tail = tail
                cache_position = kwargs.get("cache_position", args[6] if len(args) > 6 else None)
                if cache_position is not None and int(cache_position.shape[-1]) != int(hidden.shape[-2]):
                    raise RuntimeError("cache_position rows do not align with selected-layer hidden rows")
                self.active.layer.setdefault(_idx, LayerDecisionMetrics()).position_rows_verified = True
            self._attention_pre_handles.append(attention.register_forward_pre_hook(validate_attention_positions, with_kwargs=True))
            for kind in ("k_proj", "v_proj"):
                module = getattr(attention, kind)
                original = module.forward
                self._module_originals[(layer_idx, kind)] = original
                def projection_wrapper(hidden_states: Any, _idx: int = layer_idx, _kind: str = kind, _original: Callable[..., Any] = original):
                    return self._project(_idx, _kind, _original, hidden_states)
                module.forward = projection_wrapper
        self._bound = True

    def _force_refresh(self, reason: str) -> None:
        if self.active is None:
            return
        if not self.active.effective_refresh:
            self.active.effective_refresh = True
            self.active.fallback_reason = reason
        # clear source now, but stage replacement tensors until call succeeds
        self.layer_cache.clear()
        self.source_decision = None

    def bind(self) -> None:
        """Install lightweight instance-local wrappers once, outside policy timing."""
        self._install()

    @contextmanager
    def decision(self, decision_index: int) -> Iterator[DecisionMetrics]:
        if self.active is not None:
            raise RuntimeError("Text reuse decision contexts cannot be nested")
        scheduled = (self.next_refresh_decision is None or decision_index >= self.next_refresh_decision)
        forced = bool(self.force_full_refresh_next)
        self.force_full_refresh_next = False
        record = DecisionMetrics(decision=decision_index, scheduled_refresh=scheduled,
                                 effective_refresh=scheduled or forced or self.source_decision is None,
                                 fallback_reason="diagnostic_counterfactual_fresh_text" if forced else None,
                                 next_refresh_decision=self.next_refresh_decision)
        if not self.reuse_layers:
            record.effective_refresh = True
            yield record
            self.events.append({"decision": decision_index, "mode": "control_every_decision"})
            return
        if not self._bound:
            self._install()
        self.active = record
        self.pending = {}
        pre_start = time.perf_counter()
        try:
            record.controller_host_nonpolicy_ms += (time.perf_counter() - pre_start) * 1000
            yield record
            post_start = time.perf_counter()
            if record.effective_refresh:
                missing = [i for i in self.reuse_layers if i not in self.pending]
                if missing:
                    raise RuntimeError(f"Successful text refresh did not capture selected layers {missing}")
                self.layer_cache = self.pending
                self.source_decision = int(decision_index)
                self.next_refresh_decision = int(decision_index) + self.refresh_interval
            record.next_refresh_decision = self.next_refresh_decision
            age = None if self.source_decision is None else int(decision_index) - self.source_decision
            for layer in self.reuse_layers:
                rec = record.layer.get(layer)
                if rec is not None:
                    rec.source_decision = self.source_decision
                    rec.source_age = age
                    rec.cache_mode = "refresh" if record.effective_refresh else "reuse"
            record.controller_host_nonpolicy_ms += (time.perf_counter() - post_start) * 1000
            self.events.append({"decision": decision_index, "scheduled_refresh": scheduled,
                                "effective_refresh": record.effective_refresh,
                                "fallback_reason": record.fallback_reason,
                                "next_refresh_decision": record.next_refresh_decision,
                                "source_decision": self.source_decision, "source_age": age,
                                "layers": {str(k): vars(v) for k, v in record.layer.items()}})
        except BaseException:
            # Abort cannot publish partially refreshed text sources.
            self.layer_cache.clear()
            self.source_decision = None
            raise
        finally:
            self.active = None
            self.pending = {}

    def _project(self, layer: int, kind: str, original: Callable[..., Any], hidden: Any):
        import torch
        if self.active is None or hidden.ndim != 3 or int(hidden.shape[1]) <= 1:
            return original(hidden)
        t0 = time.perf_counter()
        rec = self.active.layer.setdefault(layer, LayerDecisionMetrics())
        q_rows = int(hidden.shape[1])
        text_n = int(self.text_count or 0)
        if text_n <= 0 or q_rows <= text_n:
            raise RuntimeError(f"Layer {layer} active rows {q_rows} do not contain a non-text prefix and text suffix")
        rec.active_rows = q_rows
        rec.text_rows = text_n
        rec.source_decision = self.source_decision
        rec.source_age = None if self.source_decision is None else self.active.decision - self.source_decision
        rec.cache_mode = "refresh" if self.active.effective_refresh else "reuse"
        if self.capture_diagnostic:
            self.diagnostic_hidden[layer] = hidden[:, -text_n:, :].detach()
        if self.active.effective_refresh:
            output = original(hidden)
            text = output[:, -text_n:, :].detach().clone()
            pending = self.pending.setdefault(layer, {})
            pending[kind[0]] = text
            rec.k_projection_calls += int(kind == "k_proj")
            rec.v_projection_calls += int(kind == "v_proj")
            if kind == "k_proj": rec.k_rows_projected += q_rows
            else: rec.v_rows_projected += q_rows
        else:
            if layer not in self.layer_cache or kind[0] not in self.layer_cache[layer]:
                raise RuntimeError(f"Validated text source disappeared at selected layer {layer} ({kind})")
            else:
                source = self.layer_cache[layer][kind[0]]
                if int(source.shape[1]) != text_n:
                    raise RuntimeError(f"Validated text source shape changed at selected layer {layer} ({kind})")
                else:
                    nontext_n = q_rows - text_n
                    fresh = original(hidden[:, :nontext_n, :])
                    output = torch.cat((fresh, source.to(device=hidden.device, dtype=fresh.dtype)), dim=1)
                    if kind == "k_proj":
                        rec.k_projection_calls += 1; rec.k_rows_projected += nontext_n; rec.k_rows_skipped += text_n
                    else:
                        rec.v_projection_calls += 1; rec.v_rows_projected += nontext_n; rec.v_rows_skipped += text_n
        rec.host_projection_wrapper_elapsed_ms += (time.perf_counter() - t0) * 1000
        return output

    def _uninstall(self) -> None:
        if not self._bound:
            return
        layers = self.model.language_model.model.layers
        for (layer_idx, kind), forward in self._module_originals.items():
            getattr(layers[layer_idx].self_attn, kind).forward = forward
        for handle in self._attention_pre_handles:
            handle.remove()
        self._attention_pre_handles.clear()
        if self._language_forward_original is not None:
            self.model.language_model.forward = self._language_forward_original
        if self._model_forward_original is not None:
            self.model.forward = self._model_forward_original
        self._module_originals.clear()
        self._language_forward_original = None
        self._bound = False

    def reset_episode(self) -> None:
        if self.active is not None:
            raise RuntimeError("Cannot reset text cache while a decision is active")
        self.layer_cache.clear()
        self.pending.clear()
        self.source_decision = None
        self.next_refresh_decision = None
        self.prompt_ids = None
        self.prompt_identity = None
        self.text_start = None
        self.text_count = None
        self.force_full_refresh_next = False
        self.capture_diagnostic = False
        self.diagnostic_hidden.clear()
        self.events.clear()

    def snapshot_state(self) -> dict[str, Any]:
        """Clone episode-local text cache state for isolated counterfactuals."""
        import copy
        if self.active is not None:
            raise RuntimeError("Cannot snapshot text state during an active policy decision")
        return {
            "layer_cache": copy.deepcopy(self.layer_cache),
            "source_decision": self.source_decision,
            "next_refresh_decision": self.next_refresh_decision,
            "prompt_ids": None if self.prompt_ids is None else self.prompt_ids.detach().clone(),
            "prompt_identity": self.prompt_identity,
            "text_start": self.text_start,
            "text_count": self.text_count,
            "events": copy.deepcopy(self.events),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        import copy
        if self.active is not None:
            raise RuntimeError("Cannot restore text state during an active policy decision")
        self.layer_cache = copy.deepcopy(state["layer_cache"])
        self.source_decision = state["source_decision"]
        self.next_refresh_decision = state["next_refresh_decision"]
        self.prompt_ids = None if state["prompt_ids"] is None else state["prompt_ids"].detach().clone()
        self.prompt_identity = state["prompt_identity"]
        self.text_start = state["text_start"]
        self.text_count = state["text_count"]
        self.events = copy.deepcopy(state["events"])
        self.force_full_refresh_next = False

    def collect_projection_diagnostics(self, current_decision: int) -> list[dict[str, Any]]:
        """Compare stored raw text K/V with local fresh projections, off-timer."""
        import torch
        output = []
        if not self.capture_diagnostic:
            return output
        for layer, hidden in sorted(self.diagnostic_hidden.items()):
            source = self.layer_cache[layer]
            for key, kind in (("k", "k_proj"), ("v", "v_proj")):
                fresh = self._module_originals[(layer, kind)](hidden)
                cached = source[key]
                fresh_f = fresh.float()
                cached_f = cached.to(device=fresh.device, dtype=torch.float32)
                diff = cached_f - fresh_f
                per_token_rel = torch.linalg.vector_norm(diff, dim=-1) / torch.clamp(
                    torch.linalg.vector_norm(fresh_f, dim=-1), min=1e-8
                )
                per_token_cos = torch.nn.functional.cosine_similarity(cached_f, fresh_f, dim=-1, eps=1e-8)
                abs_flat = diff.abs().reshape(-1)
                q = torch.quantile(abs_flat, torch.tensor([0.50, 0.95, 0.99], device=abs_flat.device))
                output.append({
                    "layer": layer,
                    "projection": key.upper(),
                    "source_decision": self.source_decision,
                    "source_age": None if self.source_decision is None else int(current_decision) - self.source_decision,
                    "relative_l2": float(torch.linalg.vector_norm(diff) / torch.clamp(torch.linalg.vector_norm(fresh_f), min=1e-8)),
                    "cosine_similarity_mean": float(per_token_cos.mean()),
                    "absolute_error_q50_q95_q99": [float(x) for x in q],
                    "per_token_relative_l2": per_token_rel[0].detach().cpu().tolist(),
                    "per_token_cosine_similarity": per_token_cos[0].detach().cpu().tolist(),
                    "text_count": int(hidden.shape[1]),
                })
        self.capture_diagnostic = False
        self.diagnostic_hidden.clear()
        return output

    def close(self) -> None:
        self._uninstall()
        if self.active is not None:
            self.layer_cache.clear()
            self.source_decision = None
