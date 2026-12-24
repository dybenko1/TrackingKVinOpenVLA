"""Passive same-forward E3 selection hook for the pinned VLA-Cache pipeline.

The E3 selector is installed on OpenVLA's existing DINO block 24 output. It
does not launch a second vision forward. Upstream VLA-Cache task-relevance
filtering and layer schedule are injected as callbacks and remain authoritative.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable

import numpy as np

from .e3_selector import E3_THRESHOLD, NUM_PATCHES, predict


@dataclass
class E3SelectionTrace:
    calls: int = 0
    scores: np.ndarray | None = None
    foreground: np.ndarray | None = None
    background_candidates: list[int] | None = None
    reusable_lm_positions: list[int] | None = None
    overlay: np.ndarray | None = None
    gripper_mask: np.ndarray | None = None
    gripper_center_xy: tuple[float, float] | None = None
    gripper_confidence: float | None = None
    gripper_valid: bool | None = None
    gripper_detection_ms: float = 0.0
    gripper_protected_tokens: int = 0
    full_refresh_fallback: bool = False
    scoring_ms: float = 0.0
    task_relevance_ms: float = 0.0
    keepb_fraction: float = 0.0
    keepb_schedule_host_ms: float = 0.0
    keepb_candidate_count: int = 0
    keepb_native_layer2_target: int | None = None
    keepb_layer2_added: int = 0
    keepb_layer2_target: int | None = None
    keepb_native_schedule: Any | None = None


def find_dino_featurizer(vla: Any) -> Any:
    """Resolve the DINO module from supported OpenVLA Prismatic variants."""
    vision = getattr(vla, "vision_backbone", None)
    if vision is None:
        raise RuntimeError("OpenVLA model exposes no vision_backbone")
    for name in ("dino_featurizer", "featurizer", "dino"):
        candidate = getattr(vision, name, None)
        if candidate is not None and hasattr(candidate, "blocks") and hasattr(candidate, "norm"):
            return candidate
    raise RuntimeError("Could not resolve the OpenVLA DINOv2 featurizer for passive E3 capture")


def install_e3_selection_hook(
    vla: Any,
    projected_queries: Any,
    previous_attentions: Any,
    image: Any,
    *,
    allow_reuse: bool,
    task_relevant_selection: Callable[..., tuple[Any, list[int]]],
    layer_mask_schedule: Callable[..., Any],
    gripper_detector: Any | None = None,
    gripper_confidence_threshold: float = 0.10108617693185806,
    reuse_admission_fraction: float = 0.0,
) -> tuple[Any, E3SelectionTrace]:
    """Install one block-24 forward hook and update official VLA-Cache config.

    E3 background candidates are row-major DINO patch ids 0..255. The official
    task-relevance helper then performs its unchanged top-k filtering and
    translates retained patch id ``p`` to language/cache position ``p + 1``
    (BOS at position 0). A first/full prefill always receives no reusable rows.
    """
    import torch

    if projected_queries is None or len(projected_queries.shape) != 2 or projected_queries.shape[1] != 1024:
        raise ValueError("Expected cached E3 projected query embeddings [Q,1024]")
    if projected_queries.shape[0] < 1:
        raise ValueError("E3 query embedding matrix is empty")

    dino = find_dino_featurizer(vla)
    if len(dino.blocks) != 24 or int(getattr(dino, "embed_dim", -1)) != 1024:
        raise RuntimeError("E3 selector requires the validated ViT-L/14-register 24-block DINO backbone")
    if not allow_reuse:
        vla.language_model.config.reusable_patches = None
        vla.language_model.config.proportion_attn_var = None
    vla._vla_cache_force_full_refresh = False

    if not 0.0 <= float(reuse_admission_fraction) <= 1.0:
        raise ValueError("reuse_admission_fraction must be in [0,1]")
    trace = E3SelectionTrace(keepb_fraction=float(reuse_admission_fraction))

    def capture(_module: Any, _inputs: Any, output: Any) -> None:
        if trace.calls != 0:
            raise RuntimeError("Expected exactly one native DINO block-24 forward per policy observation")
        trace.calls += 1
        sequence = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(sequence, torch.Tensor) or sequence.ndim != 3:
            raise RuntimeError(f"Unexpected block-24 DINO output: {type(sequence)} / {getattr(sequence, 'shape', None)}")
        if tuple(sequence.shape) != (1, 261, 1024):
            raise RuntimeError(f"Expected native [1,261,1024] block-24 sequence, got {tuple(sequence.shape)}")

        # Match E3 Global inference exactly: final DINO norm, discard CLS and
        # four register tokens, preserve row-major patch order 0..255.
        with torch.inference_mode():
            score_started = time.perf_counter()
            patches = dino.norm(sequence)[:, 5:261, :][0]
            scores, foreground = predict(patches, projected_queries)
            foreground_np = foreground.detach().to(device="cpu").numpy().astype(bool, copy=True)
            scores_np = scores.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
            trace.scoring_ms = (time.perf_counter() - score_started) * 1000.0
        if scores_np.shape[1] != NUM_PATCHES or foreground_np.shape != (NUM_PATCHES,):
            raise RuntimeError("E3 selector returned a mask not aligned to the 16x16 DINO grid")
        trace.scores = scores_np
        trace.foreground = foreground_np
        trace.background_candidates = np.flatnonzero(~foreground_np).astype(int).tolist()

        # The historical S1 keypoint head was trained on the same normalized
        # E3/OpenVLA block-24 patch representation. Reuse this capture; never
        # launch another DINO forward or block execution for detection.
        if gripper_detector is not None:
            from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import (
                gripper_protection_mask,
            )
            detector_started = time.perf_counter()
            with torch.inference_mode():
                logits = gripper_detector(patches.unsqueeze(0))
                center, confidence = gripper_detector.decode(logits)
            center_xy = center[0].detach().float().cpu().tolist()
            confidence_value = float(confidence[0].detach().float().cpu())
            valid = bool(np.isfinite(center_xy).all() and np.isfinite(confidence_value)
                         and confidence_value >= float(gripper_confidence_threshold))
            mask = (gripper_protection_mask(center_xy[0], center_xy[1]) if valid
                    else np.zeros(NUM_PATCHES, dtype=bool))
            trace.gripper_mask = np.asarray(mask, dtype=bool).copy()
            trace.gripper_center_xy = (float(center_xy[0]), float(center_xy[1])) if valid else None
            trace.gripper_confidence = confidence_value
            trace.gripper_valid = valid
            trace.gripper_protected_tokens = int(trace.gripper_mask.sum())
            trace.gripper_detection_ms = (time.perf_counter() - detector_started) * 1000.0
            if valid:
                trace.background_candidates = np.flatnonzero(
                    (~foreground_np) & (~trace.gripper_mask)
                ).astype(int).tolist()
            else:
                # Match historical S1 fail-safe behavior: an uncertain
                # keypoint forces a full visual refresh for this observation.
                trace.background_candidates = []
                trace.full_refresh_fallback = True

        if not allow_reuse:
            trace.reusable_lm_positions = []
            return
        if previous_attentions is None:
            raise RuntimeError("VLA-Cache reuse requested without previous-step attention")

        # Do not reimplement ranking: this is the official VLA-Cache filter.
        task_started = time.perf_counter()
        overlay, reusable_positions = task_relevant_selection(
            previous_attentions, image, trace.background_candidates
        )
        trace.task_relevance_ms = (time.perf_counter() - task_started) * 1000.0
        if reusable_positions:
            vla.language_model.config.reusable_patches = torch.tensor(
                reusable_positions,
                dtype=torch.long,
                device=next(vla.language_model.parameters()).device,
            )
            schedule = layer_mask_schedule(previous_attentions)
            trace.keepb_candidate_count = len(reusable_positions)
            trace.keepb_native_schedule = schedule.detach()
            if reuse_admission_fraction:
                # Preserve upstream ordering and pruning code. At pruning_loc[0]
                # (layer 2), raising this one target admits a longer V2 prefix.
                # The pinned Llama implementation retains that selected set at
                # later boundaries until its unchanged adaptive target catches up.
                from .keep_b_01.layer2_admission import expanded_schedule
                schedule_started = time.perf_counter()
                schedule, admission = expanded_schedule(
                    schedule, len(reusable_positions), float(reuse_admission_fraction)
                )
                trace.keepb_schedule_host_ms = (time.perf_counter() - schedule_started) * 1000.0
                # These scalar tensors are converted to host values after the
                # synchronized policy-call timing boundary by the runner.
                trace.keepb_layer2_added = admission.added_count
                trace.keepb_layer2_target = admission.expanded_target
            else:
                trace.keepb_layer2_added = 0
                trace.keepb_layer2_target = None
            vla.language_model.config.proportion_attn_var = schedule
        else:
            # VLA-Cache's patched Llama layers require the reuse schedule and
            # token list to be enabled together. An empty candidate set is an
            # ordinary full-refresh decision, so clear both controls.
            vla.language_model.config.reusable_patches = None
            vla.language_model.config.proportion_attn_var = None
            trace.full_refresh_fallback = True
            vla._vla_cache_force_full_refresh = True
        trace.overlay = np.asarray(overlay)
        trace.reusable_lm_positions = [int(index) for index in reusable_positions]
        if __import__("os").environ.get("VLA_CACHE_DEBUG_SELECTION") == "1":
            print(
                "E3_SELECTION_DEBUG",
                {
                    "foreground": int(trace.foreground.sum()),
                    "background_candidates": len(trace.background_candidates),
                    "gripper_valid": trace.gripper_valid,
                    "gripper_protected": trace.gripper_protected_tokens,
                    "reusable_count": len(trace.reusable_lm_positions),
                    "reusable_min": min(trace.reusable_lm_positions, default=None),
                    "reusable_max": max(trace.reusable_lm_positions, default=None),
                },
                flush=True,
            )

    handle = dino.blocks[23].register_forward_hook(capture)
    return handle, trace


def validate_selection_trace(trace: E3SelectionTrace, *, allow_reuse: bool) -> None:
    """Fail closed if capture, shape, or token-position invariants were missed."""
    if trace.calls != 1:
        raise RuntimeError(f"Expected one passive E3 feature capture, observed {trace.calls}")
    if trace.foreground is None or trace.scores is None:
        raise RuntimeError("E3 selector hook did not produce probabilities and a foreground mask")
    if trace.scores.ndim != 2 or trace.scores.shape[1] != NUM_PATCHES:
        raise RuntimeError(f"Unexpected E3 score matrix shape {trace.scores.shape}")
    if trace.foreground.shape != (NUM_PATCHES,):
        raise RuntimeError(f"Unexpected E3 foreground mask shape {trace.foreground.shape}")
    if trace.gripper_mask is not None and trace.gripper_valid:
        if np.any(np.isin(trace.background_candidates, np.flatnonzero(trace.gripper_mask))):
            raise RuntimeError("E3 background candidates include a gripper-protected patch")
    expected_background = ~trace.foreground
    if trace.gripper_mask is not None and trace.gripper_valid:
        expected_background &= ~trace.gripper_mask
    if trace.gripper_mask is not None and trace.gripper_valid is False:
        expected_background[:] = False
    if trace.background_candidates != np.flatnonzero(expected_background).astype(int).tolist():
        raise RuntimeError("E3 background candidates do not match semantic BG minus gripper protection/fallback")
    if allow_reuse:
        if trace.reusable_lm_positions is None:
            raise RuntimeError("Expected task-relevance filtered candidates on a reuse step")
        allowed = set(int(i) + 1 for i in trace.background_candidates)
        if not set(trace.reusable_lm_positions).issubset(allowed):
            raise RuntimeError("Official reuse positions are not a subset of E3 BG patches with the BOS offset")
        if any(i < 1 or i > NUM_PATCHES for i in trace.reusable_lm_positions):
            raise RuntimeError("VLA-Cache reusable position is outside the 256 visual-token range")
        if trace.gripper_mask is not None:
            protected_lm_positions = {int(p) + 1 for p in np.flatnonzero(trace.gripper_mask)}
            if protected_lm_positions.intersection(trace.reusable_lm_positions):
                raise RuntimeError("A gripper-protected visual token was returned as reusable")
            if trace.gripper_valid is False and trace.reusable_lm_positions:
                raise RuntimeError("Invalid gripper detection must force a full visual refresh")
        if trace.full_refresh_fallback and trace.reusable_lm_positions:
            raise RuntimeError("Full-refresh fallback returned reusable positions")


class ProjectionRowMonitor:
    """Snapshot real decoder hidden and K/V projection rows for one decision.

    Hooks are kept outside the upstream model and do not modify weights or
    forward methods. `snapshot()` copies lists so later decisions cannot mutate
    earlier per-step measurements.
    """

    def __init__(self, vla: Any):
        import torch

        self.core = getattr(vla.language_model, "model", vla.language_model)
        self.layer_rows = {str(i): [] for i in range(len(self.core.layers))}
        self.projection_rows = {
            f"{i}.{kind}": []
            for i, layer in enumerate(self.core.layers)
            for kind in ("k_proj", "v_proj")
        }
        self.handles = []
        for i, layer in enumerate(self.core.layers):
            key = str(i)

            def layer_input(_module, inputs, key=key):
                hidden = inputs[0]
                self.layer_rows[key].append(int(hidden.shape[-2]))

            self.handles.append(layer.register_forward_pre_hook(layer_input))
            for kind in ("k_proj", "v_proj"):
                module = getattr(layer.self_attn, kind)
                pkey = f"{i}.{kind}"

                def projection_input(_module, inputs, pkey=pkey):
                    hidden = inputs[0]
                    self.projection_rows[pkey].append(int(hidden.shape[-2]))

                self.handles.append(module.register_forward_pre_hook(projection_input))

    def clear(self) -> None:
        for rows in self.layer_rows.values():
            rows.clear()
        for rows in self.projection_rows.values():
            rows.clear()

    def snapshot(self) -> dict[str, Any]:
        selected = [int(i) for i in getattr(self.core, "pruning_loc", [])]
        layers = {key: list(value) for key, value in self.layer_rows.items()}
        projections = {key: list(value) for key, value in self.projection_rows.items()}
        prompt_rows = None
        if layers:
            prompt_rows = layers["0"][0] if layers["0"] else None
        skipped_hidden_rows = 0
        skipped_kv_rows = 0
        by_layer = {}
        for i in selected:
            actual_hidden = layers[str(i)][0] if layers[str(i)] else None
            krows = projections[f"{i}.k_proj"][0] if projections[f"{i}.k_proj"] else None
            vrows = projections[f"{i}.v_proj"][0] if projections[f"{i}.v_proj"] else None
            baseline = prompt_rows
            hidden_skip = max(0, baseline - actual_hidden) if baseline is not None and actual_hidden is not None else None
            k_skip = max(0, baseline - krows) if baseline is not None and krows is not None else None
            v_skip = max(0, baseline - vrows) if baseline is not None and vrows is not None else None
            if hidden_skip is not None:
                skipped_hidden_rows += hidden_skip
            if k_skip is not None:
                skipped_kv_rows += k_skip
            if v_skip is not None:
                skipped_kv_rows += v_skip
            by_layer[str(i)] = {
                "prompt_layer_input_rows": actual_hidden,
                "prompt_k_projection_rows": krows,
                "prompt_v_projection_rows": vrows,
                "hidden_rows_omitted_vs_full_prompt": hidden_skip,
                "k_rows_omitted_vs_full_prompt": k_skip,
                "v_rows_omitted_vs_full_prompt": v_skip,
            }
        return {
            "prompt_sequence_rows": prompt_rows,
            "all_layer_input_rows": layers,
            "all_kv_projection_input_rows": projections,
            "pruning_layer_rows": by_layer,
            "hidden_state_rows_omitted_across_pruning_layers": skipped_hidden_rows,
            "kv_projection_rows_omitted_across_pruning_layers": skipped_kv_rows,
        }

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
