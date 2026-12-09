"""Live, saved-observation validation for the pinned VLA-Cache integration.

This performs model inference only; it does not start a LIBERO environment or
policy rollout. It compares Fresh and E3 full-refresh actions on one saved RGB
observation, then validates one reuse decision for both cache selectors.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.integration import find_dino_featurizer


CHECKPOINT = Path(os.environ["VLA_CACHE_CHECKPOINT"])
SAMPLE_IMAGE = Path(os.environ.get(
    "VLA_CACHE_SMOKE_IMAGE",
    "/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/images/eb3136f2c4b74471c9c8ff37.jpg",
))
OUTPUT = Path(os.environ["VLA_CACHE_RUN_DIR"]) / "live_smoke_validation.json"
TASK = "pick up the black bowl between the plate and the ramekin and place it on the plate"


class ProjectionMonitor:
    """Counts real K/V projection input rows by decoder layer."""

    def __init__(self, vla: Any):
        self.rows: dict[str, list[int]] = {}
        self.layer_rows: dict[str, list[int]] = {}
        self.layer_state: dict[str, list[dict[str, Any]]] = {}
        self.attention_input_rows: dict[str, list[int]] = {}
        self.handles = []
        language_model = vla.language_model
        core = getattr(language_model, "model", language_model)
        for layer_idx, layer in enumerate(core.layers):
            self.layer_rows[str(layer_idx)] = []
            self.layer_state[str(layer_idx)] = []
            self.attention_input_rows[str(layer_idx)] = []

            def record_layer(_module, inputs, key=str(layer_idx)):
                hidden = inputs[0]
                self.layer_rows[key].append(int(hidden.shape[-2]))
                schedule = getattr(core.config, "proportion_attn_var", None)
                reusable = getattr(core.config, "reusable_patches", None)
                self.layer_state[key].append({
                    "input_rows": int(hidden.shape[-2]),
                    "schedule_is_none": schedule is None,
                    "reusable_count": int(reusable.numel()) if isinstance(reusable, torch.Tensor) else None,
                })

            self.handles.append(layer.register_forward_pre_hook(record_layer))
            def record_attention(_module, inputs, kwargs, key=str(layer_idx)):
                hidden = kwargs.get("hidden_states")
                if hidden is None and inputs:
                    hidden = inputs[0]
                self.attention_input_rows[key].append(
                    int(hidden.shape[-2]) if isinstance(hidden, torch.Tensor) else -1
                )

            self.handles.append(layer.self_attn.register_forward_pre_hook(record_attention, with_kwargs=True))
            for kind in ("k_proj", "v_proj"):
                module = getattr(layer.self_attn, kind)
                key = f"layer{layer_idx}.{kind}"
                self.rows[key] = []

                def record(_module, inputs, _output, key=key):
                    hidden = inputs[0]
                    self.rows[key].append(int(hidden.shape[-2]))

                self.handles.append(module.register_forward_hook(record))

    def clear(self) -> None:
        for values in self.rows.values():
            values.clear()
        for values in self.layer_rows.values():
            values.clear()
        for values in self.layer_state.values():
            values.clear()
        for values in self.attention_input_rows.values():
            values.clear()

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()

    def summary(self, pruning_layers: list[int]) -> dict[str, Any]:
        by_layer = {}
        total = 0
        for layer_idx in pruning_layers:
            k = self.rows.get(f"layer{layer_idx}.k_proj", [])
            v = self.rows.get(f"layer{layer_idx}.v_proj", [])
            by_layer[str(layer_idx)] = {"k_input_rows": list(k), "v_input_rows": list(v)}
            total += sum(k) + sum(v)
        return {
            "pruning_layers": by_layer,
            # Snapshot every sequence. Returning these mutable lists directly
            # lets a later clear()/policy call rewrite an earlier Fresh report.
            "decoder_layer_input_rows": {str(i): list(self.layer_rows[str(i)]) for i in pruning_layers},
            "self_attention_input_rows": {str(i): list(self.attention_input_rows[str(i)]) for i in pruning_layers},
            "all_decoder_layer_input_rows": {k: v[:] for k, v in self.layer_rows.items()},
            "selected_layer_runtime_state": {str(i): list(self.layer_state[str(i)]) for i in pruning_layers},
            "kv_projection_input_rows": total,
        }


def policy_call(cfg, model, processor, image: Image.Image, *, cache, e3_runtime=None, queries=None, previous_image=None):
    from experiments.robot.openvla_utils import get_vla_action
    if "/references/vla-cache-a490988/src/openvla/" not in get_vla_action.__code__.co_filename:
        raise RuntimeError(f"Loaded non-upstream OpenVLA action utility: {get_vla_action.__code__.co_filename}")

    previous = image if previous_image is None else previous_image
    obs = {"full_image": np.asarray(image.convert("RGB")), "prev_image": np.asarray(previous.convert("RGB"))}
    return get_vla_action(
        cfg, model, processor, str(CHECKPOINT), obs, TASK, "libero_spatial",
        center_crop=True, last_caches=cache, e3_projected_queries=queries,
        e3_enabled=e3_runtime is not None,
    )


def main() -> None:
    from experiments.robot.libero.run_libero_eval import GenerateConfig
    from experiments.robot.robot_utils import get_model
    from experiments.robot.openvla_utils import get_processor
    from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.e3_runtime import (
        load_e3_runtime,
        projected_queries_for_task,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the live model smoke test")
    if not SAMPLE_IMAGE.is_file():
        raise FileNotFoundError(SAMPLE_IMAGE)

    cfg = GenerateConfig(pretrained_checkpoint=str(CHECKPOINT), center_crop=True, seed=7)
    cfg.unnorm_key = "libero_spatial"
    model = get_model(cfg)
    model.eval()
    processor = get_processor(cfg)
    dino = find_dino_featurizer(model)
    llama_core = getattr(model.language_model, "model", model.language_model)
    llama_forwards: list[dict[str, Any]] = []

    def record_llama_input(module, args, kwargs):
        embeds = kwargs.get("inputs_embeds")
        schedule = getattr(module.config, "proportion_attn_var", None)
        reusable = getattr(module.config, "reusable_patches", None)
        llama_forwards.append({
            "input_sequence_length": int(embeds.shape[1]) if isinstance(embeds, torch.Tensor) else None,
            "schedule_is_none": schedule is None,
            "schedule_prefix": schedule[:4].detach().cpu().tolist() if isinstance(schedule, torch.Tensor) else schedule,
            "reusable_count": int(reusable.numel()) if isinstance(reusable, torch.Tensor) else None,
        })

    llama_hook = llama_core.register_forward_pre_hook(record_llama_input, with_kwargs=True)
    config_identity = model.language_model.config is llama_core.config
    if len(dino.blocks) != 24 or int(dino.embed_dim) != 1024:
        raise RuntimeError("Loaded model is not the expected OpenVLA ViT-L/14-register configuration")
    image = Image.open(SAMPLE_IMAGE).convert("RGB")
    monitor = ProjectionMonitor(model)
    result: dict[str, Any] = {
        "sample_image": str(SAMPLE_IMAGE),
        "sample_image_size": list(image.size),
        "checkpoint_overlay": str(CHECKPOINT),
        "cuda_device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "dino_blocks": len(dino.blocks),
        "dino_embed_dim": int(dino.embed_dim),
        "attention_backend": getattr(model.config, "_attn_implementation", "unknown"),
        "lm_config_shared_with_core": bool(config_identity),
        "llama_core_class": f"{llama_core.__class__.__module__}.{llama_core.__class__.__name__}",
        "llama_forward_source": __import__("inspect").getsourcefile(llama_core.forward),
        "decoder_layer_class": f"{llama_core.layers[0].__class__.__module__}.{llama_core.layers[0].__class__.__name__}",
        "decoder_layer_forward_source": __import__("inspect").getsourcefile(llama_core.layers[0].forward),
        "attention_class": f"{llama_core.layers[0].self_attn.__class__.__module__}.{llama_core.layers[0].self_attn.__class__.__name__}",
        "attention_forward_source": __import__("inspect").getsourcefile(llama_core.layers[0].self_attn.forward),
        "smoke_policy_decisions": 0,
    }

    # Original full Fresh path on a fixed saved image.
    cfg.use_vla_cache = False
    cfg.e3_semantic_selector = False
    monitor.clear()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fresh_action, _fresh_cache, _ = policy_call(cfg, model, processor, image, cache=None)
    torch.cuda.synchronize()
    fresh_projection = monitor.summary(list(model.language_model.model.pruning_loc))
    result["fresh_llama_forwards"] = list(llama_forwards)
    llama_forwards.clear()
    result["fresh_action"] = np.asarray(fresh_action).tolist()
    result["fresh_full_policy_ms"] = (time.perf_counter() - t0) * 1000.0
    result["fresh_projection_rows"] = fresh_projection
    result["smoke_policy_decisions"] += 1

    # Official V0-Cache: prefill followed by an actual reuse-enabled decision.
    cfg.use_vla_cache = True
    cfg.e3_semantic_selector = False
    monitor.clear()
    cache_prefill_action, v0_cache, _ = policy_call(cfg, model, processor, image, cache=None)
    prefill_projection = monitor.summary(list(model.language_model.model.pruning_loc))
    result["v0_prefill_llama_forwards"] = list(llama_forwards)
    llama_forwards.clear()
    v0_prefill_schedule = getattr(model.language_model.config, "proportion_attn_var", None)
    monitor.clear()
    v0_reuse_action, v0_cache2, _ = policy_call(cfg, model, processor, image, cache=v0_cache)
    v0_projection = monitor.summary(list(model.language_model.model.pruning_loc))
    result["v0_reuse_llama_forwards"] = list(llama_forwards)
    llama_forwards.clear()
    v0_positions = getattr(model.language_model.config, "reusable_patches", None)
    v0_positions = None if v0_positions is None else [int(x) for x in v0_positions.detach().cpu().tolist()]
    model.language_model.config.reusable_patches = None
    model.language_model.config.proportion_attn_var = None
    if v0_cache2 is None:
        raise RuntimeError("V0-Cache returned no cache state after reuse call")
    result["v0_prefill_action"] = np.asarray(cache_prefill_action).tolist()
    result["v0_reuse_action"] = np.asarray(v0_reuse_action).tolist()
    result["v0_prefill_projection_rows"] = prefill_projection
    result["v0_prefill_attention_schedule"] = v0_prefill_schedule.detach().cpu().tolist() if isinstance(v0_prefill_schedule, torch.Tensor) else v0_prefill_schedule
    result["v0_reuse_projection_rows"] = v0_projection
    result["v0_reusable_positions"] = v0_positions
    result["smoke_policy_decisions"] += 2

    # Load the fixed E3 block/MLP/CLIP selector. It replaces block 24 only.
    runtime = load_e3_runtime(model)
    queries = projected_queries_for_task(TASK, runtime)
    result["e3_projected_query_shape"] = list(queries.shape)
    result["e3_query_cache_entries"] = len(runtime["query_cache"])
    result["e3_checkpoint_sha256"] = runtime["checkpoint_sha256"]
    if os.environ.get("VLA_CACHE_GRIPPER_SMOKE") == "1":
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.gripper_runtime import load_gripper_detector
        cfg.gripper_detector, cfg.gripper_detector_manifest = load_gripper_detector()
        cfg.gripper_confidence_threshold = float(cfg.gripper_detector_manifest["confidence_threshold"])
        # Test-only fail-safe validation: force the saved detector output below
        # confidence for this smoke invocation. This does not touch detector
        # weights, manifest, or the production runner's frozen threshold.
        if os.environ.get("VLA_CACHE_EXPECT_GRIPPER_FALLBACK") == "1":
            cfg.gripper_confidence_threshold = 2.0
        result["gripper_detector_manifest"] = cfg.gripper_detector_manifest

    # E3 full refresh on the same observation: action parity and one DINO hook.
    cfg.use_vla_cache = True
    cfg.e3_semantic_selector = True
    cfg.e3_projected_queries = queries
    cfg.e3_runtime = runtime
    cfg.e3_last_trace = None
    monitor.clear()
    e3_fresh_action, e3_cache, _ = policy_call(cfg, model, processor, image, cache=None, e3_runtime=runtime, queries=queries)
    e3_prefill_projection = monitor.summary(list(model.language_model.model.pruning_loc))
    result["e3_full_refresh_llama_forwards"] = list(llama_forwards)
    llama_forwards.clear()
    e3_trace = cfg.e3_last_trace
    if e3_trace is None or e3_trace.calls != 1 or e3_trace.reusable_lm_positions != []:
        raise RuntimeError("E3 full-refresh hook failed one-pass/no-reuse validation")
    action_array = np.asarray(fresh_action)
    e3_action_array = np.asarray(e3_fresh_action)
    result["e3_full_refresh_action"] = e3_action_array.tolist()
    result["fresh_vs_e3_action_exact"] = bool(np.array_equal(action_array, e3_action_array))
    result["fresh_vs_e3_action_max_abs_error"] = float(np.max(np.abs(action_array - e3_action_array)))
    result["e3_full_refresh_feature_capture_calls"] = int(e3_trace.calls)
    result["e3_full_refresh_fg_tokens"] = int(e3_trace.foreground.sum())
    result["e3_full_refresh_bg_candidates"] = len(e3_trace.background_candidates)
    result["e3_full_refresh_gripper_valid"] = e3_trace.gripper_valid
    result["e3_full_refresh_gripper_confidence"] = e3_trace.gripper_confidence
    result["e3_full_refresh_gripper_center_xy"] = e3_trace.gripper_center_xy
    result["e3_full_refresh_gripper_protected_tokens"] = e3_trace.gripper_protected_tokens
    result["e3_full_refresh_gripper_detection_ms"] = e3_trace.gripper_detection_ms
    result["e3_full_refresh_projection_rows"] = e3_prefill_projection
    result["smoke_policy_decisions"] += 1

    # E3 reuse decision using attention from that independent full refresh.
    monitor.clear()
    e3_reuse_action, e3_cache2, _ = policy_call(cfg, model, processor, image, cache=e3_cache, e3_runtime=runtime, queries=queries)
    reuse_trace = cfg.e3_last_trace
    result["e3_reuse_llama_forwards"] = list(llama_forwards)
    if reuse_trace is None or reuse_trace.calls != 1:
        raise RuntimeError("E3 reuse decision did not capture DINO exactly once")
    result["e3_reuse_projection_rows"] = monitor.summary(list(model.language_model.model.pruning_loc))
    result["e3_reuse_fg_tokens"] = int(reuse_trace.foreground.sum())
    result["e3_reuse_bg_candidates"] = len(reuse_trace.background_candidates)
    result["e3_reuse_gripper_valid"] = reuse_trace.gripper_valid
    result["e3_reuse_gripper_confidence"] = reuse_trace.gripper_confidence
    result["e3_reuse_gripper_center_xy"] = reuse_trace.gripper_center_xy
    result["e3_reuse_gripper_mask"] = reuse_trace.gripper_mask.tolist() if reuse_trace.gripper_mask is not None else None
    result["e3_reuse_gripper_protected_tokens"] = reuse_trace.gripper_protected_tokens
    result["e3_reuse_gripper_detection_ms"] = reuse_trace.gripper_detection_ms
    result["e3_reuse_full_refresh_fallback"] = bool(reuse_trace.full_refresh_fallback)
    result["e3_reuse_lm_positions"] = list(reuse_trace.reusable_lm_positions or [])
    if reuse_trace.gripper_mask is not None and reuse_trace.gripper_valid:
        protected_positions = {int(p) + 1 for p in np.flatnonzero(reuse_trace.gripper_mask)}
        if protected_positions.intersection(reuse_trace.reusable_lm_positions or []):
            raise RuntimeError("Smoke failed: a gripper-protected patch was reusable")
        result["e3_reuse_gripper_protection_invariant"] = True
    result["e3_reuse_config_positions"] = getattr(model.language_model.config, "reusable_patches", None)
    if result["e3_reuse_config_positions"] is not None:
        result["e3_reuse_config_positions"] = [int(x) for x in result["e3_reuse_config_positions"].detach().cpu().tolist()]
    schedule = getattr(model.language_model.config, "proportion_attn_var", None)
    result["e3_reuse_attention_schedule"] = schedule.detach().cpu().tolist() if isinstance(schedule, torch.Tensor) else schedule
    result["e3_reuse_cache_returned"] = e3_cache2 is not None
    result["smoke_policy_decisions"] += 1
    def reduced_against_full(reuse_rows, full_rows):
        checks = []
        for i in model.language_model.model.pruning_loc:
            for kind in ("k_input_rows", "v_input_rows"):
                r = reuse_rows["pruning_layers"][str(i)][kind]
                f = full_rows["pruning_layers"][str(i)][kind]
                # The first call of each model decision is the multimodal prefill;
                # later single-token action generation calls are not selector savings.
                if r and f:
                    checks.append(r[0] < f[0])
        return any(checks), checks

    result["e3_actual_kv_projection_rows_reduced"], result["e3_projection_reduction_checks"] = reduced_against_full(
        result["e3_reuse_projection_rows"], result["fresh_projection_rows"]
    )
    result["v0_actual_kv_projection_rows_reduced"], result["v0_projection_reduction_checks"] = reduced_against_full(
        v0_projection, result["fresh_projection_rows"]
    )
    failures = []
    expect_fallback = os.environ.get("VLA_CACHE_EXPECT_GRIPPER_FALLBACK") == "1"
    result["expected_gripper_fallback_test"] = expect_fallback
    if expect_fallback:
        e3_rows = result["e3_reuse_projection_rows"]["pruning_layers"]
        fresh_rows = result["fresh_projection_rows"]["pruning_layers"]
        fallback_full_rows = all(
            e3_rows[str(layer)]["k_input_rows"][0] == fresh_rows[str(layer)]["k_input_rows"][0]
            and e3_rows[str(layer)]["v_input_rows"][0] == fresh_rows[str(layer)]["v_input_rows"][0]
            for layer in model.language_model.model.pruning_loc
        )
        result["e3_fallback_full_projection_parity"] = bool(fallback_full_rows)
        if reuse_trace.gripper_valid is not False or not reuse_trace.full_refresh_fallback or not fallback_full_rows:
            failures.append("Invalid-confidence detector did not trigger a full K/V refresh")
    elif not result["e3_actual_kv_projection_rows_reduced"]:
        failures.append("E3 reuse did not reduce actual K/V projection input rows")
    if not result["v0_actual_kv_projection_rows_reduced"]:
        failures.append("Original VLA-Cache reuse did not reduce actual K/V projection input rows")
    if not result["fresh_vs_e3_action_exact"]:
        failures.append("E3 final-block replacement changed Fresh action on the fixed image")

    result["peak_cuda_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    result["status"] = "failed" if failures else "passed"
    result["failures"] = failures
    result["limitations"] = [
        "One saved RGB observation only; this is integration validation, not policy evaluation.",
        "Action parity compares decoded actions; no generated vocabulary-logit trace was persisted.",
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(OUTPUT)
    monitor.close()
    print(json.dumps(result, indent=2))
    print(f"Saved validation: {OUTPUT}")
    llama_hook.remove()
    if failures:
        raise RuntimeError("; ".join(failures))


if __name__ == "__main__":
    main()
