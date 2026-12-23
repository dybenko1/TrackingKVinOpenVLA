#!/usr/bin/env python3
"""Resumable multi-suite episode harness for V2-GEN-01 / V2-MEM-02.

Run inside the established OpenVLA container. This wraps the validated V2
selector/runtime and keeps each invocation to one LIBERO suite so its checkpoint
and action unnormalization key are explicit and cannot silently fall back.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np

SUITE_HORIZONS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
    "libero_100": 400,
}
SUITE_TASK_COUNTS = {
    "libero_spatial": 10, "libero_object": 10, "libero_goal": 10,
    "libero_10": 10, "libero_90": 90, "libero_100": 100,
}
ARMS = ("F0-Original", "V0-Cache", "V2-E3-Gripper")
DEFAULT_SPATIAL_CHECKPOINT = "/opt/openvla/cache/datasets/vla_cache_semantic_fgbg/openvla_checkpoint_overlay"
DEFAULT_E3 = "/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt"
DEFAULT_GRIPPER = "/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/detector_checkpoints/best_dev.pt"


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def install_vla_cache_model_methods(model):
    """Bind the exact pinned VLA-Cache OpenVLA methods to the loaded checkpoint.

    ``trust_remote_code`` resolves the checkpoint's older OpenVLA methods,
    which truncate prompts on empty cache and do not thread reused KV through
    multimodal prefill. The validated VLA-Cache source contains the intended
    implementation (including Generate*Output decoding, prompt prep, and cache
    propagation). Bind those methods instance-locally; do not edit checkpoint
    modules, standard OpenVLA source, or model weights.
    """
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction as VLA_CACHE_OPENVLA
    method_names = ("forward", "prepare_inputs_for_generation", "predict_action")
    for name in method_names:
        setattr(model, name, MethodType(getattr(VLA_CACHE_OPENVLA, name), model))
    return VLA_CACHE_OPENVLA, method_names


def parse_scenario(text: str) -> tuple[int, int]:
    try:
        task, state = (int(x) for x in text.split(":", 1))
    except Exception as exc:
        raise argparse.ArgumentTypeError("scenario must be TASK_ID:STATE_ID") from exc
    if task < 0 or state < 0:
        raise argparse.ArgumentTypeError("task and state IDs must be nonnegative")
    return task, state


def resolve_checkpoint(args: argparse.Namespace) -> Path:
    if args.checkpoint_map:
        mapping = json.loads(args.checkpoint_map.read_text())
        if args.suite not in mapping:
            raise ValueError(f"checkpoint map has no explicit entry for {args.suite}; refusing fallback")
        checkpoint = Path(mapping[args.suite]).expanduser()
    elif args.checkpoint:
        checkpoint = Path(args.checkpoint).expanduser()
    elif args.suite == "libero_spatial":
        checkpoint = Path(DEFAULT_SPATIAL_CHECKPOINT)
    else:
        raise ValueError(f"no checkpoint configured for {args.suite}; pass --checkpoint or --checkpoint-map")
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")
    return checkpoint.resolve()


def validate_checkpoint_suite(checkpoint: Path, suite: str) -> dict:
    """Fail early if action unnormalization for this suite is not checkpointed."""
    config_path = checkpoint / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"checkpoint config.json missing: {config_path}")
    config = json.loads(config_path.read_text())
    norm_stats = config.get("norm_stats") or {}
    alias = f"{suite}_no_noops"
    if suite not in norm_stats and alias not in norm_stats:
        raise ValueError(
            f"checkpoint {checkpoint} has norm_stats keys {sorted(norm_stats)}; "
            f"no {suite!r}/{alias!r} action unnormalization. Refusing silent fallback."
        )
    return {"norm_stats_keys": sorted(norm_stats), "selected_key": suite if suite in norm_stats else alias}


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", required=True, choices=tuple(SUITE_HORIZONS))
    p.add_argument("--scenario", action="append", type=parse_scenario, required=True,
                   help="TASK_ID:INITIAL_STATE_ID; repeat to run multiple episodes")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--checkpoint", help="explicit model checkpoint for this suite")
    p.add_argument("--checkpoint-map", type=Path, help="JSON map suite -> checkpoint; selected suite must be present")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--horizon", type=int, help="override official suite default and record the override")
    p.add_argument("--settling-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--center-crop", choices=("true", "false"), default="true")
    p.add_argument("--dry-run", action="store_true", help="validate scenario/config and print a manifest; no model/GPU")
    p.add_argument("--validate-libero", action="store_true", help="also validate task/state IDs against installed LIBERO")
    p.add_argument("--max-decisions", type=int, help="bounded smoke limit; separate from primary campaign")
    p.add_argument("--parity-check", action="store_true", help="replay each bounded V2 decision from a cloned incoming cache and require exact parity")
    p.add_argument("--e3-checkpoint", default=DEFAULT_E3)
    p.add_argument("--gripper-checkpoint", default=DEFAULT_GRIPPER)
    p.add_argument("--keep-a-streak", type=int, choices=(1, 3),
                   help="Enable KEEP-A persistence ordering at S=1 or S=3; default preserves V2 exactly")
    return p


def exact_nested_equal(left, right):
    """Exact recursive equality for KEEP-A parity snapshots."""
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        try:
            return np.array_equal(np.asarray(left), np.asarray(right))
        except Exception:
            return False
    if isinstance(left, dict) or isinstance(right, dict):
        return (isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys()
                and all(exact_nested_equal(left[key], right[key]) for key in left))
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return (type(left) is type(right) and len(left) == len(right)
                and all(exact_nested_equal(a, b) for a, b in zip(left, right)))
    return bool(left == right)


def validate_scenarios(suite: str, scenarios: list[tuple[int, int]], *, live: bool = False) -> dict:
    max_tasks = SUITE_TASK_COUNTS[suite]
    for task, state in scenarios:
        if not 0 <= task < max_tasks:
            raise ValueError(f"{suite} task id {task} outside [0,{max_tasks-1}]")
        if not 0 <= state < 50:
            raise ValueError(f"initial-state id {state} outside validated [0,49]")
    manifest = {"suite": suite, "task_count_expected": max_tasks, "scenario_count": len(scenarios),
                "scenarios": [{"task_id": t, "initial_state_id": s} for t, s in scenarios],
                "initial_state_count_assumption": 50, "libero_metadata_checked": False}
    if live:
        from libero.libero.benchmark import get_benchmark_dict
        suite_obj = get_benchmark_dict()[suite]()
        if suite_obj.n_tasks != max_tasks:
            raise RuntimeError(f"installed {suite} task count {suite_obj.n_tasks} != expected {max_tasks}")
        for task, state in scenarios:
            states = suite_obj.get_task_init_states(task)
            if state >= len(states):
                raise ValueError(f"{suite} task {task} has only {len(states)} initial states; requested {state}")
        manifest["libero_metadata_checked"] = True
        manifest["initial_state_counts"] = {str(t): len(suite_obj.get_task_init_states(t)) for t, _ in scenarios}
    return manifest


class _CompositeHandle:
    def __init__(self, *handles): self.handles = handles
    def remove(self):
        for handle in self.handles: handle.remove()


def _capture_tokens_wrapper(model, state, torch):
    """Record generated action token IDs beneath the latency wrapper."""
    original = model.generate
    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        if state.get("active"):
            sequences = getattr(result, "sequences", None)
            if sequences is not None:
                prompt = kwargs.get("input_ids", args[0] if args else None)
                prompt_length = int(prompt.shape[-1]) if prompt is not None and hasattr(prompt, "shape") else 0
                state["tokens"] = sequences.detach().to("cpu", dtype=torch.int64).numpy().copy()
                state["prompt_length"] = prompt_length
                state["generated_tokens"] = state["tokens"][:, prompt_length:].copy()
        return result
    model.generate = wrapped
    return original


def _save_npz_atomic(path: Path, arrays: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)
    return sha256_file(path)


def main() -> int:
    args = make_parser().parse_args()
    if args.checkpoint and args.checkpoint_map:
        raise SystemExit("Use either --checkpoint or --checkpoint-map, not both")
    if args.settling_steps < 0 or (args.horizon is not None and args.horizon <= 0):
        raise SystemExit("settling steps must be >=0 and horizon must be >0")
    if args.max_decisions is not None and args.max_decisions <= 0:
        raise SystemExit("max decisions must be >0")
    if args.parity_check and (args.arm != "V2-E3-Gripper" or (args.max_decisions or 0) < 2):
        raise SystemExit("--parity-check requires V2-E3-Gripper and --max-decisions >= 2")
    if args.keep_a_streak is not None and args.arm != "V2-E3-Gripper":
        raise SystemExit("--keep-a-streak is only valid with the frozen V2-E3-Gripper parent selector")
    checkpoint = resolve_checkpoint(args)
    checkpoint_suite = validate_checkpoint_suite(checkpoint, args.suite)
    scenarios = args.scenario
    suite_meta = validate_scenarios(args.suite, scenarios, live=args.validate_libero or args.dry_run)
    horizon = args.horizon or SUITE_HORIZONS[args.suite]
    run_manifest = {
        "experiment_id": "KEEP-A-01" if args.keep_a_streak is not None else "V2-GEN-01-MEM-02",
        "configuration_id": f"keep_a_s{args.keep_a_streak}" if args.keep_a_streak is not None else "v2_e3_gripper",
        "keep_a_streak_threshold": args.keep_a_streak,
        "suite": args.suite, "arm": args.arm,
        "checkpoint": str(checkpoint), "checkpoint_norm_stats": checkpoint_suite, "checkpoint_config_sha256": sha256_file(checkpoint / "config.json") if (checkpoint / "config.json").is_file() else None,
        "checkpoint_model_index_sha256": sha256_file(checkpoint / "model.safetensors.index.json") if (checkpoint / "model.safetensors.index.json").is_file() else None,
        "e3_checkpoint": args.e3_checkpoint if args.arm == "V2-E3-Gripper" else None,
        "gripper_checkpoint": args.gripper_checkpoint if args.arm == "V2-E3-Gripper" else None,
        "seed": args.seed, "settling_steps": args.settling_steps, "horizon": horizon,
        "horizon_source": "cli_override" if args.horizon else "official_libero_eval_default",
        "center_crop": args.center_crop == "true", "suite_validation": suite_meta,
        "protocol_version": "THESIS_EXPERIMENT_MANAGEMENT.md v1.1",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if args.dry_run:
        print(json.dumps(run_manifest, indent=2))
        return 0

    # Heavy/model imports intentionally occur only after CPU-only argument and
    # checkpoint validation. Resolve both the pinned OpenVLA source and this
    # isolated worktree before importing experiment modules.
    repo_root = Path(os.environ.get("OPENVLA_ROOT", "/opt/openvla"))
    source_root = Path(__file__).resolve().parents[5]
    sys.path.insert(0, str(source_root))
    vla_source = os.environ.get("VLA_SOURCE_ROOT", str(repo_root / "cache/references/vla-cache-a490988/src/openvla"))
    sys.path.insert(0, vla_source)
    sys.path.insert(0, str(repo_root / "cache/datasets/v2_latency_01"))
    # Reuse the established V2 episode instrumentation.
    from libero.libero import benchmark
    from experiments.robot import robot_utils
    from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env, get_libero_image, quat2axisangle
    from experiments.robot.openvla_utils import get_processor
    import torch
    import transformers
    import inspect
    import copy
    from episode_latency import Meter, cache_state, selector_state

    mem02_enabled = args.arm == "V2-E3-Gripper"
    cfg = SimpleNamespace(model_family="openvla", pretrained_checkpoint=str(checkpoint),
        load_in_4bit=False, load_in_8bit=False, center_crop=(args.center_crop == "true"),
        use_vla_cache=args.arm != "F0-Original", unnorm_key=args.suite,
        e3_semantic_selector=args.arm == "V2-E3-Gripper")
    robot_utils.set_seed_everywhere(args.seed)
    model = robot_utils.get_model(cfg)
    vla_cache_model_class, installed_vla_cache_methods = install_vla_cache_model_methods(model)
    vla_cache_method_source = inspect.getfile(vla_cache_model_class.forward)
    processor = get_processor(cfg)
    if cfg.unnorm_key not in model.norm_stats:
        alias = f"{cfg.unnorm_key}_no_noops"
        if alias not in model.norm_stats:
            raise RuntimeError(f"checkpoint lacks action norm key {cfg.unnorm_key!r} and alias {alias!r}; refusing spatial fallback")
        cfg.unnorm_key = alias
    if cfg.e3_semantic_selector:
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.e3_runtime import load_e3_runtime, projected_queries_for_task
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.gripper_runtime import load_gripper_detector
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.v2_mem_01.passive_observer import PassiveObserver
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.v2_mem_02.passive_reference import (
            maybe_capture_decision, snapshot_patch_kv,
        )
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg import integration as e3_integration
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.keep_a_01.persistence_selector import (
            PersistenceOrdering, set_active_state, reset_active_state,
        )
        cfg.e3_runtime = load_e3_runtime(model)
        cfg.gripper_detector, gripper_manifest = load_gripper_detector()
        cfg.gripper_confidence_threshold = float(gripper_manifest["confidence_threshold"])
        cfg.gripper_manifest = gripper_manifest
        if Path(args.e3_checkpoint).resolve() != Path("/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt").resolve():
            raise RuntimeError("V2 E3 checkpoint path is frozen for this campaign; custom checkpoint overrides are not supported")
        if Path(args.gripper_checkpoint).resolve() != Path(gripper_manifest["checkpoint_path"]).resolve():
            raise RuntimeError("Gripper checkpoint path does not match the validated frozen detector manifest")
        cfg._mem02_current_decision = None
        cfg._mem02_current_incoming = None
        cfg._mem02_pending_sample = None
        cfg._mem02_sample_count = 0
        cfg._mem02_event_sample_taken = False
        cfg._mem02_top120 = np.zeros(256, dtype=bool)
        cfg._mem02_parity_replay = False
        cfg._mem02_replay_top120 = np.zeros(256, dtype=bool)
        observer = PassiveObserver(model)
        observer.install()

        # The original helper remains authoritative. This wrapper records its
        # returned ranking without changing ranking, tie-breaking, or output.
        from experiments.robot import vla_cache_utils
        original_top = vla_cache_utils.get_top_attention_patches
        def capture_top(attn_scores, top_k=120):
            result = original_top(attn_scores, top_k=top_k)
            if cfg._mem02_parity_replay:
                mask = np.zeros(256, dtype=bool)
                mask[np.asarray(result, dtype=np.int64)] = True
                cfg._mem02_replay_top120 = mask
            elif cfg._mem02_current_decision is not None:
                mask = np.zeros(256, dtype=bool)
                mask[np.asarray(result, dtype=np.int64)] = True
                cfg._mem02_top120 = mask
            return result
        vla_cache_utils.get_top_attention_patches = capture_top

        # On the same DINO block-24 output, attach a passive callback after the
        # production selector callback. It snapshots only tokens currently
        # selected for reuse, before their cache values can be overwritten.
        original_install = e3_integration.install_e3_selection_hook
        def install_with_mem02(*hook_args, **hook_kwargs):
            base_handle, trace = original_install(*hook_args, **hook_kwargs)
            dino = e3_integration.find_dino_featurizer(model)
            def sample_hook(_module, _inputs, output):
                if cfg._mem02_current_decision is None or cfg._mem02_sample_count >= 4 or cfg._mem02_pending_sample is not None:
                    return
                seq = output[0] if isinstance(output, (tuple, list)) else output
                features = dino.norm(seq)[:, 5:261, :][0].detach().float().cpu().numpy()
                candidate = maybe_capture_decision(cfg._mem02_current_decision, trace, features,
                                                   observer, cfg._mem02_current_incoming)
                if candidate is None:
                    return
                if candidate["aged_drift_event"] and cfg._mem02_event_sample_taken:
                    candidate["aged_drift_event"] = False
                    if not candidate["fixed_sample"]:
                        return
                candidate["eligible_reused_patch_ids"] = candidate["patch_ids"].copy()
                candidate["patch_ids"] = np.arange(256, dtype=np.int64)
                candidate["incoming_kv"] = snapshot_patch_kv(cfg._mem02_current_incoming, candidate["patch_ids"])
                candidate["incoming_age_by_layer"] = np.maximum(
                    int(cfg._mem02_current_decision) - observer.source_step, 0
                ).astype(np.int16)
                candidate["incoming_source_known_by_layer"] = observer.source_step >= 0
                candidate["features"] = features.astype(np.float16)
                candidate["foreground"] = np.asarray(trace.foreground, dtype=bool).copy()
                candidate["scores"] = np.asarray(trace.scores, dtype=np.float32).copy()
                candidate["gripper_mask"] = np.asarray(trace.gripper_mask, dtype=bool).copy()
                candidate["task_relevance_top120"] = cfg._mem02_top120.copy()
                candidate["reusable_lm_positions"] = np.asarray(trace.reusable_lm_positions or (), dtype=np.int16)
                cfg._mem02_pending_sample = candidate
            extra_handle = dino.blocks[23].register_forward_hook(sample_hook)
            return _CompositeHandle(base_handle, extra_handle), trace
        e3_integration.install_e3_selection_hook = install_with_mem02
    suite = benchmark.get_benchmark_dict()[args.suite]()
    token_state = {"active": False, "tokens": None}
    original_generate = None
    if mem02_enabled:
        original_generate = _capture_tokens_wrapper(model, token_state, torch)
    meter = Meter(model)
    meter.install()
    original_meter_metrics = meter.metrics
    def metrics_with_timer_fallback(before, arm):
        delta = float(meter.decoder.total_cuda_time) - float(before)
        if arm != "F0-Original" and not (0.0 < delta < float("inf")):
            # Some selective-prefill schedules do not advance the inherited
            # full-sequence timer. Keep the synchronized common decoder-loop
            # CUDA-event measurement and projection-row hooks, while recording
            # that the inherited timer was unavailable for this decision.
            result = original_meter_metrics(before, "F0-Original")
            result["paper_prefill_timer"] = "common decoder-loop CUDA events (inherited timer did not advance)"
            result["inherited_timer_delta_ms"] = delta
            return result
        result = original_meter_metrics(before, arm)
        result["inherited_timer_delta_ms"] = delta if arm != "F0-Original" else None
        return result
    meter.metrics = metrics_with_timer_fallback
    run_dir = args.output / args.suite / args.arm
    run_dir.mkdir(parents=True, exist_ok=True)
    source_objects = {"policy_get_action": robot_utils.get_action,
                      "model_class": type(model), "processor_class": type(processor),
                      "decoder_layer_class": type(model.language_model.model.layers[0]),
                      "attention_class": type(model.language_model.model.layers[0].self_attn)}
    source_manifest = {}
    for name, obj in source_objects.items():
        source_path = Path(inspect.getfile(obj)).resolve()
        source_manifest[name] = {"path": str(source_path), "sha256": sha256_file(source_path)}
    atomic_json(run_dir / "RUNTIME_MANIFEST.json", {
        **run_manifest, "resolved_unnorm_key": cfg.unnorm_key,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "attention_backend": model.language_model.config._attn_implementation,
        "model_parameter_dtype": str(next(model.parameters()).dtype),
        "source_files": source_manifest,
        "e3_checkpoint_path": args.e3_checkpoint if cfg.e3_semantic_selector else None,
        "e3_checkpoint_sha256": cfg.e3_runtime.get("checkpoint_sha256") if isinstance(getattr(cfg, "e3_runtime", None), dict) else None,
        "gripper_checkpoint_path": args.gripper_checkpoint if cfg.e3_semantic_selector else None,
        "gripper_checkpoint_sha256": cfg.gripper_manifest.get("sha256") if cfg.e3_semantic_selector else None,
        "semantic_threshold": 0.475 if cfg.e3_semantic_selector else None,
        "gripper_confidence_threshold": getattr(cfg, "gripper_confidence_threshold", None),
        "selector_strategy": f"keep_a_s{args.keep_a_streak}" if args.keep_a_streak is not None else "v2_e3_gripper",
        "keep_a_streak_threshold": args.keep_a_streak,
        "vla_cache_runtime_methods": {
            "enabled": True,
            "methods": list(installed_vla_cache_methods),
            "source": vla_cache_method_source,
            "source_sha256": sha256_file(Path(vla_cache_method_source)),
            "reason": "checkpoint trust_remote_code methods are not cache-compatible; use the pinned VLA-Cache methods for multimodal prefill, KV carry, and action/cache return",
        },
    })
    status_path = run_dir / "RUN_STATUS.json"
    status = {"experiment_id": run_manifest["experiment_id"], "state": "running", "completed": [], "planned": len(scenarios), "errors": []}
    atomic_json(status_path, status)

    try:
        for task_id, state_id in scenarios:
            target = run_dir / "episodes" / f"{task_id}_{state_id}.json"
            if target.exists():
                try:
                    old = json.loads(target.read_text())
                    if old.get("episode_status") == "complete" and old.get("suite") == args.suite and old.get("arm") == args.arm:
                        status["completed"].append(f"{task_id}:{state_id}")
                        atomic_json(status_path, status)
                        continue
                except (OSError, json.JSONDecodeError):
                    pass
            robot_utils.set_seed_everywhere(args.seed)
            env, task = get_libero_env(suite.get_task(task_id), cfg.model_family, resolution=256)
            keepa_state = PersistenceOrdering(args.keep_a_streak) if args.keep_a_streak is not None else None
            keepa_context_token = set_active_state(keepa_state) if cfg.e3_semantic_selector else None
            try:
                env.reset()
                observation = env.set_init_state(suite.get_task_init_states(task_id)[state_id])
                for _ in range(args.settling_steps):
                    observation, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))
                if cfg.e3_semantic_selector:
                    cfg.e3_projected_queries = projected_queries_for_task(task, cfg.e3_runtime)
                size = robot_utils.get_image_resize_size(cfg)
                prev_image = cache = None
                rows, success = [], False
                previous_categories = None
                if cfg.e3_semantic_selector:
                    observer.source_step.fill(-1)
                    observer.last_features = None
                    cfg._mem02_event_sample_taken = False
                    cfg._mem02_sample_count = 0
                    cfg._mem02_pending_sample = None
                t0 = time.perf_counter()
                decision_limit = min(horizon, args.max_decisions) if args.max_decisions else horizon
                parity_rows = []
                for step in range(decision_limit):
                    cycle_start = time.perf_counter()
                    image = get_libero_image(observation, size)
                    obs = {"full_image": image, "prev_image": image if prev_image is None else prev_image,
                        "state": np.concatenate((observation["robot0_eef_pos"], quat2axisangle(observation["robot0_eef_quat"]), observation["robot0_gripper_qpos"]))}
                    had_cache = cache is not None
                    if mem02_enabled:
                        cfg._mem02_current_decision = step
                        cfg._mem02_current_incoming = cache
                        cfg._mem02_top120 = np.zeros(256, dtype=bool)
                        cfg._mem02_pending_sample = None
                    meter.reset()
                    before = float(getattr(meter.decoder, "total_cuda_time", 0.0))
                    validation_incoming = copy.deepcopy(cache) if args.parity_check else None
                    keepa_state_before_call = keepa_state.snapshot_state() if args.parity_check and keepa_state is not None else None
                    rng_before = None
                    if args.parity_check:
                        rng_before = (__import__("random").getstate(), np.random.get_state(),
                                      torch.random.get_rng_state(), torch.cuda.get_rng_state_all())
                    meter.active = True
                    if mem02_enabled:
                        observer.begin()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    if mem02_enabled:
                        token_state["active"] = True; token_state["tokens"] = None; token_state["generated_tokens"] = None
                    if cfg.use_vla_cache:
                        action, cache = robot_utils.get_action(cfg, model, obs, task, processor=processor, last_caches=cache)[:2]
                    else:
                        # The established helper returns (action, cache, image)
                        # for Fresh too; discard cache state in the no-reuse arm.
                        action = robot_utils.get_action(cfg, model, obs, task, processor=processor)[0]
                    torch.cuda.synchronize()
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    token_state["active"] = False
                    meter.active = False
                    if mem02_enabled:
                        active_trace_for_record = getattr(cfg, "e3_last_trace", None)
                        mem_record = observer.finish(step, active_trace_for_record)
                        mem_record["previous_categories"] = (np.full(256, 255, dtype=np.uint8)
                            if previous_categories is None else previous_categories.copy())
                        previous_categories = mem_record["categories"].copy()
                        mem_record["kv_source_step"] = observer.source_step.copy()
                        mem_record["rgb_policy_input"] = np.asarray(image, dtype=np.uint8).copy()
                        mem_record["rgb_previous_input"] = np.asarray(obs["prev_image"], dtype=np.uint8).copy()
                        mem_record["robot_state"] = np.asarray(obs["state"], dtype=np.float32).copy()
                        mem_record["gripper_center_xy"] = np.asarray(
                            active_trace_for_record.gripper_center_xy if active_trace_for_record.gripper_center_xy is not None else (-1., -1.),
                            dtype=np.float32)
                        mem_record["gripper_confidence"] = np.asarray(
                            active_trace_for_record.gripper_confidence if active_trace_for_record.gripper_confidence is not None else np.nan,
                            dtype=np.float32)
                        mem_record["full_refresh_fallback"] = np.asarray(bool(active_trace_for_record.full_refresh_fallback))
                        if active_trace_for_record.keepa_ordering is not None:
                            keepa = active_trace_for_record.keepa_ordering
                            for source_key, target_key in (
                                ("eligible_mask", "keepa_eligible_mask"),
                                ("streak_before", "keepa_streak_before"),
                                ("streak_after", "keepa_streak_after"),
                                ("persistent_mask", "keepa_persistent_mask"),
                                ("v2_positions", "keepa_v2_reusable_positions"),
                                ("ordered_positions", "keepa_ordered_positions"),
                            ):
                                mem_record[target_key] = np.asarray(keepa[source_key])
                            mem_record["keepa_boundary_prefixes_json"] = np.asarray(
                                [json.dumps(active_trace_for_record.keepa_boundary_prefixes or {}, sort_keys=True)], dtype="U8192")
                            mem_record["keepa_candidate_exclusion_counts_json"] = np.asarray(
                                [json.dumps(active_trace_for_record.keepa_candidate_exclusion_counts or {}, sort_keys=True)], dtype="U512")
                    metrics = meter.metrics(before, args.arm)
                    selection = selector_state(cfg, model)
                    active_trace = getattr(cfg, "e3_last_trace", None)
                    active_trace_snapshot = None
                    if args.parity_check:
                        active_trace_snapshot = {
                            "scores": np.array(active_trace.scores, copy=True),
                            "foreground": np.array(active_trace.foreground, copy=True),
                            "background_candidates": list(active_trace.background_candidates),
                            "reusable_lm_positions": list(active_trace.reusable_lm_positions or ()),
                            "gripper_mask": None if active_trace.gripper_mask is None else np.array(active_trace.gripper_mask, copy=True),
                            "keepa_ordering": copy.deepcopy(active_trace.keepa_ordering),
                            "keepa_boundary_prefixes": copy.deepcopy(active_trace.keepa_boundary_prefixes),
                        }
                        active_keepa_state = keepa_state.snapshot_state() if keepa_state is not None else None
                        active_cache_state = cache_state(cache)
                        active_tokens = None if token_state.get("generated_tokens") is None else token_state["generated_tokens"].copy()
                        active_rng = (__import__("random").getstate(), np.random.get_state(),
                                      torch.random.get_rng_state(), torch.cuda.get_rng_state_all())
                        active_positions = None
                        if mem02_enabled:
                            active_positions = [None if x is None else np.array(x, copy=True) for x in observer.layer_positions]
                        active_selection = selector_state(cfg, model)
                        active_top120 = cfg._mem02_top120.copy() if mem02_enabled else None
                        saved_cfg = {key: getattr(cfg, key) for key in ("e3_last_trace", "_vla_cache_force_full_refresh") if hasattr(cfg, key)}
                        saved_force = getattr(model, "_vla_cache_force_full_refresh", None)
                        language_config = model.language_model.config
                        saved_language = {key: getattr(language_config, key, None) for key in ("reusable_patches", "proportion_attn_var")}
                        active_top120 = cfg._mem02_top120.copy() if mem02_enabled else None
                        meter.active = False
                        if mem02_enabled:
                            observer.active = False
                            observer.begin()
                            cfg._mem02_current_decision = None
                            cfg._mem02_current_incoming = None
                            cfg._mem02_pending_sample = None
                            cfg._mem02_replay_top120 = np.zeros(256, dtype=bool)
                            cfg._mem02_parity_replay = True
                        if keepa_state is not None:
                            keepa_state.restore_state(keepa_state_before_call)
                            token_state["active"] = False
                        __import__("random").setstate(rng_before[0]); np.random.set_state(rng_before[1])
                        torch.random.set_rng_state(rng_before[2]); torch.cuda.set_rng_state_all(rng_before[3])
                        meter.reset(); meter.active = True
                        validation_before = float(getattr(meter.decoder, "total_cuda_time", 0.0))
                        if mem02_enabled:
                            token_state["active"] = True; token_state["tokens"] = None; token_state["generated_tokens"] = None
                        reference_action, reference_cache = robot_utils.get_action(
                            cfg, model, obs, task, processor=processor, last_caches=validation_incoming
                        )[:2]
                        validation_metrics = meter.metrics(validation_before, args.arm)
                        reference_trace = getattr(cfg, "e3_last_trace", None)
                        reference_keepa_state = keepa_state.snapshot_state() if keepa_state is not None else None
                        reference_selection = selector_state(cfg, model)
                        reference_top120 = cfg._mem02_replay_top120.copy() if mem02_enabled else None
                        reference_positions = [None if x is None else np.array(x, copy=True) for x in observer.layer_positions] if mem02_enabled else None
                        trace_equal = (
                            np.array_equal(reference_trace.scores, active_trace_snapshot["scores"])
                            and np.array_equal(reference_trace.foreground, active_trace_snapshot["foreground"])
                            and reference_trace.background_candidates == active_trace_snapshot["background_candidates"]
                            and (reference_trace.reusable_lm_positions or []) == active_trace_snapshot["reusable_lm_positions"]
                            and np.array_equal(reference_trace.gripper_mask, active_trace_snapshot["gripper_mask"])
                            and exact_nested_equal(reference_trace.keepa_ordering, active_trace_snapshot["keepa_ordering"])
                            and exact_nested_equal(reference_trace.keepa_boundary_prefixes, active_trace_snapshot["keepa_boundary_prefixes"])
                        )
                        parity = {
                            "action_exact": bool(np.array_equal(reference_action, action)),
                            "action_tokens_exact": bool(np.array_equal(token_state.get("generated_tokens"), active_tokens)),
                            "semantic_and_selector_masks_exact": bool(trace_equal),
                            "layer_schedule_and_positions_exact": bool(reference_selection == active_selection and (not mem02_enabled or all(np.array_equal(a, b) for a, b in zip(reference_positions, active_positions)))),
                            "task_relevance_top120_exact": bool(not mem02_enabled or np.array_equal(reference_top120, active_top120)),
                            "outgoing_kv_and_previous_attention_exact": bool(cache_state(reference_cache) == active_cache_state),
                            "per_layer_projection_rows_exact": bool(validation_metrics["prefill_k_rows"] == metrics["prefill_k_rows"] and validation_metrics["prefill_v_rows"] == metrics["prefill_v_rows"] and validation_metrics["prefill_q_rows"] == metrics["prefill_q_rows"]),
                            "absolute_layer_rows_exact": bool(validation_metrics["prefill_hidden_rows"] == metrics["prefill_hidden_rows"]),
                            "keepa_state_exact": bool(
                                keepa_state is None or (
                                    np.array_equal(reference_keepa_state[0], active_keepa_state[0])
                                    and reference_keepa_state[1] == active_keepa_state[1]
                                    and exact_nested_equal(
                                        None if reference_keepa_state[2] is None else reference_keepa_state[2].compact(),
                                        None if active_keepa_state[2] is None else active_keepa_state[2].compact(),
                                    )
                                )
                            ),
                        }
                        parity_rows.append({"decision": step, "parity": parity, "projection_rows": metrics["prefill_k_rows"],
                                            "hidden_rows": metrics["prefill_hidden_rows"], "cache": active_cache_state})
                        __import__("random").setstate(active_rng[0]); np.random.set_state(active_rng[1])
                        torch.random.set_rng_state(active_rng[2]); torch.cuda.set_rng_state_all(active_rng[3])
                        # Restore the state after the real policy decision so
                        # the diagnostic replay cannot affect subsequent work.
                        for key, value in saved_cfg.items(): setattr(cfg, key, value)
                        for key, value in saved_language.items(): setattr(language_config, key, value)
                        if saved_force is None:
                            if hasattr(model, "_vla_cache_force_full_refresh"): delattr(model, "_vla_cache_force_full_refresh")
                        else: model._vla_cache_force_full_refresh = saved_force
                        if mem02_enabled:
                            observer.active = False; token_state["active"] = False
                            cfg._mem02_parity_replay = False
                            cfg._mem02_current_decision = step; cfg._mem02_current_incoming = cache
                            cfg._mem02_top120 = active_top120
                        if keepa_state is not None:
                            keepa_state.restore_state(active_keepa_state)
                        meter.active = False
                        if not all(parity.values()):
                            raise RuntimeError(f"Instrumented V2 parity failed at decision {step}: {parity}")
                    if mem02_enabled:
                        trace = getattr(cfg, "e3_last_trace", None)
                        mem_record["task_relevance_top120"] = cfg._mem02_top120.copy()
                        mem_record["task_relevance_valid"] = np.asarray(had_cache, dtype=np.bool_)
                        fallback_reason = ("gripper_detector_invalid" if active_trace_for_record.gripper_valid is False
                            else "empty_reusable_set" if active_trace_for_record.full_refresh_fallback
                            else "initial_bootstrap" if step == 0 else "none")
                        mem_record["full_refresh_fallback_reason"] = np.asarray([fallback_reason], dtype="U32")
                        mem_record["action_token_ids"] = np.asarray(
                            token_state.get("generated_tokens") if token_state.get("generated_tokens") is not None else np.empty((0, 0), np.int64), dtype=np.int64)
                        mem_record["action_vector"] = np.asarray(action, dtype=np.float32)
                        mem_record["runtime_reusable_positions"] = np.asarray(
                            active_trace_for_record.reusable_lm_positions or (), dtype=np.int16)
                        schedule_value = getattr(model.language_model.config, "proportion_attn_var", None)
                        mem_record["runtime_layer_schedule"] = (
                            schedule_value.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
                            if schedule_value is not None else np.empty((0,), dtype=np.float32)
                        )
                        mem_dir = run_dir / "memory" / f"{task_id}_{state_id}"
                        mem_path = mem_dir / f"{step:04d}.npz"
                        _save_npz_atomic(mem_path, mem_record)
                        selection["mem02_memory_artifact"] = str(mem_path.relative_to(args.output))
                        sample = cfg._mem02_pending_sample
                        if sample is not None:
                            sample["categories"] = mem_record["categories"].copy()
                            sample["previous_categories"] = mem_record["previous_categories"].copy()
                            sample["processed_by_layer"] = mem_record["processed_by_layer"].copy()
                            sample["source_age_before"] = mem_record["age_before"].copy()
                            sample["source_age_after"] = mem_record["age_after"].copy()
                            sample["consecutive_cosine_distance"] = mem_record["consecutive_cosine_distance"].copy()
                            sample["source_relative_cosine_distance"] = mem_record["source_relative_cosine_distance"].copy()
                            for key in ("keepa_eligible_mask", "keepa_streak_before", "keepa_streak_after",
                                        "keepa_persistent_mask", "keepa_v2_reusable_positions",
                                        "keepa_ordered_positions", "keepa_boundary_prefixes_json",
                                        "keepa_candidate_exclusion_counts_json"):
                                if key in mem_record:
                                    sample[key] = mem_record[key].copy()
                            from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.v2_mem_02.passive_reference import (
                                compare_patch_kv, compare_snapshot_to_reference,
                            )
                            active_cache_hash = cache_state(cache)
                            policy_tokens = token_state.get("generated_tokens")
                            saved_cfg = {key: getattr(cfg, key) for key in ("e3_last_trace", "_vla_cache_force_full_refresh") if hasattr(cfg, key)}
                            saved_force_refresh = getattr(model, "_vla_cache_force_full_refresh", None)
                            language_config = model.language_model.config
                            saved_language = {key: getattr(language_config, key, None) for key in ("reusable_patches", "proportion_attn_var")}
                            py_rng = __import__("random").getstate(); np_rng = np.random.get_state()
                            torch_rng = torch.random.get_rng_state(); cuda_rng = torch.cuda.get_rng_state_all()
                            meter.active = False
                            token_state["active"] = True; token_state["tokens"] = None; token_state["generated_tokens"] = None
                            try:
                                fresh_action, fresh_cache = robot_utils.get_action(
                                    cfg, model, obs, task, processor=processor, last_caches=None
                                )[:2]
                                fresh_tokens = token_state.get("generated_tokens")
                                sample.update({f"outgoing_{key}": value for key, value in compare_patch_kv(fresh_cache, cache).items()})
                                sample.update(compare_snapshot_to_reference(sample["incoming_kv"], fresh_cache))
                                sample["fresh_action"] = np.asarray(fresh_action, dtype=np.float32)
                                sample["policy_action"] = np.asarray(action, dtype=np.float32)
                                sample["policy_action_token_ids"] = np.asarray(policy_tokens if policy_tokens is not None else np.empty((0, 0), np.int64), dtype=np.int64)
                                sample["fresh_action_token_ids"] = np.asarray(fresh_tokens if fresh_tokens is not None else np.empty((0, 0), np.int64), dtype=np.int64)
                                sample["action_exact_match"] = np.asarray(np.array_equal(fresh_action, action))
                                sample["action_max_abs_error"] = np.asarray(float(np.max(np.abs(np.asarray(fresh_action) - np.asarray(action)))))
                                sample["cache_unchanged_after_reference"] = np.asarray(cache_state(cache) == active_cache_hash)
                            finally:
                                __import__("random").setstate(py_rng); np.random.set_state(np_rng)
                                torch.random.set_rng_state(torch_rng); torch.cuda.set_rng_state_all(cuda_rng)
                                for key, value in saved_cfg.items(): setattr(cfg, key, value)
                                for key, value in saved_language.items(): setattr(language_config, key, value)
                                if saved_force_refresh is None:
                                    if hasattr(model, "_vla_cache_force_full_refresh"): delattr(model, "_vla_cache_force_full_refresh")
                                else:
                                    model._vla_cache_force_full_refresh = saved_force_refresh
                                meter.active = False; token_state["active"] = False
                            if not bool(sample["cache_unchanged_after_reference"]):
                                raise RuntimeError("Independent full-refresh reference mutated the active V2 cache")
                            sample["decision"] = step
                            sample["fixed_sample"] = np.asarray(sample["fixed_sample"])
                            sample["aged_drift_event"] = np.asarray(sample["aged_drift_event"])
                            sample["patch_ids"] = np.asarray(sample["patch_ids"], dtype=np.int16)
                            sample.pop("incoming_kv", None)
                            sample_root = run_dir / "mem02_reference"
                            sample_path = sample_root / f"{task_id}_{state_id}_decision_{step:04d}.npz"
                            sample_sha = _save_npz_atomic(sample_path, sample)
                            selection["mem02_reference_sample"] = {"path": str(sample_path.relative_to(args.output)), "sha256": sample_sha}
                            cfg._mem02_sample_count += 1
                            cfg._mem02_event_sample_taken |= bool(sample["aged_drift_event"])
                            cfg._mem02_pending_sample = None
                    action_sim = robot_utils.normalize_gripper_action(action.copy(), binarize=True)
                    action_sim = robot_utils.invert_gripper_action(action_sim)
                    observation, _, done, _ = env.step(action_sim.tolist())
                    cycle_s = time.perf_counter() - cycle_start
                    decision_trace = getattr(cfg, "e3_last_trace", None)
                    if decision_trace is not None and decision_trace.keepa_ordering is not None:
                        k = decision_trace.keepa_ordering
                        metrics.update({
                            "keepa_threshold": int(decision_trace.keepa_threshold),
                            "keepa_selector_overhead_ms": float(decision_trace.keepa_selector_ms),
                            "keepa_eligible_candidates": int(k["eligible_count"]),
                            "keepa_persistent_candidates": int(k["persistent_count"]),
                            "keepa_order_changed_positions": int(np.count_nonzero(np.asarray(k["v2_positions"]) != np.asarray(k["ordered_positions"]))),
                            "keepa_semantic_fg_count": int(decision_trace.foreground.sum()),
                            "keepa_gripper_protected_count": int(decision_trace.gripper_protected_tokens),
                            "keepa_v2_background_candidates": int(len(decision_trace.background_candidates or [])),
                            "keepa_task_relevance_excluded": int((decision_trace.keepa_candidate_exclusion_counts or {}).get("task_relevance_excluded_from_v2_background", 0)),
                            "keepa_boundary_selected_counts": {layer: len(pos) for layer, pos in (decision_trace.keepa_boundary_prefixes or {}).items()},
                        })
                    rows.append({"policy_decision": step, "policy_latency_ms": elapsed_ms,
                        "control_cycle_seconds": cycle_s, "full_refresh_decision": not had_cache or metrics["kv_projection_rows_omitted"] == 0,
                        "action_vector": np.asarray(action, dtype=np.float32).tolist(),
                        "action_token_ids": (np.asarray(token_state.get("generated_tokens"), dtype=np.int64).tolist()
                                             if token_state.get("generated_tokens") is not None else None),
                        **metrics, **selection})
                    prev_image = image
                    if done:
                        success = True
                        break
                seconds = time.perf_counter() - t0
                if args.parity_check:
                    if len(parity_rows) != 2:
                        raise RuntimeError(f"Expected two consecutive parity decisions, got {len(parity_rows)}")
                    validation_path = args.output / "validation" / args.suite / f"{task_id}_{state_id}.json"
                    atomic_json(validation_path, {"suite": args.suite, "task_id": task_id, "initial_state_id": state_id,
                        "arm": args.arm, "decisions": parity_rows, "all_passed": True,
                        "separately_restored_incoming_caches": True, "policy_episode_not_counted": True})
                    status["state"] = "validation_complete"
                    status["completed"].append(f"validation:{task_id}:{state_id}")
                    atomic_json(status_path, status)
                    continue
                atomic_json(target, {"suite": args.suite, "arm": args.arm, "task_id": task_id,
                    "initial_state_id": state_id, "success": success, "episode_status": "complete",
                    "termination_reason": "success" if success else "horizon",
                    "policy_decisions": len(rows), "horizon": horizon, "episode_wall_seconds": seconds,
                    "control_hz": len(rows) / seconds, "configured_attention": model.language_model.config._attn_implementation,
                    "actual_attention": rows[0]["actual_attention"] if rows else None,
                    "checkpoint": str(checkpoint), "unnorm_key": cfg.unnorm_key,
                    "seed": args.seed, "settling_steps": args.settling_steps,
                    "instruction": str(getattr(task, "language", "")), "decisions": rows})
                status["completed"].append(f"{task_id}:{state_id}")
                status["updated_at"] = datetime.now(timezone.utc).isoformat()
                atomic_json(status_path, status)
            finally:
                env.close()
                if cfg.e3_semantic_selector:
                    reset_active_state(keepa_context_token)
        status["state"] = "complete"
        atomic_json(status_path, status)
    except Exception as exc:
        status["state"] = "failed"
        status["error"] = repr(exc)
        status["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(status_path, status)
        raise
    finally:
        meter.remove()
        if cfg.e3_semantic_selector:
            observer.close()
            vla_cache_utils.get_top_attention_patches = original_top
            e3_integration.install_e3_selection_hook = original_install
        if original_generate is not None:
            model.generate = original_generate
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
