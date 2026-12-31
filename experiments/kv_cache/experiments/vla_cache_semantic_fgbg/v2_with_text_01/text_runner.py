#!/usr/bin/env python3
"""Resumable four-arm V2-WITH-TEXT-01 closed-loop harness.

Run inside the established OpenVLA container. This wraps the validated V2
selector/runtime and keeps each invocation to one LIBERO suite so its checkpoint
and action unnormalization key are explicit and cannot silently fall back.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
ARMS = ("V2-Control", "V2-with-text-L5", "V2-with-text-L10", "V2-with-text-L20")
TEXT_LAYERS = {"V2-Control": 0, "V2-with-text-L5": 5, "V2-with-text-L10": 10, "V2-with-text-L20": 20}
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


def load_manual_attention_vla(cfg):
    """Load the same V2 checkpoint in the required manual/eager backend.

    The shared OpenVLA utility hard-codes FlashAttention 2. This experiment
    requires eager attention so the inherited task-relevance probabilities
    remain available. Keep the override local to this experiment runner.
    """
    import json
    import os
    import torch
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
    model = AutoModelForVision2Seq.from_pretrained(
        cfg.pretrained_checkpoint,
        attn_implementation="eager",
        torch_dtype=torch.bfloat16,
        load_in_8bit=cfg.load_in_8bit,
        load_in_4bit=cfg.load_in_4bit,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if not cfg.load_in_8bit and not cfg.load_in_4bit:
        model = model.to(torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    statistics_path = os.path.join(cfg.pretrained_checkpoint, "dataset_statistics.json")
    if os.path.isfile(statistics_path):
        with open(statistics_path) as stream:
            model.norm_stats = json.load(stream)
    return model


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
    p.add_argument("--capture-actions", action="store_true", help="validation only: save continuous action and generated action-token IDs")
    p.add_argument("--diagnostic-manifest", type=Path,
                   help="predeclared scenario/decision samples for isolated text-KV and action counterfactual diagnostics")
    p.add_argument("--e3-checkpoint", default=DEFAULT_E3)
    p.add_argument("--gripper-checkpoint", default=DEFAULT_GRIPPER)
    return p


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
    if args.parity_check and (args.arm != "V2-Control" or (args.max_decisions or 0) < 2):
        raise SystemExit("--parity-check is reserved for V2-Control and requires --max-decisions >= 2")
    text_layers = TEXT_LAYERS[args.arm]
    checkpoint = resolve_checkpoint(args)
    checkpoint_suite = validate_checkpoint_suite(checkpoint, args.suite)
    scenarios = args.scenario
    diagnostic_samples = {}
    if args.diagnostic_manifest:
        diagnostic_doc = json.loads(args.diagnostic_manifest.read_text())
        diagnostic_samples = {
            (str(x["suite"]), int(x["task_id"]), int(x["initial_state_id"]), str(x["arm"])): set(map(int, x["policy_decisions"]))
            for x in diagnostic_doc.get("samples", [])
        }
    suite_meta = validate_scenarios(args.suite, scenarios, live=args.validate_libero or args.dry_run)
    horizon = args.horizon or SUITE_HORIZONS[args.suite]
    run_manifest = {
        "experiment_id": "V2-WITH-TEXT-01", "suite": args.suite, "arm": args.arm,
        "checkpoint": str(checkpoint), "checkpoint_norm_stats": checkpoint_suite, "checkpoint_config_sha256": sha256_file(checkpoint / "config.json") if (checkpoint / "config.json").is_file() else None,
        "checkpoint_model_index_sha256": sha256_file(checkpoint / "model.safetensors.index.json") if (checkpoint / "model.safetensors.index.json").is_file() else None,
        "e3_checkpoint": args.e3_checkpoint if args.arm in ARMS else None,
        "gripper_checkpoint": args.gripper_checkpoint if args.arm in ARMS else None,
        "text_reuse_layers": text_layers, "text_refresh_interval": 5 if text_layers else 1,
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

    mem02_enabled = False
    observer = None
    vla_cache_utils = None
    original_top = None
    original_install = None
    cfg = SimpleNamespace(model_family="openvla", pretrained_checkpoint=str(checkpoint),
        load_in_4bit=False, load_in_8bit=False, center_crop=(args.center_crop == "true"),
        use_vla_cache=True, unnorm_key=args.suite,
        e3_semantic_selector=True,
        keepb_admission_fraction=0.0)
    robot_utils.set_seed_everywhere(args.seed)
    model = load_manual_attention_vla(cfg)
    print(f"Loaded manual-attention VLA model: {type(model)}")
    vla_cache_model_class, installed_vla_cache_methods = install_vla_cache_model_methods(model)
    if int(len(model.language_model.model.layers)) != 32:
        raise RuntimeError(f"Expected the frozen 32-layer OpenVLA decoder, found {len(model.language_model.model.layers)} layers")
    attention_backend = str(getattr(model.language_model.config, "_attn_implementation", "unknown"))
    if attention_backend not in {"eager", "manual"}:
        raise RuntimeError(f"V2-WITH-TEXT-01 requires the original manual/eager attention path, got {attention_backend!r}")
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
    from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.v2_with_text_01.text_kv_reuse import TextKVReuseController
    text_controller = TextKVReuseController(model, reuse_layers=text_layers, refresh_interval=5) if text_layers else None
    if text_controller is not None:
        text_controller.bind()
        original_predict_action = model.predict_action
        cfg._text_decision = None
        cfg._text_metrics = None
        def predict_action_with_text_cache(*call_args, **call_kwargs):
            if cfg._text_decision is None:
                raise RuntimeError("Text K/V controller has no active policy-decision index")
            with text_controller.decision(int(cfg._text_decision)) as decision_metrics:
                result = original_predict_action(*call_args, **call_kwargs)
            cfg._text_metrics = {
                "decision": decision_metrics.decision,
                "scheduled_refresh": decision_metrics.scheduled_refresh,
                "effective_refresh": decision_metrics.effective_refresh,
                "fallback_reason": decision_metrics.fallback_reason,
                "source_decision": text_controller.source_decision,
                "source_age": (None if text_controller.source_decision is None else
                               decision_metrics.decision - text_controller.source_decision),
                "text_start_position": decision_metrics.text_start_position,
                "text_token_count": decision_metrics.text_token_count,
                "prompt_identity_verified": decision_metrics.prompt_identity_verified,
                "controller_host_nonpolicy_ms": decision_metrics.controller_host_nonpolicy_ms,
                "layers": {str(layer): vars(values) for layer, values in decision_metrics.layer.items()},
            }
            return result
        model.predict_action = predict_action_with_text_cache
    diagnostic_state = {"active": False, "patch_features": None}
    diagnostic_feature_handle = None
    diagnostic_source = {}
    if args.diagnostic_manifest and text_layers:
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.integration import find_dino_featurizer
        dino_for_diag = find_dino_featurizer(model)
        def capture_native_e3_patch_features(_module, _inputs, output):
            if not diagnostic_state["active"]:
                return
            sequence = output[0] if isinstance(output, (tuple, list)) else output
            # Retain the already-computed native block output only. Normalizing
            # and transferring it happen after the synchronized policy timer.
            diagnostic_state["patch_sequence"] = sequence.detach()
        diagnostic_feature_handle = dino_for_diag.blocks[-1].register_forward_hook(capture_native_e3_patch_features)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    token_state = {"active": False, "tokens": None}
    original_generate = None
    if args.parity_check or args.capture_actions or args.diagnostic_manifest:
        original_generate = _capture_tokens_wrapper(model, token_state, torch)
    meter = Meter(model)
    meter.install()
    original_meter_metrics = meter.metrics
    def metrics_with_timer_fallback(before, arm):
        delta = float(meter.decoder.total_cuda_time) - float(before)
        if not (0.0 < delta < float("inf")):
            # Some selective-prefill schedules do not advance the inherited
            # full-sequence timer. Keep the synchronized common decoder-loop
            # CUDA-event measurement and projection-row hooks, while recording
            # that the inherited timer was unavailable for this decision.
            result = original_meter_metrics(before, "V2-Control")
            result["paper_prefill_timer"] = "common decoder-loop CUDA events (inherited timer did not advance)"
            result["inherited_timer_delta_ms"] = delta
            return result
        result = original_meter_metrics(before, arm)
        result["inherited_timer_delta_ms"] = delta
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
        "gripper_checkpoint_sha256": (sha256_file(Path(args.gripper_checkpoint))
                                      if cfg.e3_semantic_selector and args.gripper_checkpoint else None),
        "semantic_threshold": 0.475,
        "text_reuse_layers": text_layers, "text_refresh_interval": 5 if text_layers else 1,
        "gripper_confidence_threshold": getattr(cfg, "gripper_confidence_threshold", None),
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
                if text_controller is not None:
                    text_controller.reset_episode()
                if mem02_enabled:
                    observer.source_step.fill(-1)
                    observer.last_features = None
                    cfg._mem02_event_sample_taken = False
                    cfg._mem02_sample_count = 0
                    cfg._mem02_pending_sample = None
                t0 = time.perf_counter()
                decision_limit = min(horizon, args.max_decisions) if args.max_decisions else horizon
                parity_rows = []
                diagnostic_steps = diagnostic_samples.get((args.suite, int(task_id), int(state_id), args.arm), set())
                for step in range(decision_limit):
                    cycle_start = time.perf_counter()
                    image = get_libero_image(observation, size)
                    obs = {"full_image": image, "prev_image": image if prev_image is None else prev_image,
                        "state": np.concatenate((observation["robot0_eef_pos"], quat2axisangle(observation["robot0_eef_quat"]), observation["robot0_gripper_qpos"]))}
                    had_cache = cache is not None
                    if text_controller is not None:
                        cfg._text_decision = step
                        cfg._text_metrics = None
                    diagnostic_active = step in diagnostic_steps
                    diagnostic_key = (args.suite, int(task_id), int(state_id), args.arm)
                    diagnostic_capture_feature = bool(args.diagnostic_manifest and text_layers and diagnostic_key in diagnostic_samples and (step == 0 or diagnostic_active))
                    diagnostic_incoming_controller = text_controller.snapshot_state() if diagnostic_active and text_controller is not None else None
                    diagnostic_incoming_cache = copy.deepcopy(cache) if diagnostic_active else None
                    diagnostic_incoming_cache_hash = cache_state(diagnostic_incoming_cache) if diagnostic_active else None
                    diagnostic_rng_before = None
                    if diagnostic_capture_feature:
                        diagnostic_state["active"] = True
                        diagnostic_state["patch_sequence"] = None
                    if diagnostic_active:
                        diagnostic_rng_before = (__import__("random").getstate(), np.random.get_state(),
                            torch.random.get_rng_state(), torch.cuda.get_rng_state_all())
                        if text_controller is not None:
                            text_controller.capture_diagnostic = True
                    if mem02_enabled:
                        cfg._mem02_current_decision = step
                        cfg._mem02_current_incoming = cache
                        cfg._mem02_top120 = np.zeros(256, dtype=bool)
                        cfg._mem02_pending_sample = None
                    meter.reset()
                    before = float(getattr(meter.decoder, "total_cuda_time", 0.0))
                    validation_incoming = copy.deepcopy(cache) if args.parity_check else None
                    rng_before = None
                    if args.parity_check:
                        rng_before = (__import__("random").getstate(), np.random.get_state(),
                                      torch.random.get_rng_state(), torch.cuda.get_rng_state_all())
                    meter.active = True
                    if mem02_enabled:
                        observer.begin()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    if mem02_enabled or args.parity_check or args.capture_actions or diagnostic_active:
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
                    primary_text_metrics = copy.deepcopy(cfg._text_metrics) if text_controller is not None else None
                    primary_action_tokens = (None if token_state.get("generated_tokens") is None
                                             else token_state["generated_tokens"].copy())
                    text_diagnostic = None
                    current_features = None
                    if diagnostic_capture_feature:
                        diagnostic_state["active"] = False
                        current_sequence = diagnostic_state.get("patch_sequence")
                        if current_sequence is None or tuple(current_sequence.shape) != (1, 261, 1024):
                            raise RuntimeError("Diagnostic passive block-24 feature capture was absent or misaligned")
                        with torch.inference_mode():
                            current_features = dino_for_diag.norm(current_sequence)[:, 5:261, :].float().cpu().numpy()[0].copy()
                        current_trace = getattr(cfg, "e3_last_trace", None)
                        if current_trace is None or current_trace.foreground is None:
                            raise RuntimeError("Diagnostic E3 semantic trace missing")
                        current_fg = np.asarray(current_trace.foreground, dtype=bool).copy()
                        current_schedule_value = selector_state(cfg, model).get("schedule")
                        current_schedule = np.asarray([] if current_schedule_value is None else current_schedule_value, dtype=np.int64)
                        current_relevance = set(map(int, current_trace.reusable_lm_positions or ()))
                        if step == 0:
                            diagnostic_source[diagnostic_key] = {
                                "features": current_features.copy(), "foreground": current_fg.copy(),
                                "schedule": current_schedule.copy(), "relevance": current_relevance,
                            }
                    if diagnostic_active:
                        if current_features is None:
                            raise RuntimeError("Diagnostic current-frame feature was not captured")
                        source = diagnostic_source[(args.suite, int(task_id), int(state_id), args.arm)]
                        source_fg = source["foreground"]
                        union_fg = int(np.logical_or(source_fg, current_fg).sum())
                        fg_iou = (float(np.logical_and(source_fg, current_fg).sum()) / union_fg) if union_fg else 1.0
                        fg_to_bg = int(np.count_nonzero(source_fg & ~current_fg))
                        bg_to_fg = int(np.count_nonzero(~source_fg & current_fg))
                        dino_diff = current_features.astype(np.float32) - source["features"].astype(np.float32)
                        dino_rel = np.linalg.norm(dino_diff, axis=-1) / np.maximum(np.linalg.norm(source["features"].astype(np.float32), axis=-1), 1e-8)
                        schedule_union = set(map(int, source["schedule"].tolist())) | set(map(int, current_schedule.tolist()))
                        schedule_inter = set(map(int, source["schedule"].tolist())) & set(map(int, current_schedule.tolist()))
                        relevance_union = source["relevance"] | current_relevance
                        relevance_inter = source["relevance"] & current_relevance
                        proj_diagnostics = text_controller.collect_projection_diagnostics(step) if text_controller is not None else []
                        counterfactual_started = time.perf_counter()
                        post_controller = text_controller.snapshot_state() if text_controller is not None else None
                        saved_trace = getattr(cfg, "e3_last_trace", None)
                        saved_cfg_force = getattr(cfg, "_vla_cache_force_full_refresh", None)
                        saved_model_force = getattr(model, "_vla_cache_force_full_refresh", None)
                        language_config = model.language_model.config
                        saved_language = {key: getattr(language_config, key, None) for key in ("reusable_patches", "proportion_attn_var")}
                        primary_rng_after = (__import__("random").getstate(), np.random.get_state(),
                            torch.random.get_rng_state(), torch.cuda.get_rng_state_all())
                        meter.active = False
                        token_state["active"] = True; token_state["tokens"] = None; token_state["generated_tokens"] = None
                        if text_controller is not None:
                            text_controller.restore_state(diagnostic_incoming_controller)
                            text_controller.force_full_refresh_next = True
                            cfg._text_decision = step
                        try:
                            reference_action, reference_cache = robot_utils.get_action(
                                cfg, model, obs, task, processor=processor,
                                last_caches=copy.deepcopy(diagnostic_incoming_cache) if diagnostic_incoming_cache is not None else None,
                            )[:2]
                            reference_action_tokens = None if token_state.get("generated_tokens") is None else token_state["generated_tokens"].copy()
                        finally:
                            token_state["active"] = False
                            if text_controller is not None:
                                text_controller.restore_state(post_controller)
                            cfg.e3_last_trace = saved_trace
                            if saved_cfg_force is None:
                                if hasattr(cfg, "_vla_cache_force_full_refresh"): delattr(cfg, "_vla_cache_force_full_refresh")
                            else: cfg._vla_cache_force_full_refresh = saved_cfg_force
                            if saved_model_force is None:
                                if hasattr(model, "_vla_cache_force_full_refresh"): delattr(model, "_vla_cache_force_full_refresh")
                            else: model._vla_cache_force_full_refresh = saved_model_force
                            for key, value in saved_language.items(): setattr(language_config, key, value)
                            __import__("random").setstate(primary_rng_after[0]); np.random.set_state(primary_rng_after[1])
                            torch.random.set_rng_state(primary_rng_after[2]); torch.cuda.set_rng_state_all(primary_rng_after[3])
                            meter.active = False
                        ref_action_np = np.asarray(reference_action, dtype=np.float32)
                        primary_action_np = np.asarray(action, dtype=np.float32)
                        ref_tokens_list = None if reference_action_tokens is None else reference_action_tokens.tolist()
                        primary_tokens_list = None if primary_action_tokens is None else primary_action_tokens.tolist()
                        text_diagnostic = {
                            "decision": step, "requested_source_age": step,
                            "actual_source_age": (None if primary_text_metrics is None else primary_text_metrics.get("source_age")),
                            "fresh_projection_errors": proj_diagnostics,
                            "dino_feature_drift_vs_decision0_mean_relative_l2": float(np.mean(dino_rel)),
                            "dino_feature_drift_vs_decision0_p95_relative_l2": float(np.quantile(dino_rel, .95)),
                            "semantic_fg_flip_tokens_vs_decision0": int(np.count_nonzero(source_fg != current_fg)),
                            "semantic_fg_to_bg_tokens_vs_decision0": fg_to_bg,
                            "semantic_bg_to_fg_tokens_vs_decision0": bg_to_fg,
                            "semantic_fg_iou_vs_decision0": fg_iou,
                            "task_relevance_jaccard_vs_decision0": (float(len(relevance_inter) / len(relevance_union)) if relevance_union else 1.0),
                            "layer_schedule_jaccard_vs_decision0": (float(len(schedule_inter) / len(schedule_union)) if schedule_union else 1.0),
                            "matched_fresh_text_action_max_abs_error": float(np.max(np.abs(ref_action_np - primary_action_np))),
                            "matched_fresh_text_action_mean_abs_error": float(np.mean(np.abs(ref_action_np - primary_action_np))),
                            "matched_fresh_text_action_exact": bool(np.array_equal(reference_action, action)),
                            "matched_fresh_text_action_token_ids_exact": bool(ref_tokens_list == primary_tokens_list),
                            "matched_fresh_text_action_token_disagreements": (None if ref_tokens_list is None or primary_tokens_list is None else int(np.sum(np.asarray(ref_tokens_list) != np.asarray(primary_tokens_list))) if np.asarray(ref_tokens_list).shape == np.asarray(primary_tokens_list).shape else None),
                            "counterfactual_wall_ms_excluded_from_policy_latency": (time.perf_counter() - counterfactual_started) * 1000.0,
                            "counterfactual_incoming_cache_unchanged": bool(cache_state(diagnostic_incoming_cache) == diagnostic_incoming_cache_hash),
                        }
                        diag_dir = run_dir / "diagnostics" / f"{task_id}_{state_id}"
                        diag_dir.mkdir(parents=True, exist_ok=True)
                        diag_arrays = {"dino_relative_l2_by_patch": dino_rel.astype(np.float32),
                            "semantic_fg_source": source_fg.astype(np.uint8), "semantic_fg_current": current_fg.astype(np.uint8),
                            "source_dino_patch_features": source["features"].astype(np.float16),
                            "current_dino_patch_features": current_features.astype(np.float16)}
                        for record in proj_diagnostics:
                            tag = f"layer{int(record['layer']):02d}_{record['projection'].lower()}"
                            diag_arrays[tag + "_relative_l2"] = np.asarray(record["per_token_relative_l2"], dtype=np.float32)
                            diag_arrays[tag + "_cosine"] = np.asarray(record["per_token_cosine_similarity"], dtype=np.float32)
                        diag_path = diag_dir / f"decision_{step:04d}.npz"
                        diagnostic_hash = _save_npz_atomic(diag_path, diag_arrays)
                        text_diagnostic["artifact"] = str(diag_path.relative_to(args.output))
                        text_diagnostic["artifact_sha256"] = diagnostic_hash
                        diagnostic_state["patch_sequence"] = None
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
                    metrics = meter.metrics(before, args.arm)
                    selection = selector_state(cfg, model)
                    active_trace = getattr(cfg, "e3_last_trace", None)
                    if active_trace is not None:
                        native_schedule = (active_trace.keepb_native_schedule.detach().float().cpu().tolist()
                                           if active_trace.keepb_native_schedule is not None else None)
                        candidate_count = int(active_trace.keepb_candidate_count)
                        native_target = (max(1, int(float(native_schedule[2]) * candidate_count))
                                         if candidate_count and native_schedule is not None else 0)
                        added = math.floor(float(active_trace.keepb_fraction) * (candidate_count - native_target)) if candidate_count else 0
                        admitted_lm_positions = list(active_trace.reusable_lm_positions or ())[native_target:native_target + added]
                        admitted_patch_ids = [int(position) - 1 for position in admitted_lm_positions
                                              if 1 <= int(position) <= 256]
                        selection.update({
                            "keepb_admission_fraction": float(active_trace.keepb_fraction),
                            "keepb_candidate_count": candidate_count,
                            "keepb_native_layer2_target": native_target,
                            "keepb_layer2_added": added,
                            "keepb_layer2_added_lm_positions": [int(x) for x in admitted_lm_positions],
                            "keepb_layer2_added_patch_ids": admitted_patch_ids,
                            "keepb_layer2_target": native_target + added,
                            "keepb_native_schedule": native_schedule,
                            "keepb_effective_schedule": selection.get("schedule"),
                            "keepb_schedule_host_ms": float(active_trace.keepb_schedule_host_ms),
                        })
                        if mem02_enabled:
                            mem_record["keepb_layer2_added_patch_ids"] = np.asarray(admitted_patch_ids, dtype=np.int16)
                    active_trace_snapshot = None
                    if args.parity_check:
                        active_trace_snapshot = {
                            "scores": np.array(active_trace.scores, copy=True),
                            "foreground": np.array(active_trace.foreground, copy=True),
                            "background_candidates": list(active_trace.background_candidates),
                            "reusable_lm_positions": list(active_trace.reusable_lm_positions or ()),
                            "gripper_mask": None if active_trace.gripper_mask is None else np.array(active_trace.gripper_mask, copy=True),
                        }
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
                            token_state["active"] = False
                        __import__("random").setstate(rng_before[0]); np.random.set_state(rng_before[1])
                        torch.random.set_rng_state(rng_before[2]); torch.cuda.set_rng_state_all(rng_before[3])
                        meter.reset(); meter.active = True
                        validation_before = float(getattr(meter.decoder, "total_cuda_time", 0.0))
                        if args.parity_check:
                            token_state["active"] = True; token_state["tokens"] = None; token_state["generated_tokens"] = None
                        if mem02_enabled:
                            token_state["active"] = True; token_state["tokens"] = None; token_state["generated_tokens"] = None
                        reference_action, reference_cache = robot_utils.get_action(
                            cfg, model, obs, task, processor=processor, last_caches=validation_incoming
                        )[:2]
                        validation_metrics = meter.metrics(validation_before, args.arm)
                        reference_trace = getattr(cfg, "e3_last_trace", None)
                        reference_selection = selector_state(cfg, model)
                        reference_top120 = cfg._mem02_replay_top120.copy() if mem02_enabled else None
                        reference_positions = [None if x is None else np.array(x, copy=True) for x in observer.layer_positions] if mem02_enabled else None
                        trace_equal = (
                            np.array_equal(reference_trace.scores, active_trace_snapshot["scores"])
                            and np.array_equal(reference_trace.foreground, active_trace_snapshot["foreground"])
                            and reference_trace.background_candidates == active_trace_snapshot["background_candidates"]
                            and (reference_trace.reusable_lm_positions or []) == active_trace_snapshot["reusable_lm_positions"]
                            and np.array_equal(reference_trace.gripper_mask, active_trace_snapshot["gripper_mask"])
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
                        }
                        parity_rows.append({"decision": step, "parity": parity, "projection_rows": metrics["prefill_k_rows"],
                                            "hidden_rows": metrics["prefill_hidden_rows"], "cache": active_cache_state,
                                            "selection": selection})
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
                            sample["keepb_layer2_added_patch_ids"] = mem_record.get(
                                "keepb_layer2_added_patch_ids", np.empty(0, dtype=np.int16)).copy()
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
                    rows.append({"policy_decision": step, "policy_latency_ms": elapsed_ms,
                        "text_kv": primary_text_metrics,
                        "text_diagnostic": text_diagnostic,
                        "validation_action": (np.asarray(action, dtype=np.float32).tolist() if args.capture_actions else None),
                        "validation_action_token_ids": (primary_action_tokens.tolist()
                            if (args.capture_actions or diagnostic_active) and primary_action_tokens is not None else None),
                        "control_cycle_seconds": cycle_s, "full_refresh_decision": not had_cache or metrics["kv_projection_rows_omitted"] == 0,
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
                    "text_reuse_layers": text_layers, "text_refresh_interval": 5 if text_layers else 1,
                    "checkpoint": str(checkpoint), "unnorm_key": cfg.unnorm_key,
                    "seed": args.seed, "settling_steps": args.settling_steps,
                    "instruction": str(getattr(task, "language", "")), "decisions": rows})
                status["completed"].append(f"{task_id}:{state_id}")
                status["updated_at"] = datetime.now(timezone.utc).isoformat()
                atomic_json(status_path, status)
            finally:
                env.close()
        status["state"] = "complete"
        atomic_json(status_path, status)
    except Exception as exc:
        status["state"] = "failed"
        status["error"] = repr(exc)
        status["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(status_path, status)
        raise
    finally:
        if diagnostic_feature_handle is not None:
            diagnostic_feature_handle.remove()
        meter.remove()
        if mem02_enabled:
            observer.close()
            vla_cache_utils.get_top_attention_patches = original_top
            e3_integration.install_e3_selection_hook = original_install
        if original_generate is not None:
            model.generate = original_generate
        if text_controller is not None:
            text_controller.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
