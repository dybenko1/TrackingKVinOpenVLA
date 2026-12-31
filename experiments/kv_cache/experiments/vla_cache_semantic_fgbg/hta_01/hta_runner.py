#!/usr/bin/env python3
"""Resumable paired episode harness for HTA-01.

Run inside the established OpenVLA container. The inherited V2 selector is
unchanged. HTA-N2 changes only the attention backend on alternating complete
policy decisions and carries forward the latest valid attention statistics.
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
ARMS = ("HTA-Control", "HTA-N2")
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


def install_hta_predict_wrapper(model):
    """Use the pinned decoder unchanged; on FA2 return held attention stats."""
    import numpy as np
    import torch
    original = model.predict_action

    def predict_action(self, input_ids=None, unnorm_key=None, **kwargs):
        if getattr(self, "_hta_mode", "manual") != "flash_attention_2":
            return original(input_ids=input_ids, unnorm_key=unnorm_key, **kwargs)
        if getattr(self, "_hta_retained_attention", None) is None:
            raise RuntimeError("HTA-N2 FA2 decision has no valid incoming manual attention statistics")
        if not torch.all(input_ids[:, -1] == 29871):
            input_ids = torch.cat((input_ids, torch.tensor([29871], device=input_ids.device).view(1, 1)), dim=1)
        kwargs["output_attentions"] = False
        kwargs["return_dict_in_generate"] = True
        results = self.generate(input_ids, max_new_tokens=self.get_action_dim(unnorm_key), **kwargs)
        past_key_values = results.past_key_values
        max_cache_length = past_key_values._seen_tokens - self.get_action_dim(unnorm_key) + 1
        past_key_values.crop(max_length=max_cache_length)
        last_caches = {"past_key_values": past_key_values,
                       "attentions": self._hta_retained_attention}
        predicted_ids = results.sequences[0, -self.get_action_dim(unnorm_key):].cpu().numpy()
        discretized = np.clip(self.vocab_size - predicted_ids - 1,
                              a_min=0, a_max=self.bin_centers.shape[0] - 1)
        normalized = self.bin_centers[discretized]
        stats = self.get_action_stats(unnorm_key)
        mask = stats.get("mask", np.ones_like(stats["q01"], dtype=bool))
        high, low = np.asarray(stats["q99"]), np.asarray(stats["q01"])
        actions = np.where(mask, 0.5 * (normalized + 1) * (high - low) + low, normalized)
        self._hta_last_generate_output = results
        return actions, last_caches

    model.predict_action = MethodType(predict_action, model)
    return original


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
    p.add_argument("--parity-check", action="store_true", help="replay each bounded decision from a cloned incoming cache and require exact parity")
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
        if state.get("capture_scores") or state.get("capture_confidence"):
            kwargs["output_scores"] = True
        result = original(*args, **kwargs)
        if state.get("active"):
            sequences = getattr(result, "sequences", None)
            if sequences is not None:
                prompt = kwargs.get("input_ids", args[0] if args else None)
                prompt_length = int(prompt.shape[-1]) if prompt is not None and hasattr(prompt, "shape") else 0
                state["tokens"] = sequences.detach().to("cpu", dtype=torch.int64).numpy().copy()
                state["prompt_length"] = prompt_length
                state["generated_tokens"] = state["tokens"][:, prompt_length:].copy()
                scores = tuple(getattr(result, "scores", None) or ())
                if state.get("capture_scores"):
                    state["scores"] = [x.detach().float().cpu().numpy().copy() for x in scores]
                if state.get("capture_confidence"):
                    margins, entropies = [], []
                    for logits in scores:
                        probs = torch.softmax(logits.float(), dim=-1)
                        top2 = torch.topk(probs, k=2, dim=-1).values
                        margins.append(float((top2[..., 0] - top2[..., 1]).mean().detach().cpu()))
                        entropies.append(float((-(probs * probs.clamp_min(1e-30).log()).sum(-1)).mean().detach().cpu()))
                    state["confidence"] = margins
                    state["entropy"] = entropies
        return result
    model.generate = wrapped
    return original


def compare_cache_kv(left, right):
    """Return maximum absolute K/V error, excluding attention statistics."""
    import torch
    def pairs(state):
        cache = state["past_key_values"]
        if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
            return list(zip(cache.key_cache, cache.value_cache))
        return [(x[0], x[1]) for x in cache]
    a, b = pairs(left), pairs(right)
    if len(a) != len(b):
        return float("inf"), False
    maximum = 0.0
    errors, references = [], []
    for (ak, av), (bk, bv) in zip(a, b):
        if ak.shape != bk.shape or av.shape != bv.shape:
            return float("inf"), False
        maximum = max(maximum, float((ak - bk).abs().float().max()), float((av - bv).abs().float().max()))
        errors.extend(((ak - bk).abs().float().flatten(), (av - bv).abs().float().flatten()))
        references.extend((ak.float().flatten(), av.float().flatten()))
    error = torch.cat(errors)
    reference = torch.cat(references)
    stride = max(1, error.numel() // 200_000)
    stats = {"max_abs": float(error.max()), "mean_abs": float(error.mean()),
             "p99_abs_sampled": float(torch.quantile(error[::stride], 0.99)),
             "relative_l2": float(torch.linalg.vector_norm(error) / torch.linalg.vector_norm(reference).clamp_min(1e-12))}
    return maximum, True, stats


def attention_reference_summary(attention, vla_cache_utils):
    """Compact ranking, schedule, and entropy statistics from one manual map."""
    import torch
    if attention is None:
        raise RuntimeError("manual reference did not return attention statistics")
    merged = vla_cache_utils.token_attention_merge(attention).detach().float().reshape(-1)
    if merged.numel() != 256:
        raise RuntimeError(f"task relevance score has {merged.numel()} values, expected 256")
    ids = np.asarray(vla_cache_utils.get_top_attention_patches(merged, top_k=120), dtype=np.int16)
    top = np.zeros(256, dtype=bool); top[ids] = True
    schedule = vla_cache_utils.get_layer_mask_schedule(attention).detach().float().cpu().numpy().copy()
    entropy = []
    for layer_attention in attention[:-1]:
        probs = layer_attention.detach().float().mean(dim=1)[0]
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-10)
        entropy.append(float((-(probs * probs.clamp_min(1e-10).log()).sum(-1)).mean().cpu()))
    return {"scores": merged.cpu().numpy().astype(np.float32), "top120": top,
            "schedule": schedule, "entropy_by_layer": np.asarray(entropy, dtype=np.float32)}


def hta_manual_reference_decisions(horizon: int) -> list[int]:
    """Frozen up-to-eight FA2 decision sample, spread across episode phases."""
    targets = (0.10, 0.20, 0.30, 0.40, 0.55, 0.65, 0.75, 0.85)
    fa_decisions = [x for x in range(1, horizon) if x % 2 == 1]
    selected = []
    for phase in targets:
        if not fa_decisions:
            break
        target = phase * max(horizon - 1, 0)
        chosen = min(fa_decisions, key=lambda x: (abs(x - target), x))
        if chosen not in selected:
            selected.append(chosen)
    return sorted(selected)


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
    if args.parity_check and (args.max_decisions or 0) < 2:
        raise SystemExit("--parity-check requires --max-decisions >= 2")
    checkpoint = resolve_checkpoint(args)
    checkpoint_suite = validate_checkpoint_suite(checkpoint, args.suite)
    scenarios = args.scenario
    suite_meta = validate_scenarios(args.suite, scenarios, live=args.validate_libero or args.dry_run)
    horizon = args.horizon or SUITE_HORIZONS[args.suite]
    run_manifest = {
        "experiment_id": "HTA-01", "suite": args.suite, "arm": args.arm,
        "checkpoint": str(checkpoint), "checkpoint_norm_stats": checkpoint_suite, "checkpoint_config_sha256": sha256_file(checkpoint / "config.json") if (checkpoint / "config.json").is_file() else None,
        "checkpoint_model_index_sha256": sha256_file(checkpoint / "model.safetensors.index.json") if (checkpoint / "model.safetensors.index.json").is_file() else None,
        "e3_checkpoint": args.e3_checkpoint,
        "gripper_checkpoint": args.gripper_checkpoint,
        "keepb_admission_fraction": 0.0,
        "seed": args.seed, "settling_steps": args.settling_steps, "horizon": horizon,
        "horizon_source": "cli_override" if args.horizon else "official_libero_eval_default",
        "center_crop": args.center_crop == "true", "suite_validation": suite_meta,
        "protocol_version": "THESIS_EXPERIMENT_MANAGEMENT.md v1.1",
        "attention_policy": "manual_every_decision" if args.arm == "HTA-Control" else "fixed_manual_fa2_alternation_n2",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if args.dry_run:
        print(json.dumps(run_manifest, indent=2))
        return 0

    # Heavy/model imports intentionally occur only after CPU-only argument and
    # checkpoint validation. Resolve both the pinned OpenVLA source and this
    # isolated worktree before importing experiment modules.
    repo_root = Path(os.environ.get("OPENVLA_ROOT", "/opt/openvla"))
    run_dir = args.output / args.suite / args.arm
    run_dir.mkdir(parents=True, exist_ok=True)
    runtime_root = repo_root / "cache/datasets/vla_cache_semantic_fgbg"
    runtime_site = runtime_root / "runtime_site"
    compat_root = repo_root / "cache/worktrees/trackb-vla-cache-semantic-fgbg/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/compat"
    cv2_site = repo_root / "cache/venvs/v1-coco-eval-opencv"
    history_runtime = repo_root / "cache/worktrees/trackb-keep-b-01/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/keep_b_01/runtime"
    # LIBERO prompts interactively if LIBERO_CONFIG_PATH points at a directory
    # that has not yet been initialized. Reuse a verified existing config so
    # detached workers never block on first-run input.
    if not os.environ.get("LIBERO_CONFIG_PATH"):
        config_candidates = (
            repo_root / "cache/datasets/v2_mem_01/runtime/libero_config",
            repo_root / "cache/libero_config_e2",
            history_runtime / "libero_config",
        )
        selected_config = next((p for p in config_candidates if (p / "config.yaml").is_file()), config_candidates[0])
        os.environ["LIBERO_CONFIG_PATH"] = str(selected_config)
    for path in (runtime_site, compat_root, cv2_site):
        if path.is_dir():
            sys.path.insert(0, str(path))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(run_dir / "runtime/numba_cache"))
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / "runtime/matplotlib"))
    Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    source_root = Path(__file__).resolve().parents[5]
    sys.path.insert(0, str(source_root))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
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
    from attention_dispatch import DecisionAttentionDispatch, validate_schedule

    mem02_enabled = True
    cfg = SimpleNamespace(model_family="openvla", pretrained_checkpoint=str(checkpoint),
        load_in_4bit=False, load_in_8bit=False, center_crop=(args.center_crop == "true"),
        use_vla_cache=True, unnorm_key=args.suite,
        e3_semantic_selector=True,
        keepb_admission_fraction=0.0)
    robot_utils.set_seed_everywhere(args.seed)
    model = robot_utils.get_model(cfg)
    vla_cache_model_class, installed_vla_cache_methods = install_vla_cache_model_methods(model)
    original_predict_action = install_hta_predict_wrapper(model)
    attention_dispatch = DecisionAttentionDispatch(model.language_model)
    model._hta_mode = "manual"
    model._hta_retained_attention = None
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
            hook_kwargs["reuse_admission_fraction"] = float(cfg.keepb_admission_fraction)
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
    token_state = {"active": False, "tokens": None, "capture_scores": False, "capture_confidence": False,
                   "scores": [], "hidden": [], "confidence": [], "entropy": []}
    def _capture_decoder_hidden(_module, _inputs, output):
        if token_state.get("active") and token_state.get("capture_scores"):
            value = output[0] if isinstance(output, (tuple, list)) else getattr(output, "last_hidden_state", None)
            if value is not None:
                token_state["hidden"].append(value.detach().float().cpu().numpy().copy())
    hidden_handle = model.language_model.model.register_forward_hook(_capture_decoder_hidden)

    def manual_counterfactual(obs, task, incoming_cache):
        """Run one non-policy manual replay on a cloned cache, without observer writes."""
        import random
        saved_random = (random.getstate(), np.random.get_state(), torch.random.get_rng_state(), torch.cuda.get_rng_state_all())
        saved_token = {key: copy.deepcopy(value) for key, value in token_state.items()}
        saved_trace = getattr(cfg, "e3_last_trace", None)
        saved_fields = {key: getattr(cfg, key) for key in (
            "_mem02_current_decision", "_mem02_current_incoming", "_mem02_pending_sample",
            "_mem02_top120", "_mem02_parity_replay") if hasattr(cfg, key)}
        saved_force = getattr(model, "_vla_cache_force_full_refresh", None)
        saved_mode = model._hta_mode
        saved_attention = model._hta_retained_attention
        saved_observer_active = observer.active
        saved_layer_config = {key: getattr(model.language_model.config, key, None)
                              for key in ("reusable_patches", "proportion_attn_var")}
        cfg._mem02_current_decision = None
        cfg._mem02_current_incoming = None
        cfg._mem02_pending_sample = None
        cfg._mem02_parity_replay = False
        observer.active = False
        meter.active = False
        model._hta_mode = "manual"
        model._hta_retained_attention = incoming_cache.get("attentions")
        token_state.update({"active": True, "tokens": None, "generated_tokens": None,
                            "capture_scores": False, "capture_confidence": False,
                            "scores": [], "hidden": [], "confidence": [], "entropy": []})
        try:
            action, output_cache = robot_utils.get_action(
                cfg, model, obs, task, processor=processor, last_caches=incoming_cache
            )[:2]
            trace = getattr(cfg, "e3_last_trace", None)
            return {"action": np.asarray(action).copy(),
                    "tokens": None if token_state.get("generated_tokens") is None else token_state["generated_tokens"].copy(),
                    "cache": output_cache, "trace": trace,
                    "selection": selector_state(cfg, model)}
        finally:
            random.setstate(saved_random[0]); np.random.set_state(saved_random[1])
            torch.random.set_rng_state(saved_random[2]); torch.cuda.set_rng_state_all(saved_random[3])
            for key, value in saved_fields.items(): setattr(cfg, key, value)
            for key, value in saved_layer_config.items(): setattr(model.language_model.config, key, value)
            if saved_force is None:
                if hasattr(model, "_vla_cache_force_full_refresh"): delattr(model, "_vla_cache_force_full_refresh")
            else:
                model._vla_cache_force_full_refresh = saved_force
            cfg.e3_last_trace = saved_trace
            model._hta_mode = saved_mode
            model._hta_retained_attention = saved_attention
            observer.active = saved_observer_active
            token_state.clear(); token_state.update(saved_token)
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
    source_objects = {"policy_get_action": robot_utils.get_action,
                      "model_class": type(model), "processor_class": type(processor),
                      "decoder_layer_class": type(model.language_model.model.layers[0]),
                      "attention_class": type(model.language_model.model.layers[0].self_attn)}
    source_manifest = {}
    for name, obj in source_objects.items():
        source_path = Path(inspect.getfile(obj)).resolve()
        source_manifest[name] = {"path": str(source_path), "sha256": sha256_file(source_path)}
    source_manifest["hta_attention_dispatch"] = {
        "path": str(Path(__file__).with_name("attention_dispatch.py").resolve()),
        "sha256": sha256_file(Path(__file__).with_name("attention_dispatch.py")),
    }
    source_manifest["hta_runner"] = {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__))}
    atomic_json(run_dir / "RUNTIME_MANIFEST.json", {
        **run_manifest, "resolved_unnorm_key": cfg.unnorm_key,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "attention_backend_config_at_load": model.language_model.config._attn_implementation,
        "attention_backend_dispatch": "instance-local per-decision wrapper; FA2 varlen exact-prefix route",
        "attention_module_class_at_load": str(type(model.language_model.model.layers[0].self_attn)),
        "model_parameter_dtype": str(next(model.parameters()).dtype),
        "source_files": source_manifest,
        "e3_checkpoint_path": args.e3_checkpoint if cfg.e3_semantic_selector else None,
        "e3_checkpoint_sha256": cfg.e3_runtime.get("checkpoint_sha256") if isinstance(getattr(cfg, "e3_runtime", None), dict) else None,
        "gripper_checkpoint_path": args.gripper_checkpoint if cfg.e3_semantic_selector else None,
        "gripper_checkpoint_sha256": (sha256_file(Path(args.gripper_checkpoint))
                                      if cfg.e3_semantic_selector and args.gripper_checkpoint else None),
        "semantic_threshold": 0.475 if cfg.e3_semantic_selector else None,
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
                previous_confidence_margin = None
                hta_reference_records = []
                pending_attention_reference = None
                hta_reference_decisions = (set(hta_manual_reference_decisions(horizon))
                                           if args.arm == "HTA-N2" else set())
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
                    hta_schedule = validate_schedule("control" if args.arm == "HTA-Control" else "hta_n2", step)
                    backend = hta_schedule["backend"]
                    image = get_libero_image(observation, size)
                    obs = {"full_image": image, "prev_image": image if prev_image is None else prev_image,
                        "state": np.concatenate((observation["robot0_eef_pos"], quat2axisangle(observation["robot0_eef_quat"]), observation["robot0_gripper_qpos"]))}
                    had_cache = cache is not None
                    next_step_reference = None
                    if pending_attention_reference is not None and pending_attention_reference["due_step"] == step and cache is not None:
                        stale_state = copy.deepcopy(cache)
                        refreshed_state = copy.deepcopy(cache)
                        refreshed_state["attentions"] = pending_attention_reference["fresh_attention"]
                        stale_replay = manual_counterfactual(obs, task, stale_state)
                        fresh_replay = manual_counterfactual(obs, task, refreshed_state)
                        stale_positions = stale_replay["selection"].get("reusable_positions", [])
                        fresh_positions = fresh_replay["selection"].get("reusable_positions", [])
                        stale_set, fresh_set = set(stale_positions), set(fresh_positions)
                        stale_action = stale_replay["action"]
                        fresh_action = fresh_replay["action"]
                        next_step_reference = {
                            "source_fa2_decision": pending_attention_reference["source_decision"],
                            "counterfactual_decision": step,
                            "manual_backend_for_both_replays": True,
                            "incoming_kv_cloned_identically": True,
                            "stale_attention_source_decision": pending_attention_reference["stale_source_decision"],
                            "fresh_attention_source_decision": pending_attention_reference["source_decision"],
                            "stale_reusable_count": len(stale_set),
                            "fresh_reusable_count": len(fresh_set),
                            "reusable_positions_added_by_fresh_stats": sorted(fresh_set - stale_set),
                            "reusable_positions_removed_by_fresh_stats": sorted(stale_set - fresh_set),
                            "selection_jaccard": (len(stale_set & fresh_set) / len(stale_set | fresh_set)
                                                  if stale_set | fresh_set else 1.0),
                            "action_exact": bool(np.array_equal(stale_action, fresh_action)),
                            "action_l2_deviation": float(np.linalg.norm(stale_action - fresh_action)),
                            "action_max_abs_deviation": float(np.max(np.abs(stale_action - fresh_action))),
                            "stale_action_tokens": None if stale_replay["tokens"] is None else stale_replay["tokens"].tolist(),
                            "fresh_action_tokens": None if fresh_replay["tokens"] is None else fresh_replay["tokens"].tolist(),
                            "stale_attention_schedule": stale_replay["selection"].get("schedule"),
                            "fresh_attention_schedule": fresh_replay["selection"].get("schedule"),
                        }
                        ref_path = run_dir / "attention_references" / f"{task_id}_{state_id}_next_{step:04d}.json"
                        atomic_json(ref_path, next_step_reference)
                        pending_attention_reference = None
                    if mem02_enabled:
                        cfg._mem02_current_decision = step
                        cfg._mem02_current_incoming = cache
                        cfg._mem02_top120 = np.zeros(256, dtype=bool)
                        cfg._mem02_pending_sample = None
                    # Attention selector state comes from the incoming cache.
                    # A manual result generated below is only for later calls.
                    model._hta_mode = backend
                    model._hta_retained_attention = (cache.get("attentions") if cache is not None else None)
                    reference_snapshot_started = time.perf_counter()
                    hta_reference_incoming = (
                        copy.deepcopy(cache) if step in hta_reference_decisions
                        and backend == "flash_attention_2" and cache is not None else None
                    )
                    reference_snapshot_ms = (time.perf_counter() - reference_snapshot_started) * 1000.0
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
                    if mem02_enabled:
                        token_state["active"] = True; token_state["tokens"] = None; token_state["generated_tokens"] = None
                        token_state["capture_scores"] = bool(args.parity_check); token_state["scores"] = []; token_state["hidden"] = []
                        token_state["capture_confidence"] = True; token_state["confidence"] = []; token_state["entropy"] = []
                    if backend == "flash_attention_2":
                        attention_dispatch.enable_fa2()
                    fa_calls_before = attention_dispatch.kernel_calls()
                    try:
                        action, cache = robot_utils.get_action(
                            cfg, model, obs, task, processor=processor, last_caches=cache
                        )[:2]
                    finally:
                        attention_dispatch.disable_fa2()
                    torch.cuda.synchronize()
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    fa_calls_after = attention_dispatch.kernel_calls()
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
                    metrics = meter.metrics(before, args.arm)
                    metrics["actual_attention"] = backend
                    metrics["fa2_attention_kernel_calls"] = int(fa_calls_after - fa_calls_before)
                    metrics["attention_stats_source_decision_zero_based"] = hta_schedule["attention_stats_source_decision_zero_based"]
                    metrics["attention_stats_age_decisions"] = hta_schedule["attention_stats_age_decisions"]
                    metrics["attention_stats_newly_captured"] = backend == "manual"
                    metrics["attention_stats_refreshed_for_fallback"] = bool(
                        getattr(getattr(cfg, "e3_last_trace", None), "full_refresh_fallback", False)
                        and backend == "manual"
                    )
                    metrics["hta_reference_snapshot_overhead_ms"] = reference_snapshot_ms
                    active_confidence = [float(x) for x in token_state.get("confidence", [])]
                    active_entropy = [float(x) for x in token_state.get("entropy", [])]
                    metrics["action_token_confidence_margins"] = active_confidence
                    metrics["mean_action_token_confidence_margin"] = (
                        float(np.mean(active_confidence)) if active_confidence else None
                    )
                    metrics["min_action_token_confidence_margin"] = (
                        float(np.min(active_confidence)) if active_confidence else None
                    )
                    metrics["action_token_probability_entropy"] = active_entropy
                    current_margin = metrics["mean_action_token_confidence_margin"]
                    metrics["confidence_margin_change_from_previous_decision"] = (
                        None if previous_confidence_margin is None or current_margin is None
                        else float(current_margin - previous_confidence_margin)
                    )
                    previous_confidence_margin = current_margin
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
                        active_scores = [np.array(x, copy=True) for x in token_state.get("scores", [])]
                        active_hidden = [np.array(x, copy=True) for x in token_state.get("hidden", [])]
                        active_confidence = [float(x) for x in token_state.get("confidence", [])]
                        active_entropy = [float(x) for x in token_state.get("entropy", [])]
                        active_backend = backend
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
                        if mem02_enabled:
                            token_state["active"] = True; token_state["tokens"] = None; token_state["generated_tokens"] = None
                            token_state["capture_scores"] = True; token_state["scores"] = []
                            token_state["hidden"] = []
                        # Compare an FA2 decision with manual attention on the
                        # same observation and independently cloned incoming
                        # cache.  This replay is diagnostic and excluded from
                        # episode timing and the live trajectory.
                        model._hta_mode = "manual"
                        model._hta_retained_attention = (
                            validation_incoming.get("attentions") if validation_incoming is not None else None
                        )
                        reference_action, reference_cache = robot_utils.get_action(
                            cfg, model, obs, task, processor=processor, last_caches=validation_incoming
                        )[:2]
                        validation_metrics = meter.metrics(validation_before, args.arm)
                        reference_scores = [np.array(x, copy=True) for x in token_state.get("scores", [])]
                        reference_hidden = [np.array(x, copy=True) for x in token_state.get("hidden", [])]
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
                        kv_max_error, kv_shapes_equal, kv_stats = compare_cache_kv(reference_cache, cache)
                        score_shapes_equal = len(reference_scores) == len(active_scores)
                        score_max_error = 0.0
                        if score_shapes_equal:
                            score_errors = []
                            for ref_score, active_score in zip(reference_scores, active_scores):
                                if ref_score.shape != active_score.shape:
                                    score_shapes_equal = False
                                    break
                                score_errors.append(np.abs(ref_score - active_score).astype(np.float32).ravel())
                                score_max_error = max(score_max_error, float(np.max(score_errors[-1])))
                        else:
                            score_errors = []
                            score_max_error = float("inf")
                        score_p99 = float(np.quantile(np.concatenate(score_errors), .99)) if score_errors else float("inf")
                        score_relative_l2 = float("inf")
                        if score_errors and reference_scores:
                            score_ref_values = np.concatenate([x.astype(np.float32).ravel() for x in reference_scores])
                            score_diff_values = np.concatenate(score_errors)
                            score_relative_l2 = float(np.linalg.norm(score_diff_values) / max(float(np.linalg.norm(score_ref_values)), 1e-12))
                        hidden_shapes_equal = len(reference_hidden) == len(active_hidden)
                        hidden_error_values = []
                        if hidden_shapes_equal:
                            for ref_hidden, active_hidden_value in zip(reference_hidden, active_hidden):
                                if ref_hidden.shape != active_hidden_value.shape:
                                    hidden_shapes_equal = False
                                    break
                                hidden_error_values.append(np.abs(ref_hidden - active_hidden_value).astype(np.float32).ravel())
                        hidden_stats = {"max_abs": float("inf"), "mean_abs": float("inf"), "p99_abs": float("inf")}
                        if hidden_shapes_equal and hidden_error_values:
                            hidden_error = np.concatenate(hidden_error_values)
                            hidden_stats = {"max_abs": float(hidden_error.max()),
                                            "mean_abs": float(hidden_error.mean()),
                                            "p99_abs": float(np.quantile(hidden_error, .99))}
                        parity = {
                            "action_exact": bool(np.array_equal(reference_action, action)),
                            "action_tokens_exact": bool(np.array_equal(token_state.get("generated_tokens"), active_tokens)),
                            "processed_action_logits_shape_equal": bool(score_shapes_equal),
                            "processed_action_logits_max_abs_error": score_max_error,
                            "processed_action_logits_p99_abs_error": score_p99,
                            "processed_action_logits_relative_l2": score_relative_l2,
                            "processed_action_logits_top_action_exact": bool(np.array_equal(token_state.get("generated_tokens"), active_tokens)),
                            "processed_action_logits_within_bf16_tolerance": bool(score_shapes_equal and score_p99 <= 0.5 and score_relative_l2 <= 0.02 and np.array_equal(token_state.get("generated_tokens"), active_tokens)),
                            "decoder_hidden_shape_equal": bool(hidden_shapes_equal),
                            "decoder_hidden_error": hidden_stats,
                            "decoder_hidden_within_bf16_tolerance": bool(hidden_shapes_equal and hidden_stats["mean_abs"] <= 0.05 and hidden_stats["p99_abs"] <= 0.20),
                            "semantic_and_selector_masks_exact": bool(trace_equal),
                            "layer_schedule_and_positions_exact": bool(reference_selection == active_selection and (not mem02_enabled or all(np.array_equal(a, b) for a, b in zip(reference_positions, active_positions)))),
                            "task_relevance_top120_exact": bool(not mem02_enabled or np.array_equal(reference_top120, active_top120)),
                            "outgoing_kv_shape_equal": bool(kv_shapes_equal),
                            "outgoing_kv_max_abs_error": float(kv_max_error),
                            "outgoing_kv_error": kv_stats,
                            "outgoing_kv_within_bf16_tolerance": bool(kv_shapes_equal and kv_stats["relative_l2"] <= 0.01 and kv_stats["p99_abs_sampled"] <= 0.05),
                            "per_layer_projection_rows_exact": bool(validation_metrics["prefill_k_rows"] == metrics["prefill_k_rows"] and validation_metrics["prefill_v_rows"] == metrics["prefill_v_rows"] and validation_metrics["prefill_q_rows"] == metrics["prefill_q_rows"]),
                            "absolute_layer_rows_exact": bool(validation_metrics["prefill_hidden_rows"] == metrics["prefill_hidden_rows"]),
                        }
                        parity_rows.append({"decision": step, "active_backend": active_backend,
                                            "reference_backend": "manual", "parity": parity,
                                            "projection_rows": metrics["prefill_k_rows"],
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
                        model._hta_mode = active_backend
                        model._hta_retained_attention = cache.get("attentions") if cache is not None else None
                        token_state["generated_tokens"] = active_tokens
                        token_state["scores"] = active_scores
                        token_state["hidden"] = active_hidden
                        token_state["confidence"] = active_confidence
                        token_state["entropy"] = active_entropy
                        token_state["capture_scores"] = bool(args.parity_check)
                        boolean_checks = [value for value in parity.values() if isinstance(value, (bool, np.bool_))]
                        if not all(boolean_checks):
                            failed_validation_path = args.output / "validation" / args.suite / f"{task_id}_{state_id}.json"
                            atomic_json(failed_validation_path, {
                                "suite": args.suite, "task_id": task_id,
                                "initial_state_id": state_id, "arm": args.arm,
                                "decisions": parity_rows, "all_passed": False,
                                "failure": parity, "active_backend": active_backend,
                                "reference_backend": "manual",
                                "separately_restored_incoming_caches": True,
                                "policy_episode_not_counted": True,
                            })
                            raise RuntimeError(f"Instrumented V2 parity failed at decision {step}: {parity}")
                    if (not args.parity_check and hta_reference_incoming is not None
                            and hta_reference_incoming.get("attentions") is not None):
                        reference_started = time.perf_counter()
                        stale_summary = attention_reference_summary(
                            hta_reference_incoming["attentions"], vla_cache_utils
                        )
                        manual_reference = manual_counterfactual(obs, task, hta_reference_incoming)
                        fresh_attention = manual_reference["cache"].get("attentions")
                        fresh_summary = attention_reference_summary(fresh_attention, vla_cache_utils)
                        old_top, new_top = stale_summary["top120"], fresh_summary["top120"]
                        active_reuse = set(int(position) - 1 for position in
                                           (active_trace.reusable_lm_positions or ())
                                           if 1 <= int(position) <= 256)
                        newly_relevant = new_top & ~old_top
                        stale_relevant_reused = sorted(int(x) for x in np.flatnonzero(newly_relevant)
                                                       if int(x) in active_reuse)
                        union = old_top | new_top
                        jaccard = float(np.logical_and(old_top, new_top).sum() / union.sum()) if union.any() else 1.0
                        attn_kv_max, attn_kv_shape, attn_kv_stats = compare_cache_kv(manual_reference["cache"], cache)
                        reference_record = {
                            "suite": args.suite, "task_id": task_id, "initial_state_id": state_id,
                            "fa2_decision_zero_based": step,
                            "attention_source_before_decision": hta_schedule["attention_stats_source_decision_zero_based"],
                            "reference_backend": "manual", "reference_uses_cloned_incoming_cache": True,
                            "top120_overlap": int(np.logical_and(old_top, new_top).sum()),
                            "top120_jaccard": jaccard,
                            "newly_relevant_patch_ids": np.flatnonzero(newly_relevant).astype(int).tolist(),
                            "stale_only_protected_patch_ids": np.flatnonzero(old_top & ~new_top).astype(int).tolist(),
                            "newly_relevant_but_actually_reused_patch_ids": stale_relevant_reused,
                            "stale_unnecessary_protection_count": int((old_top & ~new_top).sum()),
                            "entropy_delta_mean_abs": float(np.mean(np.abs(
                                stale_summary["entropy_by_layer"] - fresh_summary["entropy_by_layer"]))),
                            "schedule_changed_layers": int(np.count_nonzero(
                                np.abs(stale_summary["schedule"] - fresh_summary["schedule"]) > 1e-6)),
                            "schedule_mean_abs_delta": float(np.mean(np.abs(
                                stale_summary["schedule"] - fresh_summary["schedule"]))),
                            "schedule_max_abs_delta": float(np.max(np.abs(
                                stale_summary["schedule"] - fresh_summary["schedule"]))),
                            "same_input_action_exact": bool(np.array_equal(manual_reference["action"], action)),
                            "same_input_action_l2_deviation": float(np.linalg.norm(manual_reference["action"] - action)),
                            "same_input_action_token_disagreements": (
                                None if manual_reference["tokens"] is None or token_state.get("generated_tokens") is None
                                else int(np.count_nonzero(manual_reference["tokens"] != token_state["generated_tokens"]))),
                            "manual_reference_extra_latency_ms": (time.perf_counter() - reference_started) * 1000.0,
                            "manual_reference_outgoing_kv_shape_equal": bool(attn_kv_shape),
                            "manual_reference_outgoing_kv_max_abs_error": float(attn_kv_max),
                            "manual_reference_outgoing_kv_error": attn_kv_stats,
                            "counterfactual_next_step_pending": step + 1 < decision_limit,
                        }
                        ref_path = run_dir / "attention_references" / f"{task_id}_{state_id}_fa2_{step:04d}.json"
                        atomic_json(ref_path, reference_record)
                        ref_npz = ref_path.with_suffix(".npz")
                        _save_npz_atomic(ref_npz, {
                            "stale_score_256": stale_summary["scores"],
                            "fresh_manual_score_256": fresh_summary["scores"],
                            "stale_top120": old_top, "fresh_manual_top120": new_top,
                            "stale_schedule": stale_summary["schedule"],
                            "fresh_manual_schedule": fresh_summary["schedule"],
                            "stale_entropy_by_layer": stale_summary["entropy_by_layer"],
                            "fresh_manual_entropy_by_layer": fresh_summary["entropy_by_layer"],
                            "reused_patch_ids_under_stale_stats": np.asarray(sorted(active_reuse), dtype=np.int16),
                        })
                        reference_record["artifact"] = str(ref_npz.relative_to(args.output))
                        atomic_json(ref_path, reference_record)
                        hta_reference_records.append(reference_record)
                        if step + 1 < decision_limit:
                            pending_attention_reference = {
                                "due_step": step + 1, "source_decision": step,
                                "stale_source_decision": hta_schedule["attention_stats_source_decision_zero_based"],
                                "fresh_attention": fresh_attention,
                            }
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
                        "control_cycle_seconds": cycle_s, "full_refresh_decision": not had_cache or metrics["kv_projection_rows_omitted"] == 0,
                        "attention_staleness_counterfactual": next_step_reference,
                        **metrics, **selection})
                    prev_image = image
                    if done:
                        success = True
                        break
                seconds = time.perf_counter() - t0
                if args.parity_check:
                    if len(parity_rows) != decision_limit:
                        raise RuntimeError(f"Expected {decision_limit} consecutive parity decisions, got {len(parity_rows)}")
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
                    "instruction": str(getattr(task, "language", "")), "decisions": rows,
                    "attention_reference_decisions": hta_reference_records,
                    "pending_attention_reference_without_next_step": (
                        None if pending_attention_reference is None else {
                            "source_decision": pending_attention_reference["source_decision"],
                            "reason": "episode ended before next decision",
                        })})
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
        attention_dispatch.disable_fa2()
        hidden_handle.remove()
        model.predict_action = original_predict_action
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
