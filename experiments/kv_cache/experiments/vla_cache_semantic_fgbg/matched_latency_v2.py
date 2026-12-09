"""Paired timing on saved LIBERO observations with genuine sequential cache aging.

Each source scenario contributes four ordered, distinct RGB observations. The
three cache arms receive one measured fresh anchor then reuse their own
evolving cache through the next three observations. A separate same-image test
rebuilds the anchor for every source image before measuring its reuse call.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.integration import ProjectionRowMonitor
from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.live_smoke import CHECKPOINT, policy_call

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(os.environ["VLA_CACHE_RUN_DIR"])
S1_ROOT = Path(os.environ.get(
    "VLA_CACHE_S1_ROOT",
    "/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/gripper",
))
EPISODES = S1_ROOT / "episodes"
ARMS = ("V0-Fresh", "V0-Cache", "V1-E3", "V2-E3-Gripper")
TASK_IDS = (4, 5, 7)
STATE_IDS = (0, 1, 2)
FRAMES_PER_SEQUENCE = 4


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def append_jsonl(path: Path, item: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(item, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_sequences(task_text: dict[int, str]) -> list[dict]:
    sequences = []
    for task_id in TASK_IDS:
        for state_id in STATE_IDS:
            path = EPISODES / f"task{task_id}_state{state_id}.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            episode = json.loads(path.read_text())
            if episode.get("status") != "complete":
                raise RuntimeError(f"S1 source episode is not complete: {path}")
            records = episode.get("records", [])
            chosen = records[:FRAMES_PER_SEQUENCE]
            if len(chosen) != FRAMES_PER_SEQUENCE:
                raise RuntimeError(f"Expected {FRAMES_PER_SEQUENCE} source observations in {path}")
            frames = []
            for record in chosen:
                artifact = Path(record["diagnostic_artifact"])
                with np.load(artifact, allow_pickle=False) as values:
                    rgb = np.asarray(values["policy_input_rgb"], dtype=np.uint8).copy()
                if rgb.shape != (224, 224, 3):
                    raise RuntimeError(f"Unexpected policy RGB geometry {rgb.shape} in {artifact}")
                frames.append({
                    "image": Image.fromarray(rgb),
                    "step": int(record["step"]),
                    "artifact": str(artifact),
                    "artifact_sha256": record["diagnostic_artifact_sha256"],
                    "rgb_sha256": sha256_bytes(rgb.tobytes()),
                })
            sequences.append({
                "task_id": task_id,
                "state_id": state_id,
                "task": task_text[task_id],
                "episode_source": str(path),
                "frames": frames,
            })
    return sequences


def setup_arm(cfg, arm: str, runtime, detector=None, detector_manifest=None) -> None:
    cfg.use_vla_cache = arm != "V0-Fresh"
    cfg.e3_semantic_selector = arm in {"V1-E3", "V2-E3-Gripper"}
    cfg.e3_projected_queries = None
    cfg.e3_runtime = runtime if cfg.e3_semantic_selector else None
    cfg.e3_last_trace = None
    cfg.gripper_detector = detector if arm == "V2-E3-Gripper" else None
    cfg.gripper_detector_manifest = detector_manifest if arm == "V2-E3-Gripper" else None
    cfg.gripper_confidence_threshold = (
        float(detector_manifest["confidence_threshold"]) if arm == "V2-E3-Gripper" else None
    )


def main() -> None:
    from experiments.robot.libero.run_libero_eval import GenerateConfig
    from experiments.robot.robot_utils import get_model
    from experiments.robot.openvla_utils import get_processor
    from libero.libero.benchmark import get_benchmark_dict
    from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.e3_runtime import (
        load_e3_runtime, projected_queries_for_task,
    )
    from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.gripper_runtime import load_gripper_detector

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for matched timing")
    suite = get_benchmark_dict()["libero_spatial"]()
    task_text = {task_id: suite.get_task(task_id).language for task_id in TASK_IDS}
    sequences = load_sequences(task_text)

    cfg = GenerateConfig(pretrained_checkpoint=str(CHECKPOINT), center_crop=True, seed=7)
    cfg.unnorm_key = "libero_spatial"
    model = get_model(cfg)
    model.eval()
    processor = get_processor(cfg)
    runtime = load_e3_runtime(model)
    detector, detector_manifest = load_gripper_detector()
    monitor = ProjectionRowMonitor(model)
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "matched_latency_v2.json"
    records_path = OUT / "matched_latency_v2_records.jsonl"
    records_path.unlink(missing_ok=True)
    record_id = 0
    peak = 0

    # Four-arm warm-up is separate and excluded. It uses one fixed image and
    # runs both a fresh anchor and one reuse decision for each cache arm.
    warm_image = sequences[0]["frames"][0]["image"]
    warm_task = sequences[0]["task"]
    warm_queries = projected_queries_for_task(warm_task, runtime)
    for arm in ARMS:
        setup_arm(cfg, arm, runtime, detector, detector_manifest)
        cfg.e3_projected_queries = warm_queries if cfg.e3_semantic_selector else None
        warm_cache = None
        warm_previous_image = None
        for repeat in range(2 if arm != "V0-Fresh" else 1):
            monitor.clear()
            cfg.e3_last_trace = None
            _, updated, _ = policy_call(cfg, model, processor, warm_image, cache=warm_cache,
                        previous_image=warm_previous_image or warm_image,
                        e3_runtime=runtime if cfg.e3_semantic_selector else None,
                        queries=cfg.e3_projected_queries)
            warm_cache = updated if arm != "V0-Fresh" else None
            warm_previous_image = warm_image
            # Warmup actions and cache are intentionally discarded after each arm.
            torch.cuda.synchronize()

    # Genuine aged-cache replay: each cache arm starts from its own measured
    # full refresh, then processes three new saved observations in order.
    for seq_idx, seq in enumerate(sequences):
        caches = {arm: None for arm in ARMS}
        previous_images = {arm: None for arm in ARMS}
        queries = projected_queries_for_task(seq["task"], runtime)
        for frame_idx, frame in enumerate(seq["frames"]):
            order_offset = (seq_idx + frame_idx) % len(ARMS)
            order = ARMS[order_offset:] + ARMS[:order_offset]
            for arm in order:
                setup_arm(cfg, arm, runtime, detector, detector_manifest)
                cfg.e3_projected_queries = queries if cfg.e3_semantic_selector else None
                model.language_model.config.reusable_patches = None
                model.language_model.config.proportion_attn_var = None
                monitor.clear()
                torch.cuda.synchronize()
                started = time.perf_counter()
                action, updated, _ = policy_call(
                    cfg, model, processor, frame["image"], cache=caches[arm],
                    previous_image=previous_images[arm] or frame["image"],
                    e3_runtime=runtime if cfg.e3_semantic_selector else None,
                    queries=queries if cfg.e3_semantic_selector else None,
                )
                torch.cuda.synchronize()
                latency_ms = (time.perf_counter() - started) * 1000.0
                projection = monitor.snapshot()
                trace = getattr(cfg, "e3_last_trace", None) if cfg.e3_semantic_selector else None
                configured = getattr(model.language_model.config, "reusable_patches", None) if arm != "V0-Fresh" else None
                reuse_count = int(configured.numel()) if isinstance(configured, torch.Tensor) else 0
                if trace is not None:
                    reuse_count = len(trace.reusable_lm_positions or [])
                full_refresh = caches[arm] is None or bool(trace is not None and trace.full_refresh_fallback)
                row = {
                    "record_id": record_id, "protocol": "aged_sequence_replay", "warmup": False,
                    "sequence_index": seq_idx, "task_id": seq["task_id"], "initial_state_id": seq["state_id"],
                    "task_instruction": seq["task"], "source_decision": frame["step"], "arm": arm,
                    "frame_rgb_sha256": frame["rgb_sha256"], "source_npz": frame["artifact"],
                    "source_npz_sha256": frame["artifact_sha256"], "cache_age_steps": frame_idx,
                    "full_refresh": bool(full_refresh), "policy_latency_ms": float(latency_ms),
                    "candidate_reusable_visual_tokens": int(reuse_count),
                    "actual_kv_projection_rows_omitted": int(projection["kv_projection_rows_omitted_across_pruning_layers"]),
                    "actual_hidden_rows_omitted": int(projection["hidden_state_rows_omitted_across_pruning_layers"]),
                    "prompt_sequence_rows": int(projection["prompt_sequence_rows"] or 0),
                    "projection_rows": projection,
                    "semantic_foreground_tokens": int(trace.foreground.sum()) if trace is not None else None,
                    "gripper_valid": trace.gripper_valid if trace is not None else None,
                    "gripper_confidence": trace.gripper_confidence if trace is not None else None,
                    "gripper_protected_tokens": int(trace.gripper_protected_tokens) if trace is not None else 0,
                    "gripper_detection_ms": float(trace.gripper_detection_ms) if trace is not None else 0.0,
                    "e3_scoring_ms": float(trace.scoring_ms) if trace is not None else 0.0,
                    "task_relevance_ms": float(trace.task_relevance_ms) if trace is not None else None,
                    "v0_selector_timings": getattr(cfg, "vla_cache_selector_timings", None) if arm == "V0-Cache" else None,
                    "action": np.asarray(action).tolist(),
                    "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                }
                append_jsonl(records_path, row)
                record_id += 1
                peak = max(peak, row["peak_cuda_allocated_bytes"])
                caches[arm] = updated if arm != "V0-Fresh" else None
                previous_images[arm] = frame["image"]

    # Rebuilt same-image cache checks: rebuild each anchor, then issue one
    # reuse call on the exact same RGB and task for each sequence/arm.
    for seq_idx, seq in enumerate(sequences):
        frame = seq["frames"][0]
        image = frame["image"]
        queries = projected_queries_for_task(seq["task"], runtime)
        for arm in ARMS:
            setup_arm(cfg, arm, runtime, detector, detector_manifest)
            cfg.e3_projected_queries = queries if cfg.e3_semantic_selector else None
            model.language_model.config.reusable_patches = None
            model.language_model.config.proportion_attn_var = None
            if arm == "V0-Fresh":
                monitor.clear(); torch.cuda.synchronize(); started = time.perf_counter()
                action, _, _ = policy_call(cfg, model, processor, image, cache=None)
                torch.cuda.synchronize(); latency_ms = (time.perf_counter() - started) * 1000.0
                projection = monitor.snapshot(); trace = None
                protocol_role = "fresh_reference"
            else:
                _, anchor, _ = policy_call(
                    cfg, model, processor, image, cache=None,
                    e3_runtime=runtime if cfg.e3_semantic_selector else None,
                    queries=queries if cfg.e3_semantic_selector else None,
                )
                monitor.clear(); torch.cuda.synchronize(); started = time.perf_counter()
                action, _, _ = policy_call(
                    cfg, model, processor, image, cache=anchor, previous_image=image,
                    e3_runtime=runtime if cfg.e3_semantic_selector else None,
                    queries=queries if cfg.e3_semantic_selector else None,
                )
                torch.cuda.synchronize(); latency_ms = (time.perf_counter() - started) * 1000.0
                projection = monitor.snapshot(); trace = getattr(cfg, "e3_last_trace", None)
                protocol_role = "same_image_reuse"
            row = {
                "record_id": record_id, "protocol": "rebuilt_same_observation", "warmup": False,
                "sequence_index": seq_idx, "task_id": seq["task_id"], "initial_state_id": seq["state_id"],
                "task_instruction": seq["task"], "source_decision": frame["step"], "arm": arm,
                "frame_rgb_sha256": frame["rgb_sha256"], "source_npz": frame["artifact"],
                "source_npz_sha256": frame["artifact_sha256"], "cache_age_steps": 0,
                "full_refresh": arm == "V0-Fresh" or bool(trace is not None and trace.full_refresh_fallback), "protocol_role": protocol_role,
                "policy_latency_ms": float(latency_ms),
                "candidate_reusable_visual_tokens": len(trace.reusable_lm_positions or []) if trace is not None else 0,
                "actual_kv_projection_rows_omitted": int(projection["kv_projection_rows_omitted_across_pruning_layers"]),
                "actual_hidden_rows_omitted": int(projection["hidden_state_rows_omitted_across_pruning_layers"]),
                "prompt_sequence_rows": int(projection["prompt_sequence_rows"] or 0),
                "projection_rows": projection,
                "gripper_valid": trace.gripper_valid if trace is not None else None,
                "gripper_protected_tokens": int(trace.gripper_protected_tokens) if trace is not None else 0,
                "gripper_detection_ms": float(trace.gripper_detection_ms) if trace is not None else 0.0,
                "e3_scoring_ms": float(trace.scoring_ms) if trace is not None else 0.0,
                "task_relevance_ms": float(trace.task_relevance_ms) if trace is not None else None,
                "action": np.asarray(action).tolist(),
                "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            }
            append_jsonl(records_path, row)
            record_id += 1
            peak = max(peak, row["peak_cuda_allocated_bytes"])

    records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    summary = {
        "status": "complete", "arms": list(ARMS),
        "paired_distinct_observations": len(sequences) * FRAMES_PER_SEQUENCE,
        "sequence_count": len(sequences), "frames_per_sequence": FRAMES_PER_SEQUENCE,
        "same_image_checks_per_arm": len(sequences),
        "warmup_policy": "one full refresh plus one reuse decision per cache arm; excluded",
        "aged_cache_protocol": "each sequence starts from a measured independent full refresh and carries its returned K/V through three different subsequent saved observations; no simulator or policy action generation",
        "same_image_protocol": "for each sequence and cache arm, build a new full-refresh cache and time one reuse call on the identical RGB and instruction",
        "run_order": "four arms rotated by sequence and frame index",
        "source_manifest": [
            {"task_id": s["task_id"], "state_id": s["state_id"], "instruction": s["task"],
             "frames": [{k: f[k] for k in ("step", "artifact", "artifact_sha256", "rgb_sha256")} for f in s["frames"]]}
            for s in sequences
        ],
        "records_file": str(records_path), "peak_cuda_allocated_bytes": peak,
        "record_count": len(records),
    }
    tmp = output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(tmp, output)
    monitor.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
