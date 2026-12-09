"""Interleaved fixed-RGB latency comparison for the three VLA-Cache arms."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.integration import ProjectionRowMonitor
from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.live_smoke import CHECKPOINT, SAMPLE_IMAGE, TASK, policy_call

OUTPUT = Path(os.environ["VLA_CACHE_RUN_DIR"]) / "fixed_input_interleaved_latency.json"
WARMUP_ROUNDS = int(os.environ.get("VLA_CACHE_LATENCY_WARMUP", "2"))
MEASURED_ROUNDS = int(os.environ.get("VLA_CACHE_LATENCY_ROUNDS", "12"))


def main() -> None:
    from experiments.robot.libero.run_libero_eval import GenerateConfig
    from experiments.robot.robot_utils import get_model
    from experiments.robot.openvla_utils import get_processor
    from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.e3_runtime import load_e3_runtime, projected_queries_for_task

    if not torch.cuda.is_available():
        raise RuntimeError("The interleaved timing comparison requires CUDA")
    image = Image.open(SAMPLE_IMAGE).convert("RGB")
    cfg = GenerateConfig(pretrained_checkpoint=str(CHECKPOINT), center_crop=True, seed=7)
    cfg.unnorm_key = "libero_spatial"
    model = get_model(cfg)
    model.eval()
    processor = get_processor(cfg)
    runtime = load_e3_runtime(model)
    queries = projected_queries_for_task(TASK, runtime)
    monitor = ProjectionRowMonitor(model)

    arms = ("V0-Fresh", "V0-Cache", "V1-E3")
    cache_states = {arm: None for arm in arms}
    records = []
    peak = 0

    # Rotate the order each round to reduce warm-up and shared-load bias.
    total_rounds = WARMUP_ROUNDS + MEASURED_ROUNDS
    for round_idx in range(total_rounds):
        order = list(arms[round_idx % len(arms):] + arms[:round_idx % len(arms)])
        for arm in order:
            cfg.use_vla_cache = arm != "V0-Fresh"
            cfg.e3_semantic_selector = arm == "V1-E3"
            cfg.e3_projected_queries = queries if arm == "V1-E3" else None
            cfg.e3_runtime = runtime if arm == "V1-E3" else None
            cfg.e3_last_trace = None
            monitor.clear()
            previous = None if arm == "V0-Fresh" else cache_states[arm]
            torch.cuda.synchronize()
            started = time.perf_counter()
            action, updated, _ = policy_call(
                cfg, model, processor, image, cache=previous,
                e3_runtime=runtime if arm == "V1-E3" else None,
                queries=queries if arm == "V1-E3" else None,
            )
            torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - started) * 1000.0
            rows = monitor.snapshot()
            if arm != "V0-Fresh":
                cache_states[arm] = updated
            trace = getattr(cfg, "e3_last_trace", None) if arm == "V1-E3" else None
            reusable = getattr(model.language_model.config, "reusable_patches", None) if arm != "V0-Fresh" else None
            reusable_count = int(reusable.numel()) if isinstance(reusable, torch.Tensor) else 0
            peak = max(peak, int(torch.cuda.max_memory_allocated()))
            selector_times = getattr(cfg, "vla_cache_selector_timings", None) if arm == "V0-Cache" else None
            if trace is not None:
                selector_times = {
                    "e3_scoring_ms": float(trace.scoring_ms),
                    "task_relevance_ms": float(trace.task_relevance_ms),
                }
            records.append({
                "round": round_idx,
                "warmup": round_idx < WARMUP_ROUNDS,
                "arm": arm,
                "latency_ms": float(latency_ms),
                "full_refresh": previous is None,
                "reusable_candidates": reusable_count,
                "semantic_fg_tokens": int(trace.foreground.sum()) if trace is not None else None,
                "projection_measurements": rows,
                "selector_timings_ms": selector_times,
                "action": np.asarray(action).tolist(),
                "fresh_action_exact_reference": None,
            })
        # Keep the model in eval/cache-compatible state between timed batches.

    fresh_actions = [r["action"] for r in records if r["arm"] == "V0-Fresh" and not r["warmup"]]
    reference = fresh_actions[0]
    for row in records:
        row["fresh_action_exact_reference"] = bool(np.array_equal(np.asarray(row["action"]), np.asarray(reference)))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "complete",
        "input_image": str(SAMPLE_IMAGE),
        "input_dimensions": list(image.size),
        "task": TASK,
        "warmup_rounds": WARMUP_ROUNDS,
        "measured_rounds_per_arm": MEASURED_ROUNDS,
        "round_order_policy": "rotating interleaved order",
        "attention_backend": getattr(model.config, "_attn_implementation", "unknown"),
        "peak_cuda_allocated_bytes": peak,
        "records": records,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {OUTPUT}")
    monitor.close()


if __name__ == "__main__":
    main()
