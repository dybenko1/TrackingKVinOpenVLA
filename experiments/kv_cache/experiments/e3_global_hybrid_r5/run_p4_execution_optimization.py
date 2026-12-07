#!/usr/bin/env python3
"""Paired fixed-observation P4 benchmark for opt-in selective K/V optimizations.

The benchmark is an offline inference replay, not a policy rollout. Each sample
uses an authentic saved policy RGB and the mask selected by the completed P2/P3
episode. Dense fresh cache values are used as the immutable source snapshot so
this phase isolates execution cost; it does not claim to reproduce aged hybrid
K/V contents or validate temporal policy behavior.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import statistics
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
OUT = ROOT / "experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization"
P2 = ROOT / "experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse"
P2M = P2 / "policy_matrix"
P3 = ROOT / "experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector"
SAMPLE_MANIFEST = OUT / "common_observation_manifest.json"
CONFIG_PATH = OUT / "configuration.json"
VARIANTS = {
    "selective_reference": {},
    "O1_persistent_buffers": {"buffer_pool": True},
    "O2_cached_indices": {"optimized_indices": True},
    "O3_fast_validated_merge": {"fast_merge": True, "strict_row_checks": False},
    "O4_fused_kv_projection": {"fused_kv_projection": True},
    "O1_O2_O3_combined": {"buffer_pool": True, "optimized_indices": True,
                           "fast_merge": True, "strict_row_checks": False},
    "O1_O2_O3_O4_combined": {"buffer_pool": True, "optimized_indices": True,
                              "fast_merge": True, "strict_row_checks": False,
                              "fused_kv_projection": True},
}
REPEATS = 3
SEED = 7


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, indent=2, sort_keys=True, default=str)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_csv(path: Path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV: {path}")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader(); writer.writerows(rows); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _load(path):
    return json.loads(Path(path).read_text())


def _source_commit():
    # The container's worktree .git file may point to a host-only common Git
    # directory. The persistent host supervisor therefore supplies the exact
    # host HEAD. A local Git lookup is only a fallback for interactive runs.
    supplied = os.environ.get("TRACKB_SOURCE_COMMIT", "").strip()
    if supplied:
        return supplied
    result = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else "unavailable_in_container"


def _o5_backend_audit():
    """Record whether the installed Transformers/SDPA path accepts paged K/V."""
    import inspect
    import transformers
    from transformers.cache_utils import DynamicCache
    from torch.nn.functional import scaled_dot_product_attention
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    try:
        cache_update = inspect.getsource(DynamicCache.update)
    except (OSError, TypeError):
        cache_update = "source unavailable"
    try:
        sdpa_signature = str(inspect.signature(scaled_dot_product_attention))
    except (TypeError, ValueError):
        sdpa_signature = (getattr(scaled_dot_product_attention, "__doc__", "") or "").splitlines()[0:1]
    audit = {
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "available_attention_backends": sorted(ALL_ATTENTION_FUNCTIONS.keys()),
        "active_backend": "sdpa",
        "dynamic_cache_update_source_excerpt": cache_update[:5000],
        "pytorch_sdpa_signature": sdpa_signature,
        "supports_paged_or_segmented_kv_input": False,
        "finding": "The active Transformers attention interface consumes dense K/V tensors and DynamicCache stores dense per-layer tensors. No installed paged/segmented K/V attention backend is exposed by this policy path. Avoiding full assembled K/V materialization would require a separate attention-kernel implementation, outside this bounded optimization experiment.",
        "decision": "O5 audited; no unsupported attention rewrite attempted. Persistent buffer reuse (O1) is the supported cache-layout optimization measured here.",
    }
    atomic_json(OUT / "o5_attention_layout_feasibility.json", audit)
    return audit


def _ensure_p3_report():
    summary_path = P3 / "detector_comparison.json"
    if not summary_path.is_file():
        return
    summary = _load(summary_path)
    status = _load(P3 / "RUN_STATUS.json") if (P3 / "RUN_STATUS.json").is_file() else {}
    old = summary.get("original_detector_heldout", {})
    new = summary.get("block23_detector_heldout", {})
    lines = ["# P3 — Native block-23 gripper detector", "",
        f"**Status:** `{status.get('status', 'unknown')}`; predeclared closed-loop acceptance gate: **{'passed' if summary.get('passed_closed_loop_gate') else 'not passed'}**.", "",
        "The detector head uses native frozen OpenVLA block-23 features captured from the ordinary visual pass. It does not add a second DINO forward or modify policy weights.", "",
        "## Demonstration-disjoint held-out comparison", "",
        "| Metric | Original E3 block-24 detector | Native block-23 detector |", "|---|---:|---:|"]
    for key, label in (("mean_error_px", "Mean center error (px)"), ("median_error_px", "Median center error (px)"),
                        ("p95_error_px", "P95 center error (px)"), ("exact_patch_accuracy", "Exact-patch accuracy"),
                        ("within_one_patch_accuracy", "Within-one-patch accuracy"), ("detection_rate", "Accepted detection rate")):
        lines.append(f"| {label} | {old.get(key, 'unavailable')} | {new.get(key, 'unavailable')} |")
    lines += ["", f"- New detector: {summary.get('parameter_count', 'unknown')} parameters, {summary.get('new_checkpoint_size_bytes', 'unknown')} bytes.",
        f"- P3 held-out row count: {summary.get('heldout_rows_valid', 'unknown')}; demo-disjoint split: {summary.get('train_dev_heldout_demo_disjoint', 'unknown')}.",
        f"- Closed-loop gate: `{summary.get('predeclared_closed_loop_comparability_gate', {})}`.",
        "- If the gate passed, the matched nine-scenario detector-swap report is in `policy_swap/BLOCK23_DETECTOR_SWAP_REPORT.md`.",
        "- If the gate failed, no unnecessary detector-swap policy matrix was run.",
        "- The dataset provides point centers rather than pixel masks; area coverage is unavailable.",
        "- Results assess this detector split only and do not establish task-disjoint generalization.", ""]
    (P3 / "BLOCK23_GRIPPER_DETECTOR_REPORT.md").write_text("\n".join(lines))


def _choose_arm():
    summary = _load(P2M / "configuration_summary.json")
    if summary.get("status") != "complete":
        raise RuntimeError("P2 selective matrix is not complete")
    configs = summary.get("configs", [])
    if len(configs) != 4:
        raise RuntimeError(f"Expected four completed P2 arms, found {len(configs)}")
    chosen = max(configs, key=lambda x: (int(x["successes"]), float(x["actual_reuse_all_decisions"]),
                                          -float(x["mean_end_to_end_latency_ms"]), str(x["configuration"])))
    p3_status_path = P3 / "RUN_STATUS.json"
    p3_json = P3 / "detector_comparison.json"
    use_p3 = False
    detector_sha = None
    p3_policy_candidate = {"considered": False, "selected": False, "reason": "P3 swap is unavailable"}
    if p3_status_path.is_file() and p3_json.is_file():
        p3_status = _load(p3_status_path); p3_summary = _load(p3_json)
        if p3_status.get("status") == "complete" and p3_summary.get("passed_closed_loop_gate"):
            swap_status = P3 / "policy_swap/RUN_STATUS.json"
            swap_report = P3 / "policy_swap/BLOCK23_DETECTOR_SWAP_REPORT.md"
            if swap_status.is_file() and swap_report.is_file() and _load(swap_status).get("status") == "complete":
                p3_policy = _load(P3 / "policy_swap/summary.json")
                p3_policy_candidate = {"considered": True, "selected": False,
                    "matched_reference_arm": p3_policy.get("matched_reference_arm"),
                    "p2_successes": p3_policy.get("old_detector_successes"),
                    "block23_successes": p3_policy.get("block23_detector_successes"),
                    "p2_mean_scenario_reuse": p3_policy.get("old_detector_mean_scenario_reuse"),
                    "block23_mean_scenario_reuse": p3_policy.get("block23_detector_mean_scenario_reuse"),
                    "p2_mean_latency_ms": p3_policy.get("old_detector_equal_scenario_mean_latency_ms"),
                    "block23_mean_latency_ms": p3_policy.get("block23_detector_equal_scenario_mean_latency_ms")}
                chosen_name = p3_policy.get("matched_reference_arm")
                matched_p2 = next((x for x in configs if x["configuration"] == chosen_name), None)
                preserves_success = (matched_p2 is not None and
                    int(p3_policy.get("block23_detector_successes", -1)) >= int(p3_policy.get("old_detector_successes", 0)))
                if preserves_success:
                    use_p3 = True; detector_sha = p3_summary.get("new_checkpoint_sha256")
                    chosen = matched_p2
                    p3_policy_candidate.update({"selected": True, "reason": "matched closed-loop success was preserved"})
                else:
                    p3_policy_candidate.update({"reason": "rejected for P4: matched closed-loop success regressed; P4 retains the P2 detector/policy"})
    arm = chosen["configuration"]
    source = (P3 / "policy_swap" / arm) if use_p3 else (P2M / arm)
    if use_p3:
        summary_file = source / "summary.json"
        if not summary_file.is_file():
            raise FileNotFoundError(f"Chosen block23 detector policy summary missing: {summary_file}")
        arm_summary = _load(summary_file)
    else:
        # P2 stores each arm's aggregate inside the matrix-level config list;
        # per-arm directories intentionally contain episodes/configuration but
        # no duplicate summary.json.
        arm_summary = chosen
    return {"arm": arm, "arm_summary": arm_summary, "policy_source": str(source),
            "detector_variant": "native_block23" if use_p3 else "original_e3_block24",
            "p3_detector_sha256": detector_sha, "p3_detector_swap_used": use_p3,
            "p3_policy_candidate": p3_policy_candidate}


def _select_samples(selection, target=36):
    source = Path(selection["policy_source"])
    episodes_dir = source / "episodes"
    episodes = sorted(episodes_dir.glob("task*_state*.json"))
    picked = []
    for ep_path in episodes:
        ep = _load(ep_path)
        if ep.get("status") != "complete":
            continue
        records = [r for r in ep.get("records", []) if r.get("diagnostic_artifact") and int(r.get("step", 0)) > 0]
        records = [r for r in records if Path(r["diagnostic_artifact"]).is_file() and int(r.get("actual_reused_tokens", 0)) > 0]
        if not records:
            continue
        # Select across observed reuse coverage, not visually attractive frames.
        records.sort(key=lambda r: (float(r.get("actual_reuse_coverage", 0.0)), int(r["step"])))
        n = min(4, len(records))
        ix = np.linspace(0, len(records) - 1, n).round().astype(int)
        seen = set()
        for j in ix:
            rec = records[int(j)]
            key = (int(rec["task_id"]), int(rec["state_id"]), int(rec["step"]))
            if key in seen:
                continue
            seen.add(key)
            path = Path(rec["diagnostic_artifact"])
            with np.load(path, allow_pickle=False) as z:
                rgb_key = "policy_input_rgb"
                mask_key = "fresh_mask" if "fresh_mask" in z.files else "fresh_mask"
                if rgb_key not in z.files or mask_key not in z.files:
                    raise RuntimeError(f"Diagnostic NPZ lacks policy RGB/fresh mask: {path}")
                if np.asarray(z[rgb_key]).shape != (224, 224, 3) or np.asarray(z[mask_key]).shape != (256,):
                    raise RuntimeError(f"Unexpected RGB/mask geometry in {path}")
            picked.append({"task_id": key[0], "state_id": key[1], "step": key[2],
                           "reuse_coverage": float(rec["actual_reuse_coverage"]),
                           "npz_path": str(path), "npz_sha256": sha(path),
                           "policy_rgb_sha256": rec.get("policy_rgb_sha256"),
                           "run_fingerprint": rec.get("run_fingerprint")})
    if len(picked) < 30:
        raise RuntimeError(f"P4 needs >=30 common observations; found {len(picked)}")
    # Keep task/state coverage, then cap to 36 deterministic observations.
    picked.sort(key=lambda x: (x["task_id"], x["state_id"], x["step"]))
    return picked[:target]


def preflight():
    p2_matrix = _load(P2M / "RUN_STATUS.json")
    p2_root = _load(P2 / "RUN_STATUS.json")
    if p2_matrix.get("status") != "complete" or p2_root.get("closed_loop_status") != "complete":
        raise RuntimeError("P2 must be fully finalized before P4 preflight")
    if p2_matrix.get("episodes") != 45:
        raise RuntimeError("P2 finalizer did not validate all 45 episodes")
    p3_status = _load(P3 / "RUN_STATUS.json")
    if p3_status.get("status") not in ("complete", "failed"):
        raise RuntimeError(f"P3 is not terminal yet: {p3_status}")
    _ensure_p3_report()
    selection = _choose_arm()
    o5_audit = _o5_backend_audit()
    samples = _select_samples(selection)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "frozen", "target_samples": len(samples), "selection_rule":
        "four per completed task/state episode, sampled at evenly spaced observed reuse-coverage ranks; deterministic order",
        "source_configuration": selection, "samples": samples}
    atomic_json(SAMPLE_MANIFEST, manifest)
    config = {"experiment": "P4 isolated runtime execution optimization",
        "policy_matrix_source": selection["policy_source"], "selected_arm": selection["arm"],
        "detector_variant": selection["detector_variant"], "P3_detector_sha256": selection["p3_detector_sha256"],
        "p2_policy_summary": selection["arm_summary"], "samples": len(samples), "repeats": REPEATS,
        "variants": VARIANTS,
        "p3_policy_candidate": selection["p3_policy_candidate"],
        "o5_attention_layout_finding": o5_audit["decision"],
        "timing_scope": "paired fixed-observation OpenVLA inference; uninstrumented ProjectionRowMonitor; P2's measured selection-component costs reported separately",
        "source_cache_limitation": "Per-sample source K/V is a Fresh snapshot of the same observation; isolates execution mechanics, not aged rolling-cache numerical effects.",
        "source_commit": _source_commit(),
        "run_fingerprint": hashlib.sha256((SAMPLE_MANIFEST.read_text() + json.dumps(VARIANTS, sort_keys=True)).encode()).hexdigest()}
    atomic_json(CONFIG_PATH, config)
    atomic_json(OUT / "RUN_STATUS.json", {"status": "preflight_passed", "stage": "p4_preflight",
        "samples": len(samples), "selected_arm": selection["arm"], "selected_detector": selection["detector_variant"],
        "updated_unix": time.time(), "resume_command": f"python {HERE} benchmark --resume"})
    print(json.dumps({"status": "preflight_passed", "samples": len(samples), "arm": selection["arm"],
                      "detector": selection["detector_variant"]}, indent=2))


def benchmark(resume=False):
    manifest = _load(SAMPLE_MANIFEST); config = _load(CONFIG_PATH)
    if manifest.get("status") != "frozen":
        raise RuntimeError("P4 sample manifest is not frozen")
    sys_path = str(ROOT)
    import sys
    sys.path.insert(0, sys_path)
    from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
    from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip
    from experiments.kv_cache.experiments.e3_global_hybrid_r5.p4_execution_optimization import PersistentRollingBufferPool
    from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
    from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import seed_everything
    from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache

    model, processor, dino, runtime = core.base.load_components()
    device = torch.device("cuda:0")
    key = core.base.resolve_unnorm_key(model, "libero_spatial")
    model.eval()
    first_attn = model.language_model.model.layers[0].self_attn
    lm_cfg = model.language_model.config
    architecture = {"layers": len(model.language_model.model.layers),
        "hidden_size": int(first_attn.q_proj.in_features), "query_heads": int(first_attn.q_proj.out_features // first_attn.head_dim),
        "kv_heads": int(first_attn.k_proj.out_features // first_attn.head_dim), "head_dim": int(first_attn.head_dim),
        "intermediate_size": int(model.language_model.model.layers[0].mlp.gate_proj.out_features),
        "vocab_size": int(getattr(lm_cfg, "vocab_size", 0)),
        "attention_backend": getattr(lm_cfg, "_attn_implementation", None),
        "projection_shapes": {"q": list(first_attn.q_proj.weight.shape), "k": list(first_attn.k_proj.weight.shape),
                              "v": list(first_attn.v_proj.weight.shape), "o": list(first_attn.o_proj.weight.shape)}}
    atomic_json(OUT / "model_architecture.json", architecture)
    attention_enabled = str(config["selected_arm"]).endswith("tr20")
    results_path = OUT / "paired_latency_benchmark.csv"
    done_path = OUT / "completed_sample_ids.json"
    completed = set(_load(done_path).get("sample_ids", [])) if resume and done_path.is_file() else set()
    rows = []
    if resume and results_path.is_file():
        with results_path.open(newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("sample_id") in completed]
    total = len(manifest["samples"])
    buffer_pools = {}
    buffer_pool_task = None
    smoke_sample_id = None
    smoke_reference_actions = None
    atomic_json(OUT / "RUN_STATUS.json", {"status": "running", "stage": "paired_inference_benchmark",
        "completed_samples": len(completed), "total_samples": total, "selected_arm": config["selected_arm"],
        "updated_unix": time.time(), "resume_command": f"python {HERE} benchmark --resume"})

    # Resolve task-language prompts without resetting or stepping the simulator.
    descriptions = {}
    for task_id in sorted({int(x["task_id"]) for x in manifest["samples"]}):
        task, states, env = core.make_env_and_task(task_id)
        descriptions[task_id] = task.language
        env.close()

    variants = {name: opts for name, opts in VARIANTS.items()}
    for si, sample in enumerate(manifest["samples"]):
        sample_id = f"task{sample['task_id']}_state{sample['state_id']}_step{sample['step']}"
        if smoke_sample_id is None: smoke_sample_id = sample_id
        if sample_id in completed:
            continue
        if buffer_pool_task != int(sample["task_id"]):
            buffer_pools.clear()
            buffer_pool_task = int(sample["task_id"])
            if device.type == "cuda": torch.cuda.empty_cache()
        path = Path(sample["npz_path"])
        if sha(path) != sample["npz_sha256"]:
            raise RuntimeError(f"P2/P3 sample changed after manifest freeze: {path}")
        with np.load(path, allow_pickle=False) as z:
            image = np.asarray(z["policy_input_rgb"], dtype=np.uint8).copy()
            refresh_mask = np.asarray(z["fresh_mask"], dtype=bool).copy()
        prompt = f"In: What action should the robot take to {descriptions[int(sample['task_id'])].lower()}?\nOut:"
        query = core.base.cached_task_queries(descriptions[int(sample["task_id"])], runtime)
        projected = query["projected"]["e3_global_r5"]

        def call_fresh():
            dino.blocks[23].load_state_dict(runtime["original_block"], strict=True)
            seed_everything(SEED)
            return _policy_call(model, processor, image, prompt, device, key, None, monitor=False)

        torch.cuda.reset_peak_memory_stats(device)
        fresh_pred, fresh_ms, _ = call_fresh()
        source_cache = clone_prefill_cache(fresh_pred["cache"])
        fresh_runs = [(fresh_pred, fresh_ms, float(torch.cuda.max_memory_allocated(device)))]
        for _ in range(1, REPEATS):
            torch.cuda.reset_peak_memory_stats(device)
            fresh_runs.append((*call_fresh()[:2], float(torch.cuda.max_memory_allocated(device))))
        sample_rows = []
        for ri, (fresh_i, fresh_latency, fresh_peak) in enumerate(fresh_runs):
            sample_rows.append({"sample_id": sample_id, "task_id": sample["task_id"], "state_id": sample["state_id"],
                        "step": sample["step"], "reuse_coverage": sample["reuse_coverage"],
                        "variant": "Fresh_OpenVLA", "repeat": ri, "latency_ms": float(fresh_latency),
                        "peak_gpu_memory_bytes": int(fresh_peak),
                        "persistent_buffer_pool_bytes": 0,
                        "actual_k_rows_projected": fresh_pred["prefill_length"] * 32,
                        "actual_v_rows_projected": fresh_pred["prefill_length"] * 32,
                        "action_token_ids": json.dumps(fresh_i["action_token_ids"]),
                        "source_mode": "not_applicable"})
        fresh_tokens = fresh_pred["action_token_ids"]
        dino.blocks[23].load_state_dict(runtime["e3_payload"]["block"], strict=True)

        for name, options in variants.items():
            pool = None
            if options.get("buffer_pool"):
                pool = buffer_pools.setdefault((name, int(sample["task_id"])), PersistentRollingBufferPool())
            for repeat in range(REPEATS):
                source = clone_prefill_cache(source_cache)
                manager = AdaptiveRollingKVSkip(model, source, dict(fresh_pred["layout"]),
                    capture_attention=attention_enabled, optimized_indices=options.get("optimized_indices", False),
                    strict_row_checks=options.get("strict_row_checks", True),
                    fast_merge=options.get("fast_merge", False),
                    buffer_pool=pool,
                    fused_kv_projection=options.get("fused_kv_projection", False))
                manager.set_mask(refresh_mask)
                # Selection is frozen to the actual episode mask. This tap
                # includes E3 patch scoring overhead without changing the mask.
                def score_callback(features):
                    _ = core.current_e3_probabilities(features, projected)
                tap = core.E3Block24Tap(dino, score_callback)
                seed_everything(SEED)
                torch.cuda.reset_peak_memory_stats(device)
                with tap:
                    pred, elapsed, _ = _policy_call(model, processor, image, prompt, device, key,
                                                    manager, monitor=False)
                peak_memory = int(torch.cuda.max_memory_allocated(device))
                if repeat == 0 and sample_id == f"task{manifest['samples'][0]['task_id']}_state{manifest['samples'][0]['state_id']}_step{manifest['samples'][0]['step']}":
                    # The first pass is a warmup and is not retained.
                    continue
                manager.validate(pred["cache"])
                if tap.calls != 1 or tuple(tap.features.shape) != (1, 256, 1024):
                    raise RuntimeError("P4 semantic feature hook did not capture exactly one native DINO pass")
                if sample_id == smoke_sample_id and repeat == 0:
                    if name == "selective_reference":
                        smoke_reference_actions = pred["action_token_ids"]
                    elif smoke_reference_actions is None:
                        raise RuntimeError("P4 reference action output was not captured before optimization variants")
                    elif pred["action_token_ids"] != smoke_reference_actions:
                        print(f"[P4] numerical acceptance failure recorded for {name}; continuing isolated benchmark", flush=True)
                expected = int(refresh_mask.sum()) + 1 + (fresh_pred["layout"]["language"][1] - fresh_pred["layout"]["language"][0] + 1)
                if any(r["k_projected_rows"] != expected or r["v_projected_rows"] != expected
                       for r in manager.diag["rows_by_layer"]):
                    raise RuntimeError("P4 measured K/V projection rows disagree with frozen mask")
                sample_rows.append({"sample_id": sample_id, "task_id": sample["task_id"], "state_id": sample["state_id"],
                    "step": sample["step"], "reuse_coverage": sample["reuse_coverage"], "variant": name,
                    "repeat": repeat, "latency_ms": float(elapsed), "actual_k_rows_projected": expected * 32,
                    "actual_v_rows_projected": expected * 32,
                    "peak_gpu_memory_bytes": peak_memory,
                    "persistent_buffer_pool_bytes": int(pool.allocated_bytes) if pool is not None else 0,
                    "actual_k_rows_skipped": (fresh_pred["prefill_length"] - expected) * 32,
                    "actual_v_rows_skipped": (fresh_pred["prefill_length"] - expected) * 32,
                    "action_token_ids": json.dumps(pred["action_token_ids"]),
                    "exact_action_agreement_fresh": pred["action_token_ids"] == fresh_tokens,
                    "source_mode": "same-observation Fresh cache snapshot"})
        rows.extend(sample_rows)
        atomic_csv(results_path, rows)
        completed.add(sample_id)
        atomic_json(done_path, {"sample_ids": sorted(completed), "count": len(completed)})
        atomic_json(OUT / "RUN_STATUS.json", {"status": "running", "stage": "paired_inference_benchmark",
            "completed_samples": len(completed), "total_samples": total, "active_sample": sample_id,
            "updated_unix": time.time(), "resume_command": f"python {HERE} benchmark --resume"})
        print(f"[P4] completed {len(completed)}/{total} {sample_id}", flush=True)
    atomic_json(OUT / "RUN_STATUS.json", {"status": "benchmark_complete_pending_report", "stage": "paired_inference_benchmark",
        "completed_samples": len(completed), "total_samples": total, "updated_unix": time.time(),
        "resume_command": f"python {HERE} finalize"})


def finalize():
    config = _load(CONFIG_PATH)
    with (OUT / "paired_latency_benchmark.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    sample_ids = sorted({r["sample_id"] for r in rows})
    if len(sample_ids) < 30:
        raise RuntimeError("Fewer than 30 paired observations reached the P4 benchmark")
    def value(row, key, default=0.0):
        raw = row.get(key, "")
        return default if raw in (None, "") else float(raw)
    def variant_rows(name):
        return [r for r in rows if r["variant"] == name]
    def per_sample_mean(subset, key):
        grouped = {}
        for row in subset:
            grouped.setdefault(row["sample_id"], []).append(value(row, key))
        return {sid: float(np.mean(vals)) for sid, vals in grouped.items()}
    def per_sample_first(subset, key):
        out = {}
        for row in subset:
            out.setdefault(row["sample_id"], row.get(key))
        return out
    def mean_of(mapping):
        return float(np.mean(list(mapping.values()))) if mapping else None
    def quantile_of(mapping, q):
        return float(np.quantile(list(mapping.values()), q)) if mapping else None
    summary = []
    fresh = variant_rows("Fresh_OpenVLA")
    fresh_by_sample = per_sample_mean(fresh, "latency_ms")
    fresh_values = [value(r, "latency_ms") for r in fresh]
    summary.append({"variant": "Fresh_OpenVLA", "observations": len(fresh_by_sample),
                    "mean_latency_ms": float(np.mean(fresh_values)), "median_latency_ms": float(np.median(fresh_values)),
                    "p95_latency_ms": float(np.quantile(fresh_values, .95)), "mean_k_rows_skipped": 0,
                    "mean_v_rows_skipped": 0, "speedup_vs_fresh_fraction": 0.0})
    reference_rows = variant_rows("selective_reference")
    ref = per_sample_mean(reference_rows, "latency_ms")
    ref_actions = per_sample_first(reference_rows, "action_token_ids")
    acceptance = {}
    for name in VARIANTS:
        subset = variant_rows(name)
        per_sample = per_sample_mean(subset, "latency_ms")
        aligned = sorted(set(per_sample) & set(ref))
        delta_by_sample = {sid: per_sample[sid] - ref[sid] for sid in aligned}
        delta = list(delta_by_sample.values())
        fresh_aligned = sorted(set(per_sample) & set(fresh_by_sample))
        fresh_delta = [per_sample[sid] - fresh_by_sample[sid] for sid in fresh_aligned]
        actions_match = None
        if name != "selective_reference":
            candidate_actions = per_sample_first(subset, "action_token_ids")
            matched = [json.loads(candidate_actions[sid]) == json.loads(ref_actions[sid])
                       for sid in candidate_actions if sid in ref_actions]
            actions_match = float(np.mean(matched)) if matched else None
        # Equal-scenario paired bootstrap; scenarios, not frames, are resampled.
        by_scenario = {}
        for sid, dlt in delta_by_sample.items():
            by_scenario.setdefault(sid.rsplit("_step", 1)[0], []).append(dlt)
        scenario_delta = np.asarray([np.mean(v) for v in by_scenario.values()], dtype=np.float64)
        rng = np.random.default_rng(123)
        if scenario_delta.size:
            boot = np.asarray([rng.choice(scenario_delta, size=len(scenario_delta), replace=True).mean() for _ in range(5000)])
            ci_low, ci_high = np.quantile(boot, [.025, .975]).tolist()
        else:
            ci_low = ci_high = None
        accepted = bool(name == "selective_reference" or
                        (actions_match == 1.0 and ci_high is not None and ci_high < 0.0))
        acceptance[name] = {"exact_actions_match_selective_reference": actions_match,
                            "paired_delta_mean_ms": float(np.mean(delta)) if delta else None,
                            "scenario_bootstrap_95ci_ms": [ci_low, ci_high],
                            "accepted_for_integration": accepted}
        sample_latencies = list(per_sample.values())
        action_fresh = per_sample_first(subset, "exact_action_agreement_fresh")
        summary.append({"variant": name, "observations": len(per_sample),
            "mean_latency_ms": float(np.mean(sample_latencies)), "median_latency_ms": float(np.median(sample_latencies)),
            "p95_latency_ms": float(np.quantile(sample_latencies, .95)), "paired_delta_vs_selective_reference_ms":
            (0.0 if name == "selective_reference" else (float(np.mean(delta)) if delta else None)),
            "paired_delta_vs_fresh_ms": float(np.mean(fresh_delta)) if fresh_delta else None,
            "speedup_vs_fresh_fraction": float(-np.mean(fresh_delta) / np.mean([fresh_by_sample[sid] for sid in fresh_aligned])) if fresh_delta else None,
            "mean_k_rows_skipped": float(np.mean([value(r, "actual_k_rows_skipped") for r in subset])) if subset and subset[0].get("actual_k_rows_skipped") else None,
            "mean_v_rows_skipped": float(np.mean([value(r, "actual_v_rows_skipped") for r in subset])) if subset and subset[0].get("actual_v_rows_skipped") else None,
            "accepted_for_integration": accepted,
            "exact_action_agreement_fresh_fraction": float(np.mean([str(v).lower() == "true" for v in action_fresh.values()]))
                if action_fresh and action_fresh.get(next(iter(action_fresh)), "") not in (None, "") else None})
    atomic_csv(OUT / "optimization_ablation.csv", summary)
    architecture = _load(OUT / "model_architecture.json")
    H = architecture["hidden_size"]; I = architecture["intermediate_size"]
    QH = architecture["query_heads"]; KVH = architecture["kv_heads"]; HD = architecture["head_dim"]
    layers = architecture["layers"]
    seq_len = int(np.mean([value(r, "actual_k_rows_projected") for r in fresh]) / layers)
    reused = float(np.mean([value(r, "reuse_coverage") for r in reference_rows]))
    saved_kv_flops = 4.0 * (reused * 256.0) * H * KVH * HD * layers
    qkv_attn_mlp_flops = layers * (2.0 * seq_len * H * H + 4.0 * seq_len * H * KVH * HD +
        2.0 * seq_len * H * H + 6.0 * seq_len * H * I + 4.0 * QH * seq_len * seq_len * HD)
    atomic_json(OUT / "theoretical_flop_savings.json", {"formula": "FLOPs for omitted K+V linear rows = 4 * reused_visual_tokens * hidden_size * kv_heads * head_dim * layers",
        "model_architecture": architecture, "mean_prefill_sequence_length": seq_len,
        "mean_reused_visual_tokens": reused * 256.0, "estimated_omitted_prefill_kv_projection_flops": saved_kv_flops,
        "estimated_full_llama_prefill_flops_per_decision": qkv_attn_mlp_flops,
        "upper_bound_fraction_of_llama_prefill_flops": saved_kv_flops / qkv_attn_mlp_flops if qkv_attn_mlp_flops else None,
        "scope_limitation": "This upper bound excludes unchanged DINO/SigLIP, autoregressive action decoding, selection and cache assembly. It is not a total-inference speedup."})
    atomic_json(OUT / "numerical_validation.json", {"variants": acceptance,
        "comparison_reference": "selective_reference uses the same saved selection mask and same-observation Fresh source cache.",
        "acceptance_rule": "exact action tokens vs selective reference and 95% equal-scenario bootstrap CI for latency delta entirely below zero."})
    variant_names = sorted({r["variant"] for r in rows})
    memory_by_variant = {}
    pool_bytes_by_variant = {}
    projection_by_variant = {}
    for name in variant_names:
        subset = variant_rows(name)
        peak_by_sample = {}
        for r in subset:
            peak_by_sample[r["sample_id"]] = max(peak_by_sample.get(r["sample_id"], 0), int(value(r, "peak_gpu_memory_bytes")))
        memory_by_variant[name] = int(np.mean(list(peak_by_sample.values()))) if peak_by_sample else 0
        pool_bytes_by_variant[name] = max([int(value(r, "persistent_buffer_pool_bytes")) for r in subset] or [0])
        projection_by_variant[name] = {"k_mean": float(np.mean([value(r, "actual_k_rows_projected") for r in subset])),
            "v_mean": float(np.mean([value(r, "actual_v_rows_projected") for r in subset])),
            "k_skipped_mean": float(np.mean([value(r, "actual_k_rows_skipped") for r in subset])) if subset and subset[0].get("actual_k_rows_skipped") else 0,
            "v_skipped_mean": float(np.mean([value(r, "actual_v_rows_skipped") for r in subset])) if subset and subset[0].get("actual_v_rows_skipped") else 0}
    atomic_json(OUT / "kernel_and_memory_profile.json", {"paired_observation_count": len(sample_ids),
        "mean_peak_gpu_memory_bytes_by_variant": memory_by_variant,
        "persistent_buffer_pool_bytes_by_variant": pool_bytes_by_variant,
        "actual_rows_projected_by_variant": projection_by_variant,
        "note": "Memory values are max allocated during each synchronized policy call. They exclude host-side artifacts and reflect this Jetson/container runtime."})
    fresh_component_file = P2M / "per_decision_metrics.csv"
    if fresh_component_file.is_file():
        with fresh_component_file.open(newline="") as f: component_rows = list(csv.DictReader(f))
        chosen_arm = config["selected_arm"]
        component_rows = [r for r in component_rows if r.get("arm") == chosen_arm]
        columns = [c for c in ("selection_overhead_ms", "detector_inference_ms", "detector_feature_block_ms",
            "attention_ranking_ms", "attention_capture_ms", "cache_assembly_cpu_ms", "temporal_gate_ms") if c in (component_rows[0] if component_rows else {})]
        component_summary = {c: {"mean_ms": float(np.mean([float(r[c]) for r in component_rows])) if component_rows else None,
                                  "median_ms": float(np.median([float(r[c]) for r in component_rows])) if component_rows else None,
                                  "source": str(fresh_component_file)} for c in columns}
        atomic_json(OUT / "runtime_component_profile.json", {"selected_arm": chosen_arm, "components": component_summary,
            "note": "These components are imported from the contemporaneous P2 measurements and are not added to paired core inference latency."})
        component_rows = [{"component": key, "mean_ms": value["mean_ms"], "median_ms": value["median_ms"],
                           "source": value["source"]} for key, value in component_summary.items()]
        if not component_rows:
            component_rows = [{"component": "component timing unavailable in P2 records", "mean_ms": None,
                               "median_ms": None, "source": str(fresh_component_file)}]
        atomic_csv(OUT / "runtime_component_profile.csv", component_rows)
    o5_audit = _o5_backend_audit()
    figure_dir = OUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = ["Fresh_OpenVLA", *VARIANTS.keys()]
        latency_by_variant = [list(per_sample_mean(variant_rows(name), "latency_ms").values()) for name in names]
        means = [float(np.mean(v)) for v in latency_by_variant]
        stds = [float(np.std(v)) for v in latency_by_variant]
        fig, ax = plt.subplots(figsize=(11, 5.8))
        y = np.arange(len(names))
        ax.barh(y, means, xerr=stds, color=["#555555"] + ["#3b82f6"] * len(VARIANTS), alpha=.85, capsize=3)
        ax.set_yticks(y, labels=[n.replace("_", " ") for n in names]); ax.invert_yaxis()
        ax.set_xlabel("Synchronized end-to-end policy-call latency (ms; across-sample SD)")
        ax.set_title("P4 paired fixed-observation runtime comparison")
        ax.grid(axis="x", alpha=.25); fig.tight_layout()
        fig.savefig(figure_dir / "paired_latency_by_variant.png", dpi=160); plt.close(fig)
        comp_file = OUT / "runtime_component_profile.csv"
        if comp_file.is_file():
            with comp_file.open(newline="") as f:
                comp = [r for r in csv.DictReader(f) if r.get("mean_ms", "") not in ("", "nan", "NaN")]
            if comp:
                fig, ax = plt.subplots(figsize=(10, 5.5))
                ax.barh([r["component"] for r in comp], [float(r["mean_ms"]) for r in comp], color="#d97706", alpha=.88)
                ax.set_xlabel("Mean measured component time (ms)")
                ax.set_title("Selection and sidecar costs imported from contemporaneous P2 measurements")
                ax.grid(axis="x", alpha=.25); fig.tight_layout()
                fig.savefig(figure_dir / "selection_component_costs.png", dpi=160); plt.close(fig)
        flop = _load(OUT / "theoretical_flop_savings.json")
        fig, ax = plt.subplots(figsize=(6.8, 4.5))
        ax.bar(["Omitted K/V linear\nupper bound"], [100 * flop["upper_bound_fraction_of_llama_prefill_flops"]], color="#7c3aed")
        ax.set_ylabel("Estimated fraction of Llama prefill FLOPs (%)")
        ax.set_title("Projection-row savings are not end-to-end speedup")
        ax.grid(axis="y", alpha=.25); fig.tight_layout()
        fig.savefig(figure_dir / "theoretical_flop_upper_bound.png", dpi=160); plt.close(fig)
        atomic_json(OUT / "figure_generation.json", {"status": "complete", "figures": [p.name for p in sorted(figure_dir.glob("*.png"))]})
    except Exception as exc:
        atomic_json(OUT / "figure_generation.json", {"status": "failed", "error": repr(exc)})
    atomic_json(OUT / "RUN_STATUS.json", {"status": "complete", "stage": "paired_inference_benchmark_and_report",
        "observations": len(sample_ids), "selected_arm": config["selected_arm"], "updated_unix": time.time()})
    atomic_json(OUT / "summary.json", {
        "status": "complete",
        "evaluation_type": "paired fixed-observation offline replay; no LIBERO actions applied",
        "observations": len(sample_ids),
        "selected_arm": config["selected_arm"],
        "detector_variant": config["detector_variant"],
        "variants": summary,
        "acceptance": acceptance,
        "limitations": [
            "Does not replay aged rolling-cache values.",
            "Does not demonstrate closed-loop task success or deployment latency.",
            "P2 selection and detector timing are reported separately, not rerun in this benchmark."
        ]
    })
    lines = ["# P4 — K/V execution optimization", "",
        "**Evaluation type:** fixed-observation offline replay; no actions were applied to LIBERO. The common RGB inputs and masks are from the completed selected P2/P3 arm. For each observation the source snapshot is a Fresh cache from that same observation; this isolates execution behavior and is not a replay of aged rolling cache values.", "",
        f"Selected policy: `{config['selected_arm']}` with detector `{config['detector_variant']}`. Observations: {len(sample_ids)}.", "",
        "## Paired runtime results", "", "| Variant | N | Mean ms | Median ms | P95 ms | Δ vs selective | Δ vs Fresh | Speedup vs Fresh | Accepted |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in summary:
        lines.append(f"| {r['variant']} | {r['observations']} | {r['mean_latency_ms']:.2f} | {r['median_latency_ms']:.2f} | {r['p95_latency_ms']:.2f} | {r.get('paired_delta_vs_selective_reference_ms', '—')} | {r.get('paired_delta_vs_fresh_ms', '—')} | {r.get('speedup_vs_fresh_fraction', '—')} | {r.get('accepted_for_integration', 'baseline')} |")
    lines += ["", "## O4 projection and O5 attention-layout audits", "",
        "O4 fused selected-row K/V projection was benchmarked as a separate variant; it concatenates the frozen K/V weights at execution time, so the measured latency includes that cost and it retains no duplicate persistent projection weights. Action-token parity and paired latency acceptance are reported in `numerical_validation.json` and `optimization_ablation.csv`.",
        f"O5 finding: {o5_audit['finding']}",
        "No custom paged-attention kernel was introduced. This is a backend feasibility decision, not a claim that paged K/V is impossible in other runtimes.",
        "", "## Interpretation limits", "",
        "The benchmark retains the same OpenVLA model, image processor, generation routine, semantic mask and attention-capture setting across selective variants. It disables the intrusive projection-row monitor during primary timing and validates projection rows and source preservation after each timed forward. P2's saved detector, temporal-gate and selection timings remain separate; this replay does not rerun detector or temporal selection.",
        "Only an optimization that preserves exact action-token output relative to the selective reference and demonstrates a robust paired latency reduction should be retained. The machine-readable decision is in `numerical_validation.json`. Persistent buffers consume additional memory; the measured implementation is not a KV-storage redesign.", "",
        "See `paired_latency_benchmark.csv`, `optimization_ablation.csv`, `runtime_component_profile.csv`, `o5_attention_layout_feasibility.json`, `configuration.json`, and `common_observation_manifest.json` for the exact comparison and provenance.",
        "Figures: `figures/paired_latency_by_variant.png`, `figures/selection_component_costs.png` (when available), and `figures/theoretical_flop_upper_bound.png`.",
        "The runtime breakdown combines end-to-end paired timing with selection/sidecar component measurements imported from P2. It does not claim an additive full per-kernel decomposition; GPU/CPU substage profiling remains a limitation where instrumentation was not collected.", ""]
    (OUT / "KV_EXECUTION_OPTIMIZATION_REPORT.md").write_text("\n".join(lines))
    # Synchronize the experiment-level status only after P4 has genuinely
    # completed; the live P2 matrix status remains the source during execution.
    p2_status = _load(P2M / "RUN_STATUS.json")
    p2_summary = _load(P2M / "configuration_summary.json")
    p3_status_path = P3 / "RUN_STATUS.json"
    p3_status = _load(p3_status_path) if p3_status_path.is_file() else {"status": "missing"}
    overall = "complete" if p3_status.get("status") == "complete" else "complete_with_documented_P3_failure"
    phase_summary_path = ROOT / "experiments/kv_cache/outputs/semantic_temporal_kv_optimization/phase_completion_summary.json"
    phase_summary = _load(phase_summary_path) if phase_summary_path.is_file() else {"phases": {}}
    phase_summary["last_updated"] = time.strftime("%Y-%m-%d", time.gmtime())
    phase_summary["overall_status"] = overall
    phase_summary.setdefault("phases", {}).update({
        "P2": {"status": "complete", "report": "P2_semantic_temporal_reuse/policy_matrix/SEMANTIC_TEMPORAL_POLICY_REPORT.md",
               "episodes": p2_status.get("episodes", 45), "selective_episodes": p2_status.get("total_scenarios", 36),
               "configuration_summary": p2_summary},
        "P3": {"status": p3_status.get("status"), "report": "P3_block23_gripper_detector/BLOCK23_GRIPPER_DETECTOR_REPORT.md",
               "passed_closed_loop_gate": bool(p3_status.get("passed_closed_loop_gate", False))},
        "P4": {"status": "complete", "report": "P4_execution_optimization/KV_EXECUTION_OPTIMIZATION_REPORT.md",
               "observations": len(sample_ids), "variants": list(VARIANTS)},
    })
    atomic_json(phase_summary_path, phase_summary)
    root_status_path = ROOT / "experiments/kv_cache/outputs/semantic_temporal_kv_optimization/RUN_STATUS.json"
    root_status = _load(root_status_path) if root_status_path.is_file() else {}
    root_status.update({"status": overall, "current_phase": "P4_complete", "stage": "all runnable phases finalized; see P3 report for terminal state",
        "phases": phase_summary["phases"], "updated_unix": time.time(),
        "persistent_worker": {"status": "complete", "container": "trackb-v1-coco-object-20261126",
            "result": "P0-P4 reports finalized; P2/P3/P4 validity and caveats are in phase reports."}})
    atomic_json(root_status_path, root_status)
    master = ROOT / "experiments/kv_cache/outputs/semantic_temporal_kv_optimization/MASTER_EXPERIMENT_REPORT.md"
    master_text = master.read_text() if master.is_file() else "# Master report — Semantic-temporal OpenVLA K/V reuse\n"
    current = ("## Current state\n\nP0–P4 pipeline reached terminal status; P3 status is `" + str(p3_status.get("status")) +
        "`. See the linked phase reports for methods, numerical caveats, episode results, detector gate and paired runtime measurements. The experiment does not establish deployment safety or generalization beyond its evaluated regression data.\n")
    if "## Current state" in master_text:
        before, rest = master_text.split("## Current state", 1)
        rest = rest.split("\n## ", 1)
        suffix = ("\n## " + rest[1]) if len(rest) > 1 else ""
        master_text = before + current + suffix
    else:
        master_text = master_text.rstrip() + "\n\n" + current
    if "## P4 — Runtime optimization" not in master_text:
        master_text += "\n## P4 — Runtime optimization\n\n" + "\n".join(lines[1:])
    master.write_text(master_text)
    decisions = ROOT / "experiments/kv_cache/outputs/semantic_temporal_kv_optimization/RESEARCH_DECISIONS.md"
    decision_note = "- P4 execution optimization completed: see `P4_execution_optimization/KV_EXECUTION_OPTIMIZATION_REPORT.md`; retain only variants passing both action-token parity and paired latency criteria. O5 was audited against the active dense Transformers/SDPA path and no unsupported attention rewrite was added."
    prior_decisions = decisions.read_text() if decisions.is_file() else ""
    if decision_note not in prior_decisions:
        with decisions.open("a") as f:
            f.write("\n" + decision_note + "\n")
    print(json.dumps({"status": "complete", "summary": summary}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", "benchmark", "finalize"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stage == "preflight": preflight()
    elif args.stage == "benchmark": benchmark(resume=args.resume)
    else: finalize()


if __name__ == "__main__":
    main()
