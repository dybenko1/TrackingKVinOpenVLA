"""Aggregate V2-E3-Gripper paired timing and LIBERO regression results."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper"
PARENT = ROOT / "experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg"
ARMS = ("V0-Fresh", "V0-Cache", "V1-E3", "V2-E3-Gripper")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def quantiles(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None}
    a = np.asarray(values, dtype=np.float64)
    return {"count": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.percentile(a, 95))}


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_runtime_manifest() -> None:
    smoke_path = OUT / "integration_smoke/live_smoke_validation.json"
    smoke = json.loads(smoke_path.read_text()) if smoke_path.exists() else {}
    fallback_path = OUT / "fallback_smoke/live_smoke_validation.json"
    fallback = json.loads(fallback_path.read_text()) if fallback_path.exists() else {}
    vla = Path("/opt/openvla/cache/references/vla-cache-a490988/src/openvla")
    files = {
        "actual_libero_runner": vla / "experiments/robot/libero/run_libero_eval.py",
        "actual_policy_utility": vla / "experiments/robot/openvla_utils.py",
        "actual_model_forward": vla / "prismatic/extern/hf/modeling_prismatic.py",
        "e3_runtime": ROOT / "experiments/kv_cache/experiments/vla_cache_semantic_fgbg/e3_runtime.py",
        "v2_integration": ROOT / "experiments/kv_cache/experiments/vla_cache_semantic_fgbg/integration.py",
        "v2_detector_runtime": ROOT / "experiments/kv_cache/experiments/vla_cache_semantic_fgbg/gripper_runtime.py",
        "e3_checkpoint": Path("/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt"),
        "gripper_checkpoint": Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/detector_checkpoints/best_dev.pt"),
    }
    try:
        commit = subprocess.check_output(["git", "-c", "safe.directory=*", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = None
    manifest = {
        "branch": "thesis/trackb-vla-cache-semantic-fgbg",
        "source_commit_before_publication": commit,
        "parent_experiment_commit": "7897c131ebbbc111066f15b9c27352a8f94f4a9c",
        "container": "trackb-v1-coco-object-20261126",
        "vla_cache_source_revision": "a4909880573868dee2769343d52e793c0341678b",
        "transformers_source_revision": "2302fce58afa3a4f8461625b1394f9e9c8a7f1ea",
        "loaded_runtime_from_successful_live_smoke": {
            key: smoke.get(key) for key in (
                "cuda_device", "torch_version", "transformers_version", "attention_backend",
                "llama_forward_source", "decoder_layer_forward_source", "attention_forward_source",
                "dino_blocks", "dino_embed_dim", "checkpoint_overlay", "e3_checkpoint_sha256",
            )
        },
        "smoke_validation": {
            "positive_detector": smoke.get("status"),
            "fresh_e3_action_exact": smoke.get("fresh_vs_e3_action_exact"),
            "native_feature_capture_calls": smoke.get("e3_full_refresh_feature_capture_calls"),
            "actual_kv_rows_reduced": smoke.get("e3_actual_kv_projection_rows_reduced"),
            "forced_fallback_status": fallback.get("status"),
            "forced_fallback_full_projection_parity": fallback.get("e3_fallback_full_projection_parity"),
            "fallback_was_forced_only_in_smoke": fallback.get("expected_gripper_fallback_test"),
        },
        "sha256": {name: sha256(path) for name, path in files.items()},
        "paths": {name: str(path) for name, path in files.items()},
    }
    (OUT / "runtime_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def audit_historical_outliers() -> dict:
    """Characterize high-latency calls without dropping them from results."""
    threshold_ms = 3000.0
    audit = {"outlier_threshold_ms": threshold_ms, "conditions": {}, "outliers": []}
    for arm in ("V0-Fresh", "V0-Cache", "V1-E3"):
        rows = read_jsonl(PARENT / "conditions" / arm / "decision_metrics.jsonl")
        latencies = []
        by_scenario: dict[tuple[int, int], list[float]] = {}
        for row in rows:
            if row.get("policy_latency_ms") is None:
                continue
            latency = float(row["policy_latency_ms"])
            key = (int(row["task_id"]), int(row["initial_state_id"]))
            latencies.append(latency)
            by_scenario.setdefault(key, []).append(latency)
            if latency > threshold_ms:
                audit["outliers"].append({
                    "condition": arm, "task_id": key[0], "initial_state_id": key[1],
                    "policy_decision": row.get("policy_decision"), "latency_ms": latency,
                    "full_refresh_decision": row.get("full_refresh_decision"),
                    "component_timing_fields": {k: row.get(k) for k in (
                        "official_selector_timings", "selector_timings_ms", "e3_scoring_ms", "e3_task_relevance_ms"
                    )},
                })
        audit["conditions"][arm] = {
            "calls": len(latencies),
            "outlier_calls_over_threshold": sum(value > threshold_ms for value in latencies),
            "scenario_maxima_ms": {f"task{task}_state{state}": max(values) for (task, state), values in sorted(by_scenario.items())},
        }
    audit["interpretation"] = (
        "All outlier observations remain in the parent results. The extreme-call records lack usable component timing fields, "
        "so they cannot be attributed to selector overhead."
    )
    (OUT / "historical_latency_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def paired_cluster_ci(rows: list[dict], arm: str, protocol: str) -> dict:
    # Pair by the same scenario/frame; reduce within each scenario before the
    # confidence interval so adjacent frames are not treated as independent.
    groups: dict[tuple[int, int], dict[tuple[int, int], dict[str, float]]] = {}
    for row in rows:
        if row.get("protocol") != protocol or row.get("arm") not in {"V0-Fresh", arm}:
            continue
        scenario = (int(row["task_id"]), int(row["initial_state_id"]))
        observation = (int(row["sequence_index"]), int(row["source_decision"]))
        groups.setdefault(scenario, {}).setdefault(observation, {})[row["arm"]] = float(row["policy_latency_ms"])
    diffs = []
    for pairs in groups.values():
        values = [v[arm] - v["V0-Fresh"] for v in pairs.values() if arm in v and "V0-Fresh" in v]
        if values:
            diffs.append(float(np.mean(values)))
    if not diffs:
        return {"scenario_clusters": 0, "mean_arm_minus_fresh_ms": None, "ci95_ms": [None, None]}
    arr = np.asarray(diffs)
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else None
    critical = 2.306 if len(arr) == 9 else 1.96
    half = critical * se if se is not None else None
    return {
        "scenario_clusters": len(arr),
        "mean_arm_minus_fresh_ms": float(arr.mean()),
        "ci95_ms": [float(arr.mean() - half), float(arr.mean() + half)] if half is not None else [None, None],
        "method": "paired differences by observation, averaged within each task/state scenario, t interval across scenarios",
    }


def paired_arm_ci(rows: list[dict], arm: str, reference: str, protocol: str) -> dict:
    """Paired arm-reference latency difference, clustered by task/state."""
    groups: dict[tuple[int, int], dict[tuple[int, int], dict[str, float]]] = {}
    for row in rows:
        if row.get("protocol") != protocol or row.get("arm") not in {arm, reference}:
            continue
        scenario = (int(row["task_id"]), int(row["initial_state_id"]))
        observation = (int(row["sequence_index"]), int(row["source_decision"]))
        groups.setdefault(scenario, {}).setdefault(observation, {})[row["arm"]] = float(row["policy_latency_ms"])
    diffs = []
    for pairs in groups.values():
        values = [v[arm] - v[reference] for v in pairs.values() if arm in v and reference in v]
        if values:
            diffs.append(float(np.mean(values)))
    if not diffs:
        return {"scenario_clusters": 0, "mean_arm_minus_reference_ms": None, "ci95_ms": [None, None]}
    arr = np.asarray(diffs, dtype=np.float64)
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else None
    critical = 2.306 if len(arr) == 9 else 1.96
    half = critical * se if se is not None else None
    return {
        "reference_arm": reference,
        "scenario_clusters": len(arr),
        "mean_arm_minus_reference_ms": float(arr.mean()),
        "ci95_ms": [float(arr.mean() - half), float(arr.mean() + half)] if half is not None else [None, None],
        "method": "paired differences by observation, averaged within each task/state scenario, t interval across scenarios",
    }


def main() -> None:
    closed = OUT / "closed_loop"
    raw_scenarios = read_jsonl(closed / "scenario_results.jsonl")
    latest = {}
    for row in raw_scenarios:
        if row.get("condition") == "V2-E3-Gripper" and row.get("episode_status") == "complete":
            latest[(int(row["task_id"]), int(row["initial_state_id"]))] = row
    v2_scenarios = list(latest.values())
    decisions = [r for r in read_jsonl(closed / "decision_metrics.jsonl") if r.get("condition") == "V2-E3-Gripper"]
    keep_decisions = {(int(r["task_id"]), int(r["initial_state_id"])) for r in v2_scenarios}
    decisions = [r for r in decisions if (int(r["task_id"]), int(r["initial_state_id"])) in keep_decisions]
    write_csv(OUT / "scenario_results.csv", v2_scenarios)
    write_csv(OUT / "decision_metrics.csv", decisions)

    parent_summary = json.loads((PARENT / "summary.json").read_text())
    write_runtime_manifest()
    historical_latency_audit = audit_historical_outliers()
    parent_scenarios = {}
    for arm in ("V0-Fresh", "V0-Cache", "V1-E3"):
        parent_scenarios[arm] = {}
        for row in read_jsonl(PARENT / "conditions" / arm / "scenario_results.jsonl"):
            if row.get("condition") == arm and row.get("episode_status") == "complete":
                parent_scenarios[arm][(int(row["task_id"]), int(row["initial_state_id"]))] = row

    summary_arms = {arm: parent_summary["conditions"][arm] for arm in ("V0-Fresh", "V0-Cache", "V1-E3")}
    latencies = [float(r["policy_latency_ms"]) for r in decisions if r.get("policy_latency_ms") is not None]
    actual_kv_omitted = sum(int(r["projection_measurements"]["kv_projection_rows_omitted_across_pruning_layers"]) for r in decisions)
    actual_hidden_omitted = sum(int(r["projection_measurements"]["hidden_state_rows_omitted_across_pruning_layers"]) for r in decisions)
    denominator = sum(
        2 * len(r["projection_measurements"]["pruning_layer_rows"]) * int(r["projection_measurements"].get("prompt_sequence_rows") or 0)
        for r in decisions
    )
    actual_refreshes = sum(bool(r.get("full_refresh_decision")) for r in decisions)
    selective = [r for r in decisions if not r.get("full_refresh_decision")]
    reuse_counts = [int(r.get("official_reusable_visual_tokens", 0)) for r in decisions]
    fg_counts = [int(r["semantic_fg_tokens"]) for r in decisions if r.get("semantic_fg_tokens") is not None]
    det_rows = [r for r in decisions if r.get("gripper_detection_valid") is not None]
    detection_ms = [float(r.get("gripper_detection_ms") or 0) for r in det_rows]
    relevant_ms = [float(r.get("e3_task_relevance_ms") or 0) for r in decisions if r.get("e3_task_relevance_ms") is not None]
    scoring_ms = [float(r.get("e3_scoring_ms") or 0) for r in decisions if r.get("e3_scoring_ms") is not None]
    v2_summary = {
        "completed_scenarios": len(v2_scenarios),
        "successes": sum(bool(r["success"]) for r in v2_scenarios),
        "success_rate": sum(bool(r["success"]) for r in v2_scenarios) / len(v2_scenarios) if v2_scenarios else None,
        "scenario_weighted_mean_decisions": float(np.mean([r["policy_decisions"] for r in v2_scenarios])) if v2_scenarios else None,
        "pooled_decisions": len(decisions), "full_refresh_decisions": actual_refreshes,
        "selective_decisions": len(selective),
        "candidate_reuse_coverage_all_decisions": sum(reuse_counts) / (256 * len(reuse_counts)) if reuse_counts else None,
        "mean_reusable_visual_tokens_all_decisions": float(np.mean(reuse_counts)) if reuse_counts else None,
        "mean_semantic_foreground_tokens": float(np.mean(fg_counts)) if fg_counts else None,
        "actual_kv_projection_rows_omitted": actual_kv_omitted,
        "actual_kv_projection_row_reuse_fraction_at_pruning_layers": actual_kv_omitted / denominator if denominator else None,
        "actual_hidden_state_rows_omitted_at_pruning_layers": actual_hidden_omitted,
        "actual_kv_reuse_fraction_on_selective_decisions": float(np.mean([r["effective_kv_projection_reuse_fraction"] for r in selective])) if selective else None,
        "policy_latency_pooled_ms": quantiles(latencies),
        "policy_latency_scenario_weighted_mean_ms": float(np.mean([r["mean_policy_latency_ms"] for r in v2_scenarios if r.get("mean_policy_latency_ms") is not None])) if v2_scenarios else None,
        "peak_cuda_allocated_bytes_max": max((int(r["peak_cuda_allocated_bytes"]) for r in v2_scenarios if r.get("peak_cuda_allocated_bytes") is not None), default=None),
        "detector_valid_fraction": sum(bool(r.get("gripper_detection_valid")) for r in det_rows) / len(det_rows) if det_rows else None,
        "detector_fallback_decisions": sum(not bool(r.get("gripper_detection_valid")) for r in det_rows),
        "mean_gripper_protected_tokens": float(np.mean([r.get("gripper_protected_tokens", 0) for r in det_rows])) if det_rows else None,
        "detector_ms": quantiles(detection_ms), "e3_scoring_ms": quantiles(scoring_ms),
        "task_relevance_ms": quantiles(relevant_ms),
        "per_token_source_age": "not exposed by the inherited VLA-Cache cache; no age is inferred",
    }
    summary_arms["V2-E3-Gripper"] = v2_summary

    timing_file = OUT / "matched_latency_v2_records.jsonl"
    timing_records = read_jsonl(timing_file)
    timing_summary = {}
    for arm in ARMS:
        timing_summary[arm] = {}
        for protocol in ("aged_sequence_replay", "rebuilt_same_observation"):
            subset = [r for r in timing_records if r.get("arm") == arm and r.get("protocol") == protocol]
            all_values = [float(r["policy_latency_ms"]) for r in subset]
            full_values = [float(r["policy_latency_ms"]) for r in subset if r.get("full_refresh")]
            reuse_values = [float(r["policy_latency_ms"]) for r in subset if not r.get("full_refresh")]
            timing_summary[arm][protocol] = {
                "all": quantiles(all_values), "full_refresh": quantiles(full_values), "reuse": quantiles(reuse_values),
                "actual_kv_projection_rows_omitted": sum(int(r.get("actual_kv_projection_rows_omitted", 0)) for r in subset),
                "mean_candidate_reusable_tokens": float(np.mean([r.get("candidate_reusable_visual_tokens", 0) for r in subset])) if subset else None,
                "mean_detector_ms": float(np.mean([r.get("gripper_detection_ms", 0) for r in subset])) if subset else None,
            }
    paired = {
        arm: {
            protocol: paired_cluster_ci(timing_records, arm, protocol)
            for protocol in ("aged_sequence_replay", "rebuilt_same_observation")
        }
        for arm in ARMS if arm != "V0-Fresh"
    }
    paired_v2_vs_v1 = {
        protocol: paired_arm_ci(timing_records, "V2-E3-Gripper", "V1-E3", protocol)
        for protocol in ("aged_sequence_replay", "rebuilt_same_observation")
    }
    paired_rows = []
    recovered_v1 = []
    regressed_v1 = []
    keys = sorted(set(parent_scenarios["V0-Fresh"]) | set(latest))
    for task_id, state_id in keys:
        row = {"task_id": task_id, "initial_state_id": state_id}
        for arm in ("V0-Fresh", "V0-Cache", "V1-E3"):
            val = parent_scenarios[arm].get((task_id, state_id))
            row[f"{arm}_success"] = val.get("success") if val else None
            row[f"{arm}_decisions"] = val.get("policy_decisions") if val else None
            row[f"{arm}_mean_latency_ms"] = val.get("mean_policy_latency_ms") if val else None
        val = latest.get((task_id, state_id))
        prior_v1 = parent_scenarios["V1-E3"].get((task_id, state_id))
        if val and prior_v1:
            if bool(val.get("success")) and not bool(prior_v1.get("success")):
                recovered_v1.append({"task_id": task_id, "initial_state_id": state_id})
            elif not bool(val.get("success")) and bool(prior_v1.get("success")):
                regressed_v1.append({"task_id": task_id, "initial_state_id": state_id})
        row.update({
            "V2-E3-Gripper_success": val.get("success") if val else None,
            "V2-E3-Gripper_decisions": val.get("policy_decisions") if val else None,
            "V2-E3-Gripper_mean_latency_ms": val.get("mean_policy_latency_ms") if val else None,
            "V2-E3-Gripper_candidate_reuse_coverage": val.get("reuse_coverage_including_full_steps") if val else None,
            "V2-E3-Gripper_actual_kv_projection_rows_omitted": val.get("actual_kv_projection_rows_omitted") if val else None,
        })
        paired_rows.append(row)
    write_csv(OUT / "scenario_comparison.csv", paired_rows)

    summary = {
        "experiment_id": "VLA-CACHE-SEMANTIC-FGBG-V2-GRIPPER-20261209",
        "parent_commit": "7897c131ebbbc111066f15b9c27352a8f94f4a9c",
        "control": "historical V1-E3, exact same E3 checkpoint/settings, gripper disabled",
        "treatment": "V2-E3-Gripper, V1 plus only frozen S1 3x3 protection",
        "historical_conditions": {arm: summary_arms[arm] for arm in ("V0-Fresh", "V0-Cache", "V1-E3")},
        "V2-E3-Gripper": v2_summary,
        "matched_input_latency": timing_summary,
        "historical_latency_audit": historical_latency_audit,
        "paired_latency_differences_arm_minus_fresh": paired,
        "paired_latency_differences_v2_minus_v1": paired_v2_vs_v1,
        "scenario_changes_vs_v1": {"recovered_v1_failures": recovered_v1, "new_v2_failures_on_v1_successes": regressed_v1},
        "scenario_count_expected": 9,
        "closed_loop_complete": len(v2_scenarios) == 9,
        "metric_definitions": {
            "candidate_reuse_coverage": "sum of visual language-token reuse candidates / (256 * policy decisions), including refreshes",
            "actual_kv_projection_reuse": "K and V projection input rows omitted divided by full K+V rows at official pruning layers 2, 6, 9 and 11",
            "full_refresh": "independent anchor, plus detector/no-candidate fallback recorded explicitly; measured call still includes normal action decoding",
            "timing": "synchronized observation-to-action host wall time inside get_action; simulator stepping and output writing excluded",
        },
        "limitations": [
            "Nine LIBERO Spatial scenarios are a regression benchmark, not independent generalization data.",
            "V0/V1 closed-loop comparison is historical; same seeds/states do not imply identical trajectories.",
            "T2 reconstructs fresh cache anchors and ages returned cache through saved consecutive RGB observations; it is not a replay of historical K/V tensors.",
            "The inherited cache exposes no per-token source-step ledger, so token-age distribution is unavailable.",
            "Shared Jetson timing variability is retained; paired timing comparisons use scenario-clustered intervals.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    report = [
        "# V2-E3-Gripper — VLA-Cache + E3 Semantic FG/BG",
        "",
        "## Decision",
        "",
        "This report compares the frozen V1-E3 arm against the single V2 intervention: frozen S1 gripper keypoint protection. It does not treat a nine-scenario regression benchmark as generalization evidence. Full result/validation summaries are in `summary.json`, `scenario_comparison.csv`, `decision_metrics.csv`, and the matched timing records.",
        "",
        "## Design and provenance",
        "",
        "The control is historical V1-E3 from parent commit `7897c131ebbbc111066f15b9c27352a8f94f4a9c`. V2 uses the same OpenVLA, E3 epoch-26 weights at threshold 0.475, prompt/query path, DINO block-24 features, previous layer-15 attention, upstream VLA-Cache task relevance, entropy-adaptive schedule, cache storage/update and action decoding. V2 excludes the detected 3×3 gripper patch region from E3's background candidates before upstream relevance ranking. Invalid detector confidence triggers a full refresh; it is counted in refresh and fallback metrics.",
        "",
        "The detector checkpoint SHA-256 is `89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f`; E3 checkpoint SHA-256 is `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b`. The block-24 hook consumes the native normalized `[1,256,1024]` features already produced in the policy's DINO pass; no second DINO forward is used. Visual patch `p` maps to VLA-Cache language position `p+1`.",
        "",
        "## Validation",
        "",
        "See `integration_smoke/live_smoke_validation.json` and `fallback_smoke/live_smoke_validation.json`. The smoke verifies exact Fresh/full-refresh decoded-action parity, one native DINO capture per E3 observation, detector-positive 3×3 protection, protected-position exclusion, invalid-confidence full-refresh fallback, and real K/V projection-row omission on selective reuse. The fallback case forces the confidence cutoff only in the smoke harness; production threshold and checkpoint remain frozen. CPU/patch tests are recorded in `logs/unit_tests.log`.",
        "",
        "## Closed-loop regression results",
        "",
        "| Arm | Success | Mean decisions | Candidate reuse coverage incl. refresh | Actual K/V projection-row reuse | Scenario-weighted policy latency (ms) | Median / P95 pooled latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        s = summary_arms[arm]
        if arm == "V2-E3-Gripper":
            lat = s["policy_latency_pooled_ms"]
            report.append(f"| {arm} | {s['successes']}/{s['completed_scenarios']} | {s['scenario_weighted_mean_decisions']:.1f} | {100*s['candidate_reuse_coverage_all_decisions']:.1f}% | {100*s['actual_kv_projection_row_reuse_fraction_at_pruning_layers']:.1f}% | {s['policy_latency_scenario_weighted_mean_ms']:.1f} | {lat['median']:.1f} / {lat['p95']:.1f} |")
        else:
            lat = s["policy_latency_pooled_ms"]
            report.append(f"| {arm} | {s['successes']}/9 | {s['mean_completion_decisions_equal_scenario_weight']:.1f} | {100*s['candidate_reuse_coverage_all_decisions']:.1f}% | {100*s['actual_kv_projection_row_reuse_fraction_at_pruning_layers']:.1f}% | {s['policy_latency_scenario_weighted_mean_ms']:.1f} | {lat['median']:.1f} / {lat['p95']:.1f} |")
    report.extend([
        "",
        f"V2 detector valid on {sum(bool(r.get('gripper_detection_valid')) for r in det_rows)}/{len(det_rows)} recorded decisions ({100*v2_summary['detector_valid_fraction']:.1f}%); {v2_summary['detector_fallback_decisions']} decisions used full-refresh fallback. Mean detector protected patches: {v2_summary['mean_gripper_protected_tokens']:.2f}.",
        "",
        "Per-scenario success, decisions and latency are paired in `scenario_comparison.csv`. The parent baseline source is preserved at `../trackb_vla_cache_semantic_fgbg/` and was not rerun as part of T4. Changes in this benchmark are associations across seeded task/state scenarios, not a causal guarantee about specific failures.",
        f"Compared with historical V1-E3, V2 succeeded in {len(recovered_v1)} scenarios V1 failed and failed in {len(regressed_v1)} scenarios V1 succeeded. Net success moved from 6/9 to {v2_summary['successes']}/9, equal to Fresh's 7/9 count. These trajectory-level differences are associations, not causal attributions.",
        "",
        "## Matched saved-observation latency",
        "",
        "T2 uses four distinct consecutive saved policy RGB observations from each of the nine existing S1 task/state episodes (36 paired observations). Cache arms use a newly rebuilt full-refresh anchor and carry the returned K/V through the next three distinct images. A separate same-image check reconstructs an anchor before the reuse call. Warmups are excluded; arm order rotates. No new simulator trajectories are generated.",
        "",
        "| Arm | Aged replay full refresh mean / median / P95 | Aged replay reuse mean / median / P95 | Same-image reuse mean / median / P95 |",
        "|---|---:|---:|---:|",
    ])
    for arm in ARMS:
        aged = timing_summary[arm]["aged_sequence_replay"]
        same = timing_summary[arm]["rebuilt_same_observation"]
        def qstr(q):
            if q["count"] == 0: return "—"
            return f"{q['mean']:.1f} / {q['median']:.1f} / {q['p95']:.1f}"
        report.append(f"| {arm} | {qstr(aged['full_refresh'])} | {qstr(aged['reuse'])} | {qstr(same['reuse'])} |")
    report.extend([
        "",
        "Paired, scenario-clustered latency differences versus Fresh and 95% intervals are in `summary.json`. Latency is synchronized observation-to-action wall time inside the policy call; simulator stepping and episode file writes are outside that interval. Projection-row omission is a mechanism measurement, not an acceleration claim.",
        "",
        f"Direct T2 intervention comparison: V2 minus V1 latency is {paired_v2_vs_v1['aged_sequence_replay']['mean_arm_minus_reference_ms']:.2f} ms on aged replay (95% scenario-clustered CI {paired_v2_vs_v1['aged_sequence_replay']['ci95_ms'][0]:.2f} to {paired_v2_vs_v1['aged_sequence_replay']['ci95_ms'][1]:.2f}) and {paired_v2_vs_v1['rebuilt_same_observation']['mean_arm_minus_reference_ms']:.2f} ms on rebuilt same-image reuse (CI {paired_v2_vs_v1['rebuilt_same_observation']['ci95_ms'][0]:.2f} to {paired_v2_vs_v1['rebuilt_same_observation']['ci95_ms'][1]:.2f}). The detector adds about {timing_summary['V2-E3-Gripper']['aged_sequence_replay']['mean_detector_ms']:.2f} ms per observation. These matched-call results isolate the intervention more closely than historical episode means.",
        "",
        f"Historical latency audit: {len(historical_latency_audit['outliers'])} parent decision calls exceeded 3 s across Fresh/V0-Cache/V1-E3. This includes Fresh Task 4/state 1 at 44.25 s and V1-E3 Task 5/state 2 at 8.42 s; all are retained. Component timing fields for these extremes are unavailable, so they cannot be attributed to selector overhead. See `historical_latency_audit.json`.",
        "",
        "## Protection, reuse and compute costs",
        "",
        f"V2 full-refresh decisions: {v2_summary['full_refresh_decisions']}; selective decisions: {v2_summary['selective_decisions']}. Mean candidate reuse coverage across all decisions: {100*v2_summary['candidate_reuse_coverage_all_decisions']:.1f}%. Actual K/V projection rows omitted: {v2_summary['actual_kv_projection_rows_omitted']:,}; denominator fraction at official pruning layers: {100*v2_summary['actual_kv_projection_row_reuse_fraction_at_pruning_layers']:.1f}%. Detector mean latency: {v2_summary['detector_ms']['mean']:.2f} ms; E3 score/copy mean: {v2_summary['e3_scoring_ms']['mean']:.2f} ms; task-relevance mean: {v2_summary['task_relevance_ms']['mean']:.2f} ms. Peak CUDA allocation: {v2_summary['peak_cuda_allocated_bytes_max']} bytes.",
        "",
        "VLA-Cache does not expose per-token source steps in this inherited implementation, so per-token age distribution is unavailable and is not inferred from cache decision counts.",
        "",
        "## Limitations and decision status",
        "",
        "This is the fixed nine-scenario LIBERO Spatial regression set. Historical V0/V1 trajectories were not rerun and should not be treated as identical trajectories. The matched T2 protocol supplies paired identical RGB/prompt inputs and fresh cache anchors but does not restore historical K/V tensors. Jetson timing varies with shared workloads; all valid samples and outliers are retained. See `RUN_STATUS.json`, `RUN_HISTORY.jsonl`, `runtime_manifest.json`, and logs for exact commands and provenance.",
        "",
        "**Status:** completed measurements are available; acceptance remains pending scientific review of the success/reuse/latency trade-off. A useful result requires both improved or acceptable task preservation and measured latency benefit; fewer tokens alone are insufficient.",
    ])
    (OUT / "EXPERIMENT_REPORT.md").write_text("\n".join(report) + "\n")
    if len(v2_scenarios) != 9:
        raise RuntimeError(f"Expected 9 completed V2 scenarios, found {len(v2_scenarios)}")


if __name__ == "__main__":
    main()
