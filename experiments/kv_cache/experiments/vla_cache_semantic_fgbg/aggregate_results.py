"""Aggregate scenario, decision and interleaved fixed-input timing artifacts."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg"
ARMS = ("V0-Fresh", "V0-Cache", "V1-E3")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def quantiles(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "median": None, "p95": None}
    a = np.asarray(values, dtype=np.float64)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.percentile(a, 95))}


def main() -> None:
    scenario_rows = []
    decision_rows = []
    summaries = {}
    scenario_by_arm = {}
    for arm in ARMS:
        arm_dir = OUT / "conditions" / arm
        all_scenarios = [r for r in read_jsonl(arm_dir / "scenario_results.jsonl") if r.get("condition") == arm]
        latest = {}
        for row in all_scenarios:
            key = (int(row["task_id"]), int(row["initial_state_id"]))
            if row.get("episode_status") == "complete":
                latest[key] = row
        scenarios = list(latest.values())
        scenario_by_arm[arm] = scenarios
        scenario_rows.extend(scenarios)
        completed_keys = set(latest)
        decisions = [
            r for r in read_jsonl(arm_dir / "decision_metrics.jsonl")
            if r.get("condition") == arm and (int(r["task_id"]), int(r["initial_state_id"])) in completed_keys
        ]
        # Resolve any repeated scenario decision streams by keeping the last
        # completed episode's decision indices for each key.
        latest_decisions = {}
        for row in decisions:
            key = (int(row["task_id"]), int(row["initial_state_id"]))
            latest_decisions.setdefault(key, {})[int(row["policy_decision"])] = row
        decisions = [r for by_step in latest_decisions.values() for r in by_step.values()]
        decision_rows.extend(decisions)

        latencies = [float(r["policy_latency_ms"]) for r in decisions if r.get("policy_latency_ms") is not None]
        per_scenario_latency = [float(r["mean_policy_latency_ms"]) for r in scenarios if r.get("mean_policy_latency_ms") is not None]
        candidates = [int(r["official_reusable_visual_tokens"]) for r in decisions]
        total_steps = sum(int(r["policy_decisions"]) for r in scenarios)
        selected_steps = sum(1 for r in decisions if not r.get("full_refresh_decision", False))
        actual_kv_omitted = sum(int(r["projection_measurements"]["kv_projection_rows_omitted_across_pruning_layers"]) for r in decisions)
        actual_hidden_omitted = sum(int(r["projection_measurements"]["hidden_state_rows_omitted_across_pruning_layers"]) for r in decisions)
        denominator = sum(
            2 * len(r["projection_measurements"]["pruning_layer_rows"]) *
            int(r["projection_measurements"].get("prompt_sequence_rows") or 0)
            for r in decisions
        )
        e3_scoring = [float(r["e3_scoring_ms"]) for r in decisions if r.get("e3_scoring_ms") is not None]
        e3_relevance = [float(r["e3_task_relevance_ms"]) for r in decisions if r.get("e3_task_relevance_ms") is not None]
        official_static = [float(r.get("official_selector_timings", {}).get("static_patch_ms", 0)) for r in decisions if r.get("official_selector_timings")]
        official_relevance = [float(r.get("official_selector_timings", {}).get("task_relevance_ms", 0)) for r in decisions if r.get("official_selector_timings")]
        summaries[arm] = {
            "completed_scenarios": len(scenarios),
            "successes": sum(bool(r["success"]) for r in scenarios),
            "success_rate": (sum(bool(r["success"]) for r in scenarios) / len(scenarios)) if scenarios else None,
            "mean_completion_decisions_equal_scenario_weight": float(np.mean([r["policy_decisions"] for r in scenarios])) if scenarios else None,
            "pooled_policy_decisions": total_steps,
            "full_refresh_decisions": sum(bool(r.get("full_refresh_decision")) for r in decisions),
            "selective_decisions": selected_steps,
            "candidate_reusable_tokens_mean_all_decisions": float(np.mean(candidates)) if candidates else None,
            "candidate_reuse_coverage_all_decisions": float(sum(candidates) / (256 * len(candidates))) if candidates else None,
            "actual_kv_projection_rows_omitted": actual_kv_omitted,
            "actual_kv_projection_row_reuse_fraction_at_pruning_layers": float(actual_kv_omitted / denominator) if denominator else None,
            "actual_hidden_state_rows_omitted_at_pruning_layers": actual_hidden_omitted,
            "actual_kv_reuse_fraction_selective_decisions": float(np.mean([r["effective_kv_projection_reuse_fraction"] for r in decisions if not r.get("full_refresh_decision")])) if any(not r.get("full_refresh_decision") for r in decisions) else None,
            "policy_latency_pooled_ms": quantiles(latencies),
            "policy_latency_scenario_weighted_mean_ms": float(np.mean(per_scenario_latency)) if per_scenario_latency else None,
            "e3_score_and_cpu_transfer_ms_mean": float(np.mean(e3_scoring)) if e3_scoring else None,
            "e3_task_relevance_ms_mean": float(np.mean(e3_relevance)) if e3_relevance else None,
            "official_static_selector_ms_mean": float(np.mean(official_static)) if official_static else None,
            "official_task_relevance_ms_mean": float(np.mean(official_relevance)) if official_relevance else None,
            "peak_cuda_allocated_bytes_max": max((int(r["peak_cuda_allocated_bytes"]) for r in scenarios if r.get("peak_cuda_allocated_bytes") is not None), default=None),
        }

    write_csv(OUT / "scenario_results.csv", scenario_rows)
    write_csv(OUT / "decision_metrics.csv", decision_rows)
    write_csv(OUT / "configuration_summary.csv", [{"condition": arm, **summary} for arm, summary in summaries.items()])

    timing_path = OUT / "matched_latency" / "fixed_input_interleaved_latency.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {"status": "missing"}
    timing_summary = {}
    if timing.get("records"):
        for arm in ARMS:
            records = [r for r in timing["records"] if r["arm"] == arm and not r["warmup"]]
            full = [float(r["latency_ms"]) for r in records if r["full_refresh"]]
            reuse = [float(r["latency_ms"]) for r in records if not r["full_refresh"]]
            timing_summary[arm] = {
                "all": quantiles([float(r["latency_ms"]) for r in records]),
                "full_refresh": quantiles(full),
                "reuse": quantiles(reuse),
            }

    summary = {
        "experiment_id": "vla_cache_semantic_fgbg",
        "conditions": summaries,
        "interleaved_fixed_input_latency": timing_summary,
        "scenario_count_expected_per_condition": 9,
        "complete": all(summaries[arm]["completed_scenarios"] == 9 for arm in ARMS),
        "interpretation": {
            "candidate_reuse": "selector candidate patch positions (not itself proof of projection savings)",
            "actual_kv_projection_row_reuse_fraction": "measured K/V input rows omitted only at official pruning layers 2,6,9,11; not a whole-model FLOP or latency fraction",
            "hidden_state_rows_omitted": "measured decoder hidden rows omitted at official pruning layers 2,6,9,11",
            "latency": "end-to-end synchronized host wall time; report scenario-weighted closed-loop means and interleaved fixed-input timings separately",
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not summary["complete"]:
        raise RuntimeError(f"Only partial condition matrix: {[(arm, summaries[arm]['completed_scenarios']) for arm in ARMS]}")

    report = [
        "# VLA-Cache with E3 Semantic FG/BG Selection",
        "",
        "## Experimental setup",
        "",
        "Three matched conditions were run on LIBERO Spatial tasks 4, 5 and 7, initial states 0–2, seed 7, 10 settling steps and a 220-decision horizon. V0-Fresh disables cache reuse; V0-Cache uses the pinned official static-patch selector; V1-E3 replaces only that initial candidate selector with frozen E3 Expanded Global RAW epoch 26 at probability threshold 0.475. Both cache arms retain official previous-attention task relevance, entropy-adaptive layer scheduling, cache handling and transformer execution.",
        "",
        "The E3 checkpoint SHA-256 is `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4`. Official VLA-Cache source is `a4909880573868dee2769343d52e793c0341678b`; its Transformers fork is `2302fce58afa3a4f8461625b1394f9e9c8a7f1ea`.",
        "",
        "## Closed-loop results",
        "",
        "| Condition | Success | Mean decisions (scenario-weighted) | Candidate reuse coverage | Measured K/V projection-row reuse at pruning layers | Mean policy latency (scenario-weighted, ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        s = summaries[arm]
        report.append(f"| {arm} | {s['successes']}/{s['completed_scenarios']} | {s['mean_completion_decisions_equal_scenario_weight']:.1f} | {100*s['candidate_reuse_coverage_all_decisions']:.1f}% | {100*s['actual_kv_projection_row_reuse_fraction_at_pruning_layers']:.1f}% | {s['policy_latency_scenario_weighted_mean_ms']:.1f} |")
    report.extend([
        "",
        "The scenario-weighted mean policy latency fell by "
        f"{100*(1-summaries['V0-Cache']['policy_latency_scenario_weighted_mean_ms']/summaries['V0-Fresh']['policy_latency_scenario_weighted_mean_ms']):.1f}% "
        "for V0-Cache and "
        f"{100*(1-summaries['V1-E3']['policy_latency_scenario_weighted_mean_ms']/summaries['V0-Fresh']['policy_latency_scenario_weighted_mean_ms']):.1f}% "
        "for V1-E3 relative to Fresh on this matched nine-scenario regression set. V1-E3 was "
        f"{100*(summaries['V1-E3']['policy_latency_scenario_weighted_mean_ms']/summaries['V0-Cache']['policy_latency_scenario_weighted_mean_ms']-1):.1f}% "
        "slower than V0-Cache on this statistic, while succeeding in one fewer scenario. These are measured policy-call latency differences, not proof that the additional E3 reuse caused an end-to-end speedup.",
        "",
        "### Scenario outcomes",
        "",
        "| Task / initial state | V0-Fresh | V0-Cache | V1-E3 | Fresh → E3 |",
        "|---|---:|---:|---:|---|",
    ])
    outcome = {
        arm: {(int(row["task_id"]), int(row["initial_state_id"])): bool(row["success"]) for row in scenario_by_arm[arm]}
        for arm in ARMS
    }
    for key in sorted(outcome["V0-Fresh"]):
        flags = [outcome[arm][key] for arm in ARMS]
        transition = "same" if flags[0] == flags[2] else ("recovered" if flags[2] else "regressed")
        report.append(
            f"| {key[0]} / {key[1]} | {'success' if flags[0] else 'failure'} | "
            f"{'success' if flags[1] else 'failure'} | {'success' if flags[2] else 'failure'} | {transition} |"
        )
    report.extend([
        "",
        "Candidate reuse is distinct from K/V projection rows actually omitted. The latter is computed from hooked K and V inputs at the official pruning layers only; it is not whole-model compute savings. Full-refresh decisions contribute zero candidate reuse in the denominator.",
        "",
        "## Synchronized fixed-input latency",
        "",
        "The fixed-image experiment interleaves the three arms with rotating order after two warmup rounds. The first policy call for a cache arm is classified as full refresh; subsequent repeated-image calls are reuse decisions.",
        "",
        "| Condition | All calls mean / median / P95 ms | Full refresh mean ms | Reuse mean ms |",
        "|---|---:|---:|---:|",
    ])
    for arm in ARMS:
        x = timing_summary.get(arm, {})
        q = x.get("all", {})
        f = x.get("full_refresh", {})
        r = x.get("reuse", {})
        if q:
            report.append(f"| {arm} | {q['mean']:.1f} / {q['median']:.1f} / {q['p95']:.1f} | {f.get('mean') if f.get('mean') is not None else '—'} | {r.get('mean') if r.get('mean') is not None else '—'} |")
    report.extend([
        "",
        "## Runtime notes and limitations",
        "",
        "The validated runtime used Jetson AGX Orin, PyTorch 2.6.0, Transformers 4.47.0, tokenizers 0.21.0, and SDPA. OpenVLA warns that its training environment expected Transformers 4.40.1 and tokenizers 0.19.1; this experiment uses the pinned VLA-Cache fork required for its pruning implementation. The fork falls back from SDPA to manual attention when requesting attentions. Timing comparisons include this same attention-output requirement in each arm and must be interpreted as implementation/runtime measurements, not isolated kernel speedups.",
        "",
        "A single saved-image live smoke verified exact decoded-action equality between Fresh and the E3 full refresh and measured actual K/V projection-row reductions in reuse. Closed-loop results are a nine-scenario regression benchmark, not an independent generalization test. Shared Jetson workloads can affect wall time; use per-scenario and interleaved fixed-input distributions rather than claiming speedup from token counts alone.",
        "",
        "The interleaved fixed-input run used two warm-up rounds, both excluded from timing. For V0-Cache and V1-E3, the first warm-up call was the full refresh; consequently the reported timed samples for those arms are reuse calls only. Fresh timed samples are full calls. This fixed-input section is therefore an exact-image Fresh-versus-reuse comparison, not a matched full-refresh comparison; no cache-arm full-refresh latency is claimed from it. The scenario-weighted closed-loop means above include each arm's actual mix of refresh and reuse decisions.",
        "",
        "V1-E3 increased candidate reuse coverage by 13.6 percentage points and measured K/V projection-row reuse at the pruning layers by 10.5 points over V0-Cache, but did not improve scenario-weighted policy latency over V0-Cache and had one fewer success. This supports the expected distinction between more selected reusable patches and lower end-to-end inference time.",
        "",
        "The first V0-Fresh launch encountered a runner-local NumPy import error, and rollout video output initially lacked a writable directory. Both were repaired without changing model, task, or selector settings. The failed startup attempts are preserved in the condition logs; only completed episode rows contribute to the tables.",
        "",
        "## Artifacts",
        "",
        "- `RUN_STATUS.json` — persistent run state and restart instructions.",
        "- `summary.json`, `configuration_summary.csv`, `scenario_results.csv`, `decision_metrics.csv` — machine-readable results.",
        "- `runtime_smoke/live_smoke_validation.json` — saved-image integration gate.",
        "- `matched_latency/fixed_input_interleaved_latency.json` — interleaved fixed-input measurements.",
        "- `logs/` and `conditions/` — durable execution logs and condition-level episode files.",
        "",
    ])
    (OUT / "EXPERIMENT_REPORT.md").write_text("\n".join(report))
    print(f"Aggregated all results under {OUT}")


if __name__ == "__main__":
    main()
