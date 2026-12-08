#!/usr/bin/env python3
"""Generate evidence-linked A/B/C/D and master reports from saved artifacts.

This script performs no inference. It reads completed phase CSV/JSON outputs,
uses equal scenario weighting for policy comparisons, and refuses to mark a
phase complete when its source RUN_STATUS is incomplete.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
OUT = ROOT / "experiments/kv_cache/outputs/level1_level2_execution_optimization"
BASE = OUT
SOURCE = HERE.parent


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict) -> None:
    atomic_text(path, json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")


def atomic_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def number(row: dict, key: str, default=None):
    try:
        value = float(row[key])
        return value if math.isfinite(value) else default
    except (KeyError, TypeError, ValueError):
        return default


def truth(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def avg(values):
    values = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return statistics.mean(values) if values else None


def pct(value, digits=2):
    return "—" if value is None else f"{100*float(value):.{digits}f}%"


def ms(value, digits=1):
    return "—" if value is None else f"{float(value):,.{digits}f} ms"


def numeric(value, digits=6):
    return "—" if value is None else f"{float(value):.{digits}g}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def scenario_bootstrap_ci(pairs: list[tuple[str, float]], *, seed=7321, rounds=5000):
    """Percentile CI resampling whole LIBERO task/state scenario clusters."""
    import random
    grouped = {}
    for scenario, value in pairs:
        grouped.setdefault(scenario, []).append(float(value))
    keys = sorted(grouped)
    if len(keys) < 2:
        return None
    per_scenario = [statistics.mean(grouped[k]) for k in keys]
    rng = random.Random(seed)
    draws = []
    for _ in range(rounds):
        draws.append(statistics.mean(per_scenario[rng.randrange(len(keys))] for _ in keys))
    draws.sort()
    return [draws[int(.025 * (rounds - 1))], draws[int(.975 * (rounds - 1))]]


def make_a_report() -> dict:
    folder = OUT / "A_precision_followup"
    status = read_json(folder / "RUN_STATUS.json")
    if status.get("status") != "repeated_latency_complete" or int(status.get("completed_rows", 0)) != 432:
        raise RuntimeError(f"Phase A is not complete: {status}")
    rows = read_csv(folder / "repeated_latency_recheck.csv")
    if len(rows) != 432 or any(r.get("status") != "complete" for r in rows):
        raise RuntimeError(f"Expected 432 valid repeated A rows; found {len(rows)}")
    modes = sorted({r["mode"] for r in rows})
    report_rows = []
    summary = {"status": "complete", "rows": len(rows), "selected_observations": status.get("selected_observations"),
        "repeats_per_observation_mode": 3, "modes": {}}
    mode_sample = {}
    for mode in modes:
        subset = [r for r in rows if r["mode"] == mode and truth(r.get("warmup_excluded"))]
        grouped = {}
        for r in subset:
            grouped.setdefault(r["sample_id"], []).append(r)
        lat = {k: avg([number(r, "selective_latency_ms") for r in v]) for k, v in grouped.items()}
        fresh = {k: avg([number(r, "fresh_source_latency_ms") for r in v]) for k, v in grouped.items()}
        paired = [(k, lat[k] - fresh[k]) for k in sorted(set(lat) & set(fresh)) if lat[k] is not None and fresh[k] is not None]
        lat_values = list(lat.values())
        exact_values = [truth(r.get("exact_actions_vs_fresh")) for r in subset]
        logit_values = [number(r, "prefill_logit_mae_vs_fresh") for r in subset]
        js_values = [number(r, "first_action_js_vs_fresh") for r in subset]
        policy_values = [number(r, "policy_action_max_abs_vs_fresh") for r in subset]
        deltas = [x[1] for x in paired]
        ci = scenario_bootstrap_ci([(k.split("/")[0] + "/" + k.split("/")[1] + "/" + k.split("/")[2], d)
                                    for k, d in paired])
        mode_sample[mode] = {"observation_latency_ms": lat, "paired_delta_ms": paired}
        row = {"mode": mode, "observations": len(grouped), "measurements": len(subset),
            "mean_selective_ms_equal_observation": avg(lat_values),
            "median_selective_ms_equal_observation": statistics.median(lat_values) if lat_values else None,
            "p95_selective_ms_equal_observation": (sorted(lat_values)[int(.95*(len(lat_values)-1))] if lat_values else None),
            "mean_fresh_source_ms_equal_observation": avg([fresh[k] for k in fresh]),
            "mean_paired_delta_vs_fresh_ms": avg(deltas),
            "paired_delta_scenario_bootstrap_95ci_low_ms": ci[0] if ci else None,
            "paired_delta_scenario_bootstrap_95ci_high_ms": ci[1] if ci else None,
            "per_decision_exact_action_fraction": avg(exact_values),
            "mean_prefill_logit_mae": avg(logit_values), "mean_first_action_js": avg(js_values),
            "mean_policy_action_max_abs": avg(policy_values),
            "faster_than_fresh_fraction": avg([d < 0 for d in deltas])}
        report_rows.append(row); summary["modes"][mode] = row
    atomic_csv(folder / "phase_a_repeated_latency_summary.csv", report_rows)
    base = next((r for r in report_rows if "A0" in r["mode"] or "bf16" in r["mode"].lower()), None)
    if base is None and report_rows: base = report_rows[0]
    summary["decision"] = "retain BF16 policy precision unless complete paired evidence shows a material, reproducible accuracy benefit within acceptable runtime/memory"
    summary["baseline_mode"] = base["mode"] if base else None
    aged = read_csv(folder / "aged_cache_divergent_cases.csv")
    summary["aged_cache_diagnostic_rows"] = len(aged)
    aged_summary = []
    for mode in sorted({r.get("mode", "") for r in aged}):
        group = [r for r in aged if r.get("mode") == mode]
        aged_summary.append({
            "mode": mode,
            "cases": len(group),
            "source_map_match_fraction": avg([truth(r.get("reconstructed_source_step_map_matches_saved_artifact")) for r in group]),
            "mean_source_age_before_target": avg([number(r, "source_age_mean_before_target") for r in group]),
            "mean_max_source_age_before_target": avg([number(r, "source_age_max_before_target") for r in group]),
            "mean_fresh_source_ms": avg([number(r, "fresh_source_latency_ms") for r in group]),
            "mean_selective_ms": avg([number(r, "selective_policy_call_latency_ms") for r in group]),
            "mean_paired_delta_ms": avg([
                number(r, "selective_policy_call_latency_ms") - number(r, "fresh_source_latency_ms")
                for r in group
                if number(r, "selective_policy_call_latency_ms") is not None and number(r, "fresh_source_latency_ms") is not None
            ]),
            "exact_action_fraction": avg([truth(r.get("exact_actions_vs_fresh")) for r in group]),
            "mean_prefill_logit_mae": avg([number(r, "prefill_logit_mae_vs_fresh") for r in group]),
            "mean_first_action_js": avg([number(r, "first_action_js_vs_fresh") for r in group]),
            "mean_policy_action_max_abs": avg([number(r, "policy_action_max_abs_vs_fresh") for r in group]),
        })
    atomic_csv(folder / "aged_cache_summary.csv", aged_summary)
    summary["aged_cache_modes"] = aged_summary
    summary["limitations"] = ["36 previously saved observations, repeated three times; not a new task-level holdout.",
        "Single policy runtime/device condition; report speed distributions rather than claiming end-to-end acceleration.",
        "Exact action field is same-observation per-decision agreement, not an entire autoregressive episode sequence.",
        "Aged-cache results use eight previously divergent saved observations with four precision modes; they are a targeted diagnostic, not a representative holdout."]
    atomic_json(folder / "phase_a_summary.json", summary)
    lines=["# Phase A — Numerical Precision Follow-up", "",
        "## Design", "",
        "Four predeclared execution modes were compared on the same 36 saved observations. Each observation/mode was measured three times in randomized order after one excluded warm-up call. This is a bounded numerical and latency follow-up, not a new closed-loop policy benchmark.", "",
        "## Results", "",
        "| Mode | Mean selective latency | Paired Δ vs fresh (95% scenario CI) | Per-decision exact action agreement | Logit MAE | First-token JS |", "|---|---:|---:|---:|---:|---:|"]
    for r in report_rows:
        ci=(f"[{r['paired_delta_scenario_bootstrap_95ci_low_ms']:.1f}, {r['paired_delta_scenario_bootstrap_95ci_high_ms']:.1f}]" if r["paired_delta_scenario_bootstrap_95ci_low_ms"] is not None else "—")
        lines.append(f"| {r['mode']} | {ms(r['mean_selective_ms_equal_observation'])} | {ms(r['mean_paired_delta_vs_fresh_ms'])} ({ci}) | {pct(r['per_decision_exact_action_fraction'])} | {r['mean_prefill_logit_mae']:.5f} | {r['mean_first_action_js']:.5f} |")
    lines += ["", "The paired latency difference is selective execution minus the contemporaneous fresh-source call on each saved input. A negative value means faster for that observation. The interval resamples nine task/state clusters, not individual repeats.", "",
        "## Aged-cache cases", "", f"The saved aged-cache diagnostic contains {len(aged)} mode-case rows across {len({r.get('sample_id') for r in aged})} previously divergent observations. These are reported separately from same-observation measurements.", "",
        "| Mode | Cases | Mean source age | Exact action agreement | Logit MAE | First-token JS | Selective latency | Δ vs fresh |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in aged_summary:
        lines.append(f"| {r['mode']} | {r['cases']} | {numeric(r['mean_source_age_before_target'])} | {pct(r['exact_action_fraction'])} | {numeric(r['mean_prefill_logit_mae'])} | {numeric(r['mean_first_action_js'])} | {ms(r['mean_selective_ms'])} | {ms(r['mean_paired_delta_ms'])} |")
    lines += ["", "These aged-cache measurements preserve their source-step maps and compare selective inference against Fresh on the same target observations. They diagnose drift/numerical divergence; they do not estimate general task-level accuracy.", "",
        "## Decision", "", "No precision mode is selected from latency alone. BF16 remains the policy runtime reference unless the measured accuracy/runtime trade-off supports a change. This experiment does not modify model weights.", "",
        "## Artifacts", "", "- `repeated_latency_recheck.csv` — raw repeated measurements.", "- `phase_a_repeated_latency_summary.csv` — per-mode repeated-measurement summary.", "- `aged_cache_divergent_cases.csv` — raw aged-cache cases.", "- `aged_cache_summary.csv` — compact aged-cache summary by precision mode.", "- `preflight_validation.json` — source and shape checks.", ""]
    atomic_text(folder / "PRECISION_FOLLOWUP_REPORT.md", "\n".join(lines))
    return summary


def read_episode_summary(path: Path, *, arm_key="arm") -> list[dict]:
    rows=read_csv(path)
    if not rows: return []
    result=[]
    for arm in sorted({r[arm_key] for r in rows}):
        group=[r for r in rows if r[arm_key]==arm]
        result.append({"configuration":arm,"episodes":len(group),"successes":sum(truth(r["success"]) for r in group),
            "mean_steps_equal_scenario":avg([number(r,"steps") for r in group]),
            "mean_latency_ms_equal_scenario":avg([number(r,"mean_policy_latency_ms") for r in group]),
            "median_scenario_latency_ms":statistics.median([number(r,"mean_policy_latency_ms") for r in group if number(r,"mean_policy_latency_ms") is not None]) if group else None,
            "reuse_coverage_all_decisions_equal_scenario":avg([number(r,"mean_reuse_coverage") for r in group]),
            "reuse_coverage_selective_only_equal_scenario":avg([number(r,"mean_reuse_selective_only") for r in group]),
            "k_projection_rows_skipped":sum(int(number(r,"k_rows_skipped",0) or 0) for r in group),
            "v_projection_rows_skipped":sum(int(number(r,"v_rows_skipped",0) or 0) for r in group),
            "failure_scenarios":[f"task{r['task_id']}/state{r['state_id']}" for r in group if not truth(r["success"])],
            "source":"contemporary B closed-loop matrix"})
    return result


def make_b_report() -> tuple[dict, list[dict]]:
    folder=OUT/"B_level1_true_inplace";status=read_json(folder/"RUN_STATUS.json")
    if status.get("status")!="complete" or int(status.get("completed_episodes",0))!=36:
        raise RuntimeError(f"Phase B is not complete: {status}")
    rows=read_episode_summary(folder/"closed_loop_results.csv")
    if len(rows)!=4 or any(r["episodes"]!=9 for r in rows):raise RuntimeError("B matrix must contain four arms x nine scenarios")
    raw=read_csv(folder/"closed_loop_results.csv")
    field_rows=[]
    for arm in sorted({r["arm"] for r in raw}):
        group=[r for r in raw if r["arm"]==arm]
        field_rows.append({"configuration":arm,"successes":sum(truth(r["success"]) for r in group),"episodes":len(group),
            "mean_steps_equal_scenario":avg([number(r,"steps") for r in group]),
            "mean_latency_ms_equal_scenario":avg([number(r,"mean_policy_latency_ms") for r in group]),
            "reuse_coverage_all_decisions_equal_scenario":avg([number(r,"mean_reuse_coverage") for r in group]),
            "reuse_coverage_selective_only_equal_scenario":avg([number(r,"mean_reuse_selective_only") for r in group]),
            "k_projection_rows_skipped":sum(int(number(r,"k_rows_skipped",0) or 0) for r in group),
            "v_projection_rows_skipped":sum(int(number(r,"v_rows_skipped",0) or 0) for r in group),
            "cache_capture_copy_bytes":sum(int(number(r,"cache_capture_copy_bytes",0) or 0) for r in group),
            "failure_scenarios":";".join(f"task{r['task_id']}/state{r['state_id']}" for r in group if not truth(r["success"]))})
    # Derive the required cache provenance and runtime summaries from the
    # saved per-decision records rather than inferring them from episode means.
    b3_dir=folder/"episodes/B3_S1_true_inplace"
    source_records=0;source_tokens=0;max_age=0;sum_age=0;fresh_source_mismatch=0
    reused_nonprior=0;bad_shape=0;skipped_k=0;skipped_v=0;cache_copy_bytes=0
    component_rows=[];memory_rows=[]
    per_episode_memory={}
    for arm in sorted({r["arm"] for r in raw}):
        decision_groups={"full_refresh":[],"selective_reuse":[]}
        component_values={mode:{k:[] for k in ("selection_ms","attention_capture_ms","attention_ranking_ms","rolling_cache_bookkeeping_ms")}
                          for mode in decision_groups}
        arm_episode_peak=[]
        for entry in [r for r in raw if r["arm"]==arm]:
            ep_path=folder/f"episodes/{arm}/task{entry['task_id']}_state{entry['state_id']}.json"
            episode=read_json(ep_path)
            records=episode.get("records",[]);extras=episode.get("source_extras",[])
            peak=max([int(number(x,"peak_gpu_memory_bytes",0) or 0) for x in records],default=0)
            arm_episode_peak.append(peak)
            if arm=="B3_S1_true_inplace":
                for rec in records:
                    source_records+=1
                    sources=rec.get("source_steps",[]);fresh_indices=rec.get("fresh_indices",[]);reused_indices=rec.get("reused_indices",[])
                    if len(sources)!=256:
                        bad_shape+=1
                        continue
                    step=int(rec.get("step",0));ages=[step-int(src) for src in sources]
                    source_tokens+=len(ages);sum_age+=sum(ages);max_age=max(max_age,max(ages,default=0))
                    if any(age<0 or age>4 for age in ages):
                        bad_shape+=1
                    fresh_source_mismatch+=sum(int(sources[int(i)])!=step for i in fresh_indices)
                    reused_nonprior+=sum(int(sources[int(i)])>=step for i in reused_indices)
                    skipped_k+=int(number(rec,"k_projection_rows_skipped",0) or 0)
                    skipped_v+=int(number(rec,"v_projection_rows_skipped",0) or 0)
                    cache_copy_bytes+=int(number(rec,"cache_capture_copy_bytes",0) or 0)
            for idx,rec in enumerate(records):
                mode="selective_reuse" if int(rec.get("actual_reused_tokens",0) or 0)>0 else "full_refresh"
                decision_groups[mode].append(float(rec.get("policy_latency_ms",0) or 0))
                extra=extras[idx] if idx<len(extras) and isinstance(extras[idx],dict) else {}
                for key in component_values[mode]:
                    val=number(extra,key)
                    if val is None:val=number(rec,key)
                    if val is not None:component_values[mode][key].append(val)
        memory_rows.append({"configuration":arm,"episodes":len(arm_episode_peak),
            "mean_episode_peak_gpu_bytes_equal_scenario":avg(arm_episode_peak),
            "max_episode_peak_gpu_bytes":max(arm_episode_peak,default=0)})
        for mode,values in decision_groups.items():
            if not values:continue
            component_rows.append({"configuration":arm,"decision_type":mode,"decisions":len(values),
                "mean_policy_latency_ms":avg(values),"median_policy_latency_ms":statistics.median(values),
                "p95_policy_latency_ms":sorted(values)[int(.95*(len(values)-1))],
                "mean_selection_ms":avg(component_values[mode]["selection_ms"]),
                "mean_attention_capture_ms":avg(component_values[mode]["attention_capture_ms"]),
                "mean_attention_ranking_ms":avg(component_values[mode]["attention_ranking_ms"]),
                "mean_rolling_cache_bookkeeping_ms":avg(component_values[mode]["rolling_cache_bookkeeping_ms"]),
                "component_means_scope":"available instrumented decisions by arm; not additive to end-to-end latency"})
    provenance={"status":"passed" if source_records>0 and not (fresh_source_mismatch or reused_nonprior or bad_shape) else "failed",
        "configuration":"B3_S1_true_inplace","episodes":9,"decisions":source_records,
        "tokens_checked":source_tokens,"source_step_map_length_per_decision":256,
        "fresh_rows_match_current_decision":fresh_source_mismatch==0,
        "reused_rows_have_prior_source":reused_nonprior==0,"negative_or_over_4_age_rows":bad_shape,
        "maximum_observed_age":max_age,"mean_token_age":(sum_age/source_tokens if source_tokens else None),
        "max_age_limit":4,"k_projection_rows_skipped":skipped_k,"v_projection_rows_skipped":skipped_v,
        "cache_capture_copy_bytes":cache_copy_bytes,
        "run_fingerprints":sorted({r.get("run_fingerprint") for r in raw if r.get("arm")=="B3_S1_true_inplace"})}
    atomic_json(folder/"rolling_cache_provenance_validation.json",provenance)
    smoke=read_json(folder/"live_smoke_validation.json")
    ownership={"status":"passed" if smoke.get("status")=="passed" and smoke.get("storage_signature_preserved") is True and cache_copy_bytes==0 and provenance["status"]=="passed" else "failed",
        "basis":"six-decision live CUDA smoke plus nine B3 closed-loop episode records",
        "smoke_status":smoke.get("status"),"inplace_transactions":smoke.get("inplace_transactions"),
        "storage_signature_preserved":smoke.get("storage_signature_preserved"),
        "observed_layers_per_selective_decision":smoke.get("recorded_cache_extras",[{}])[1].get("projection_layers_observed") if len(smoke.get("recorded_cache_extras",[]))>1 else None,
        "b3_closed_loop_cache_capture_copy_bytes":cache_copy_bytes,
        "inplace_selective_transaction_smoke_passed":any(x.get("inplace_transaction_summary",{}).get("kind")=="selective_in_place"
            for x in smoke.get("recorded_cache_extras",[]) if isinstance(x.get("inplace_transaction_summary"),dict)),
        "limitations":"Ownership evidence is scoped to the instrumented smoke and saved B3 runs; it does not by itself establish numerical equivalence or speedup."}
    atomic_json(folder/"cache_ownership_validation.json",ownership)
    atomic_csv(folder/"memory_comparison.csv",memory_rows)
    atomic_csv(folder/"runtime_component_profile.csv",component_rows)
    memory_by_arm={r["configuration"]:r for r in memory_rows}
    for row in field_rows:
        arm=row["configuration"]
        per_episode=[number(r,"mean_policy_latency_ms") for r in raw if r["arm"]==arm and number(r,"mean_policy_latency_ms") is not None]
        ordered=sorted(per_episode)
        row["p95_episode_mean_policy_latency_ms"]=(ordered[int(.95*(len(ordered)-1))] if ordered else None)
        row["mean_episode_peak_gpu_memory_bytes_equal_scenario"]=memory_by_arm.get(arm,{}).get("mean_episode_peak_gpu_bytes_equal_scenario")
        row["max_episode_peak_gpu_memory_bytes"]=memory_by_arm.get(arm,{}).get("max_episode_peak_gpu_bytes")
    latency_pairs=[]
    fresh_by={(int(r["task_id"]),int(r["state_id"])):r for r in raw if r["arm"]=="B0_Fresh"}
    for r in raw:
        if r["arm"]=="B0_Fresh":continue
        fresh=fresh_by[(int(r["task_id"]),int(r["state_id"]))]
        s=float(number(r,"mean_policy_latency_ms",0) or 0);f=float(number(fresh,"mean_policy_latency_ms",0) or 0)
        latency_pairs.append({"configuration":r["arm"],"task_id":r["task_id"],"state_id":r["state_id"],
            "selective_mean_policy_latency_ms":s,"fresh_scenario_mean_policy_latency_ms":f,
            "scenario_mean_delta_ms":s-f,"scenario_mean_delta_percent":(100*(s-f)/f if f else None),
            "selective_success":r["success"],"fresh_success":fresh["success"],
            "pairing_scope":"same task/state only; closed-loop trajectories and observations may diverge"})
    atomic_csv(folder/"paired_latency_benchmark.csv",latency_pairs)
    atomic_csv(folder/"configuration_summary.csv",field_rows)
    summary={"status":"complete","episodes":36,"arms":field_rows,
        "smoke_validation":read_json(folder/"live_smoke_validation.json"),
        "preflight_validation":read_json(folder/"preflight_validation.json"),
        "cache_ownership_validation":ownership,"rolling_cache_provenance_validation":provenance,
        "interpretation":"The nine LIBERO Spatial scenarios are an established regression benchmark; scenario outcomes are not identical trajectories across arms.",
        "latency_caveat":"Projection-row omission and cache-copy avoidance do not prove acceleration. Compare end-to-end wall-clock timings under matched runtime conditions."}
    atomic_json(folder/"phase_b_summary.json",summary)
    lines=["# Phase B — Level 1 True In-Place K/V Cache", "", "## Experimental matrix", "",
        "Each of four arms completed all nine established LIBERO Spatial regression scenarios (tasks 4/5/7 × states 0/1/2, seed 7, 10 settling actions, horizon 220). Means below give equal weight to each scenario.", "",
        "| Arm | Success | Mean steps | Actual reuse, all decisions | Reuse, selective decisions | Mean policy latency | K rows skipped | V rows skipped | Failures |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in field_rows:
        lines.append(f"| {r['configuration']} | {r['successes']}/{r['episodes']} | {r['mean_steps_equal_scenario']:.1f} | {pct(r['reuse_coverage_all_decisions_equal_scenario'])} | {pct(r['reuse_coverage_selective_only_equal_scenario'])} | {ms(r['mean_latency_ms_equal_scenario'])} | {r['k_projection_rows_skipped']:,} | {r['v_projection_rows_skipped']:,} | {r['failure_scenarios'] or 'None'} |")
    paired_summary=[]
    for arm in sorted({r["configuration"] for r in latency_pairs}):
        group=[r for r in latency_pairs if r["configuration"]==arm]
        paired_summary.append({"configuration":arm,"scenario_pairs":len(group),
            "mean_scenario_paired_delta_ms":avg([number(r,"scenario_mean_delta_ms") for r in group]),
            "faster_scenarios":sum(number(r,"scenario_mean_delta_ms",0)<0 for r in group)})
    lines += ["", "## Scenario-matched latency against Fresh", "",
        "Pairing is by task/state label, not identical observations: closed-loop trajectories can diverge. Treat this as a regression comparison rather than a controlled paired-observation timing test.", "",
        "| Arm | Scenario pairs | Mean scenario latency Δ vs Fresh | Scenarios faster than Fresh |", "|---|---:|---:|---:|"]
    for r in paired_summary:
        lines.append(f"| {r['configuration']} | {r['scenario_pairs']} | {ms(r['mean_scenario_paired_delta_ms'])} | {r['faster_scenarios']}/{r['scenario_pairs']} |")
    lines += ["", "## Interpretation", "", "True in-place updates were evaluated in live closed-loop episodes with the existing S1 selector and projection-row monitors. This is stronger evidence than replaying fixed masks, but arms can diverge after actions; these are scenario-matched regression outcomes, not identical trajectories.", "",
        "B3 eliminated measured full-cache capture copy bytes, but its equal-scenario mean policy latency remained above Fresh. Removing cache copies did not demonstrate net inference acceleration. Actual K/V projection-row skipping is a computation count, not itself a speedup claim. Component timings are not additive to end-to-end latency.", "",
        "## Validation and artifacts", "", "- `preflight_validation.json` — selector/checkpoint/spatial gates.", "- `live_smoke_validation.json` — six-step CUDA cache ownership and action-parity smoke.", "- `cache_ownership_validation.json` and `rolling_cache_provenance_validation.json` — derived structural checks over the live smoke and all B3 records.", "- `paired_latency_benchmark.csv` — same task/state means; trajectories may diverge.", "- `memory_comparison.csv` and `runtime_component_profile.csv` — measured episode memory and instrumented decision-component timings.", "- `closed_loop_results.csv` — all 36 episode summaries.", "- `episodes/` — local episode-level records; large diagnostic data remain local.", ""]
    atomic_text(folder/"LEVEL1_EXECUTION_REPORT.md","\n".join(lines))
    return summary,field_rows


def make_c_report() -> tuple[dict, list[dict]]:
    folder=OUT/"C_level2_hidden_state_skipping";status=read_json(folder/"RUN_STATUS.json")
    if status.get("status")!="complete" or int(status.get("completed_episodes",0))!=18:
        raise RuntimeError(f"Phase C is not complete: {status}")
    rows=read_csv(folder/"hidden_state_schedule_comparison.csv")
    schedules=sorted({r["schedule"] for r in rows})
    if len(rows)!=18 or set(schedules)!={"C1_cutoff6","C2_progressive"}:
        raise RuntimeError(f"Expected C1/C2 x nine episodes, got {len(rows)} rows / {schedules}")
    summaries=[]
    for schedule in schedules:
        group=[r for r in rows if r["schedule"]==schedule]
        summaries.append({"configuration":schedule,"episodes":len(group),"successes":sum(truth(r["success"]) for r in group),
            "mean_steps_equal_scenario":avg([number(r,"steps") for r in group]),
            "mean_latency_ms_equal_scenario":avg([number(r,"mean_policy_latency_ms") for r in group]),
            "p95_latency_ms_scenario":(sorted(number(r,"p95_policy_latency_ms") for r in group if number(r,"p95_policy_latency_ms") is not None)[int(.95*(len(group)-1))] if group else None),
            "reuse_coverage_all_decisions_equal_scenario":avg([number(r,"reuse_coverage_all_decisions") for r in group]),
            "reuse_coverage_selective_only_equal_scenario":avg([number(r,"reuse_coverage_selective_decisions") for r in group]),
            "hidden_query_reduction_mean":avg([number(r,"hidden_query_reduction_mean") for r in group]),
            "hidden_state_flop_reduction_mean_vs_c0":avg([number(r,"hidden_state_flop_reduction_mean_vs_c0") for r in group]),
            "total_matmul_flop_reduction_mean_vs_fresh":avg([number(r,"total_matmul_flop_reduction_mean_vs_fresh") for r in group]),
            "k_projection_rows_skipped":sum(int(number(r,"k_projection_rows_skipped",0) or 0) for r in group),
            "v_projection_rows_skipped":sum(int(number(r,"v_projection_rows_skipped",0) or 0) for r in group),
            "max_token_age":max([int(number(r,"max_token_age",0) or 0) for r in group],default=0),
            "peak_gpu_memory_bytes":max([int(number(r,"peak_gpu_memory_bytes",0) or 0) for r in group],default=0),
            "failure_scenarios":";".join(f"task{r['task_id']}/state{r['state_id']}" for r in group if not truth(r["success"]))})
    atomic_csv(folder/"configuration_summary.csv",summaries)
    smoke=read_json(folder/"validation/smoke_summary.json")
    summary={"status":"complete","episodes":18,"schedules":summaries,"smoke_validation":smoke,
        "rectangular_attention_validation":read_json(folder/"validation/rectangular_attention_validation.json"),
        "interpretation":"C0 is a bounded zero-removal parity control; C1 and C2 are the evaluated Level 2 schedules. B3 is the contemporaneous Level 1 reference.",
        "latency_caveat":"Theoretical/matmul FLOP reduction, hidden query-row reduction, K/V row skipping and measured end-to-end latency are reported separately."}
    atomic_json(folder/"phase_c_summary.json",summary)
    lines=["# Phase C — Level 2 Hidden-State Skipping", "", "## Validation", "",
        f"The live C0/C1/C2 six-decision CUDA smoke status was `{smoke.get('status')}`. It checks zero-removal parity, action-token shape/range, in-place cache transactions and progressive boundaries. See `validation/rectangular_attention_validation.json` for per-schedule details.", "",
        "## Closed-loop results", "", "C1 and C2 each completed nine scenarios. Means give equal weight to task/state scenarios.", "",
        "| Schedule | Success | Mean steps | Reuse all decisions | Hidden query reduction | Estimated total matmul FLOPs saved vs Fresh | Mean policy latency | K rows skipped | V rows skipped | Failures |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in summaries:
        lines.append(f"| {r['configuration']} | {r['successes']}/{r['episodes']} | {r['mean_steps_equal_scenario']:.1f} | {pct(r['reuse_coverage_all_decisions_equal_scenario'])} | {pct(r['hidden_query_reduction_mean'])} | {pct(r['total_matmul_flop_reduction_mean_vs_fresh'])} | {ms(r['mean_latency_ms_equal_scenario'])} | {r['k_projection_rows_skipped']:,} | {r['v_projection_rows_skipped']:,} | {r['failure_scenarios'] or 'None'} |")
    lines += ["", "## Interpretation", "", "Hidden-state row reduction changes the computation and is not mathematically required to reproduce S1 actions for nonzero removal. The C0 zero-removal control is the implementation parity check. FLOP estimates use recorded active Q rows, full K/V context, and actual projection widths; measured policy latency remains the deployment metric.", "", "## Artifacts", "", "- `hidden_state_schedule_comparison.csv` — per-scenario outcomes.", "- `layerwise_compute_metrics.csv` — estimates from actual recorded row shapes.", "- `layerwise_active_rows.csv` — layer-by-layer execution counts.", "- `episodes/` — detailed local trajectories.", ""]
    active_rows=read_csv(folder/"layerwise_active_rows.csv")
    compute_rows=read_csv(folder/"layerwise_compute_metrics.csv")
    if not active_rows or not compute_rows:
        raise RuntimeError("Phase C completed without the required layerwise row/compute metrics")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures=folder/"figures";figures.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,5))
    for schedule in schedules:
        vals=[]
        for layer in range(32):
            group=[number(r,"query_rows") for r in active_rows if r.get("schedule")==schedule and int(r.get("layer",-1))==layer]
            vals.append(avg(group))
        ax.plot(range(32),vals,label=schedule,linewidth=2)
    ax.set(xlabel="Llama layer index",ylabel="Mean active Q rows per prefill",title="Layerwise hidden-state rows executed")
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figures/"layerwise_active_queries.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for schedule in schedules:
        vals=[]
        for layer in range(32):
            group=[number(r,"total_flop_reduction_vs_fresh") for r in compute_rows if r.get("schedule")==schedule and int(r.get("layer",-1))==layer]
            vals.append(avg(group))
        ax.plot(range(32),vals,label=schedule,linewidth=2)
    ax.set(xlabel="Llama layer index",ylabel="Estimated matmul FLOPs saved vs Fresh",title="Layerwise compute reduction (measured row shapes)",ylim=(0,1))
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figures/"layerwise_matmul_reduction.png",dpi=160);plt.close(fig)
    lines[-2:-2]=["- `figures/layerwise_active_queries.png` — active hidden rows by layer.", "- `figures/layerwise_matmul_reduction.png` — estimated layerwise matmul reduction from actual tensor row counts."]
    atomic_text(folder/"LEVEL2_HIDDEN_STATE_SKIPPING_REPORT.md","\n".join(lines))
    return summary,summaries


def make_d_report() -> dict:
    folder=OUT/"D_temporal_adaptive_execution"
    replay=read_json(folder/"S1_kv_error_replay_validation.json")
    replay_validation=read_json(folder/"replay_validation.json")
    offline=read_json(folder/"offline_analysis_summary.json")
    selection=read_json(folder/"candidate_selection.json")
    outcomes=read_json(folder/"candidate_outcomes.json")
    pipeline_status=read_json(BASE/"phase_d_pipeline_status.json")
    candidate_status=read_json(BASE/"phase_d_candidate_status.json")
    if replay.get("status")!="complete" or replay.get("scenario_count")!=9 or offline.get("status")!="offline_analysis_complete":
        raise RuntimeError(f"D offline replay/analysis is incomplete: replay={replay}; offline={offline}")
    if selection and selection.get("status")!="selection_complete": raise RuntimeError("D candidate selection status invalid")
    if candidate_status.get("status") not in {"complete","complete_no_candidates"}:
        raise RuntimeError(f"D candidate gate is incomplete: {candidate_status}")
    for item in outcomes.get("outcomes", []):
        summary=item.get("summary", {})
        if item.get("status")!="complete" or summary.get("status")!="complete" or summary.get("scenario_count")!=9:
            raise RuntimeError(f"D candidate matrix is incomplete: {item}")
    recovery_note=None
    if pipeline_status.get("status") in {"failed","failed_resumable","blocked_resumable"}:
        recovery_note=("The orchestration wrapper recorded a resumable failure during offline summary aggregation. "
            "The source-aligned replay was preserved; None-safe aggregation was corrected and offline analysis was "
            "rerun from the saved replay artifacts. Candidate smoke tests and scenario matrices then completed. "
            "The original wrapper status is retained in phase_d_pipeline_status.json for provenance.")
    summary={"status":"complete","preflight":read_json(folder/"preflight_validation.json"),
        "legacy_provenance_audit":read_json(folder/"legacy_kv_error_provenance_audit.json"),
        "s1_replay":replay,"replay_validation":replay_validation,
        "offline_analysis":offline,"candidate_selection":selection,"candidate_outcomes":outcomes,
        "candidate_status":candidate_status,"orchestration_status":pipeline_status,
        "recovery_note":recovery_note,
        "regression_calibrated":True,"independent_holdout":False,
        "interpretation":"Feature/KV error associations are diagnostic, not causal action-error evidence."}
    atomic_json(folder/"phase_d_summary.json",summary)
    d1=read_csv(folder/"refresh_priority_summary.csv");d2=read_csv(folder/"layer_ordering_summary.csv")
    lines=["# Phase D — Temporal-Aware Refresh and Layer Ordering", "", "## Source-specific replay", "",
        f"Replayed the saved S1 arm on {replay.get('scenario_count')} task/state trajectories and {replay.get('steps_replayed')} saved observations. Saved action tokens matched in {replay.get('action_exact_frames')}/{replay.get('steps_replayed')} observations; attention-selection masks matched in {replay.get('attention_exact')}/{replay.get('attention_checks')} selective decisions. No simulator actions were applied.", "",
        "The older P2 K/V error CSV was audited and excluded as an S1 source: its target frames align to a different cache arm. D recomputed source-specific errors from S1. Full details are in `legacy_kv_error_provenance_audit.json` and `S1_source_aligned_kv_token_errors.csv`.", "",
        "## D1 budget-matched relevance/drift ranking", "", "Development evidence uses tasks 4 and 5 only; task 7 is excluded from selection. These established scenarios were previously examined, so this is regression calibration, not independent validation.", "",
        "| Alpha | Decisions | Mean optional refresh budget | Mean reuse | Dev error mass captured | Remaining sampled temporal K/V error |", "|---:|---:|---:|---:|---:|---:|"]
    if recovery_note:
        lines += ["## Execution recovery", "", recovery_note, ""]
    for r in d1:
        lines.append(f"| {r['alpha']} | {r['dev_decisions_task4_task5']} | {numeric(number(r,'mean_optional_budget'),4)} | {pct(number(r,'mean_reuse_fraction'))} | {pct(number(r,'mean_measured_error_mass_captured_dev'))} | {numeric(number(r,'mean_measured_temporal_kv_error_remaining_dev'))} |")
    lines += ["", "## D2 layer removal ordering", "", "At each fixed C2 boundary, nested removal orderings have the same removal budget. Lower temporal K/V error among tokens removed at the first boundary means lower measured drift among rows omitted earlier; it does not establish lower action error.", "",
        "| Ordering | Boundary | Cumulative removed | Mean removed temporal K/V error | Mean remaining error | Top-decile error recall |", "|---|---:|---:|---:|---:|---:|"]
    for r in d2:
        lines.append(f"| {r['ordering']} | {r['boundary_layer_index']} | {pct(number(r,'cumulative_fraction'))} | {numeric(number(r,'mean_removed_error'))} | {numeric(number(r,'mean_remaining_error'))} | {pct(number(r,'mean_top_decile_error_recall'))} |")
    if selection:
        lines += ["", "## Candidate decision", "", f"D1: `{selection.get('D1',{}).get('decision')}` (selected alpha `{selection.get('D1',{}).get('selected_alpha')}`).", "",
            f"D2: `{selection.get('D2',{}).get('decision')}` (selected ordering `{selection.get('D2',{}).get('selected_ordering')}`).", "",
            "Candidate gate values and per-scenario evidence are in `candidate_selection.json`. At most one candidate per mechanism proceeds to a six-step CUDA smoke and then the nine-scenario regression matrix."]
    else:
        lines += ["", "Candidate selection has not completed yet."]
    lines += ["", "## Limitations", "", "The saved trajectories and task 4/5 development signals were previously examined. The analysis is regression-calibrated. Temporal K/V error is not action error, and neither attention nor drift establishes causality. No new threshold or model-weight changes were made.", "", "## Artifacts", "", "- `S1_source_aligned_kv_token_errors.csv` — recomputed S1-specific sampled errors.", "- `refresh_priority_ablation.csv` and `layer_ordering_ablation.csv` — detailed offline comparisons.", "- `candidate_selection.json` and `candidate_outcomes.json` — frozen candidate gate and any live results.", ""]
    atomic_text(folder/"TEMPORAL_ADAPTIVE_EXECUTION_REPORT.md","\n".join(lines))
    return summary


def comparison_rows(b_rows, c_rows, d_summary):
    rows=[]
    for b in b_rows:
        rows.append({"configuration":b["configuration"],"success":"%d/%d"%(b["successes"],b["episodes"]),
            "mean_steps":b["mean_steps_equal_scenario"],"actual_kv_reuse":b["reuse_coverage_all_decisions_equal_scenario"],
            "hidden_state_reduction":0.0,"prefill_latency_ms":None,
            "mean_policy_latency_ms":b["mean_latency_ms_equal_scenario"],
            "p95_policy_latency_ms":b.get("p95_episode_mean_policy_latency_ms"),
            "peak_gpu_memory_bytes":b.get("max_episode_peak_gpu_memory_bytes"),
            "source":"contemporary Phase B closed-loop"})
    for c in c_rows:
        rows.append({"configuration":c["configuration"],"success":"%d/%d"%(c["successes"],c["episodes"]),
            "mean_steps":c["mean_steps_equal_scenario"],"actual_kv_reuse":c["reuse_coverage_all_decisions_equal_scenario"],
            "hidden_state_reduction":c["hidden_query_reduction_mean"],"prefill_latency_ms":None,
            "mean_policy_latency_ms":c["mean_latency_ms_equal_scenario"],
            "p95_policy_latency_ms":c["p95_latency_ms_scenario"],
            "peak_gpu_memory_bytes":c.get("peak_gpu_memory_bytes"),
            "source":"contemporary Phase C closed-loop; scenario trajectories diverge"})
    if d_summary:
        for item in d_summary.get("candidate_outcomes",{}).get("outcomes",[]):
            if item.get("status")!="complete":continue
            s=item["summary"]
            rows.append({"configuration":item["candidate"],"success":f"{s['successes']}/9","mean_steps":s["mean_steps"],
                "actual_kv_reuse":s["mean_reuse_coverage_all_decisions"],"hidden_state_reduction":None,
                "prefill_latency_ms":None,"mean_policy_latency_ms":s["mean_policy_latency_ms"],"p95_policy_latency_ms":None,
                "peak_gpu_memory_bytes":None,
                "source":"Phase D regression matrix; separate trajectory, selected on tasks 4/5 diagnostics"})
    return rows


def make_root(a_summary, b_summary, b_rows, c_summary=None, c_rows=None, d_summary=None, *, final=False):
    c_status=read_json(OUT/"C_level2_hidden_state_skipping/RUN_STATUS.json")
    d_status=read_json(BASE/"phase_d_pipeline_status.json")
    candidate_status=read_json(BASE/"phase_d_candidate_status.json")
    d_run_status=read_json(OUT/"D_temporal_adaptive_execution/RUN_STATUS.json")
    replay_validation=read_json(OUT/"D_temporal_adaptive_execution/replay_validation.json")
    candidate_outcomes=read_json(OUT/"D_temporal_adaptive_execution/candidate_outcomes.json")
    candidates_valid=all(item.get("status")=="complete" and
        item.get("summary",{}).get("status")=="complete" and
        item.get("summary",{}).get("scenario_count")==9
        for item in candidate_outcomes.get("outcomes",[]))
    if candidate_status.get("status")=="complete" and not candidate_outcomes.get("outcomes"):
        candidates_valid=False
    elif candidate_status.get("status")=="complete_no_candidates":
        candidates_valid=True
    d_complete=bool(d_summary and d_summary.get("status")=="complete" and
        read_json(OUT/"D_temporal_adaptive_execution/S1_kv_error_replay_validation.json").get("scenario_count")==9 and
        replay_validation.get("status")=="complete" and replay_validation.get("action_token_exact_fraction")==1.0 and
        replay_validation.get("saved_attention_selection_exact_fraction")==1.0 and
        d_run_status.get("status") in {"complete","offline_complete_no_candidates"} and
        candidate_status.get("status") in {"complete","complete_no_candidates"} and candidates_valid)
    complete=bool(final and c_status.get("status")=="complete" and d_complete)
    phases={"A_precision_followup":"complete","B_level1_true_inplace":"complete",
        "C_level2_hidden_state_skipping":"complete" if c_status.get("status")=="complete" else c_status.get("status","pending"),
        "D_temporal_adaptive_execution":"complete" if d_complete else candidate_status.get("status",d_status.get("status","pending"))}
    summary={"status":"complete" if complete else "in_progress","phases":phases,
        "A":{"status":"complete","rows":a_summary["rows"]},
        "B":{"status":"complete","episodes":36},
        "C":{"status":c_status.get("status"),"episodes":c_status.get("completed_episodes"),"target_episodes":18},
        "D":{"phase_status":"complete" if d_complete else d_status.get("status"),
            "orchestration_status":d_status.get("status"),"candidate_status":candidate_status.get("status"),
            "offline_status":d_run_status.get("status"),"replay_validation":replay_validation.get("status"),
            "candidate_matrices_validated":candidates_valid,
            "recovered_after_reporting_fix":bool(d_complete and d_status.get("status") in {"failed","failed_resumable","blocked_resumable"})},
        "publication":"pending" if not complete else "reports_ready",
        "updated_unix":time.time()}
    atomic_json(OUT/"phase_completion_summary.json",summary)
    atomic_json(OUT/"RUN_STATUS.json",summary)
    atomic_csv(OUT/"final_configuration_comparison.csv",comparison_rows(b_rows,c_rows or [],d_summary))
    atomic_text(OUT/"EXPERIMENT_PLAN.json",json.dumps(read_json(SOURCE/"EXPERIMENT_PLAN.json"),indent=2,sort_keys=True)+"\n")
    if complete:
        decision="""# Research Decisions\n\n- Phase A chooses policy precision based on numerical agreement and runtime jointly; a faster sparse projection alone is insufficient.\n- Phase B is the live reference for true in-place storage; report any task regressions and latency cost directly.\n- Phase C hidden-state skipping is a separate algorithmic approximation. Select it only after considering task success before speed.\n- Phase D is regression-calibrated on previously examined scenarios. Source-aligned K/V error is a diagnostic proxy and does not establish action safety.\n- No projection-row or theoretical FLOP reduction is described as a measured end-to-end acceleration.\n- None of the nine LIBERO Spatial scenarios is an independent generalization holdout.\n"""
        atomic_text(OUT/"RESEARCH_DECISIONS.md",decision)
        master=["# OpenVLA — In-Place K/V, Hidden-State Skipping and Temporal Execution", "",
            "## Completion status", "", "All four phases completed their required evaluation gates. The benchmark uses the established nine LIBERO Spatial task/state scenarios and is a regression study, not a blind generalization test.", "",
            "## Phase A — Numerical precision", "", "See [Phase A report](A_precision_followup/PRECISION_FOLLOWUP_REPORT.md). The report separates same-observation numerical agreement from aged-cache diagnostics and does not select a runtime based only on latency.", "",
            "## Phase B — True in-place Level 1", "", "See [Phase B report](B_level1_true_inplace/LEVEL1_EXECUTION_REPORT.md). Four arms were evaluated on all 36 episodes.", "",
            "## Phase C — Hidden-state skipping", "", "See [Phase C report](C_level2_hidden_state_skipping/LEVEL2_HIDDEN_STATE_SKIPPING_REPORT.md). C1 and C2 each completed the nine-scenario matrix after passing the live rectangular-attention smoke.", "",
            "## Phase D — Temporal-aware execution", "", "See [Phase D report](D_temporal_adaptive_execution/TEMPORAL_ADAPTIVE_EXECUTION_REPORT.md). Selection is explicitly regression-calibrated; any candidate rollouts were gated by source-specific offline evidence.", "",
        "## Unified results", "", "| Configuration | Success | Mean steps | Actual K/V reuse | Hidden-state query reduction | Prefill latency | Mean full-policy latency | P95 episode-mean latency | Peak GPU memory | Interpretation source |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for r in comparison_rows(b_rows,c_rows or [],d_summary):
            master.append(f"| {r['configuration']} | {r['success']} | {r['mean_steps']:.1f} | {pct(r['actual_kv_reuse'])} | {pct(r['hidden_state_reduction'])} | {ms(r.get('prefill_latency_ms'))} | {ms(r['mean_policy_latency_ms'])} | {ms(r.get('p95_policy_latency_ms'))} | {numeric(r.get('peak_gpu_memory_bytes'))} bytes | {r['source']} |")
        master += ["", "Latency compares separate run arms under the same Jetson/container, model and evaluation settings, but closed-loop paths can diverge. A matched end-to-end speedup is claimed only if the contemporaneous paired timing evidence supports it. Projection rows skipped, FLOP estimates and measured latency remain distinct.", "",
            "## Reproduction and provenance", "", "Frozen configuration, source hashes, phase summaries and compact tables are stored in this directory. Per-decision logs, simulator trajectories, feature caches and model checkpoints remain in local cache storage and are not published.", ""]
        atomic_text(OUT/"MASTER_EXPERIMENT_REPORT.md","\n".join(master))
        atomic_text(OUT/"README.md","# Level 1 / Level 2 execution optimization\n\n- [Master report](MASTER_EXPERIMENT_REPORT.md)\n- [Phase A precision follow-up](A_precision_followup/PRECISION_FOLLOWUP_REPORT.md)\n- [Phase B in-place cache](B_level1_true_inplace/LEVEL1_EXECUTION_REPORT.md)\n- [Phase C hidden-state skipping](C_level2_hidden_state_skipping/LEVEL2_HIDDEN_STATE_SKIPPING_REPORT.md)\n- [Phase D temporal execution](D_temporal_adaptive_execution/TEMPORAL_ADAPTIVE_EXECUTION_REPORT.md)\n- [Research decisions](RESEARCH_DECISIONS.md)\n")
    # Hash only compact, publishable files. Large per-episode records and caches
    # are intentionally omitted from this index.
    publishable=[]
    for p in sorted(OUT.rglob("*")):
        if not p.is_file() or p.name.endswith(".tmp"):continue
        rel=p.relative_to(OUT).as_posix()
        if rel=="artifact_manifest.json":continue
        if p.stat().st_size>8_000_000:continue
        if any(part in rel for part in ("episodes/","diagnostics/","partial/","interrupted/","logs/","replay/","s1_kv_replay/")):continue
        if p.suffix.lower() not in {".md",".csv",".json",".png"}:continue
        publishable.append({"path":rel,"size_bytes":p.stat().st_size,"sha256":sha256(p)})
    atomic_json(OUT/"artifact_manifest.json",{"status":"complete" if complete else "partial",
        "indexed_compact_files":len(publishable),"large_or_raw_artifacts_excluded":True,
        "files":publishable,"updated_unix":time.time()})
    return summary


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--phases",default="A,B,C,D",help="comma-separated phase reports to generate")
    args=ap.parse_args();requested={x.strip().upper() for x in args.phases.split(",") if x.strip()}
    a_summary=b_summary=None;b_rows=[];c_summary=None;c_rows=[];d_summary=None
    if "A" in requested:a_summary=make_a_report()
    if "B" in requested:b_summary,b_rows=make_b_report()
    if "C" in requested:c_summary,c_rows=make_c_report()
    if "D" in requested:d_summary=make_d_report()
    if a_summary is None and ("A" not in requested):
        a_summary=read_json(OUT/"A_precision_followup/phase_a_summary.json")
    if b_summary is None:
        b_summary=read_json(OUT/"B_level1_true_inplace/phase_b_summary.json")
        b_rows=read_csv(OUT/"B_level1_true_inplace/configuration_summary.csv")
    if c_summary is None and (OUT/"C_level2_hidden_state_skipping/phase_c_summary.json").is_file():
        c_summary=read_json(OUT/"C_level2_hidden_state_skipping/phase_c_summary.json");c_rows=read_csv(OUT/"C_level2_hidden_state_skipping/configuration_summary.csv")
    if d_summary is None and (OUT/"D_temporal_adaptive_execution/phase_d_summary.json").is_file():
        d_summary=read_json(OUT/"D_temporal_adaptive_execution/phase_d_summary.json")
    if a_summary and b_summary:
        final=(requested=={"A","B","C","D"} and c_summary.get("status")=="complete" and
               d_summary.get("status")=="complete")
        result=make_root(a_summary,b_summary,b_rows,c_summary,c_rows,d_summary,final=final)
        print(json.dumps(result,indent=2))
    else:
        print(json.dumps({"status":"reports_written","phases":sorted(requested)},indent=2))


if __name__=="__main__":
    main()
