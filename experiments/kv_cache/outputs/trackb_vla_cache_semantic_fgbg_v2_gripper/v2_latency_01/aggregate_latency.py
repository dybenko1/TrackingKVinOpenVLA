"""Aggregate the complete V2-LATENCY-01 matrix without mixing historical arms."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import mean, median


ARMS = ("F0-Original", "V0-Cache", "V2-E3-Gripper")
SCENARIOS = [(task, state) for task in (4, 5, 7) for state in range(3)]
METRICS = ("policy_latency_ms", "paper_prefill_cuda_ms", "common_decoder_loop_cuda_ms",
           "subsequent_decode_cuda_ms", "control_hz", "paper_action_hz", "prefill_estimated_flops",
           "kv_projection_rows_computed", "kv_projection_rows_omitted",
           "active_hidden_rows", "hidden_rows_omitted", "visual_kv_omitted_fraction",
           "hidden_omitted_fraction")


def percentile(values, fraction):
    values = sorted(values)
    index = fraction * (len(values) - 1)
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (index - lower) * (values[upper] - values[lower])


def write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    if not fields:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(",", ":"))
                             if isinstance(v, (dict, list)) else v for k, v in row.items()})


def aggregate(root):
    episodes, decisions, summaries, pairs = [], [], [], []
    per_scenario = defaultdict(dict)
    arm_paths = {arm.lower(): arm for arm in ARMS}
    seen = set()
    for path in sorted((root / "episodes").glob("*/*.json")):
        data = json.loads(path.read_text())
        arm = arm_paths.get(str(data["condition"]).lower())
        key = (data["task_id"], data["initial_state_id"])
        if arm is None or key not in SCENARIOS or (arm, key) in seen:
            raise ValueError(f"Unexpected or duplicated episode: {path}")
        seen.add((arm, key))
        rows = data.pop("decisions")
        if data["episode_status"] not in ("completed", "complete"):
            continue
        if len(rows) != data["policy_decisions"] or not rows:
            raise ValueError(f"Incomplete decision ledger: {path}")
        if len(rows) > 220 or [row["policy_decision"] for row in rows] != list(range(len(rows))):
            raise ValueError(f"Unexpected decision sequence: {path}")
        if not data["success"] and len(rows) != 220:
            raise ValueError(f"Unsuccessful episode ended before the horizon: {path}")
        identity = dict(condition=arm, task_id=key[0], initial_state_id=key[1])
        episodes.append({**data, **identity})
        for row in rows:
            row["visual_kv_omitted_fraction"] = row["kv_projection_rows_omitted"] / (2 * 32 * 256)
            row["hidden_omitted_fraction"] = row["hidden_rows_omitted"] / row["hidden_rows_dense_denominator"]
            row["decision_class"] = ("initial" if row["policy_decision"] == 0 else
                                     "full_refresh" if row["full_refresh_decision"] else "selective")
            if row.get("full_refresh_fallback"):
                row["decision_class"] = "fallback"
        decisions.extend({**row, **identity} for row in rows)
        for metric in METRICS:
            if metric in ("control_hz", "paper_action_hz"):
                values = [data[metric]] if data.get(metric) is not None else []
            else:
                values = [row[metric] for row in rows if row.get(metric) is not None]
            if values:
                per_scenario[arm, metric][key] = values

    for arm in ARMS:
        selected = [episode for episode in episodes if episode["condition"] == arm]
        for metric in METRICS:
            groups = per_scenario[arm, metric]
            if not groups:
                continue
            flattened = [value for group in groups.values() for value in group]
            summaries.append(dict(condition=arm, metric=metric, episodes=len(selected),
                                  successes=sum(bool(episode["success"]) for episode in selected),
                                  measured_scenarios=len(groups), samples=len(flattened),
                                  mean=mean(flattened), median=median(flattened),
                                  p95=percentile(flattened, .95),
                                  equal_scenario_mean=mean(map(mean, groups.values()))))
    for control, treatment in ((ARMS[0], ARMS[1]), (ARMS[0], ARMS[2]), (ARMS[1], ARMS[2])):
        for metric in METRICS[:6]:
            a, b = per_scenario[control, metric], per_scenario[treatment, metric]
            shared = sorted(a.keys() & b.keys())
            if not shared:
                continue
            paired = [(mean(a[key]), mean(b[key])) for key in shared]
            control_mean, treatment_mean = map(mean, zip(*paired))
            rng = random.Random(123)
            draws = []
            for _ in range(10000):
                sample = rng.choices(paired, k=len(paired))
                draws.append(mean(y - x for x, y in sample))
            pairs.append(dict(control=control, treatment=treatment, metric=metric,
                              matched_scenarios=len(shared), control_mean=control_mean,
                              treatment_mean=treatment_mean, difference=treatment_mean-control_mean,
                              difference_ci95_low=percentile(draws, .025) if len(shared) > 1 else None,
                              difference_ci95_high=percentile(draws, .975) if len(shared) > 1 else None,
                              latency_reduction_pct=(100*(1-treatment_mean/control_mean)
                                                     if control_mean and metric.endswith("_ms") else None),
                              speedup=(control_mean/treatment_mean
                                       if treatment_mean and metric.endswith("_ms") else None)))
    strata = defaultdict(list)
    for row in decisions:
        for metric in METRICS[:4]:
            if row.get(metric) is not None:
                strata[row["condition"], row["decision_class"], metric].append(row[metric])
    write(root / "decision_class_summary.csv", [
        dict(condition=arm, decision_class=kind, metric=metric, samples=len(values),
             mean=mean(values), median=median(values), p95=percentile(values, .95))
        for (arm, kind, metric), values in sorted(strata.items())
    ])
    write(root / "scenario_results.csv", episodes)
    write(root / "per_decision_latency.csv", decisions)
    write(root / "comparative_summary.csv", summaries)
    write(root / "paired_comparisons.csv", pairs)
    write(root / "computational_efficiency.csv", [x for x in summaries if x["metric"] in METRICS[6:]])
    return len(episodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    count = aggregate(args.directory)
    print(f"{count}/27 complete episodes")
    if count != 27 and not args.allow_partial:
        raise SystemExit(1)
