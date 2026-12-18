#!/usr/bin/env python3
"""Freeze 5 matched LIBERO initial states per task across the four suites."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
EXCLUDE = {"libero_spatial": {4: {0, 1, 2}, 5: {0, 1, 2}, 7: {0, 1, 2}}}
HORIZONS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def state_digest(value) -> str:
    arr = np.ascontiguousarray(np.asarray(value))
    return hashlib.sha256(arr.view(np.uint8)).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    from libero.libero.benchmark import get_benchmark_dict
    benchmarks = get_benchmark_dict()
    scenarios = []
    suite_details = {}
    # Independent per-task RNG streams make sampling stable if suite order changes.
    for suite_idx, suite_name in enumerate(SUITES):
        suite = benchmarks[suite_name]()
        if suite.n_tasks != 10:
            raise RuntimeError(f"Expected 10 tasks in {suite_name}, got {suite.n_tasks}")
        suite_details[suite_name] = {"horizon": HORIZONS[suite_name], "tasks": []}
        for task_id in range(10):
            states = suite.get_task_init_states(task_id)
            excluded = EXCLUDE.get(suite_name, {}).get(task_id, set())
            eligible = np.asarray([i for i in range(len(states)) if i not in excluded], dtype=np.int64)
            if len(eligible) < 5:
                raise RuntimeError(f"Only {len(eligible)} eligible initial states for {suite_name}/{task_id}")
            rng = np.random.default_rng(np.random.SeedSequence([int(args.seed), suite_idx, task_id]))
            picked = sorted(int(i) for i in rng.choice(eligible, size=5, replace=False))
            task = suite.get_task(task_id)
            desc = getattr(task, "language", None)
            if not desc:
                raise RuntimeError(f"No instruction on task {suite_name}/{task_id}")
            task_row = {"task_id": task_id, "task_name": getattr(task, "name", None),
                        "instruction": str(desc), "initial_state_count": len(states),
                        "excluded_state_ids": sorted(excluded), "sampled_state_ids": picked}
            suite_details[suite_name]["tasks"].append(task_row)
            for block, state_id in enumerate(picked, start=1):
                scenarios.append({"suite": suite_name, "task_id": task_id, "task_name": task_row["task_name"],
                    "instruction": str(desc), "initial_state_id": state_id, "initial_state_sha256": state_digest(states[state_id]),
                    "block": block, "seed": 7, "settling_steps": 10, "horizon": HORIZONS[suite_name],
                    "excluded_prior_regression_overlap": suite_name == "libero_spatial" and task_id in (4, 5, 7) and state_id in (0, 1, 2)})
    if len(scenarios) != 200 or len({(x["suite"], x["task_id"], x["initial_state_id"]) for x in scenarios}) != 200:
        raise RuntimeError("Scenario manifest did not contain 200 unique cases")
    result = {"experiment_id": "V2-GEN-01-MEM-02", "seed": args.seed,
              "sampling": "5 uniformly selected state IDs without replacement per task; SeedSequence([seed,suite_index,task_id]); sorted IDs",
              "arms": ["F0-Original", "V0-Cache", "V2-E3-Gripper"],
              "total_scenarios": len(scenarios), "total_episodes": 600,
              "bootstrap_unit": "task-cluster within suite; matched initial states across arms",
              "excluded_historical_regression_cases": {"libero_spatial": {"4": [0,1,2], "5": [0,1,2], "7": [0,1,2]}},
              "suites": suite_details, "scenarios": scenarios}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temp.replace(args.output)
    print(f"wrote {args.output}: scenarios={len(scenarios)} episodes={len(scenarios)*3}")


if __name__ == "__main__":
    main()
