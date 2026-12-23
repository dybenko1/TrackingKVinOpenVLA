#!/usr/bin/env python3
"""Freeze the outcome-independent 12-task / 36-scenario KEEP-A benchmark."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
HORIZONS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(manifest_path: Path, results_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    with results_path.open(newline="") as f:
        results = list(csv.DictReader(f))
    v2 = {
        (str(r["suite"]), int(r["task_id"]), int(r["initial_state_id"])): r
        for r in results if r.get("arm") == "V2-E3-Gripper"
    }
    by_suite_task: dict[str, dict[int, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    meta = {}
    for row in manifest["scenarios"]:
        suite, task, state = str(row["suite"]), int(row["task_id"]), int(row["initial_state_id"])
        by_suite_task[suite][task][state] = row
        meta[(suite, task, state)] = row

    selected = []
    for suite in SUITES:
        eligible_tasks = []
        for task_id, states in by_suite_task[suite].items():
            chosen_states = sorted(states)[:3]
            refs_ok = len(chosen_states) == 3
            for state_id in chosen_states:
                episode_path = results_path.parent / "closed_loop" / suite / "V2-E3-Gripper" / "episodes" / f"{task_id}_{state_id}.json"
                try:
                    episode = json.loads(episode_path.read_text())
                    refs_ok &= ((suite, task_id, state_id) in v2
                                and episode.get("episode_status") == "complete"
                                and int(episode.get("task_id", -1)) == task_id
                                and int(episode.get("initial_state_id", -1)) == state_id)
                except (OSError, ValueError, json.JSONDecodeError):
                    refs_ok = False
            if refs_ok:
                eligible_tasks.append(task_id)
        ordered_tasks = sorted(
            eligible_tasks,
            key=lambda task_id: hashlib.sha256(f"KEEP-A-01|{suite}|{task_id}".encode()).hexdigest(),
        )
        for task_id in ordered_tasks[:3]:
            task_states = by_suite_task[suite][task_id]
            chosen_states = sorted(task_states)[:3]
            for state_id in chosen_states:
                source = meta[(suite, task_id, state_id)]
                episode_path = results_path.parent / "closed_loop" / suite / "V2-E3-Gripper" / "episodes" / f"{task_id}_{state_id}.json"
                selected.append({
                    "suite": suite,
                    "task_id": task_id,
                    "task_name": source["task_name"],
                    "instruction": source["instruction"],
                    "initial_state_id": state_id,
                    "initial_state_sha256": source["initial_state_sha256"],
                    "seed": int(source["seed"]),
                    "settling_steps": int(source["settling_steps"]),
                    "horizon": HORIZONS[suite],
                    "historical_v2_reference": f"v2_gen_01/closed_loop/{suite}/V2-E3-Gripper/episodes/{task_id}_{state_id}.json",
                    "historical_v2_record_sha256": sha(episode_path),
                })
    if len(selected) != 36 or len({(x["suite"], x["task_id"]) for x in selected}) != 12:
        raise RuntimeError(f"Expected 36 scenarios / 12 tasks, got {len(selected)} / {len(set((x['suite'],x['task_id']) for x in selected))}")
    if any(sum(x["suite"] == suite for x in selected) != 9 for suite in SUITES):
        raise RuntimeError("Expected exactly nine scenarios per suite")
    if any(x["seed"] != 7 or x["settling_steps"] != 10 for x in selected):
        raise RuntimeError("Historical seed/settling settings differ from the approved campaign")
    return {
        "experiment": "KEEP-A-01",
        "selection_rule": "For each suite, eligible task IDs with three sampled states and complete V2 references are ordered by SHA256('KEEP-A-01|suite|task_id'); select first three tasks; within each choose the three smallest sampled state IDs. Selection never reads success outcomes.",
        "suite_task_counts": {suite: 3 for suite in SUITES},
        "scenarios_per_configuration": 36,
        "new_rollouts": 72,
        "historical_v2_references": 36,
        "seed": 7,
        "settling_steps": 10,
        "horizons": HORIZONS,
        "source_manifest": {"path": str(manifest_path), "sha256": sha(manifest_path)},
        "source_results": {"path": str(results_path), "sha256": sha(results_path)},
        "scenarios": selected,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--markdown", type=Path, required=True)
    a = p.parse_args()
    result = build(a.manifest, a.results)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# KEEP-A-01 benchmark selection", "", result["selection_rule"], "",
             "The 36 corresponding historical V2 rows were verified complete after this deterministic selection. Historical outcomes were not inputs to selection.", "",
             "| Suite | Task ID | Task | Initial states | Seed | Settling | Horizon |", "|---|---:|---|---|---:|---:|---:|"]
    for suite in SUITES:
        tasks = []
        for item in result["scenarios"]:
            if item["suite"] == suite and item["task_id"] not in tasks:
                tasks.append(item["task_id"])
        for task in tasks:
            group = [x for x in result["scenarios"] if x["suite"] == suite and x["task_id"] == task]
            lines.append(f"| {suite} | {task} | {group[0]['task_name']} | {', '.join(str(x['initial_state_id']) for x in group)} | 7 | 10 | {HORIZONS[suite]} |")
    lines += ["", f"Historical references verified: {result['historical_v2_references']}/36. New KEEP-A rollouts: {result['new_rollouts']}.",
              "Source manifest and result ledger SHA-256 values are recorded in `benchmark_selection.json`.", ""]
    a.markdown.write_text("\n".join(lines))
    print(json.dumps({"scenarios": len(result["scenarios"]), "tasks": len({(x['suite'],x['task_id']) for x in result['scenarios']}), "v2_references": result['historical_v2_references']}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
