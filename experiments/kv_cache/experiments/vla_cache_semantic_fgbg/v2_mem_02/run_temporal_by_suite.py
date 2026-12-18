#!/usr/bin/env python3
"""Run the MEM-02 temporal analysis one suite at a time to bound RAM use."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


TABLES = (
    "mem02a_update_frequency.csv",
    "mem02a_category_transitions.csv",
    "mem02b_background_persistence.csv",
    "mem02b_task_cluster_summary.csv",
    "mem02c_age_feature_drift.csv",
    "mem02c_age_bins.csv",
    "mem02g_semantic_transitions.csv",
)


def read_csv(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return [], []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames or [], list(reader)


def atomic_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--analyzer", required=True)
    ap.add_argument("--memory-root", required=True)
    ap.add_argument("--episode-root", required=True)
    ap.add_argument("--out", required=True)
    suites = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
    a = ap.parse_args()
    memroot, eproot, out = map(Path, (a.memory_root, a.episode_root, a.out))
    work = out / "_per_suite"
    work.mkdir(parents=True, exist_ok=True)
    summaries = []
    for suite in suites:
        subout = work / suite
        summary_path = subout / "summary.json"
        validation_path = subout / "validation.json"
        valid_existing = False
        if summary_path.exists() and validation_path.exists():
            try:
                valid_existing = bool(json.loads(validation_path.read_text()).get("valid"))
            except Exception:
                valid_existing = False
        if not valid_existing:
            cmd = [sys.executable, a.analyzer,
                   "--memory-root", str(memroot / suite / "V2-E3-Gripper"),
                   "--episode-root", str(eproot / suite / "V2-E3-Gripper"),
                   "--out", str(subout), "--default-suite", suite]
            print(f"START {suite}: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)
        s = json.loads(summary_path.read_text())
        v = json.loads(validation_path.read_text())
        if not v.get("valid", False):
            raise RuntimeError(f"{suite} temporal validation failed: {v}")
        summaries.append(s)
        print(f"DONE {suite}: episodes={s['episodes']} decisions={s['decisions']}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        all_rows, fields = [], []
        for suite in suites:
            f, rows = read_csv(work / suite / name)
            if not fields:
                fields = f
            all_rows.extend(rows)
        target = out / name
        tmp = target.with_suffix(target.suffix + ".tmp")
        with tmp.open("w", newline="") as f:
            if fields:
                writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
                writer.writeheader()
                writer.writerows(all_rows)
        os.replace(tmp, target)

    merged = {
        "experiment_id": "V2-MEM-02",
        "tau_frozen": summaries[0]["tau_frozen"],
        "episodes": sum(s["episodes"] for s in summaries),
        "decisions": sum(s["decisions"] for s in summaries),
        "suites": [x for s in summaries for x in s["suites"]],
        "k_v_error_analysis": "reported separately in mem02d_* outputs",
        "action_deviation_analysis": "reported separately in mem02e_action_deviations.csv",
        "available_npz_fields": sorted({x for s in summaries for x in s["available_npz_fields"]}),
        "unavailable_metrics": summaries[0]["unavailable_metrics"],
        "warnings": [x for s in summaries for x in s.get("warnings", [])],
        "cluster_uncertainty": summaries[0]["cluster_uncertainty"],
        "limitations": [
            "The four-suite temporal analysis is complete for the 200 observed V2 episodes; interpretation is limited to the saved records.",
            "Semantic category persistence is not segmentation accuracy.",
            "Action-token score margins are unavailable because generation was left unchanged.",
        ],
        "execution_note": "Analyzed sequentially by suite to bound peak memory after the all-suite process was OOM-killed.",
    }
    validation = {"valid": not merged["warnings"], "warnings": merged["warnings"],
                  "records": merged["decisions"], "episodes": merged["episodes"],
                  "suite_validations": {suite: json.loads((work / suite / "validation.json").read_text()) for suite in suites}}
    atomic_json(out / "summary.json", merged)
    atomic_json(out / "validation.json", validation)
    if merged["episodes"] != 200:
        raise RuntimeError(f"Expected 200 V2 analyzed episodes (50 per suite), got {merged['episodes']}")
    print(json.dumps({"episodes": merged["episodes"], "decisions": merged["decisions"],
                      "suites": merged["suites"], "valid": validation["valid"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
