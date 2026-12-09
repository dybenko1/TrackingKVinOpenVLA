#!/usr/bin/env python3
"""Validate and summarize one immutable four-mode matched-prefill screen."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


MODES = ("Fresh", "B3", "C2")
CONFIGS = ("control_flags_off", "index_plan_only", "rope_cache_only", "index_and_rope")
METRICS = ("wall_ms", "llama_prefill_cuda_ms")


def load_rows(run_root: Path):
    by_config = {}
    for config in CONFIGS:
        path = run_root / config / "matched_prefill_calls.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 90:
            raise ValueError(f"{config}: expected 90 timed rows (6 samples x 3 modes x 5 repeats), got {len(rows)}")
        seen = set()
        for row in rows:
            key = (int(row["sample_index"]), row["mode"], int(row["repeat"]))
            if key in seen:
                raise ValueError(f"{config}: duplicate sample/mode/repeat {key}")
            seen.add(key)
            for metric in METRICS:
                value = float(row[metric])
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"{config}: invalid {metric}={row[metric]}")
                row[metric] = value
            row["sample_index"] = int(row["sample_index"])
            row["task_id"] = int(row["task_id"])
            row["state_id"] = int(row["state_id"])
            row["repeat"] = int(row["repeat"])
        wanted = {(i, mode, rep) for i in range(6) for mode in MODES for rep in range(5)}
        if seen != wanted:
            raise ValueError(f"{config}: incomplete mode/sample/repeat coverage")
        by_config[config] = rows

    hashes = {}
    samples = {}
    for config, rows in by_config.items():
        hashes[config] = {}
        for row in rows:
            i = row["sample_index"]
            signature = (row.get("rgb_sha256", ""), row.get("mask_sha256", ""))
            if not all(signature):
                raise ValueError(f"{config} sample {i}: missing paired RGB/mask hash")
            if i in hashes[config] and hashes[config][i] != signature:
                raise ValueError(f"{config} sample {i}: hashes differ across modes/repeats")
            hashes[config][i] = signature
            samples.setdefault(i, (row["task_id"], row["state_id"]))
            if samples[i] != (row["task_id"], row["state_id"]):
                raise ValueError(f"sample {i}: task/state identity changed")
    reference = hashes[CONFIGS[0]]
    if any(hashes[c] != reference for c in CONFIGS[1:]):
        raise ValueError("configuration inputs are not identical by sample RGB and mask hashes")
    if set(samples) != set(range(6)):
        raise ValueError(f"expected six sample IDs 0..5, got {sorted(samples)}")
    return by_config, samples


def summarize(run_root: Path, *, bootstrap_reps: int = 20_000, seed: int = 123):
    rows_by_config, samples = load_rows(run_root)
    per_sample = {}
    metric_rows = []
    for config, rows in rows_by_config.items():
        for sample in range(6):
            for mode in MODES:
                selected = [r for r in rows if r["sample_index"] == sample and r["mode"] == mode]
                summary = {m: [float(r[m]) for r in selected] for m in METRICS}
                per_sample[(config, sample, mode)] = {m: float(np.mean(v)) for m, v in summary.items()}
                out = {"configuration": config, "sample_index": sample,
                       "task_id": samples[sample][0], "state_id": samples[sample][1],
                       "mode": mode, "n_repeats": len(selected)}
                for metric, values in summary.items():
                    out[f"{metric}_mean"] = float(np.mean(values))
                    out[f"{metric}_median"] = float(np.median(values))
                    out[f"{metric}_p95"] = float(np.percentile(values, 95))
                metric_rows.append(out)

    comparisons = []
    rng = np.random.default_rng(seed)

    def add_comparison(config, mode_a, config_b, mode_b, label):
        for metric in METRICS:
            # Positive means the first arm is slower than the second.
            differences = np.array([
                per_sample[(config, i, mode_a)][metric]
                - per_sample[(config_b, i, mode_b)][metric]
                for i in range(6)
            ], dtype=np.float64)
            draws = differences[rng.integers(0, len(differences), size=(bootstrap_reps, len(differences)))].mean(axis=1)
            comparisons.append({
                "comparison": label, "metric": metric, "n_paired_samples": 6,
                "mean_paired_difference_ms": float(differences.mean()),
                "median_paired_difference_ms": float(np.median(differences)),
                "bootstrap_95ci_low_ms": float(np.quantile(draws, 0.025)),
                "bootstrap_95ci_high_ms": float(np.quantile(draws, 0.975)),
                "interpretation": "screening only; six saved observations do not establish generalization",
            })

    for config in CONFIGS:
        for mode in ("B3", "C2"):
            add_comparison(config, mode, config, "Fresh", f"{config}:{mode}-Fresh")
        add_comparison(config, "C2", config, "B3", f"{config}:C2-B3")
    for config in CONFIGS[1:]:
        add_comparison(config, "C2", "control_flags_off", "C2", f"{config}:C2-control_C2")

    output = {
        "status": "screen_summary_complete",
        "run_id": run_root.name,
        "configurations": list(CONFIGS), "modes": list(MODES),
        "samples": 6, "technical_repeats_per_sample_mode": 5,
        "timed_rows": sum(len(x) for x in rows_by_config.values()),
        "same_rgb_and_mask_hashes_across_all_arms": True,
        "paired_resampling_unit": "sample image; repeats averaged within sample",
        "bootstrap_replicates": bootstrap_reps, "bootstrap_seed": seed,
        "performance_gate": "not auto-accepted; screening only, confirm promising effects on predeclared 36 observations",
        "latency_interpretation": "Fresh/B3/C2 matched calls; separate CUDA Llama-prefill event and wall-call latency",
    }
    run_root.joinpath("paired_sample_metrics.csv").write_text(_csv_text(metric_rows))
    run_root.joinpath("paired_effects.csv").write_text(_csv_text(comparisons))
    run_root.joinpath("summary.json").write_text(json.dumps({**output, "effects": comparisons}, indent=2) + "\n")
    return output


def _csv_text(rows):
    if not rows:
        return ""
    from io import StringIO
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run_root), indent=2))


if __name__ == "__main__":
    main()
