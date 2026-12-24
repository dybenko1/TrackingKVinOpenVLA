#!/usr/bin/env python3
"""Audit KEEP-A per-layer row counts against V2 on exact matched inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def load_csv(path: Path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    layers = load_csv(root / "per_layer_reuse_metrics.csv")
    layer_count = {
        (x["configuration"], x["suite"], int(x["task_id"]),
         int(x["initial_state_id"]), int(x["decision"]), int(x["layer_index"])):
        int(x["kv_projection_rows_computed"])
        for x in layers
    }
    matched = load_csv(root / "matched_action_analysis.csv")
    parity = {}
    for cfg in ("KEEP-A1", "KEEP-A3"):
        rows = [x for x in matched if x["configuration"] == cfg and x["same_rgb_and_robot_state"] == "1"]
        count = mismatches = 0
        examples = []
        for x in rows:
            prefix = (x["suite"], int(x["task_id"]), int(x["initial_state_id"]), int(x["decision"]))
            for layer in range(32):
                v2key = ("V2", *prefix, layer)
                keepkey = (cfg, *prefix, layer)
                if v2key not in layer_count or keepkey not in layer_count:
                    continue
                count += 1
                if layer_count[v2key] != layer_count[keepkey]:
                    mismatches += 1
                    if len(examples) < 10:
                        examples.append({"suite": prefix[0], "task_id": prefix[1],
                            "initial_state_id": prefix[2], "decision": prefix[3],
                            "layer_index": layer, "keepa_rows": layer_count[keepkey],
                            "v2_rows": layer_count[v2key]})
        parity[cfg] = {
            "identical_rgb_and_robot_state_decisions": len(rows),
            "matched_decision_layer_cells": count,
            "per_layer_row_count_mismatches": mismatches,
            "mismatch_fraction": mismatches / count if count else None,
            "exact_budget_parity": bool(count and mismatches == 0),
            "examples": examples,
            "interpretation": "Counts are compared only where the saved pre-action RGB and robot state match exactly."
        }

    validation_path = root / "ANALYSIS_VALIDATION.json"
    validation = json.loads(validation_path.read_text())
    validation["budget_parity_vs_v2_on_identical_inputs"] = parity
    validation["scientific_control_valid"] = all(x["exact_budget_parity"] for x in parity.values())
    validation["valid"] = True  # structural/data integrity passed; see control flag above
    write_json(validation_path, validation)

    status_path = root / "RUN_STATUS.json"
    status = json.loads(status_path.read_text())
    status.update({"state": "analysis_complete_with_control_deviation",
        "stage": "final_analysis_and_validation_complete",
        "completed_new_episodes": 72, "planned_new_episodes": 72,
        "scientific_control_valid": validation["scientific_control_valid"],
        "strict_v2_budget_parity": validation["scientific_control_valid"],
        "control_deviation": "realized per-layer K/V row counts differed from V2 on matched RGB and robot-state inputs",
        "updated_at_utc": datetime.now(timezone.utc).isoformat()})
    write_json(status_path, status)
    history_path = root / "RUN_HISTORY.jsonl"
    with history_path.open("a") as f:
        f.write(json.dumps({"event": "final_audit_complete_with_control_deviation",
            "timestamp_utc": status["updated_at_utc"], "episodes_complete": 72,
            "scientific_control_valid": validation["scientific_control_valid"],
            "budget_parity": parity}, sort_keys=True) + "\n")

    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["budget_parity_vs_v2_on_identical_inputs"] = parity
    summary["scientific_control_valid"] = validation["scientific_control_valid"]
    write_json(summary_path, summary)

    a1 = parity["KEEP-A1"]
    a3 = parity["KEEP-A3"]
    body = f"""

## Final interpretation and strict budget audit

The episode ledger contains 36 V2 references, 36 KEEP-A1 episodes and 36 KEEP-A3 episodes. The exact candidate population and each treatment's observed processed mask passed the internal per-decision selector arithmetic checks across {validation['per_decision_invariants_checked']:,} decisions.

The stricter comparison against V2 does not pass. Among decisions with identical saved RGB and robot state, KEEP-A1 had {a1['per_layer_row_count_mismatches']:,} changed per-layer K/V row counts across {a1['matched_decision_layer_cells']:,} layer cells ({a1['mismatch_fraction']:.1%}). KEEP-A3 had {a3['per_layer_row_count_mismatches']:,} changed counts across {a3['matched_decision_layer_cells']:,} cells ({a3['mismatch_fraction']:.1%}). The saved adaptive layer schedules also differ at those matched inputs. This means exact V2 compute-budget parity was not achieved. The intervention changed the cache content, and the inherited entropy-adaptive schedule then produced different layer budgets. Closed-loop and latency differences therefore cannot isolate candidate ordering under a fixed compute budget.

### Closed-loop and latency findings

V2 succeeded on 29/36 scenarios (80.6%). KEEP-A1 succeeded on 25/36 (69.4%), with 2 paired wins and 6 losses. KEEP-A3 succeeded on 29/36 (80.6%), with 5 wins and 5 losses. The task-cluster bootstrap interval for KEEP-A1's success difference was -19.4 to 0.0 percentage points. KEEP-A3's interval was -11.1 to +13.9 points. These are descriptive intervals from a small benchmark.

The measured K/V row reuse was 33.59% for V2, 33.86% for KEEP-A1 and 33.95% for KEEP-A3. Mean selector overhead was 16.22 ms for KEEP-A1 and 16.02 ms for KEEP-A3. Paired scenario mean policy-call latency was +28.3 ms for KEEP-A1 (task-cluster bootstrap 95% interval +3.3 to +56.4 ms) and -55.4 ms for KEEP-A3 (95% interval -59.5 to -51.6 ms). KEEP-A3 was faster in all 36 paired scenarios. Since layer budgets changed, these latency differences are measured outcomes, not a clean causal estimate of persistence ordering.

### KV reliability and action comparisons

For KEEP-A3's sparse reference samples, reused entries in the persistent-priority group had mean outgoing relative L2 errors of 0.247 for K and 0.663 for V. The eligible fallback group had 0.133 for K and 0.354 for V, with much smaller sample counts. This direction does not support the claim that the persistence group was more reliable. KEEP-A1 has no eligible fallback group because S=1 qualifies every eligible candidate, so its persistence effect cannot be separated from candidate eligibility. These measurements are sparse and descriptive.

There were {len(matched)} saved identical-input action comparisons across both treatments. KEEP-A1 matched action-token IDs in 350/386 observations (90.7%). KEEP-A3 matched them in 370/406 (91.1%). The historical V2 decision artifacts do not contain continuous action vectors, so per-dimension continuous action deltas are unavailable. The CSV records per-dimension token-ID deltas. In the separate fresh-reference samples, correlations between reused outgoing K/V error and maximum action deviation were small (Pearson r from 0.079 to 0.135 across the four configuration/metric pairs, 105 samples each). This does not establish that K/V error is harmless.

### Hypothesis decisions

- **H1, persistence improves K/V reliability, not supported.** Available KEEP-A3 group means are higher for the persistent-priority entries than for the eligible fallback entries. KEEP-A1 has no within-eligible fallback group.
- **H2, exact computational parity, failed.** The strict matched-input layer-row audit found the mismatches above, despite the internal selector-mask arithmetic checks passing.
- **H3, S=3 temporal conservatism, inconclusive.** KEEP-A3 retained the V2 success count and had slightly more measured reuse, but its changed layer schedules prevent attribution to persistence ordering alone.
- **H4, success preservation, mixed.** KEEP-A1 regressed by four successes. KEEP-A3 matched V2 overall with broad uncertainty and suite-level changes.
- **H5, practical efficiency, inconclusive.** KEEP-A3 had lower measured latency, while both selectors added about 16 ms. Because compute schedules differed, latency cannot be attributed to the ordering intervention under a fixed budget.

### Recommendation

Do not treat KEEP-A1 or KEEP-A3 as a validated fixed-budget parent for KEEP-B. Keep V2 as the supported parent until the adaptive schedule can be held to a matched budget trace and this control requirement is validated before any new closed-loop run. No KEEP-B run is launched by this analysis.
"""
    master = root / "KEEP_A01_MASTER_REPORT.md"
    old = master.read_text()
    marker = "## Final interpretation and strict budget audit"
    if marker in old:
        old = old[:old.index(marker)].rstrip() + "\n"
    master.write_text(old + body)
    (root / "NEXT_EXPERIMENT_RECOMMENDATION.md").write_text(
        "# Next experiment recommendation\n\n"
        "The strict V2 per-layer budget audit failed on matched RGB and robot-state inputs. KEEP-A1 and KEEP-A3 changed layer row counts because the entropy-adaptive schedule changed with cache contents. The measured outcomes do not isolate persistence ordering at a fixed compute budget. Keep V2 as the parent for subsequent work. A future fixed-budget study would need a frozen matched V2 schedule trace, followed by a new pre-registered run and parity validation before policy evaluation. KEEP-B is not recommended from this result set.\n")
    (root / "EXPERIMENT_LIMITATIONS.md").write_text(
        "# Limitations\n\n"
        "The benchmark contains 36 scenario identities per arm, with only three tasks per suite. It is not a formal noninferiority test or broad LIBERO generalization study. V2 trajectories are historical references, so observations cease to be paired after their states diverge. Exact-input action comparisons use only decisions whose saved RGB and robot state match. Historical V2 records provide action token IDs but not continuous action vectors. K/V reliability is measured at sparse independent-reference events. Most importantly, KEEP-A did not preserve exact V2 per-layer row counts. The adaptive layer schedule differed on matched inputs, so success and latency differences cannot be attributed solely to persistence ordering under a fixed compute budget.\n")

    manifest_path = root / "ARTIFACT_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    refresh = ["ANALYSIS_VALIDATION.json", "summary.json", "RUN_STATUS.json", "RUN_HISTORY.jsonl", "KEEP_A01_MASTER_REPORT.md",
               "NEXT_EXPERIMENT_RECOMMENDATION.md", "EXPERIMENT_LIMITATIONS.md"]
    by_path = {x["path"]: x for x in manifest.get("files", [])}
    for rel in refresh:
        path = root / rel
        by_path[rel] = {"path": rel, "size_bytes": path.stat().st_size, "sha256": sha256(path)}
    manifest["files"] = sorted(by_path.values(), key=lambda x: x["path"])
    write_json(manifest_path, manifest)
    print(json.dumps({"budget_parity": parity, "scientific_control_valid": validation["scientific_control_valid"]}, indent=2))


if __name__ == "__main__":
    main()
