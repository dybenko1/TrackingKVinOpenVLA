#!/usr/bin/env python3
"""Validate and freeze the KEEP-B-01 live two-decision preflight evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


PARITY_FIELDS = (
    "action_exact", "action_tokens_exact", "semantic_and_selector_masks_exact",
    "task_relevance_top120_exact", "layer_schedule_and_positions_exact",
    "per_layer_projection_rows_exact", "absolute_layer_rows_exact",
    "outgoing_kv_and_previous_attention_exact",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    root = a.preflight / "live"
    runs = {}
    for arm in ("V2-E3-Gripper", "KEEP-B50"):
        validation_path = root / arm / "validation/libero_spatial/9_13.json"
        validation = json.loads(validation_path.read_text())
        if validation.get("arm") != arm or validation.get("all_passed") is not True:
            raise SystemExit(f"failed validation for {arm}")
        decisions = validation.get("decisions", [])
        if len(decisions) != 2:
            raise SystemExit(f"{arm}: expected two consecutive decisions, found {len(decisions)}")
        for i, decision in enumerate(decisions):
            missing = [k for k in PARITY_FIELDS if decision.get("parity", {}).get(k) is not True]
            if missing:
                raise SystemExit(f"{arm} decision {i}: failed parity fields {missing}")
            if len(decision.get("hidden_rows", [])) != 32 or len(decision.get("projection_rows", [])) != 32:
                raise SystemExit(f"{arm} decision {i}: expected 32 layer measurements")
        runtime_path = next((root / arm).rglob("RUNTIME_MANIFEST.json"))
        runtime = json.loads(runtime_path.read_text())
        if runtime.get("arm") != arm or runtime.get("experiment_id") != "KEEP-B-01":
            raise SystemExit(f"unexpected runtime manifest for {arm}")
        runs[arm] = {
            "validation_file": str(validation_path),
            "validation_sha256": sha256(validation_path),
            "runtime_manifest": str(runtime_path),
            "runtime_manifest_sha256": sha256(runtime_path),
            "runtime": runtime,
            "decisions": decisions,
        }

    base, treatment = runs["V2-E3-Gripper"]["decisions"], runs["KEEP-B50"]["decisions"]
    if base[0]["hidden_rows"] != treatment[0]["hidden_rows"]:
        raise SystemExit("episode bootstrap differs between V2 and B50")
    if base[0]["projection_rows"] != treatment[0]["projection_rows"]:
        raise SystemExit("episode bootstrap K/V rows differ between V2 and B50")
    # At the first selective decision, only layer 2 may have direct extra
    # admissions. Later layers can subsequently differ through native adaptive
    # schedule evolution, so the report stores both complete observed arrays.
    direct = [b - t for b, t in zip(base[1]["hidden_rows"], treatment[1]["hidden_rows"])]
    if any(v < 0 for v in direct):
        raise SystemExit(f"B50 unexpectedly processed more rows: {direct}")
    if any(direct[i] != 0 for i in [0, 1, *range(6, 32)]):
        raise SystemExit(f"unexpected direct B50 row changes outside layers 2-5: {direct}")
    if direct[2] <= 0:
        raise SystemExit("B50 did not omit additional layer-2 rows")
    b50_selection = treatment[1].get("selection", {})
    admitted = b50_selection.get("keepb_layer2_added_patch_ids", [])
    if int(b50_selection.get("keepb_layer2_added", -1)) != len(admitted):
        raise SystemExit("B50 admitted patch IDs do not match the recorded layer-2 admission count")
    if int(b50_selection.get("keepb_layer2_target", -1)) != int(b50_selection.get("keepb_native_layer2_target", -2)) + len(admitted):
        raise SystemExit("B50 native + additional target does not equal the effective layer-2 target")
    report = {
        "experiment_id": "KEEP-B-01",
        "status": "passed",
        "two_decision_parity": True,
        "b0_equivalence": True,
        "b50_layer2_omission_verified": True,
        "scenario": {"suite": "libero_spatial", "task_id": 9, "initial_state_id": 13,
                     "seed": 7, "settling_steps": 10},
        "parity_fields": list(PARITY_FIELDS),
        "decisions_per_arm": 2,
        "layers_measured": 32,
        "bootstrap_rows_v2": base[0]["hidden_rows"],
        "bootstrap_rows_b50": treatment[0]["hidden_rows"],
        "first_selective_hidden_rows_v2": base[1]["hidden_rows"],
        "first_selective_hidden_rows_b50": treatment[1]["hidden_rows"],
        "direct_layer_row_differences_v2_minus_b50": direct,
        "additional_layer2_rows_omitted": direct[2],
        "additional_k_projection_rows_omitted_layer2": base[1]["projection_rows"][2] - treatment[1]["projection_rows"][2],
        "additional_v_projection_rows_omitted_layer2": base[1]["projection_rows"][2] - treatment[1]["projection_rows"][2],
        "b50_admitted_patch_ids": admitted,
        "b50_admitted_patch_id_count": len(admitted),
        "note": "Differences after layer 2 can arise from the inherited adaptive schedule evolving on each arm's own cache state. This two-step result verifies mechanism execution, not a closed-loop latency or task-success effect.",
        "arms": runs,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "two_decision_parity", "b0_equivalence", "additional_layer2_rows_omitted")}, indent=2))


if __name__ == "__main__":
    main()
