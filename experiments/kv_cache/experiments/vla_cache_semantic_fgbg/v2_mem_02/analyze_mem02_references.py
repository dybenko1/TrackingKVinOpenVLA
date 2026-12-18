#!/usr/bin/env python3
"""CPU analysis of sampled matched full-refresh K/V and action references."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LAYER_GROUPS = ((0, 1, "0-1"), (2, 5, "2-5"), (6, 8, "6-8"),
                (9, 10, "9-10"), (11, 31, "11-31"))
AGE_BINS = ((1, 2, "1-2"), (3, 5, "3-5"), (6, 10, "6-10"),
            (11, 20, "11-20"), (21, 40, "21-40"), (41, 80, "41-80"), (81, 10**9, "81+"))
CATEGORY = {0: "GRIPPER", 1: "FOREGROUND", 2: "RELEVANT_BACKGROUND", 3: "BACKGROUND", 255: "UNKNOWN"}
ANALYSIS_LAYERS = (0, 2, 6, 9, 11, 15, 31)
TAU = 0.05570436269044876


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text(""); return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def _age_bin(age):
    if age <= 0: return "0"
    for lo, hi, label in AGE_BINS:
        if lo <= age <= hi: return label
    return "unknown"


def _sample_id(path):
    return path.stem.replace("decision_", "")


def analyze(reference_root: Path, out: Path):
    # Keep only paths in memory. A sample contains full per-layer K/V arrays;
    # retaining all decompressed NPZs at once can exceed Jetson host RAM.
    sample_paths = sorted(p for p in reference_root.rglob("*.npz")
                          if p.parent.name == "mem02_reference")
    if not sample_paths:
        raise ValueError(f"no sampled mem02_reference NPZ files under {reference_root}")

    layer_rows = []
    patch_rows = []
    action_rows = []
    opportunity_acc = defaultdict(lambda: {"n": 0, "potential": 0, "fresh_error": [], "actual_reused": 0,
                                            "actual_processed": 0, "eligible": 0, "low_adj": 0,
                                            "low_src": 0, "rel_l2": [], "cos": []})
    fixed_n = event_n = 0
    sample_manifest_rows = []
    for sample_path in sample_paths:
        with np.load(sample_path, allow_pickle=False) as z:
            s = {k: np.asarray(z[k]) for k in z.files}
        s["path"] = str(sample_path)
        s["episode"] = sample_path.stem.split("_decision_")[0]
        suite = str(s.get("suite", "unknown"))
        # Suite/task/state are included in the enclosing runner tree. Derive
        # identifiers from ancestry without depending on model outputs.
        parts = Path(s["path"]).parts
        arm_idx = next((i for i, part in enumerate(parts) if part == "V2-E3-Gripper"), None)
        if arm_idx is not None and arm_idx >= 2:
            suite = parts[arm_idx - 1].replace("libero_", "")
        # Runner stores samples directly in mem02_reference/ as
        # <task>_<state>_decision_<step>.npz (there is no scenario directory).
        # Derive IDs from that immutable filename rather than the directory
        # immediately below the arm, which is the literal "mem02_reference".
        import re
        match = re.fullmatch(r"(\d+)_(\d+)_decision_(\d+)", Path(s["path"]).stem)
        if match is None:
            raise ValueError(f"unrecognized sampled-reference filename: {s['path']}")
        task, state, filename_decision = map(int, match.groups())
        decision = int(np.asarray(s["decision"]).item())
        if decision != filename_decision:
            raise ValueError(f"sample decision mismatch in {s['path']}: array={decision} filename={filename_decision}")
        fixed = bool(np.asarray(s["fixed_sample"]).item())
        event = bool(np.asarray(s["aged_drift_event"]).item())
        fixed_n += int(fixed); event_n += int(event)
        ids = np.asarray(s["patch_ids"], np.int64)
        categories = np.asarray(s["categories"], np.uint8)
        previous_categories = np.asarray(s["previous_categories"], np.uint8)
        processed = np.asarray(s["processed_by_layer"], bool)
        ages = np.asarray(s["source_age_before"], np.int32)
        incoming_ages = np.asarray(s["incoming_age_by_layer"], np.int32)
        known = np.asarray(s["incoming_source_known_by_layer"], bool)
        adj = np.asarray(s["consecutive_cosine_distance"], np.float32)
        src = np.asarray(s["source_relative_cosine_distance"], np.float32)
        reused_ids = np.asarray(s.get("eligible_reused_patch_ids", []), np.int64)
        reused_mask = np.zeros(256, bool); reused_mask[reused_ids[(reused_ids >= 0) & (reused_ids < 256)]] = True
        sample_manifest_rows.append({"sample": sample_path.name, "decision": decision,
            "fixed": fixed, "aged_drift_event": event,
            "current_reused_positions": int(reused_ids.size),
            "incoming_positions_compared": int(ids.size)})
        for layer in ANALYSIS_LAYERS:
            for pos, patch in enumerate(ids):
                cat = int(categories[patch]); age = int(ages[layer, patch])
                processed_now = bool(processed[layer, patch])
                error_rows = []
                for tensor in ("key", "value"):
                    out_l2 = float(s[f"outgoing_{tensor}_relative_l2"][layer, patch])
                    out_cos = float(s[f"outgoing_{tensor}_cosine_distance"][layer, patch])
                    in_l2 = float(s[f"incoming_{tensor}_relative_l2"][layer, patch])
                    in_cos = float(s[f"incoming_{tensor}_cosine_distance"][layer, patch])
                    error_rows.append((tensor, out_l2, out_cos, in_l2, in_cos))
                    # D: directly measure retained actual K/V error. For rows
                    # actually recomputed, outgoing error is not evidence about
                    # whether that recomputation could have been skipped.
                    if not processed_now:
                        layer_rows.append({"suite": suite, "task_id": task, "state_id": state,
                            "decision": decision, "sample_type": "fixed" if fixed else "aged_drift_event",
                            "layer": layer, "tensor": tensor, "patch": int(patch),
                            "previous_category": CATEGORY.get(int(previous_categories[patch]), "UNKNOWN"),
                            "current_category": CATEGORY.get(cat, "UNKNOWN"), "incoming_age": age,
                            "age_bin": _age_bin(age), "background_streak": None,
                            "consecutive_feature_distance": float(adj[patch]),
                            "source_relative_feature_distance": float(src[layer, patch]),
                            "relative_l2_error": out_l2, "cosine_distance_error": out_cos,
                            "reference_boundary": "post-block-24 K/V at identical absolute visual position"})
                    # F: incoming K/V is captured before this decision's
                    # overwrite; evaluate hypothetical skipping only for rows
                    # actually recomputed and currently eligible background.
                    is_bg = cat in (2, 3)
                    if processed_now and is_bg and known[layer, patch]:
                        for lo, hi, label in LAYER_GROUPS:
                            if lo <= layer <= hi:
                                key = (suite, label, tensor)
                                acc = opportunity_acc[key]
                                acc["n"] += 1; acc["actual_processed"] += 1; acc["eligible"] += 1
                                acc["fresh_error"].append(in_l2); acc["rel_l2"].append(in_l2); acc["cos"].append(in_cos)
                                if np.isfinite(adj[patch]) and adj[patch] <= TAU: acc["low_adj"] += 1
                                if np.isfinite(src[layer, patch]) and src[layer, patch] <= TAU: acc["low_src"] += 1
                                if in_l2 <= .05: acc["potential"] += 1
                                break
                    elif not processed_now and is_bg:
                        for lo, hi, label in LAYER_GROUPS:
                            if lo <= layer <= hi:
                                acc = opportunity_acc[(suite, label, tensor)]
                                acc["actual_reused"] += 1; acc["eligible"] += 1
                                break
        policy_action = np.asarray(s["policy_action"], np.float32).reshape(-1)
        fresh_action = np.asarray(s["fresh_action"], np.float32).reshape(-1)
        policy_tok = np.asarray(s["policy_action_token_ids"], np.int64)
        fresh_tok = np.asarray(s["fresh_action_token_ids"], np.int64)
        reused_actual = (~processed) & np.isin(np.arange(256)[None, :], reused_ids)
        patch_l2 = np.concatenate([np.asarray(s[f"outgoing_{t}_relative_l2"], np.float32)[reused_actual] for t in ("key", "value")])
        incoming_age_vals = ages[reused_actual]
        action_rows.append({"suite": suite, "task_id": task, "state_id": state, "decision": decision,
            "sample_fixed": fixed, "sample_aged_drift_event": event,
            "exact_action_vector_match": bool(np.asarray(s["action_exact_match"]).item()),
            "action_l2": float(np.linalg.norm(policy_action - fresh_action)),
            "translation_l2": float(np.linalg.norm(policy_action[:3] - fresh_action[:3])),
            "rotation_l2": float(np.linalg.norm(policy_action[3:6] - fresh_action[3:6])),
            "gripper_command_disagreement": bool(policy_action[-1] != fresh_action[-1]),
            "action_token_exact_match": bool(policy_tok.shape == fresh_tok.shape and np.array_equal(policy_tok, fresh_tok)),
            "action_tokens_available": bool(policy_tok.size and fresh_tok.size),
            "action_score_margins_available": False,
            "action_max_abs_error": float(np.asarray(s["action_max_abs_error"]).item()),
            "cache_unchanged_after_reference": bool(np.asarray(s["cache_unchanged_after_reference"]).item()),
            "actual_reused_patch_count": int(reused_mask.sum()),
            "mean_retained_kv_relative_l2": float(np.nanmean(patch_l2)) if patch_l2.size else None,
            "mean_incoming_reused_source_age": float(np.mean(incoming_age_vals[incoming_age_vals >= 0])) if np.any(incoming_age_vals >= 0) else None,
            "mean_feature_drift_reused": float(np.nanmean(adj[reused_mask])) if reused_mask.any() else None,
            "mean_source_feature_drift_reused": float(np.nanmean(src[:, reused_mask])) if reused_mask.any() else None})

    opportunity_rows = []
    for (suite, group, tensor), acc in sorted(opportunity_acc.items()):
        opportunity_rows.append({"suite": suite, "layer_group": group, "tensor": tensor,
            "eligible_patch_layer_rows": acc["eligible"], "actually_processed_eligible_bg_rows": acc["actual_processed"],
            "actually_reused_eligible_bg_rows": acc["actual_reused"],
            "low_adjacent_drift_rows_le_frozen_tau": acc["low_adj"],
            "low_source_drift_rows_le_frozen_tau": acc["low_src"],
            "incoming_reference_rows_relative_l2_le_0_05_descriptive_only": acc["potential"],
            "mean_incoming_relative_l2_for_recomputed_bg": float(np.mean(acc["rel_l2"])) if acc["rel_l2"] else None,
            "p95_incoming_relative_l2_for_recomputed_bg": float(np.quantile(acc["rel_l2"], .95)) if acc["rel_l2"] else None,
            "mean_incoming_cosine_distance_for_recomputed_bg": float(np.mean(acc["cos"])) if acc["cos"] else None,
            "safe_threshold_claim": False})

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "mem02d_kv_error_by_layer_category_age.csv", layer_rows)
    write_csv(out / "mem02e_action_deviations.csv", action_rows)
    write_csv(out / "mem02f_layer_reuse_opportunity.csv", opportunity_rows)
    write_csv(out / "mem02d_samples.csv", sample_manifest_rows)
    summary = {"reference_samples": len(sample_paths), "fixed_samples": fixed_n, "aged_drift_event_samples": event_n,
        "maximum_per_episode": 4, "layers_analyzed": list(ANALYSIS_LAYERS),
        "action_score_margins_available": False,
        "error_semantics": "Incoming K/V is compared before current overwrite; outgoing retained K/V is compared after current decision. Current recomputation outgoing error is never labeled as hypothetical skip error.",
        "limitations": ["Observational matched-input cache error is not causal evidence of task failure.",
            "No threshold for safe reuse is asserted; 0.05 appears only as a descriptive bin.",
            "Sampled reference decisions are deliberately separated into fixed-index and event-triggered groups."]}
    (out / "mem02d_evidence_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    analyze(args.reference_root, args.output)


if __name__ == "__main__":
    main()
