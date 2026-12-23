#!/usr/bin/env python3
"""Require exact live V2/KEEP-A parity where the selected lists are identical."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SUITE = "libero_spatial"
TASK = 0
STATE = 28
STEPS = (0, 1)
FULL_REFRESH_FIELDS = (
    "rgb_policy_input", "robot_state", "action_token_ids", "action_vector",
    "scores", "foreground", "gripper", "background_candidates",
    "task_relevant_background", "task_relevance_top120", "selector_reusable",
    "processed_by_layer", "age_before", "age_after", "kv_source_step",
    "runtime_reusable_positions", "runtime_layer_schedule",
)
SELECTOR_FIELDS = (
    "rgb_policy_input", "robot_state", "scores", "foreground", "gripper",
    "background_candidates", "task_relevant_background", "task_relevance_top120",
    "selector_reusable", "runtime_layer_schedule",
)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {name: z[name].copy() for name in z.files}


def validate(root: Path) -> dict:
    arms = {"v2": root / "validation/v2_e3_gripper", "s1": root / "validation/keep_a_s1", "s3": root / "validation/keep_a_s3"}
    validation_docs = {}
    memories = {}
    for label, arm_root in arms.items():
        vp = arm_root / "validation" / SUITE / f"{TASK}_{STATE}.json"
        doc = json.loads(vp.read_text())
        if doc.get("all_passed") is not True or len(doc.get("decisions", [])) != 2:
            raise RuntimeError(f"{label} independent-cache parity did not pass for two decisions")
        for d in doc["decisions"]:
            if not all(d["parity"].values()):
                raise RuntimeError(f"{label} parity fields failed at step {d['decision']}: {d['parity']}")
        validation_docs[label] = doc
        memories[label] = {}
        for step in STEPS:
            p = arm_root / SUITE / "V2-E3-Gripper" / "memory" / f"{TASK}_{STATE}" / f"{step:04d}.npz"
            memories[label][step] = load_npz(p)

    matched = {}
    for label in ("s1", "s3"):
        checks = {}
        for step in STEPS:
            base, treatment = memories["v2"][step], memories[label][step]
            fields = FULL_REFRESH_FIELDS if step == 0 else SELECTOR_FIELDS
            for name in fields:
                if name not in base or name not in treatment:
                    raise RuntimeError(f"missing {name} in live validation step {step} ({label})")
                if not np.array_equal(base[name], treatment[name]):
                    raise RuntimeError(f"V2/{label} smoke mismatch in {name}, step {step}")
            base_positions = (np.flatnonzero(base["selector_reusable"]) + 1).astype(np.int64)
            ordered = treatment.get("keepa_ordered_positions")
            if ordered is None or not np.array_equal(np.sort(ordered.astype(np.int64)), np.sort(base_positions)):
                raise RuntimeError(f"{label} changed the V2 eligible population at step {step}")
            if step == 0:
                if not np.array_equal(base_positions, ordered.astype(np.int64)):
                    raise RuntimeError(f"{label} changed ordering during the independent full refresh")
                if validation_docs["v2"]["decisions"][step]["cache"] != validation_docs[label]["decisions"][step]["cache"]:
                    raise RuntimeError(f"full-refresh K/V/attention cache differs between V2 and {label}")
                checks[str(step)] = {"full_refresh_arrays_exact": True, "outgoing_cache_hash_exact": True,
                                     "eligible_population_exact": True, "policy_action_exact": True}
            else:
                v2doc = validation_docs["v2"]["decisions"][step]
                tdoc = validation_docs[label]["decisions"][step]
                # Selection changes membership at the existing fixed prefix budgets,
                # so downstream K/V and action values may legitimately diverge.
                if v2doc["projection_rows"] != tdoc["projection_rows"] or v2doc["hidden_rows"] != tdoc["hidden_rows"]:
                    raise RuntimeError(f"{label} changed a K/V or hidden-row computation budget at step {step}")
                if not np.array_equal(base["runtime_layer_schedule"], treatment["runtime_layer_schedule"]):
                    raise RuntimeError(f"{label} changed the inherited adaptive layer schedule at step {step}")
                expected_ids = (np.flatnonzero(treatment["keepa_persistent_mask"]) + 1).astype(np.int64)
                if len(expected_ids) and not np.array_equal(ordered[:len(expected_ids)], expected_ids):
                    raise RuntimeError(f"{label} did not prioritize persistent eligible patches at step {step}")
                checks[str(step)] = {
                    "input_and_semantic_selection_exact": True,
                    "eligible_population_exact": True,
                    "reuse_budget_and_projection_rows_exact": True,
                    "adaptive_schedule_exact": True,
                    "persistent_ordering_rule_exact": True,
                    "action_or_outgoing_cache_equality_required": False,
                    "observed_action_exact": bool(np.array_equal(base["action_vector"], treatment["action_vector"])),
                    "observed_outgoing_cache_hash_exact": bool(v2doc["cache"] == tdoc["cache"]),
                }
        matched[label] = checks
    result = {
        "valid": True,
        "status": "passed",
        "scenario": {"suite": SUITE, "task_id": TASK, "initial_state_id": STATE, "seed": 7, "steps": 2},
        "per_configuration_uninstrumented_replay_parity": {
            name: {"passed": True, "decisions": 2,
                  "checks": [d["parity"] for d in doc["decisions"]]}
            for name, doc in validation_docs.items()
        },
        "cross_configuration_identical_prefix_parity": matched,
        "interpretation": "The independent full refresh must match V2 exactly. The first selective decision keeps the same candidate population, layer schedule, and projection-row budget; it may intentionally choose a different prefix membership, so K/V values and actions are compared as observations rather than parity gates.",
    }
    (root / "INTEGRATION_SMOKE_VALIDATION.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(validate(a.root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
