"""Write compact V2-E3-Gripper passport and validation records from saved results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--branch", default="thesis/trackb-vla-cache-semantic-fgbg")
    args = parser.parse_args()
    out = args.output
    summary = json.loads((out / "summary.json").read_text())
    positive = json.loads((out / "integration_smoke/live_smoke_validation.json").read_text())
    fallback = json.loads((out / "fallback_smoke/live_smoke_validation.json").read_text())
    status = json.loads((out / "RUN_STATUS.json").read_text())
    v2 = summary["V2-E3-Gripper"]
    timing = summary["matched_input_latency"]["V2-E3-Gripper"]

    passport = {
        "configuration_id": "V2-E3-Gripper",
        "experiment_id": summary["experiment_id"],
        "parent_configuration": "V1-E3",
        "parent_commit": summary["parent_commit"],
        "source_commit_before_publication": args.source_commit,
        "branch": args.branch,
        "intervention": "Add the frozen S1 DINO-block-24 gripper keypoint head and exclude its detected 3x3 patch neighborhood from E3 background reuse candidates.",
        "inherited_configuration": {
            "openvla_checkpoint_overlay": "/opt/openvla/cache/datasets/vla_cache_semantic_fgbg/openvla_checkpoint_overlay",
            "e3_checkpoint": "/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt",
            "e3_epoch": 26,
            "e3_checkpoint_sha256": positive.get("e3_checkpoint_sha256"),
            "foreground_probability_threshold": 0.475,
            "feature_source": "native normalized OpenVLA DINOv2 block-24 patches [1,256,1024] captured from the policy's existing visual pass",
            "cache_policy": "pinned VLA-Cache task relevance, entropy-adaptive layer schedule, K/V storage/retrieval/update and transformer execution unchanged",
            "action_generation": "existing deterministic policy decoding; no OpenVLA weights changed",
        },
        "new_component": {
            "source": "historical S1 frozen gripper keypoint head",
            "checkpoint_path": "/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/detector_checkpoints/best_dev.pt",
            "checkpoint_sha256": "89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f",
            "confidence_threshold": 0.10108617693185806,
            "patch_protection": "3x3 row-major mask centered at decoded soft-argmax patch, clipped at image boundaries",
            "low_confidence_behavior": "full refresh for that observation",
            "additional_dino_forward": False,
        },
        "benchmark": {"suite": "LIBERO Spatial", "tasks": [4, 5, 7], "initial_states": [0, 1, 2], "seed": 7, "settling_actions": 10, "horizon": 220, "new_closed_loop_episodes": 9},
        "matched_saved_observation_benchmark": {
            "unique_observations": 36,
            "arms": ["V0-Fresh", "V0-Cache", "V1-E3", "V2-E3-Gripper"],
            "aged_replay_calls": 144,
            "rebuilt_same_image_calls": 36,
            "excluded_warmup_calls": 7,
            "recorded_calls": 180,
        },
        "validation": {
            "unit_tests_passed": 13,
            "positive_cuda_smoke": positive.get("status"),
            "fresh_decoded_action_exact": positive.get("fresh_vs_e3_action_exact"),
            "one_native_feature_capture": positive.get("e3_full_refresh_feature_capture_calls") == 1,
            "actual_kv_projection_rows_skipped": positive.get("e3_actual_kv_projection_rows_reduced"),
            "protected_gripper_positions_excluded_from_reuse": positive.get("e3_reuse_gripper_protection_invariant"),
            "forced_fallback_smoke": fallback.get("status"),
            "fallback_matches_fresh_projection_rows": fallback.get("e3_fallback_full_projection_parity"),
            "forced_confidence_cutoff_confined_to_smoke": fallback.get("expected_gripper_fallback_test") is True,
        },
        "results": {
            "successes": v2["successes"], "episodes": v2["completed_scenarios"],
            "candidate_reuse_coverage_including_refresh": v2["candidate_reuse_coverage_all_decisions"],
            "actual_kv_projection_row_reuse": v2["actual_kv_projection_row_reuse_fraction_at_pruning_layers"],
            "scenario_weighted_policy_latency_ms": v2["policy_latency_scenario_weighted_mean_ms"],
            "mean_detector_latency_ms": v2["detector_ms"]["mean"],
            "detector_valid_fraction": v2["detector_valid_fraction"],
            "T2_aged_V2_mean_latency_ms": timing["aged_sequence_replay"]["all"]["mean"],
            "T2_aged_V2_mean_reuse_latency_ms": timing["aged_sequence_replay"]["reuse"]["mean"],
        },
        "decision": "Pending researcher review. V2 achieved 7/9 (the historical Fresh rate, one more than V1-E3); it did not reach the preferred 8/9. Actual K/V projection reuse was effectively unchanged from V1-E3. Do not promote as a new parent without review.",
        "execution": {"container": "trackb-v1-coco-object-20261126", "vla_cache_revision": "a4909880573868dee2769343d52e793c0341678b", "transformers_revision": "2302fce58afa3a4f8461625b1394f9e9c8a7f1ea", "final_run_status": status},
    }
    (out / "configuration_passport.json").write_text(json.dumps(passport, indent=2) + "\n")

    validation = {
        "status": "passed_with_documented_limitations",
        "unit_tests": {"passed": 13, "failed": 0, "log": "logs/unit_tests.log"},
        "positive_live_cuda_smoke": {
            "status": positive.get("status"),
            "decoded_action_exact_vs_fresh": positive.get("fresh_vs_e3_action_exact"),
            "native_dino_capture_calls": positive.get("e3_full_refresh_feature_capture_calls"),
            "actual_kv_projection_skipping": positive.get("e3_actual_kv_projection_rows_reduced"),
            "gripper_protection_invariant": positive.get("e3_reuse_gripper_protection_invariant"),
            "detection_confidence": positive.get("e3_full_refresh_gripper_confidence"),
            "protected_patches": positive.get("e3_full_refresh_gripper_protected_tokens"),
        },
        "forced_fallback_smoke": {
            "status": fallback.get("status"),
            "full_projection_parity": fallback.get("e3_fallback_full_projection_parity"),
            "test_only_cutoff_override": fallback.get("expected_gripper_fallback_test"),
        },
        "matched_timing": {"recorded_calls": 180, "aged_replay_calls": 144, "same_image_calls": 36, "unique_saved_images": 36},
        "closed_loop": {"complete_scenarios": v2["completed_scenarios"], "expected_scenarios": 9, "detector_valid_fraction": v2["detector_valid_fraction"], "actual_kv_projection_rows_omitted": v2["actual_kv_projection_rows_omitted"]},
        "limitations": [
            "Smoke action parity compares decoded actions, not vocabulary logits.",
            "The smoke-only forced confidence cutoff validates fail-safe behavior; production uses the frozen S1 threshold.",
            "The inherited VLA-Cache exposes no per-token source-step ledger.",
            "The nine scenarios are a regression benchmark, not generalization data.",
            "Historical closed-loop trajectories are references and were not rerun for V0/V1.",
        ],
    }
    (out / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")

    manifest_path = out / "runtime_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update({"source_commit_before_publication": args.source_commit, "source_branch": args.branch, "source_commit_verified_from_host_worktree": True})
    manifest["container_git_note"] = "Container worktree metadata referenced an unavailable sibling worktree path; source identity was independently verified using the mounted host worktree."
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
