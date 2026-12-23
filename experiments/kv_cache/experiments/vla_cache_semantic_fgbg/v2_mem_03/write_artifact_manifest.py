#!/usr/bin/env python3
"""Write local artifact checksums and retrieval instructions for MEM-03."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--derived-parity", type=Path, required=True)
    a = ap.parse_args()
    root = a.root
    parity = json.loads(a.derived_parity.read_text())
    if not parity.get("valid"):
        raise SystemExit("Need valid exact source-to-derived parity before making final manifest")
    local_names = [
        "README.md", "REPRODUCTION.md", "CALIBRATION_RULES.md",
        "MEM03_MASTER_REPORT.md", "STATIC_DYNAMIC_CLASSIFICATION.md",
        "MEMORY_GRANULARITY_REPORT.md", "EARLY_LAYER_REUSE_OPPORTUNITY.md",
        "RELEVANCE_ENTROPY_RECYCLING.md", "KEEP_ARCHITECTURAL_SPECIFICATION.md",
        "CONFIGURATION_LINEAGE.md", "DATA_AVAILABILITY_AND_LIMITATIONS.md",
        "ANALYSIS_VALIDATION.json", "RUN_STATUS.json", "RUN_HISTORY.jsonl",
        "final_audit_pipeline.log", "mem03c_corrected.log", "mem03d_recycling.log",
        "partition_manifest.json", "ARTIFACT_PROVENANCE_INVENTORY.json",
        "grouping_episode.csv", "grouping_summary.csv",
        "static_episode.csv", "static_summary.csv/static_threshold_summary.csv",
        "static_summary.csv/static_pareto.csv", "static_summary.csv/static_cluster_uncertainty.csv",
        "mem03c_smoke2/mem03c_counterfactual_rows.csv",
        "mem03c_smoke2/mem03c_episode_policy_summary.csv",
        "mem03c_smoke2/mem03c_task_policy_summary.csv",
        "mem03c_smoke2/mem03c_suite_summary.csv",
        "mem03c_smoke2/mem03c_per_layer_row_counts.csv",
        "mem03c_smoke2/mem03c_layer_workload.csv",
        "mem03c_smoke2/mem03c_sequence_length_frequency.csv",
        "mem03c_smoke2/mem03c_accounting_summary.csv",
        "mem03c_smoke2/mem03c_episode_drift_quantiles.csv",
        "mem03c_smoke2/mem03c_episode_drift_quantiles.validation.json",
        "mem03c_smoke2/mem03c_admission_selection.json",
        "mem03d_corrected/mem03d_recycling_summary.csv",
        "mem03d_corrected/mem03d_partial_validation.json",
        "mem03d_corrected/mem03d_summary_validation.json",
        "mem03d_corrected/mem03d_relevance_exposure.csv",
        "mem03c_resume_repair.json", "mem03c_smoke2/mem03c_validation_repair_audit.json",
        "unit_test_results.json",
        "final_validation_tests.log",
        "derived_exact_parity.json",
    ]
    files = []
    local_large = []
    for figure in sorted((root / "figures_mem03").glob("*")):
        if figure.is_file():
            local_names.append(str(figure.relative_to(root)))
    for name in local_names:
        p = root / name
        if p.is_file():
            item = {"path": str(p.resolve()), "bytes": p.stat().st_size, "sha256": sha(p)}
            if p.stat().st_size > 8 * 1024 * 1024:
                item["publication"] = "local-only; excluded from Git"
                local_large.append(item)
            else:
                item["publication"] = "compact artifact"
                files.append(item)
        elif name not in ("RUN_STATUS.json", "ANALYSIS_VALIDATION.json"):
            raise SystemExit(f"Expected final artifact is absent: {p}")
    derived_files = parity.get("derived_episode_checksums", [])
    source_files = [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(a.src.glob("*.py"))]
    manifest = {
        "experiment": "V2-MEM-03",
        "root": str(root.resolve()),
        "parent_campaign_commit": "ca137163972a2f09eaf6bd36233c6df89b2fd494",
        "source_to_derived_parity": {
            "valid": parity.get("valid"),
            "episodes": parity.get("episodes_validated"),
            "source_decision_npz": parity.get("source_npz_rows_checked"),
            "fields_exactly_compared": parity.get("fields"),
            "array_elements_compared": parity.get("array_elements_compared"),
            "derived_sha256_entries": len(derived_files),
            "derived_episode_checksums": derived_files,
        },
        "compact_artifacts": files,
        "analysis_source_files": source_files,
        "large_local_artifacts": local_large + [
            {"path": str((root / "derived").resolve()), "scope": "200 derived per-episode NPZ files; SHA-256 per file is in source-to-derived parity JSON; retain locally; do not commit"},
            {"path": str((root / "mem03d_corrected" / "mem03d_relevance_exposure.csv").resolve()), "scope": "Event-level relevance/schedule exposure rows; SHA-256 is listed above when present; retain locally; do not commit"},
        ],
        "retrieval_instructions": [
            "Use the persistent lab storage path recorded in root and verify each artifact with the listed SHA-256.",
            "The raw V2-GEN-01 campaign remains under experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_gen_01/closed_loop/.",
            "Reproduce MEM-03 with the commands in REPRODUCTION.md and the source commit recorded in CONFIGURATION_LINEAGE.md.",
            "Large event-level CSV/NPZ files are intentionally excluded from Git; obtain them from the local persistent experiment storage path above.",
        ],
    }
    (root / "ARTIFACT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"compact_artifacts": len(files), "derived_checksums": len(derived_files), "manifest": str(root / 'ARTIFACT_MANIFEST.json')}))


if __name__ == "__main__":
    main()
