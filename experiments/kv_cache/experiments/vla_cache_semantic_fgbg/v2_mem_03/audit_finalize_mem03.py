#!/usr/bin/env python3
"""Detached CPU-only final audit and report pipeline for V2-MEM-03."""
from __future__ import annotations
import json
import hashlib
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[4]
OUT = ROOT / "experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_mem_03"
GEN = ROOT / "experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_gen_01"
STATUS = OUT / "RUN_STATUS.json"
HISTORY = OUT / "RUN_HISTORY.jsonl"
LOG = OUT / "final_audit_pipeline.log"


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, doc):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    os.replace(tmp, path)


def event(**fields):
    fields["utc"] = now()
    with HISTORY.open("a") as f:
        f.write(json.dumps(fields, sort_keys=True) + "\n")


def valid_exact_parity_checkpoint():
    """Use the already completed exact audit when its durable checkpoint is intact.

    This avoids repeating a 13B-element source/derived comparison merely to
    resume a later CPU-only stage. The partition and per-episode derived digest
    metadata must agree with the completed audit before it is reused.
    """
    report_path = OUT / "derived_exact_parity.json"
    progress_path = OUT / "derived_exact_parity.progress.json"
    partition_path = OUT / "partition_manifest.json"
    try:
        report = json.loads(report_path.read_text())
        progress = json.loads(progress_path.read_text())
        partition_hash = hashlib.sha256(partition_path.read_bytes()).hexdigest()
        report_map = {x["episode"]: x["derived_sha256"] for x in report["derived_episode_checksums"]}
        progress_map = {x["episode"]: x["derived_sha256"] for x in progress["episode_results"]}
        return bool(
            report.get("valid") is True
            and report.get("episodes_validated") == 200
            and report.get("source_npz_rows_checked") == 42376
            and report.get("error_count") == 0
            and progress.get("episodes_completed") == 200
            and progress.get("episodes_expected") == 200
            and progress.get("partition_sha256") == partition_hash
            and len(report_map) == len(progress_map) == 200
            and report_map == progress_map
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def command(name, args, state):
    state["final_audit"]["stage"] = name
    state["final_audit"]["stage_started_utc"] = now()
    state["final_audit"]["last_command"] = [str(x) for x in args]
    atomic_json(STATUS, state)
    event(event="final_audit_stage_started", stage=name, command=[str(x) for x in args])
    with LOG.open("a") as f:
        f.write(f"\n[{now()}] START {name}: {args}\n")
        f.flush()
        rc = subprocess.call([str(x) for x in args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        f.write(f"[{now()}] END {name}: exit={rc}\n")
    state["final_audit"]["last_exit_code"] = rc
    state["final_audit"]["last_stage_finished_utc"] = now()
    atomic_json(STATUS, state)
    event(event="final_audit_stage_finished", stage=name, exit_code=rc)
    if rc:
        raise RuntimeError(f"{name} exited {rc}; see {LOG}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATUS.read_text())
    state["status"] = "final_audit_running"
    state["final_audit"] = {"status": "running", "pid": os.getpid(), "started_utc": now(), "log": str(LOG),
                            "restartable": True, "parity_checkpoint": str(OUT/"derived_exact_parity.progress.json")}
    atomic_json(STATUS, state)
    event(event="final_audit_pipeline_started", pid=os.getpid(), log=str(LOG), mode="CPU-only; no inference, training, or rollouts")
    try:
        if valid_exact_parity_checkpoint():
            state["final_audit"]["stage"] = "full_exact_source_derived_parity"
            state["final_audit"]["stage_started_utc"] = now()
            state["final_audit"]["last_command"] = ["reuse validated derived_exact_parity.json checkpoint"]
            state["final_audit"]["last_exit_code"] = 0
            state["final_audit"]["last_stage_finished_utc"] = now()
            atomic_json(STATUS, state)
            event(event="final_audit_stage_checkpoint_reused", stage="full_exact_source_derived_parity",
                  checkpoint=str(OUT/"derived_exact_parity.json"), reason="valid 200-episode exact parity checkpoint and matching partition/digest metadata")
            with LOG.open("a") as f:
                f.write(f"\n[{now()}] REUSE full_exact_source_derived_parity: validated 200 episodes / 42,376 rows; matching partition and derived digest metadata\n")
        else:
            command("full_exact_source_derived_parity", [sys.executable, "-u", SRC/"validate_derived.py",
                "--closed-loop", GEN/"closed_loop", "--partition", OUT/"partition_manifest.json",
                "--derived", OUT/"derived", "--out", OUT/"derived_exact_parity.json", "--resume"], state)
        command("retained_row_drift_quantiles", [sys.executable, "-u", SRC/"compute_early_drift_quantiles.py",
            "--derived", OUT/"derived", "--ledger-root", GEN/"closed_loop", "--partition", OUT/"partition_manifest.json",
            "--counterfactual-csv", OUT/"mem03c_smoke2/mem03c_counterfactual_rows.csv",
            "--out", OUT/"mem03c_smoke2/mem03c_episode_drift_quantiles.csv", "--resume"], state)
        command("freeze_keep_b_admission", [sys.executable, SRC/"select_keepb_admission.py",
            "--drift-quantiles", OUT/"mem03c_smoke2/mem03c_episode_drift_quantiles.csv",
            "--summary", OUT/"mem03c_smoke2/mem03c_summary_validation.json",
            "--validation", OUT/"mem03c_smoke2/mem03c_episode_drift_quantiles.validation.json",
            "--out", OUT/"mem03c_smoke2/mem03c_admission_selection.json"], state)
        command("generate_mem03c_figures", [sys.executable, SRC/"plot_early.py",
            "--summary-dir", OUT/"mem03c_smoke2", "--out", OUT/"figures_mem03"], state)
        package = "experiments.kv_cache.experiments.vla_cache_semantic_fgbg.v2_mem_03."
        test_args = [sys.executable, "-m", "unittest", *(package + n for n in (
            "test_mem03_invariants", "test_static_invariants", "test_recycling", "test_early_summary")), "-v"]
        command("focused_cpu_tests", test_args, state)
        command("generate_reports", [sys.executable, SRC/"finalize_reports.py", "--root", OUT], state)
        command("cross_workstream_validation", [sys.executable, SRC/"validate_final.py", "--root", OUT,
            "--out", OUT/"ANALYSIS_VALIDATION.json"], state)
        command("artifact_checksums_and_retrieval_manifest", [sys.executable, SRC/"write_artifact_manifest.py",
            "--root", OUT, "--src", SRC, "--derived-parity", OUT/"derived_exact_parity.json"], state)
        state["status"] = "analysis_validated_publication_pending"
        state["final_audit"].update({"status": "complete", "finished_utc": now(), "last_stage": "artifact_checksums_and_retrieval_manifest"})
        state["next_steps"] = ["Review final report and compact artifacts", "Publish validated source, reports, tests, and figures to thesis/trackb-vla-cache-semantic-fgbg", "Verify remote commit and artifact links"]
        atomic_json(STATUS, state)
        event(event="final_audit_pipeline_complete", validation=str(OUT/"ANALYSIS_VALIDATION.json"), manifest=str(OUT/"ARTIFACT_MANIFEST.json"))
    except Exception as e:
        state["status"] = "final_audit_failed_recoverable"
        state["final_audit"].update({"status": "failed", "error": repr(e), "failed_utc": now(), "log": str(LOG)})
        atomic_json(STATUS, state)
        event(event="final_audit_pipeline_failed", error=repr(e), log=str(LOG))
        raise


if __name__ == "__main__":
    main()
