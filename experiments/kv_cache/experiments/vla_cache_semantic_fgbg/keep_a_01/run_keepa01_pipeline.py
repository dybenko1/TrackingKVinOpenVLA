#!/usr/bin/env python3
"""Persistent sequential KEEP-A-01 GPU campaign supervisor.

The host process is intended to run in a detached tmux session. It calls the
already-running authorized OpenVLA container sequentially and relies on the
V2 runner's atomic per-episode JSON/NPZ writes for safe restart.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
SRC = ROOT / "experiments/kv_cache/experiments/vla_cache_semantic_fgbg"
OUT = ROOT / "experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/keep_a_01"
CONTAINER = "trackb-v1-coco-object-20261126"
CONTAINER_ROOT = "/opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg-v2genmem02"
SELECTION = OUT / "benchmark_selection.json"
STATUS = OUT / "RUN_STATUS.json"
HISTORY = OUT / "RUN_HISTORY.jsonl"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
UNIT_MODULES = (
    "experiments.kv_cache.experiments.vla_cache_semantic_fgbg.keep_a_01.test_persistence_selector",
    "experiments.kv_cache.experiments.vla_cache_semantic_fgbg.test_e3_selector",
    "experiments.kv_cache.experiments.vla_cache_semantic_fgbg.test_v2_gripper_selector",
    "experiments.kv_cache.experiments.vla_cache_semantic_fgbg.test_projection_monitor",
    "experiments.kv_cache.experiments.vla_cache_semantic_fgbg.test_runtime_compat",
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def history(event: str, **values) -> None:
    with HISTORY.open("a") as f:
        f.write(json.dumps({"utc": now(), "event": event, **values}, sort_keys=True) + "\n")
        f.flush(); os.fsync(f.fileno())


def read_selection() -> dict:
    return json.loads(SELECTION.read_text())


def complete_episodes(config: str) -> list[dict]:
    rows = []
    for suite in SUITES:
        folder = OUT / config / suite / "V2-E3-Gripper" / "episodes"
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.json")):
            try:
                row = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if row.get("episode_status") == "complete":
                rows.append(row)
    return rows


def write_completion_ledger() -> None:
    output = OUT / "episode_completion_ledger.csv"
    fields = ("configuration", "suite", "task_id", "initial_state_id", "success", "termination_reason",
              "policy_decisions", "episode_wall_seconds", "record_path")
    with output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for config in ("keep_a_s1", "keep_a_s3"):
            for row in complete_episodes(config):
                w.writerow({"configuration": config, "suite": row["suite"], "task_id": row["task_id"],
                            "initial_state_id": row["initial_state_id"], "success": int(row["success"]),
                            "termination_reason": row.get("termination_reason"), "policy_decisions": row.get("policy_decisions"),
                            "episode_wall_seconds": row.get("episode_wall_seconds"),
                            "record_path": str((OUT / config / row["suite"] / "V2-E3-Gripper" / "episodes" /
                                                f"{row['task_id']}_{row['initial_state_id']}.json").relative_to(ROOT))})


def status(stage: str, **values) -> None:
    old = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    if stage != "failed_recoverable":
        old.pop("error", None)
    completed = {config: len(complete_episodes(config)) for config in ("keep_a_s1", "keep_a_s3")}
    old.update({"experiment": "KEEP-A-01", "state": stage, "stage": stage,
                "updated_at_utc": now(), "completed_new_episodes": sum(completed.values()),
                "configurations": {"keep_a_s1": {"completed": completed["keep_a_s1"], "planned": 36},
                                   "keep_a_s3": {"completed": completed["keep_a_s3"], "planned": 36}}, **values})
    atomic_json(STATUS, old)
    write_completion_ledger()


def build_container_script(suite: str, config: str, *, smoke: bool) -> str:
    selection = read_selection()
    scenarios = [x for x in selection["scenarios"] if x["suite"] == suite]
    remote_out_root = Path(CONTAINER_ROOT) / OUT.relative_to(ROOT)
    out = remote_out_root / "validation" / config if smoke else remote_out_root / config
    threshold = 1 if config == "keep_a_s1" else 3
    command = [
        "python", str(Path(CONTAINER_ROOT) / "experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_gen_01/gen01_runner.py"), "--suite", suite,
        "--arm", "V2-E3-Gripper", "--checkpoint-map", str(remote_out_root / "checkpoint_map.json"),
        "--output", str(out), "--seed", "7", "--settling-steps", "10",
    ]
    if config != "v2_e3_gripper":
        command += ["--keep-a-streak", str(threshold)]
    if smoke:
        command += ["--scenario", "0:28", "--max-decisions", "2", "--parity-check"]
        suite = "libero_spatial"
        command[command.index("--suite") + 1] = suite
    else:
        for item in scenarios:
            command += ["--scenario", f"{item['task_id']}:{item['initial_state_id']}"]
    quote = subprocess.list2cmdline  # commands consist of controlled path/ID arguments
    pyline = " ".join(quote([x]) for x in command)
    exp = str(remote_out_root)
    return f"""set -e
export OPENVLA_ROOT=/opt/openvla
export HF_HOME=/opt/openvla/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLA_CACHE_CHECKPOINT=/opt/openvla/cache/datasets/vla_cache_semantic_fgbg/openvla_checkpoint_overlay
export VLA_CACHE_S1_ROOT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation
export LIBERO_CONFIG_PATH={exp}/runtime/libero_config
export NUMBA_CACHE_DIR={exp}/runtime/numba_cache
export MPLCONFIGDIR={exp}/runtime/matplotlib
export HOME={exp}/runtime/home
export PYTHONPATH=/opt/openvla/cache/references/vla-cache-a490988/src/openvla:/opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg-v2genmem02/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/compat:/opt/openvla/cache/venvs/v1-coco-eval-opencv:/opt/openvla/cache/references/transformers-2302fce58afa3a4f8461625b1394f9e9c8a7f1ea/src:/opt/openvla/cache/datasets/vla_cache_semantic_fgbg/runtime_site:/opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg-v2genmem02
mkdir -p "$LIBERO_CONFIG_PATH" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$HOME"
test -f "$LIBERO_CONFIG_PATH/config.yaml" || printf 'assets: /opt/LIBERO/libero/libero/assets\\nbddl_files: /opt/LIBERO/libero/libero/bddl_files\\nbenchmark_root: /opt/LIBERO/libero/libero\\ndatasets: /opt/LIBERO/libero/datasets\\ninit_states: /opt/LIBERO/libero/libero/init_files\\n' > "$LIBERO_CONFIG_PATH/config.yaml"
cd {CONTAINER_ROOT}
{pyline}
"""


def execute(name: str, script: str, logfile: Path, *, stage: str, retry_limit: int = 2) -> None:
    logfile.parent.mkdir(parents=True, exist_ok=True)
    command = ["docker", "exec", CONTAINER, "bash", "-lc", script]
    for attempt in range(retry_limit + 1):
        status(stage, active_job=name, attempt=attempt + 1, worker_pid=os.getpid(), active_log=str(logfile))
        history("job_started", job=name, attempt=attempt + 1, command=command, log=str(logfile))
        with logfile.open("a") as log:
            log.write(f"\n[{now()}] START {name} attempt {attempt+1}\n"); log.flush()
            proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                time.sleep(20)
                status(stage, active_job=name, attempt=attempt + 1, child_pid=proc.pid,
                       active_log=str(logfile), restartable=True)
            rc = proc.returncode
            log.write(f"[{now()}] EXIT {name} rc={rc}\n"); log.flush()
        history("job_finished", job=name, attempt=attempt + 1, return_code=rc)
        if rc == 0:
            return
        if attempt < retry_limit:
            time.sleep(min(30 * (attempt + 1), 90))
    raise RuntimeError(f"{name} failed after {retry_limit+1} attempts; inspect {logfile}")


def run_smokes() -> None:
    tasks = [("libero_spatial", "v2_e3_gripper"), ("libero_spatial", "keep_a_s1"), ("libero_spatial", "keep_a_s3")]
    for suite, config in tasks:
        execute(f"smoke_{config}", build_container_script(suite, config, smoke=True),
                OUT / "logs" / f"smoke_{config}.log", stage="live_integration_smoke")
    # Smoke comparison uses NumPy in the host environment and is read-only.
    command = [sys.executable, str(SRC / "keep_a_01/validate_smoke.py"), "--root", str(OUT)]
    with (OUT / "logs/integration_smoke_validation.log").open("a") as f:
        proc = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError("cross-configuration smoke validation failed; see integration_smoke_validation.log")
    history("live_integration_smoke_passed", validation=str(OUT / "INTEGRATION_SMOKE_VALIDATION.json"))


def run_campaign() -> None:
    for config in ("keep_a_s1", "keep_a_s3"):
        for suite in SUITES:
            execute(f"{config}_{suite}", build_container_script(suite, config, smoke=False),
                    OUT / "logs" / f"{config}_{suite}.log", stage="closed_loop_policy_evaluation")
            status("closed_loop_policy_evaluation", last_completed_job=f"{config}_{suite}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-smoke", action="store_true", help="for recovery only after a verified smoke artifact exists")
    p.add_argument("--smoke-only", action="store_true", help="run live validation and return before the 72-episode campaign")
    a = p.parse_args()
    if not SELECTION.is_file():
        raise SystemExit(f"benchmark selection is missing: {SELECTION}")
    if a.skip_smoke:
        validation = json.loads((OUT / "INTEGRATION_SMOKE_VALIDATION.json").read_text())
        if validation.get("valid") is not True:
            raise SystemExit("refusing to skip an unverified live smoke")
    status("supervisor_started", host_pid=os.getpid(), resumable=True, tmux_expected="keep-a-01")
    history("supervisor_started", pid=os.getpid(), resume=a.resume)
    try:
        # The script in the container is independently runnable and logs its
        # own versions. The initial model-free tests ran before this worker.
        if not a.skip_smoke:
            run_smokes()
        status("smoke_passed", smoke_validation=str(OUT / "INTEGRATION_SMOKE_VALIDATION.json"))
        if a.smoke_only:
            history("smoke_only_completed", validation=str(OUT / "INTEGRATION_SMOKE_VALIDATION.json"))
            return 0
        run_campaign()
        status("episodes_complete", active_job=None)
        finalizer = SRC / "keep_a_01/finalize_keepa01.py"
        if not finalizer.is_file():
            raise RuntimeError(f"finalizer not yet present at {finalizer}")
        subprocess.run([sys.executable, str(finalizer), "--root", str(OUT)], cwd=ROOT, check=True)
        status("analysis_validated", active_job=None)
        history("analysis_validated", report=str(OUT / "KEEP_A01_MASTER_REPORT.md"))
        return 0
    except Exception as exc:
        status("failed_recoverable", error=repr(exc), active_job=None,
               resume_command=f"python3 {SRC / 'keep_a_01/run_keepa01_pipeline.py'} --resume --skip-smoke")
        history("pipeline_failed", error=repr(exc))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
