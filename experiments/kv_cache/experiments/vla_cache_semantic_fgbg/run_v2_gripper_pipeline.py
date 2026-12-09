"""Persistent, restartable V2-E3-Gripper validation and regression runner."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper"
VLA = Path("/opt/openvla/cache/references/vla-cache-a490988/src/openvla")
FORK = Path("/opt/openvla/cache/references/transformers-2302fce58afa3a4f8461625b1394f9e9c8a7f1ea/src")
COMPAT = ROOT / "experiments/kv_cache/experiments/vla_cache_semantic_fgbg/compat"
CV2 = Path("/opt/openvla/cache/venvs/v1-coco-eval-opencv")
SITE = Path("/opt/openvla/cache/datasets/vla_cache_semantic_fgbg/runtime_site")
CHECKPOINT = Path("/opt/openvla/cache/datasets/vla_cache_semantic_fgbg/openvla_checkpoint_overlay")
S1_OUTPUT = Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation")
SRC = ROOT / "experiments/kv_cache/experiments/vla_cache_semantic_fgbg"
RUNNER = VLA / "experiments/robot/libero/run_libero_eval.py"
CONDITION = "V2-E3-Gripper"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def history(event: str, **fields) -> None:
    path = OUT / "RUN_HISTORY.jsonl"
    row = {"timestamp_utc": now(), "experiment_id": "VLA-CACHE-SEMANTIC-FGBG-V2-GRIPPER-20261209", "event": event, **fields}
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def count_complete(path: Path) -> int:
    result = path / "scenario_results.jsonl"
    if not result.exists():
        return 0
    done = set()
    for line in result.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("condition") == CONDITION and item.get("episode_status") == "complete":
            done.add((int(item["task_id"]), int(item["initial_state_id"])))
    return len(done)


def make_env() -> dict:
    env = os.environ.copy()
    env.update({
        "HF_HOME": "/opt/openvla/cache/huggingface",
        "TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1",
        "VLA_CACHE_CHECKPOINT": str(CHECKPOINT),
        "VLA_CACHE_S1_ROOT": str(S1_OUTPUT / "gripper"),
        "LIBERO_CONFIG_PATH": str(OUT / "runtime/libero_config"),
        "NUMBA_CACHE_DIR": str(OUT / "runtime/numba_cache"),
        "MPLCONFIGDIR": str(OUT / "runtime/matplotlib"),
        "HOME": str(OUT / "runtime/home"),
        "PYTHONPATH": os.pathsep.join(map(str, (VLA, COMPAT, CV2, FORK, SITE, ROOT))),
    })
    for key in ("LIBERO_CONFIG_PATH", "NUMBA_CACHE_DIR", "MPLCONFIGDIR", "HOME"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    config = Path(env["LIBERO_CONFIG_PATH"]) / "config.yaml"
    if not config.exists():
        config.write_text(
            "assets: /opt/LIBERO/libero/libero/assets\n"
            "bddl_files: /opt/LIBERO/libero/libero/bddl_files\n"
            "benchmark_root: /opt/LIBERO/libero/libero\n"
            "datasets: /opt/LIBERO/libero/datasets\n"
            "init_states: /opt/LIBERO/libero/libero/init_files\n"
        )
    return env


def run_logged(command: list[str], env: dict, log_path: Path, *, cwd: Path = VLA) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    history("command_started", command=command, cwd=str(cwd), log=str(log_path), pid=os.getpid())
    with log_path.open("a") as log:
        log.write(f"\n[{now()}] $ {' '.join(command)}\n")
        log.flush()
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            time.sleep(20)
            stage_status = json.loads((OUT / "RUN_STATUS.json").read_text())
            stage_status["worker_child_pid"] = proc.pid
            stage_status["updated_at_utc"] = now()
            if stage_status.get("stage") == "closed_loop_policy_evaluation":
                stage_status["completed_scenarios"] = count_complete(OUT / "closed_loop")
            atomic_json(OUT / "RUN_STATUS.json", stage_status)
        rc = int(proc.returncode)
    history("command_finished", command=command, cwd=str(cwd), log=str(log_path), return_code=rc)
    return rc


def update(run_status: dict, stage: str, **fields) -> None:
    run_status.update(stage=stage, updated_at_utc=now(), **fields)
    atomic_json(OUT / "RUN_STATUS.json", run_status)
    history("stage", stage=stage, **fields)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    status_path = OUT / "RUN_STATUS.json"
    status = {
        "experiment_id": "VLA-CACHE-SEMANTIC-FGBG-V2-GRIPPER-20261209",
        "protocol_version": "THESIS_EXPERIMENT_MANAGEMENT.md v1.1",
        "status": "running", "stage": "preflight", "started_at_utc": now(),
        "updated_at_utc": now(), "worker_pid": os.getpid(), "host": os.uname().nodename,
        "container": os.environ.get("HOSTNAME"), "branch": "thesis/trackb-vla-cache-semantic-fgbg",
        "parent_commit": "7897c131ebbbc111066f15b9c27352a8f94f4a9c",
        "completed_scenarios": 0, "planned_scenarios": 9, "blockers": [],
        "resume_command": f"python -u {SRC / 'run_v2_gripper_pipeline.py'}",
    }
    atomic_json(status_path, status)
    history("worker_started", pid=os.getpid(), container=status["container"])
    env = make_env()
    required = [RUNNER, CHECKPOINT / "config.json", SRC / "e3_runtime.py", S1_OUTPUT / "detector_manifest.json"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        update(status, "failed_preflight", status="blocked", blockers=missing)
        return 2

    tests = [
        sys.executable, "-B", "-m", "unittest",
        "experiments.kv_cache.experiments.vla_cache_semantic_fgbg.test_v2_gripper_selector",
        "experiments.kv_cache.experiments.vla_cache_semantic_fgbg.test_e3_selector",
        "experiments.kv_cache.experiments.vla_cache_semantic_fgbg.test_projection_monitor",
        "experiments.kv_cache.experiments.vla_cache_semantic_fgbg.patches.test_apply_integration",
        "experiments.kv_cache.experiments.vla_cache_semantic_fgbg.patches.test_apply_runner_patch",
    ]
    update(status, "unit_tests")
    rc = run_logged(tests, env, OUT / "logs/unit_tests.log", cwd=ROOT)
    if rc:
        update(status, "failed_tests", status="failed", last_error=f"Unit tests exit {rc}")
        return rc

    smoke_dir = OUT / "integration_smoke"
    smoke_json = smoke_dir / "live_smoke_validation.json"
    smoke_valid = False
    if smoke_json.exists():
        try:
            smoke = json.loads(smoke_json.read_text())
            smoke_valid = (
                smoke.get("status") == "passed"
                and smoke.get("fresh_vs_e3_action_exact") is True
                and smoke.get("e3_full_refresh_feature_capture_calls") == 1
                and smoke.get("e3_reuse_gripper_protection_invariant") is True
                and smoke.get("e3_actual_kv_projection_rows_reduced") is True
            )
        except (OSError, json.JSONDecodeError):
            smoke_valid = False
    if not smoke_valid:
        update(status, "live_smoke")
        smoke_env = dict(env,
            VLA_CACHE_RUN_DIR=str(smoke_dir), VLA_CACHE_GRIPPER_SMOKE="1",
            VLA_CACHE_SMOKE_IMAGE=str(OUT / "integration_smoke/s1_valid_detector_rgb.png"),
        )
        rc = run_logged(["bash", str(SRC / "run_smoke.sh")], smoke_env, OUT / "logs/live_smoke.log", cwd=ROOT)
        if rc:
            update(status, "failed_live_smoke", status="failed", last_error=f"Live smoke exit {rc}")
            return rc
    update(status, "live_smoke", smoke_validation=str(smoke_json), smoke_passed=True)

    fallback_dir = OUT / "fallback_smoke"
    fallback_json = fallback_dir / "live_smoke_validation.json"
    fallback_valid = False
    if fallback_json.exists():
        try:
            fallback = json.loads(fallback_json.read_text())
            fallback_valid = fallback.get("status") == "passed" and fallback.get("e3_fallback_full_projection_parity") is True
        except (OSError, json.JSONDecodeError):
            fallback_valid = False
    if not fallback_valid:
        update(status, "fallback_smoke")
        fallback_env = dict(env,
            VLA_CACHE_RUN_DIR=str(fallback_dir), VLA_CACHE_GRIPPER_SMOKE="1",
            VLA_CACHE_EXPECT_GRIPPER_FALLBACK="1",
        )
        rc = run_logged(["bash", str(SRC / "run_smoke.sh")], fallback_env, OUT / "logs/fallback_smoke.log", cwd=ROOT)
        if rc:
            update(status, "failed_fallback_smoke", status="failed", last_error=f"Fallback smoke exit {rc}")
            return rc
    update(status, "fallback_smoke", fallback_validation=str(fallback_json), fallback_passed=True)

    timing = OUT / "matched_latency_v2.json"
    timing_done = False
    if timing.exists():
        try:
            timing_done = json.loads(timing.read_text()).get("status") == "complete"
        except (OSError, json.JSONDecodeError):
            timing_done = False
    if not timing_done:
        update(status, "matched_input_latency")
        rc = run_logged([sys.executable, "-u", str(SRC / "matched_latency_v2.py")],
                        dict(env, VLA_CACHE_RUN_DIR=str(OUT)), OUT / "logs/matched_latency_v2.log")
        if rc:
            update(status, "failed_matched_input_latency", status="failed", last_error=f"T2 exit {rc}")
            return rc

    closed = OUT / "closed_loop"
    closed.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        complete = count_complete(closed)
        if complete == 9:
            break
        update(status, "closed_loop_policy_evaluation", attempt=attempt, completed_scenarios=complete)
        runner_env = dict(env,
            VLA_CACHE_CONDITION=CONDITION,
            VLA_CACHE_RUN_DIR=str(closed),
        )
        command = [
            sys.executable, "-u", str(RUNNER),
            "--model_family", "openvla", "--pretrained_checkpoint", str(CHECKPOINT),
            "--task_suite_name", "libero_spatial", "--center_crop", "True",
            "--num_trials_per_task", "3", "--num_steps_wait", "10", "--seed", "7",
            "--use_wandb", "False", "--local_log_dir", str(closed / "logs"),
            "--run_id_note", CONDITION,
        ]
        rc = run_logged(command, runner_env, OUT / "logs/closed_loop_v2.log")
        complete = count_complete(closed)
        status["completed_scenarios"] = complete
        if rc == 0 and complete == 9:
            break
        history("scenario_retry", attempt=attempt, completed=complete, return_code=rc,
                note="runner resumes by skipping completed task/state pairs")
        if attempt == 3:
            update(status, "failed_closed_loop", status="failed",
                   last_error=f"V2 runner after three attempts: {complete}/9 complete, exit {rc}")
            return rc or 3

    update(status, "report_generation", status="validating", completed_scenarios=count_complete(closed))
    report_command = [sys.executable, "-u", str(SRC / "aggregate_v2_gripper.py")]
    rc = run_logged(report_command, env, OUT / "logs/report_generation.log", cwd=ROOT)
    if rc:
        update(status, "failed_report_generation", status="failed", last_error=f"Report generator exit {rc}")
        return rc
    update(status, "completed_with_validation", status="completed_with_limitations",
           completed_scenarios=9, next_action="review artifacts and publish validated source/results")
    history("worker_finished", status=status["status"], completed_scenarios=9)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
