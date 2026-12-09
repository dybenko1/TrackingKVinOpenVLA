"""Persistent, scenario-resumable runner for V0-Fresh, V0-Cache and V1-E3."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg"
VLA = Path("/opt/openvla/cache/references/vla-cache-a490988/src/openvla")
FORK = Path("/opt/openvla/cache/references/transformers-2302fce58afa3a4f8461625b1394f9e9c8a7f1ea/src")
COMPAT = ROOT / "experiments/kv_cache/experiments/vla_cache_semantic_fgbg/compat"
CV2 = Path("/opt/openvla/cache/venvs/v1-coco-eval-opencv")
SITE = Path("/opt/openvla/cache/datasets/vla_cache_semantic_fgbg/runtime_site")
CHECKPOINT = Path("/opt/openvla/cache/datasets/vla_cache_semantic_fgbg/openvla_checkpoint_overlay")
RUNNER = VLA / "experiments/robot/libero/run_libero_eval.py"
CONDITIONS = ("V0-Fresh", "V0-Cache", "V1-E3")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def count_complete(path: Path, condition: str) -> int:
    result = path / "scenario_results.jsonl"
    if not result.exists():
        return 0
    rows = {}
    for line in result.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("condition") == condition and item.get("episode_status") == "complete":
            rows[(item["task_id"], item["initial_state_id"])] = item
    return len(rows)


def make_env() -> dict:
    env = os.environ.copy()
    env.update({
        "HF_HOME": "/opt/openvla/cache/huggingface",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "VLA_CACHE_CHECKPOINT": str(CHECKPOINT),
        "LIBERO_CONFIG_PATH": str(OUT / "runtime/libero_config"),
        "NUMBA_CACHE_DIR": str(OUT / "runtime/numba_cache"),
        "MPLCONFIGDIR": str(OUT / "runtime/matplotlib"),
        "HOME": str(OUT / "runtime/home"),
        "PYTHONPATH": os.pathsep.join(map(str, (VLA, COMPAT, CV2, FORK, SITE, ROOT))),
    })
    for name in ("LIBERO_CONFIG_PATH", "NUMBA_CACHE_DIR", "MPLCONFIGDIR", "HOME"):
        Path(env[name]).mkdir(parents=True, exist_ok=True)
    cfg = Path(env["LIBERO_CONFIG_PATH"]) / "config.yaml"
    if not cfg.exists():
        cfg.write_text(
            "assets: /opt/LIBERO/libero/libero/assets\n"
            "bddl_files: /opt/LIBERO/libero/libero/bddl_files\n"
            "benchmark_root: /opt/LIBERO/libero/libero\n"
            "datasets: /opt/LIBERO/libero/datasets\n"
            "init_states: /opt/LIBERO/libero/libero/init_files\n"
        )
    return env


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    status_path = OUT / "RUN_STATUS.json"
    status = {
        "experiment_id": "vla_cache_semantic_fgbg",
        "status": "running",
        "stage": "interleaved_fixed_input_latency",
        "started_at_utc": utcnow(),
        "updated_at_utc": utcnow(),
        "pid": os.getpid(),
        "host": os.uname().nodename,
        "branch": "thesis/trackb-vla-cache-semantic-fgbg",
        "upstream_vla_cache_commit": "a4909880573868dee2769343d52e793c0341678b",
        "transformers_fork_commit": "2302fce58afa3a4f8461625b1394f9e9c8a7f1ea",
        "completed_scenarios": {},
        "active_condition": None,
        "last_error": None,
        "resume_command": "python -u experiments/kv_cache/experiments/vla_cache_semantic_fgbg/run_matrix.py",
    }
    atomic_json(status_path, status)
    for p in (RUNNER, CHECKPOINT / "config.json", ROOT / "experiments/kv_cache/experiments/vla_cache_semantic_fgbg/e3_runtime.py"):
        if not p.exists():
            status.update(status="failed", stage="preflight", last_error=f"Missing required path: {p}", updated_at_utc=utcnow())
            atomic_json(status_path, status)
            return 2

    env = make_env()
    latency_dir = OUT / "matched_latency"
    latency_dir.mkdir(parents=True, exist_ok=True)
    timing_result = latency_dir / "fixed_input_interleaved_latency.json"
    timing_ready = False
    if timing_result.is_file():
        try:
            timing_ready = json.loads(timing_result.read_text()).get("status") == "complete"
        except json.JSONDecodeError:
            timing_ready = False
    if not timing_ready:
        # Fixed-input measurements are kept separate from closed-loop outcomes.
        status.update(stage="interleaved_fixed_input_latency", updated_at_utc=utcnow())
        atomic_json(status_path, status)
        latency_env = dict(env, VLA_CACHE_RUN_DIR=str(latency_dir))
        latency_log = OUT / "logs/matched_latency.log"
        latency_log.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", str(ROOT / "experiments/kv_cache/experiments/vla_cache_semantic_fgbg/matched_latency.py")]
        with latency_log.open("a") as log:
            proc = subprocess.run(command, cwd=VLA, env=latency_env, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode:
            status.update(status="failed", stage="interleaved_fixed_input_latency", return_code=proc.returncode,
                          last_error=f"See {latency_log}", updated_at_utc=utcnow())
            atomic_json(status_path, status)
            return proc.returncode
    else:
        status.update(stage="closed_loop_policy_evaluation", updated_at_utc=utcnow())
        atomic_json(status_path, status)

    for condition in CONDITIONS:
        cond_dir = OUT / "conditions" / condition
        cond_dir.mkdir(parents=True, exist_ok=True)
        status.update(stage="closed_loop_policy_evaluation", active_condition=condition,
                      completed_scenarios={c: count_complete(OUT / "conditions" / c, c) for c in CONDITIONS},
                      updated_at_utc=utcnow())
        atomic_json(status_path, status)
        log_path = OUT / "logs" / f"{condition}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        run_env = dict(env, VLA_CACHE_CONDITION=condition, VLA_CACHE_RUN_DIR=str(cond_dir))
        cmd = [
            sys.executable, "-u", str(RUNNER),
            "--model_family", "openvla",
            "--pretrained_checkpoint", str(CHECKPOINT),
            "--task_suite_name", "libero_spatial",
            "--center_crop", "True",
            "--num_trials_per_task", "3",
            "--num_steps_wait", "10",
            "--seed", "7",
            "--use_wandb", "False",
            "--local_log_dir", str(cond_dir / "logs"),
            "--run_id_note", condition,
        ]
        run_count = 0
        while True:
            run_count += 1
            with log_path.open("a") as log:
                log.write(f"\n[{utcnow()}] launch attempt {run_count}: {' '.join(cmd)}\n")
                log.flush()
                proc = subprocess.run(cmd, cwd=VLA, env=run_env, stdout=log, stderr=subprocess.STDOUT)
            completed = count_complete(cond_dir, condition)
            status.update(completed_scenarios={c: count_complete(OUT / "conditions" / c, c) for c in CONDITIONS},
                          updated_at_utc=utcnow(), last_return_code=proc.returncode)
            atomic_json(status_path, status)
            if proc.returncode == 0:
                if completed != 9:
                    status.update(status="failed", stage="scenario_validation",
                                  last_error=f"{condition} runner exited successfully with {completed}/9 scenarios", updated_at_utc=utcnow())
                    atomic_json(status_path, status)
                    return 3
                break
            if run_count >= 3:
                status.update(status="failed", stage="closed_loop_policy_evaluation",
                              last_error=f"{condition} failed after {run_count} restart attempts; inspect {log_path}", updated_at_utc=utcnow())
                atomic_json(status_path, status)
                return proc.returncode
            status.update(stage="recovering_scenario_boundary", last_error=f"{condition} attempt {run_count} exited {proc.returncode}; completed={completed}/9; retrying missing scenarios", updated_at_utc=utcnow())
            atomic_json(status_path, status)

    status.update(status="evaluations_complete", stage="report_generation", active_condition=None,
                  completed_scenarios={c: count_complete(OUT / "conditions" / c, c) for c in CONDITIONS}, updated_at_utc=utcnow())
    atomic_json(status_path, status)
    aggregate = [sys.executable, "-u", str(ROOT / "experiments/kv_cache/experiments/vla_cache_semantic_fgbg/aggregate_results.py")]
    with (OUT / "logs/report_generation.log").open("a") as log:
        proc = subprocess.run(aggregate, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    status.update(status="complete" if proc.returncode == 0 else "failed",
                  stage="complete" if proc.returncode == 0 else "report_generation",
                  last_return_code=proc.returncode, updated_at_utc=utcnow())
    atomic_json(status_path, status)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
