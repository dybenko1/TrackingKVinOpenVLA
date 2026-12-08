#!/usr/bin/env python3
"""Detached continuation: finish B, run randomized A recheck, then C smoke/run.

The process runs inside the already validated Docker container and writes
durable stage status and logs. It stops at a failed C smoke gate rather than
starting policy evaluation with an invalid integration.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
OUT = ROOT / "experiments/kv_cache/outputs/level1_level2_execution_optimization"
B_OUT = OUT / "B_level1_true_inplace"
STATUS = OUT / "persistent_pipeline_status.json"
LOG = OUT / "logs/persistent_pipeline.log"
LEVEL1 = HERE.parent / "run_level1_live.py"
PHASE_A = HERE.parent / "phase_a_precision.py"
LEVEL2 = HERE.parent / "run_level2_hidden_state.py"


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True); f.write("\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def record(state: str, **kwargs) -> None:
    atomic_json(STATUS, {"status": state, "worker_pid": os.getpid(),
        "updated_unix": time.time(), "source_commit": "d11f55ec6bb7d2340f3c8936250ebda66cfa66e7",
        "log_path": str(LOG), **kwargs})


def append_log(message: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC] {message}\n")
        f.flush(); os.fsync(f.fileno())


def read_json(path: Path) -> dict:
    try: return json.loads(path.read_text())
    except Exception: return {}


def pid_is_worker(pid: int) -> bool:
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        return "run_level1_live.py" in cmd and "--phase run" in cmd
    except (OSError, ValueError):
        return False


def run_logged(stage: str, command: list[str], *, attempts: int = 1,
               resume_command: list[str] | None = None) -> None:
    last = None
    for attempt in range(1, attempts + 1):
        record("running", stage=stage, attempt=attempt, target_attempts=attempts,
               command=command, worker_pid=os.getpid())
        append_log(f"START {stage} attempt={attempt}: {' '.join(command)}")
        with LOG.open("a") as f:
            proc = subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=f, stderr=subprocess.STDOUT, check=False)
            f.flush(); os.fsync(f.fileno())
        last = proc.returncode
        append_log(f"END {stage} attempt={attempt} exit={last}")
        if last == 0: return
        if resume_command is not None: command = resume_command
    raise RuntimeError(f"{stage} failed after {attempts} bounded attempt(s), exit={last}")


def finish_b() -> None:
    pidfile = B_OUT / "worker.pid"
    resume = [sys.executable, str(LEVEL1), "--phase", "run", "--resume"]
    launches = 0
    while True:
        state = read_json(B_OUT / "RUN_STATUS.json")
        completed = int(state.get("completed_episodes", 0))
        target = int(state.get("target_episodes", 36))
        if state.get("status") == "complete" and completed == 36:
            record("running", stage="A_randomized_latency_recheck", B_completed=completed)
            append_log("B completed all 36 episodes")
            return
        try: pid = int(pidfile.read_text().strip())
        except Exception: pid = -1
        if state.get("status") == "running" and pid_is_worker(pid):
            record("running", stage="B_level1_true_inplace", B_completed=completed,
                   B_target=target, B_active_scenario=state.get("active_scenario"), B_pid=pid)
            time.sleep(30); continue
        if launches >= 3:
            raise RuntimeError(f"B could not reach completion after three safe resumes; status={state}")
        launches += 1
        append_log(f"B worker absent or resumable status; safe resume {launches}/3; prior={state}")
        with LOG.open("a") as f:
            proc = subprocess.Popen(resume, cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        pidfile.write_text(str(proc.pid) + "\n")
        record("running", stage="B_level1_true_inplace", B_completed=completed,
               B_target=target, B_pid=proc.pid, resume_attempt=launches)
        time.sleep(10)


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    try:
        record("running", stage="waiting_for_B", B_status=str(B_OUT/"RUN_STATUS.json"))
        finish_b()
        a_status = read_json(OUT/"A_precision_followup"/"RUN_STATUS.json")
        if a_status.get("status") != "repeated_latency_complete":
            run_logged("A_randomized_latency_recheck",
                [sys.executable, str(PHASE_A), "--phase", "repeated", "--resume"],
                attempts=2, resume_command=[sys.executable, str(PHASE_A), "--phase", "repeated", "--resume"])
            a_status = read_json(OUT/"A_precision_followup"/"RUN_STATUS.json")
        if a_status.get("status") != "repeated_latency_complete":
            raise RuntimeError(f"A repeated latency recheck did not complete: {a_status}")
        run_logged("C_live_cuda_smoke",
            [sys.executable, str(LEVEL2), "--phase", "smoke"], attempts=1)
        c_smoke = read_json(OUT/"C_level2_hidden_state_skipping"/"validation"/"smoke_summary.json")
        if c_smoke.get("status") != "passed":
            raise RuntimeError(f"C live smoke gate failed; full C policy runs withheld: {c_smoke}")
        run_logged("C_closed_loop_matrix",
            [sys.executable, str(LEVEL2), "--phase", "run", "--resume"], attempts=2,
            resume_command=[sys.executable, str(LEVEL2), "--phase", "run", "--resume"])
        c_status = read_json(OUT/"C_level2_hidden_state_skipping"/"RUN_STATUS.json")
        if c_status.get("status") != "complete":
            raise RuntimeError(f"C status is not complete: {c_status}")
        record("complete_C_D_pending", stage="C_complete_D_pending",
               B_completed=36, A_recheck="repeated_latency_complete", C_status=c_status,
               next_action="D temporal calibration/replay and report publication")
        append_log("A/B/C automated sequence completed; D/report/publication remain for the interactive continuation")
        return 0
    except BaseException as exc:
        record("failed_resumable", stage="pipeline", error=repr(exc),
            resume_command=f"python {HERE}", B_status=read_json(B_OUT/"RUN_STATUS.json"),
            A_status=read_json(OUT/"A_precision_followup"/"RUN_STATUS.json"),
            C_status=read_json(OUT/"C_level2_hidden_state_skipping"/"RUN_STATUS.json"))
        append_log(f"PIPELINE FAILED RESUMABLY: {exc!r}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
