#!/usr/bin/env python3
"""Persistent, resumable HTA-01 paired campaign supervisor (host-side)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True, help="HTA-01 output root")
    p.add_argument("--container", default="trackb-v1-coco-object-20261126")
    p.add_argument("--manifest", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    manifest_path = args.manifest or root / "scenario_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    scenarios = manifest["scenarios"]
    expected = 72
    if len(scenarios) != 36:
        raise SystemExit(f"Expected frozen 36-scenario manifest, found {len(scenarios)}")

    script = "/opt/openvla/cache/worktrees/trackb-hta-01/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/hta_01/hta_runner.py"
    out = "/opt/openvla/cache/worktrees/trackb-hta-01/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/hta_01/closed_loop"
    checkpoint_map = "/opt/openvla/cache/worktrees/trackb-hta-01/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/hta_01/checkpoint_map.json"
    # Counterbalance arm order by suite while serializing all CUDA workloads.
    suites = []
    for row in scenarios:
        if row["suite"] not in suites:
            suites.append(row["suite"])
    jobs = []
    for i, suite in enumerate(suites):
        arms = ["HTA-Control", "HTA-N2"] if i % 2 == 0 else ["HTA-N2", "HTA-Control"]
        rows = [r for r in scenarios if r["suite"] == suite]
        for arm in arms:
            jobs.append((suite, arm, rows))

    status_path = root / "RUN_STATUS.json"
    history_path = root / "RUN_HISTORY.jsonl"
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    status = {"experiment_id": "HTA-01", "state": "running", "stage": "closed_loop",
              "planned_episodes": expected, "completed_episodes": 0,
              "manifest": str(manifest_path), "started_at": utc(), "jobs": [],
              "active_job": None, "errors": [], "supervisor_pid": os.getpid()}

    def count_complete() -> int:
        n = 0
        for suite in suites:
            for arm in ("HTA-Control", "HTA-N2"):
                d = root / "closed_loop" / suite / arm / "episodes"
                if d.exists():
                    for f in d.glob("*.json"):
                        try:
                            x = json.loads(f.read_text())
                            n += int(x.get("episode_status") == "complete" and x.get("suite") == suite and x.get("arm") == arm)
                        except Exception:
                            pass
        return n

    with history_path.open("a", buffering=1) as hist:
        hist.write(json.dumps({"timestamp_utc": utc(), "stage": "campaign", "state": "started",
                               "detail": "72 episodes, eight serialized suite/arm jobs, episode-level resume enabled"}) + "\n")
        for idx, (suite, arm, rows) in enumerate(jobs):
            job_id = f"{idx+1:02d}_{suite}_{arm}"
            job_log = logs / f"{job_id}.log"
            args_in = ["docker", "exec", "-i", "-w", "/opt/openvla/cache/worktrees/trackb-hta-01",
                       "-e", "OPENVLA_ROOT=/opt/openvla/cache/worktrees/trackb-hta-01",
                       "-e", "VLA_SOURCE_ROOT=/opt/openvla/cache/references/vla-cache-a490988/src/openvla",
                       "-e", "LIBERO_CONFIG_PATH=/opt/openvla/cache/datasets/v2_mem_01/runtime/libero_config",
                       "-e", "PYTHONPATH=/opt/openvla/cache/worktrees/trackb-hta-01/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/hta_01:/opt/openvla/cache/datasets/vla_cache_semantic_fgbg/runtime_site:/opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/compat:/opt/openvla/cache/venvs/v1-coco-eval-opencv:/opt/openvla/cache/worktrees/trackb-hta-01:/opt/openvla/cache/references/transformers-2302fce58afa3a4f8461625b1394f9e9c8a7f1ea/src:/opt/openvla/cache/references/vla-cache-a490988/src/openvla:/opt/openvla/cache/datasets/v2_latency_01",
                       "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1",
                       args.container, "python", "-u", script, "--suite", suite, "--arm", arm,
                       "--checkpoint-map", checkpoint_map, "--output", out, "--seed", str(manifest.get("seed", 7)),
                       "--settling-steps", str(manifest.get("settling_steps", 10)), "--horizon", str(rows[0]["horizon"]),
                       "--center-crop", "true", "--e3-checkpoint", "/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt",
                       "--gripper-checkpoint", "/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/detector_checkpoints/best_dev.pt"]
            for row in rows:
                args_in += ["--scenario", f"{row['task_id']}:{row['initial_state_id']}"]
            job = {"id": job_id, "suite": suite, "arm": arm, "log": str(job_log), "started_at": utc(), "state": "running"}
            status["active_job"] = job_id
            status["jobs"].append(job)
            status["completed_episodes"] = count_complete()
            atomic_json(status_path, status)
            hist.write(json.dumps({"timestamp_utc": utc(), "stage": job_id, "state": "started",
                                   "episodes": len(rows), "log": str(job_log)}) + "\n")
            # Retry the resumable runner up to three times. It skips valid, completed episodes.
            rc = 1
            for attempt in range(1, 4):
                with job_log.open("a", buffering=1) as log:
                    log.write(f"\n[{utc()}] attempt {attempt}/3: {' '.join(args_in)}\n")
                    rc = subprocess.call(args_in, stdout=log, stderr=subprocess.STDOUT)
                    log.write(f"[{utc()}] attempt {attempt} exited {rc}\n")
                status["completed_episodes"] = count_complete()
                job["last_exit_code"] = rc
                job["attempts"] = attempt
                job["completed_episodes"] = status["completed_episodes"]
                atomic_json(status_path, status)
                if rc == 0:
                    break
                hist.write(json.dumps({"timestamp_utc": utc(), "stage": job_id, "state": "retry",
                                       "attempt": attempt, "return_code": rc}) + "\n")
                time.sleep(min(attempt * 30, 90))
            job["finished_at"] = utc()
            job["state"] = "complete" if rc == 0 else "failed"
            status["completed_episodes"] = count_complete()
            atomic_json(status_path, status)
            hist.write(json.dumps({"timestamp_utc": utc(), "stage": job_id, "state": job["state"],
                                   "return_code": rc, "completed_episodes": status["completed_episodes"]}) + "\n")
            if rc != 0:
                status["errors"].append({"job": job_id, "return_code": rc, "log": str(job_log)})
                status["state"] = "failed"
                status["active_job"] = None
                atomic_json(status_path, status)
                return rc

    status["active_job"] = None
    status["completed_episodes"] = count_complete()
    status["finished_at"] = utc()
    status["state"] = "complete" if status["completed_episodes"] == expected else "incomplete"
    atomic_json(status_path, status)
    with history_path.open("a", buffering=1) as hist:
        hist.write(json.dumps({"timestamp_utc": utc(), "stage": "campaign", "state": status["state"],
                               "completed_episodes": status["completed_episodes"]}) + "\n")
    return 0 if status["state"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
