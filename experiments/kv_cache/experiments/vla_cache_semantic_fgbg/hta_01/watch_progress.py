#!/usr/bin/env python3
"""CPU-only HTA campaign progress snapshotter; does not touch the GPU worker."""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/hta_01"
OUT = ROOT / "PROGRESS.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def main():
    while True:
        completed = []
        active = None
        for suite_dir in (ROOT / "closed_loop").glob("*"):
            if not suite_dir.is_dir():
                continue
            for arm_dir in suite_dir.glob("*"):
                episodes = arm_dir / "episodes"
                for episode in episodes.glob("*.json") if episodes.exists() else ():
                    try:
                        d = json.loads(episode.read_text())
                        if d.get("episode_status") == "complete":
                            completed.append({"suite": d.get("suite"), "arm": d.get("arm"),
                                              "task_id": d.get("task_id"), "initial_state_id": d.get("initial_state_id"),
                                              "success": d.get("success"), "policy_decisions": d.get("policy_decisions")})
                    except Exception:
                        pass
                for memdir in (arm_dir / "memory").glob("*/*") if (arm_dir / "memory").exists() else ():
                    try:
                        step = int(memdir.stem)
                        stat = memdir.stat()
                        item = {"suite": suite_dir.name, "arm": arm_dir.name,
                                "scenario": memdir.parent.name, "last_saved_decision_zero_based": step,
                                "last_artifact_mtime": stat.st_mtime}
                        if active is None or stat.st_mtime > active["last_artifact_mtime"]:
                            active = item
                    except (ValueError, OSError):
                        continue
        obj = {"updated_at_utc": utc(), "completed_episodes": len(completed), "planned_episodes": 72,
               "episodes": sorted(completed, key=lambda x:(x["suite"],x["arm"],x["task_id"],x["initial_state_id"])),
               "latest_per_decision_artifact": active,
               "note": "CPU-only filesystem snapshot. Episode JSON is the completion authority; memory artifacts show ongoing progress."}
        tmp = OUT.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(obj, indent=2) + "\n")
        os.replace(tmp, OUT)
        time.sleep(30)


if __name__ == "__main__":
    main()
