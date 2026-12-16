"""Run the nine V3 episodes with atomic episode-level recovery."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]
SRC = BASE / "worktrees/trackb-vla-cache-semantic-fgbg"
HISTORICAL = SRC / "experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/runtime"
RUNTIME_SITE = BASE / "datasets/vla_cache_semantic_fgbg/runtime_site"
CV2 = BASE / "venvs/v1-coco-eval-opencv"
FORK = BASE / "references/transformers-2302fce58afa3a4f8461625b1394f9e9c8a7f1ea/src"
VLA = BASE / "references/vla-cache-a490988/src/openvla"
COMPAT = SRC / "experiments/kv_cache/experiments/vla_cache_semantic_fgbg/compat"
CHECKPOINT = BASE / "datasets/vla_cache_semantic_fgbg/openvla_checkpoint_overlay"
GRIPPER = BASE / "worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/gripper"
ARM = "V3-E3-Gripper-NonAdaptive"


def status(state, **fields):
    record = {"experiment_id": "V3-NONADAPTIVE-01", "state": state, "pid": os.getpid(),
              "planned_episodes": 9, "completed_episodes": len(list(ROOT.glob("episodes/*/*.json"))),
              "timestamp_utc": datetime.now(timezone.utc).isoformat(), **fields}
    tmp = ROOT / "RUN_STATUS.tmp"
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(ROOT / "RUN_STATUS.json")
    with (ROOT / "RUN_HISTORY.jsonl").open("a") as history:
        history.write(json.dumps(record) + "\n")


def run(arm, scenarios, validate=False):
    paths = (VLA, COMPAT, CV2, FORK, RUNTIME_SITE, SRC)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)),
               HF_HOME=str(BASE / "huggingface"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               LIBERO_CONFIG_PATH=str(HISTORICAL / "libero_config"),
               NUMBA_CACHE_DIR=str(HISTORICAL / "numba_cache"),
               MPLCONFIGDIR=str(HISTORICAL / "matplotlib"), VLA_CACHE_S1_ROOT=str(GRIPPER))
    command = [sys.executable, "-B", "-u", str(ROOT / "episode_latency.py"), "--arm", arm,
               "--checkpoint", str(CHECKPOINT), "--output", str(ROOT), "--scenarios", *scenarios]
    if validate:
        command.append("--validate")
    seq = "preflight" if validate else scenarios[0].split(":")[0]
    log_path = ROOT / "logs" / f"{seq}-{arm}.log"
    with log_path.open("a") as log:
        print("$", *command, file=log, flush=True)
        with subprocess.Popen(command, cwd=VLA, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
            state = "validating" if validate else "running"
            details = dict(arm=arm, scenarios=scenarios, child_pid=child.pid, log=str(log_path))
            while True:
                status(state, **details)
                try:
                    code = child.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    pass
    if code:
        status("blocked", returncode=code, **details)
        return False
    return True


def main():
    (ROOT / "logs").mkdir(exist_ok=True)
    with (ROOT / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (ROOT / "validation" / f"{ARM}.json").is_file():
            if not run(ARM, ["4:0"], True):
                return 1
        pending = [f"{task}:{state}" for task in (4, 5, 7) for state in range(3)
                   if not (ROOT / "episodes" / ARM / f"{task}_{state}.json").is_file()]
        if pending and not run(ARM, pending):
            return 1
        status("complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
