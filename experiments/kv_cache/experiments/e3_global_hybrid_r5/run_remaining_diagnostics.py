#!/usr/bin/env python3
"""Resume bounded diagnosis stages sequentially in the validated container.

This orchestration does not launch policy rollouts or training. It waits for
the recorded-action EGL replay validator, then runs query-map and fixed-frame
attention interventions without GPU overlap, and writes durable stage status.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis"
SRC = ROOT / "experiments/kv_cache/experiments/e3_global_hybrid_r5"
STATUS = OUT / "remaining_diagnostics_status.json"
LOG = OUT / "logs/remaining_diagnostics.log"


def write_status(stage, state, details=None):
    data = {"stage": stage, "status": state, "details": details or {}, "updated_unix": time.time()}
    tmp = STATUS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(STATUS)


def run_stage(name, script, args=()):
    write_status(name, "running")
    with LOG.open("a", buffering=1) as log:
        log.write(f"\n[{time.strftime('%FT%TZ', time.gmtime())}] START {name}\n")
        proc = subprocess.run([sys.executable, "-u", str(SRC / script), *args], cwd=ROOT,
                              stdout=log, stderr=subprocess.STDOUT)
        log.write(f"[{time.strftime('%FT%TZ', time.gmtime())}] END {name} exit={proc.returncode}\n")
    write_status(name, "complete" if proc.returncode == 0 else "failed", {"exit_code": proc.returncode})
    return proc.returncode


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    replay = OUT / "replay_determinism_validation.json"
    write_status("wait_recorded_action_replay", "running")
    while True:
        try:
            state = json.loads(replay.read_text()).get("status")
        except Exception:
            state = None
        if state in ("complete", "failed"):
            break
        time.sleep(15)
    # A failed validator is preserved as evidence; independent frozen-model
    # diagnostics still proceed because they do not depend on replay hashes.
    write_status("recorded_replay_finished", "complete", {"replay_status": state})
    if run_stage("query_score_map_interventions", "query_mask_interventions.py"):
        sys.exit(2)
    if run_stage("attention_fixed_frame_interventions", "run_attention_intervention_matrix.py"):
        sys.exit(3)
    write_status("bounded_diagnostics", "complete", {"replay_status": state})


if __name__ == "__main__":
    main()
