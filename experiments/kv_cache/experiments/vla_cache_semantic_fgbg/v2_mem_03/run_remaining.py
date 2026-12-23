#!/usr/bin/env python3
"""Persistent, restartable launcher for the unfinished CPU-only MEM-03 workstreams."""
from __future__ import annotations
import json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_mem_03"
SRC = ROOT / "experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_03"
DERIVED = OUT / "derived"
PARTITION = OUT / "partition_manifest.json"
LEDGER = ROOT / "experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_gen_01/closed_loop"
STATUS = OUT / "RUN_STATUS.json"

def stamp(): return datetime.now(timezone.utc).isoformat()
def atomic_json(path: Path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temp, path)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATUS.read_text()) if STATUS.exists() else {"experiment":"V2-MEM-03","workstreams":{}}
    state["supervisor"] = {"pid": os.getpid(), "started_utc": stamp(), "state":"running", "mode":"CPU-only; no inference/rollouts/training"}
    atomic_json(STATUS, state)
    jobs = [
      ("MEM03C_early_layer", [sys.executable, "-u", str(SRC/"analyze_early.py"), "--derived", str(DERIVED), "--ledger-root", str(LEDGER), "--partition", str(PARTITION), "--out", str(OUT/"mem03c"), "--streak", "1"]),
      ("MEM03D_recycling", [sys.executable, "-u", str(SRC/"analyze_recycling.py"), "--derived", str(DERIVED), "--ledger-root", str(LEDGER), "--partition", str(PARTITION), "--output", str(OUT/"mem03d_corrected")]),
    ]
    procs = {}
    for name, cmd in jobs:
        log_path = OUT / (name.lower() + ".log")
        log = log_path.open("a", buffering=1)
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        procs[name] = (proc, log, log_path, cmd)
        state["workstreams"][name] = {"status":"running", "pid":proc.pid,"command":cmd,"log":str(log_path),"started_utc":stamp()}
        atomic_json(STATUS, state)
    while procs:
        for name, (proc, log, log_path, cmd) in list(procs.items()):
            rc = proc.poll()
            if rc is not None:
                log.close()
                state["workstreams"][name].update({"status":"complete" if rc==0 else "failed", "exit_code":rc,"finished_utc":stamp()})
                atomic_json(STATUS, state)
                del procs[name]
        if procs: time.sleep(15)
    state["supervisor"].update({"state":"complete" if all(v.get("status")=="complete" for k,v in state["workstreams"].items() if k in ("MEM03C_early_layer","MEM03D_recycling")) else "failed", "finished_utc":stamp()})
    atomic_json(STATUS, state)
    return 0 if state["supervisor"]["state"]=="complete" else 1

if __name__ == "__main__": raise SystemExit(main())
