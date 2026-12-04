#!/usr/bin/env bash
set -euo pipefail

REPO=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2
OUT="$REPO/experiments/kv_cache/outputs/hybrid_error_characterization"
SCRIPT="$REPO/experiments/kv_cache/experiments/run_hybrid_error_characterization.py"
mkdir -p "$OUT/logs" /tmp/hybrid_mpl
cd "$REPO"
export LIBERO_CONFIG_PATH=/opt/openvla/cache/libero_config_e2
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MPLCONFIGDIR=/tmp/hybrid_mpl

write_supervisor_status() {
  local phase="$1" state="$2" err="${3:-}"
  python - "$OUT/SUPERVISOR_STATUS.json" "$phase" "$state" "$err" <<'PY'
import json, os, sys, tempfile, time
path, phase, state, error = sys.argv[1:]
obj={"phase":phase,"status":state,"updated_unix":time.time(),"pid":os.getpid(),"last_error":error or None}
fd,tmp=tempfile.mkstemp(prefix=".supervisor_status.",dir=os.path.dirname(path))
with os.fdopen(fd,"w") as f:
    json.dump(obj,f,indent=2); f.write("\n"); f.flush(); os.fsync(f.fileno())
os.replace(tmp,path)
PY
}

on_error() {
  local rc=$?
  write_supervisor_status "failed" "failed" "pipeline exited with code $rc"
  exit "$rc"
}
trap on_error ERR

write_supervisor_status "task4_state0_pilot" "running"
python -u "$SCRIPT" --mode pipeline --only-scenario 4 0 2>&1 | tee -a "$OUT/logs/task4_state0_pilot.log"

write_supervisor_status "nine_scenario_matched_replay" "running"
python -u "$SCRIPT" --mode pipeline 2>&1 | tee -a "$OUT/logs/nine_scenario_pipeline.log"

write_supervisor_status "complete" "complete"
