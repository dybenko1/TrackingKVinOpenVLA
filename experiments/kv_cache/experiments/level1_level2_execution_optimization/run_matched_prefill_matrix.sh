#!/usr/bin/env bash
set -euo pipefail

# Run the predeclared bounded four-arm matched timing screen in one persistent
# Docker process. Each mode writes to its own immutable output directory.
ROOT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2
SCRIPT="$ROOT/experiments/kv_cache/experiments/level1_level2_execution_optimization/matched_prefill_profile.py"
MANIFEST=/tmp/ceo_v2_matched_samples6.json
BASE="$ROOT/experiments/kv_cache/outputs/level1_level2_execution_optimization/CEO_V2/F2"
RUN_ID=${CEO_V2_RUN_ID:?CEO_V2_RUN_ID is required}
RUN_ROOT="$BASE/matched_timing/$RUN_ID"
mkdir -p "$RUN_ROOT"

write_status() {
  local status="$1" stage="$2" detail="$3"
  python - "$RUN_ROOT/RUN_STATUS.json" "$status" "$stage" "$detail" <<'PY'
import json, pathlib, sys, time
p, status, stage, detail = sys.argv[1:]
pathlib.Path(p).write_text(json.dumps({
    "experiment": "CEO-V2 F2 matched prefill screen",
    "status": status, "stage": stage, "detail": detail,
    "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}, indent=2) + "\n")
PY
}

write_status running preflight "tests passed; checking manifest and source"
test -r "$MANIFEST"
test -r "$SCRIPT"

run_arm() {
  local label="$1" index_flag="$2" rope_flag="$3"
  local output="$RUN_ROOT/$label"
  write_status running "$label" "starting flags index=$index_flag rope=$rope_flag"
  CEO_V2_L2_INDEX_PLAN="$index_flag" \
  CEO_V2_L2_ROPE_INDEX_CACHE="$rope_flag" \
  python -u "$SCRIPT" --manifest "$MANIFEST" --output "$output" \
      --warmups 2 --repeats 5 --execute \
      >"$RUN_ROOT/$label.log" 2>&1 || {
        rc=$?
        write_status failed "$label" "profile exited with status $rc; see $RUN_ROOT/$label.log"
        exit "$rc"
      }
  write_status running "$label" "complete"
}

run_arm control_flags_off 0 0
run_arm index_plan_only 1 0
run_arm rope_cache_only 0 1
run_arm index_and_rope 1 1
write_status complete all_arms "four configurations complete; see per-arm RUN_STATUS.json and CSV"
