#!/usr/bin/env bash
set -euo pipefail

# Run the predeclared bounded four-arm matched timing screen in one persistent
# Docker process. Each mode writes to its own immutable output directory.
ROOT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2
SCRIPT="$ROOT/experiments/kv_cache/experiments/level1_level2_execution_optimization/matched_prefill_profile.py"
MANIFEST=/tmp/ceo_v2_matched_samples6.json
BASE="$ROOT/experiments/kv_cache/outputs/level1_level2_execution_optimization/CEO_V2/F2"
RUN_ID=${CEO_V2_RUN_ID:?CEO_V2_RUN_ID is required}
SOURCE_COMMIT=${CEO_V2_SOURCE_COMMIT:?CEO_V2_SOURCE_COMMIT is required}
SOURCE_BRANCH=${CEO_V2_SOURCE_BRANCH:?CEO_V2_SOURCE_BRANCH is required}
SOURCE_DIRTY=${CEO_V2_SOURCE_DIRTY:?CEO_V2_SOURCE_DIRTY is required}
SOURCE_DIFF=${CEO_V2_SOURCE_DIFF_SHA256:?CEO_V2_SOURCE_DIFF_SHA256 is required}
CONTAINER_NAME=${CEO_V2_CONTAINER_NAME:?CEO_V2_CONTAINER_NAME is required}
CONTAINER_IMAGE=${CEO_V2_CONTAINER_IMAGE_ID:?CEO_V2_CONTAINER_IMAGE_ID is required}
[[ "$SOURCE_COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "invalid source commit SHA" >&2; exit 2; }
[[ "$SOURCE_BRANCH" == "thesis/trackb-dense-grounding-v2" ]] || { echo "unexpected source branch" >&2; exit 2; }
[[ "$SOURCE_DIRTY" == "true" || "$SOURCE_DIRTY" == "false" ]] || { echo "source dirty flag must be true or false" >&2; exit 2; }
[[ "$SOURCE_DIFF" =~ ^[0-9a-f]{64}$ ]] || { echo "invalid source diff SHA-256" >&2; exit 2; }
[[ "$CONTAINER_IMAGE" =~ ^sha256:[0-9a-f]{64}$ ]] || { echo "invalid container image ID" >&2; exit 2; }
EMPTY_DIFF_SHA256=e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
if [[ "$SOURCE_DIRTY" == "false" && "$SOURCE_DIFF" != "$EMPTY_DIFF_SHA256" ]]; then
  echo "clean source status conflicts with non-empty diff hash" >&2; exit 2
fi
if [[ "$SOURCE_DIRTY" == "true" && "$SOURCE_DIFF" == "$EMPTY_DIFF_SHA256" ]]; then
  echo "dirty source status conflicts with empty diff hash" >&2; exit 2
fi
RUN_ROOT="$BASE/matched_timing/$RUN_ID"
MASTER_STATUS="$ROOT/experiments/kv_cache/outputs/level1_level2_execution_optimization/CEO_V2/RUN_STATUS.json"
mkdir -p "$RUN_ROOT"

write_status() {
  local status="$1" stage="$2" detail="$3"
  python - "$RUN_ROOT/RUN_STATUS.json" "$MASTER_STATUS" "$status" "$stage" "$detail" "$RUN_ID" "$$" <<'PY'
import json, pathlib, sys, time
p, master, status, stage, detail, run_id, pid = sys.argv[1:]
run_status = {
    "experiment": "CEO-V2 F2 matched prefill screen",
    "status": status, "stage": stage, "detail": detail,
    "run_id": run_id, "worker_pid": int(pid),
    "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
pathlib.Path(p).write_text(json.dumps(run_status, indent=2) + "\n")
mp = pathlib.Path(master)
master_status = json.loads(mp.read_text()) if mp.exists() else {}
master_status.update({
    "phase": "F2", "status": status,
    "stage": "matched_timing_screen_" + stage,
    "run_id": run_id, "worker_pid": int(pid),
    "updated_utc": run_status["updated_utc"],
    "latest_gate_result": detail,
    "last_valid_artifact": str(pathlib.Path(p).parent),
})
tmp = mp.with_suffix(mp.suffix + ".tmp")
tmp.write_text(json.dumps(master_status, indent=2) + "\n")
tmp.replace(mp)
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
write_status running analysis "validating pair identity and computing screening-only paired summaries"
python -u "$ROOT/experiments/kv_cache/experiments/level1_level2_execution_optimization/summarize_matched_prefill.py" \
    "$RUN_ROOT" >"$RUN_ROOT/summary.log" 2>&1 || {
      rc=$?
      write_status failed analysis "paired summary failed with status $rc; see $RUN_ROOT/summary.log"
      exit "$rc"
    }
write_status complete all_arms "four configurations complete; see per-arm RUN_STATUS.json and CSV"
