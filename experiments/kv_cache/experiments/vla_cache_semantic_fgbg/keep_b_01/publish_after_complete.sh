#!/usr/bin/env bash
set -Eeuo pipefail
REPO=/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-keep-b-01
OUT="$REPO/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/keep_b_01"
STATUS="$OUT/RUN_STATUS.json"
STATE_DIR="$HOME/.cache/keepb01-publication"
mkdir -p "$STATE_DIR"
LOG="$STATE_DIR/publisher.log"
BRANCH=thesis/trackb-keep-b-01
cd "$REPO"
echo "$(date -u +%FT%TZ) watcher started pid=$$" >> "$LOG"
while :; do
  state="$(python - "$STATUS" <<'PY'
import json,sys
try: print(json.load(open(sys.argv[1])).get('state','missing'))
except Exception: print('missing')
PY
)"
  if [[ "$state" == completed ]]; then break; fi
  if [[ "$state" == failed ]]; then echo "$(date -u +%FT%TZ) campaign failed, will not publish" >> "$LOG"; exit 2; fi
  sleep 30
done

files=(
  "$OUT/EXPERIMENT_DESIGN.md" "$OUT/EXECUTION_PLAN.md" "$OUT/AGENT_ASSIGNMENTS.json" "$OUT/IMPLEMENTATION_REPORT.md"
  "$OUT/CONFIGURATION_LINEAGE.md" "$OUT/INFERENCE_PIPELINE_COMPARISON.md" "$OUT/VALIDATION_REPORT.md"
  "$OUT/CLOSED_LOOP_SUCCESS_REPORT.md" "$OUT/LATENCY_REPORT.md" "$OUT/EARLY_LAYER_REUSE_REPORT.md"
  "$OUT/KV_RELIABILITY_REPORT.md" "$OUT/KEEP_B01_MASTER_REPORT.md" "$OUT/RUNTIME_MANIFEST.json"
  "$OUT/RUN_STATUS.json" "$OUT/RUN_HISTORY.jsonl" "$OUT/artifact_manifest.json" "$OUT/scenario_manifest.json" "$OUT/run_plan.json"
  "$OUT/summary.json" "$OUT/latency_metrics.json" "$OUT/kv_reliability_summary.json" "$OUT/action_reference_summary.json"
  "$OUT/scenario_results.csv" "$OUT/paired_success_analysis.csv" "$OUT/paired_latency_analysis.csv" "$OUT/per_decision_metrics.csv"
  "$OUT/per_layer_reuse_metrics.csv" "$OUT/per_suite_summary.csv" "$OUT/per_task_summary.csv" "$OUT/kv_reliability_by_layer.csv"
  "$OUT/kv_reliability_by_age.csv" "$OUT/kv_reliability_groups.csv" "$OUT/action_reference_samples.csv"
  "$OUT/preflight/VALIDATION_REPORT.json"
)
for f in "${files[@]}"; do [[ -s "$f" ]] || { echo "$(date -u +%FT%TZ) missing required compact file $f" >> "$LOG"; exit 3; }; done
git add -f -- "${files[@]}" "$OUT/figures" "$OUT/preflight/logs"
for f in "$OUT/logs"/run_*.log; do [[ -s "$f" ]] && git add -f -- "$f"; done
git add -f -- "$OUT/logs/supervisor.log"
if ! git diff --cached --quiet; then git commit -m "Publish KEEP-B-01 early-layer reuse results" >> "$LOG" 2>&1; fi
local_sha="$(git rev-parse HEAD)"
for attempt in $(seq 1 36); do
  if timeout 60s git push origin "$BRANCH" >> "$LOG" 2>&1; then
    remote_sha="$(timeout 60s git ls-remote origin "refs/heads/$BRANCH" | awk 'NR==1{print $1}')"
    if [[ "$remote_sha" == "$local_sha" ]]; then
      printf '{"state":"verified","branch":"%s","commit":"%s","verified_at_utc":"%s","report":"%s"}\n' "$BRANCH" "$local_sha" "$(date -u +%FT%TZ)" "experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/keep_b_01/KEEP_B01_MASTER_REPORT.md" > "$STATE_DIR/PUBLISH_STATUS.json"
      echo "$(date -u +%FT%TZ) verified remote=$remote_sha" >> "$LOG"
      exit 0
    fi
    echo "$(date -u +%FT%TZ) pushed local=$local_sha but remote=$remote_sha; retrying" >> "$LOG"
  else
    echo "$(date -u +%FT%TZ) push attempt $attempt failed" >> "$LOG"
  fi
  sleep 120
done
echo "$(date -u +%FT%TZ) publication pending after bounded retry window; local=$local_sha" >> "$LOG"
printf '{"state":"pending","branch":"%s","local_commit":"%s","updated_at_utc":"%s"}\n' "$BRANCH" "$local_sha" "$(date -u +%FT%TZ)" > "$STATE_DIR/PUBLISH_STATUS.json"
exit 4
