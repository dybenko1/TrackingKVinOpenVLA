#!/usr/bin/env bash
set -euo pipefail
WORKTREE="/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-dense-grounding-v2"
OUT="$WORKTREE/experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1"
PKG="$WORKTREE/experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1"
export SLOT_STAGE1_WORKTREE="$WORKTREE"
mkdir -p "$OUT/logs"
echo "[$(date -Is)] host publication supervisor started pid=$$" >> "$OUT/logs/host_publish_supervisor.log"
MAX_RESTARTS=3
restart_count=0
worker_running() {
  local pid
  pid="$(docker exec trackb-v1-coco-object-20261126 cat "$OUT/pipeline_wrapper.pid" 2>/dev/null || true)"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  docker exec trackb-v1-coco-object-20261126 bash -lc \
    'p="$1"; test -r "/proc/$p/cmdline" && tr "\\0" " " < "/proc/$p/cmdline" | grep -Fq "experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1/pipeline.sh"' \
    _ "$pid"
}
start_worker() {
  docker exec -d trackb-v1-coco-object-20261126 bash -lc \
    'cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2 && mkdir -p experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1/logs && nohup bash experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1/pipeline.sh >/dev/null 2>&1 </dev/null & echo $! > /opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1/pipeline_wrapper.pid'
}
while true; do
  state="$(python3 - "$OUT/RUN_STATUS.json" <<'PY'
import json,sys
try: print(json.load(open(sys.argv[1])).get("state",""))
except Exception: print("")
PY
  )"
  case "$state" in
    complete_pending_publication)
      # Let the container worker exit its final status write and release the
      # pipeline lock before staging the completed artifacts.
      sleep 10
      python3 "$PKG/publish.py" >> "$OUT/logs/host_publish_supervisor.log" 2>&1
      python3 "$PKG/publish.py" --status-only >> "$OUT/logs/host_publish_supervisor.log" 2>&1
      echo "[$(date -Is)] publication and remote ref verification complete" >> "$OUT/logs/host_publish_supervisor.log"
      exit 0
      ;;
    failed)
      if worker_running; then
        sleep 30
      elif (( restart_count < MAX_RESTARTS )); then
        restart_count=$((restart_count + 1))
        echo "[$(date -Is)] worker stopped in failed state; restarting resumable pipeline ${restart_count}/${MAX_RESTARTS}" >> "$OUT/logs/host_publish_supervisor.log"
        start_worker
        sleep 15
      else
        echo "[$(date -Is)] worker stopped after ${MAX_RESTARTS} supervisor restarts; preserving partial outputs without publishing success" >> "$OUT/logs/host_publish_supervisor.log"
        exit 1
      fi
      ;;
    *) sleep 30 ;;
  esac
done
