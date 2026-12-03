#!/usr/bin/env bash
set -Eeuo pipefail
WORKTREE=/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-dense-grounding-v2
OUT="$WORKTREE/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded"
COUT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded
PKG="$WORKTREE/experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded"
LOG=/tmp/trackb_talk2dino_openvla_e3_libero_expanded_host_publish_supervisor.log
exec >>"$LOG" 2>&1
echo "[$(date -Is)] host supervisor starting pid=$$"
echo "$$" >/tmp/trackb_talk2dino_openvla_e3_libero_expanded_host_publish_supervisor.pid
restart_count=0; publish_retries=0; max_restarts=20
worker_running(){
  local pid
  pid="$(docker exec trackb-v1-coco-object-20261126 cat "$COUT/pipeline_wrapper.pid" 2>/dev/null || true)"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  docker exec trackb-v1-coco-object-20261126 bash -lc 'p="$1"; test -r "/proc/$p/cmdline" && tr "\0" " " < "/proc/$p/cmdline" | grep -Fq "run_pipeline.sh"' _ "$pid"
}
start_worker(){
 docker exec -d trackb-v1-coco-object-20261126 bash -lc 'cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2; mkdir -p experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded/logs; nohup bash experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded/run_pipeline.sh >/dev/null 2>&1 </dev/null & echo $! > experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded/pipeline_wrapper.pid'
}
if ! worker_running; then start_worker; fi
while true; do
 state="$(python3 - "$OUT/RUN_STATUS.json" <<'PY'
import json,sys
try: print(json.load(open(sys.argv[1])).get('state',''))
except Exception: print('')
PY
)"
 case "$state" in
  complete_pending_publication)
    if (( publish_retries >= 5 )); then echo "[$(date -Is)] publication retries exhausted; output is complete locally"; exit 1; fi
    publish_retries=$((publish_retries+1))
    sleep 5
    if python3 "$PKG/publish.py"; then echo "[$(date -Is)] publication and remote verification complete"; exit 0; fi
    echo "[$(date -Is)] publication attempt $publish_retries failed; retrying in 300s"; sleep 300
    ;;
  failed)
    if worker_running; then sleep 30
    elif (( restart_count < max_restarts )); then restart_count=$((restart_count+1)); echo "[$(date -Is)] waiting 60s, then restarting resumable worker $restart_count/$max_restarts"; sleep 60; start_worker; sleep 30
    else echo "[$(date -Is)] restart limit reached; inspect RUN_STATUS.json and logs"; exit 1; fi
    ;;
  published|complete) echo "[$(date -Is)] already published"; exit 0 ;;
  *) sleep 30 ;;
 esac
done
