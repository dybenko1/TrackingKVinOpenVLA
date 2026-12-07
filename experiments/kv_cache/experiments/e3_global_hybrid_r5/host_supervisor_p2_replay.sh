#!/usr/bin/env bash
# Host-side restart supervisor for the offline P2 replay in the persistent
# research container. It never stops the container or any unrelated process.
set -u
CONTAINER="${P2_CONTAINER:-trackb-v1-coco-object-20261126}"
WORKTREE="/opt/openvla/cache/worktrees/trackb-dense-grounding-v2"
SCRIPT="experiments/kv_cache/experiments/e3_global_hybrid_r5/run_p2_kv_error_replay.py"
LOG="${P2_SUPERVISOR_LOG:-$PWD/experiments/kv_cache/experiments/e3_global_hybrid_r5/worker_logs/p2_replay_supervisor.log}"
mkdir -p "$(dirname "$LOG")"
touch "$LOG"
log(){ printf '%s | %s\n' "$(date -Is)" "$*" | tee -a "$LOG"; }
retries=0

while true; do
  running="$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || true)"
  if [[ "$running" != "true" ]]; then
    log "container $CONTAINER is not running; supervisor will not start/restart it automatically"
    exit 2
  fi

  status="$(docker exec "$CONTAINER" python -c 'import json; p="/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse/RUN_STATUS.json"; print(json.load(open(p)).get("status","missing"))' 2>/dev/null || echo unavailable)"
  if [[ "$status" == "kv_replay_complete" ]]; then
    log "P2 K/V replay completed; supervisor exiting"
    exit 0
  fi

  worker="$(docker exec "$CONTAINER" bash -lc 'for p in $(pgrep -x python || true); do tr "\000" " " < /proc/$p/cmdline 2>/dev/null; done' 2>/dev/null | grep -F "$SCRIPT --resume" | head -n 1 || true)"
  if [[ -z "$worker" && "$status" != "unavailable" ]]; then
    if (( retries >= 5 )); then
      log "worker absent after five resume attempts; status=$status; stopping supervisor for inspection"
      exit 3
    fi
    retries=$((retries+1))
    log "worker absent (status=$status); launching resumable attempt $retries/5"
    docker exec -d "$CONTAINER" bash -lc "cd '$WORKTREE' && export PYTHONPATH='$WORKTREE:/opt/openvla' && nohup setsid python -u '$SCRIPT' --resume >> experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse/logs/kv_replay.log 2>&1 < /dev/null &" || true
    sleep 15
    continue
  fi
  if [[ "$status" == "unavailable" ]]; then
    log "Docker status unavailable; waiting without changing container state"
  fi
  sleep 30
done
