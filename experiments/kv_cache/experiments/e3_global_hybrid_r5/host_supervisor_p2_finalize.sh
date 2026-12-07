#!/usr/bin/env bash
set -u
CONTAINER="${P2_CONTAINER:-trackb-v1-coco-object-20261126}"
LOG="${P2_FINALIZER_LOG:-$PWD/experiments/kv_cache/experiments/e3_global_hybrid_r5/worker_logs/p2_finalizer_supervisor.log}"
mkdir -p "$(dirname "$LOG")";touch "$LOG"
log(){ printf '%s | %s\n' "$(date -Is)" "$*" | tee -a "$LOG"; }
while true;do
  running="$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || true)"
  if [[ "$running" != "true" ]];then log "container unavailable; waiting without changing its state";sleep 30;continue;fi
  status="$(docker exec "$CONTAINER" python -c 'import json; p="/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse/RUN_STATUS.json";print(json.load(open(p)).get("status","missing"))' 2>/dev/null || echo unavailable)"
  if [[ "$status" == "offline_gate_calibrated_regression_only" ]];then log "P2 offline finalization already complete";exit 0;fi
  if [[ "$status" == "kv_replay_complete" ]];then
    log "starting P2 offline aggregation"
    docker exec "$CONTAINER" bash -lc 'cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2 && PYTHONPATH=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2:/opt/openvla python -u experiments/kv_cache/experiments/e3_global_hybrid_r5/finalize_p2_offline.py' >>"$LOG" 2>&1
    rc=$?
    if (( rc==0 ));then log "P2 offline aggregation completed";exit 0;fi
    log "aggregation failed with exit=$rc; will retry once after 30 seconds"
    sleep 30
  else sleep 20;fi
done
