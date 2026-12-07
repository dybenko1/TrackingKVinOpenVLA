#!/usr/bin/env bash
# Run the P2 Fresh + four selective arms serially under the persistent host tmux.
# Episode files are checkpoints; --resume restarts only incomplete scenarios.
set -u
CONTAINER="${P2_CONTAINER:-trackb-v1-coco-object-20261126}"
WORKTREE="/opt/openvla/cache/worktrees/trackb-dense-grounding-v2"
OUT="$WORKTREE/experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse"
LOG="${P2_POLICY_LOG:-$PWD/experiments/kv_cache/experiments/e3_global_hybrid_r5/worker_logs/p2_policy_supervisor.log}"
mkdir -p "$(dirname "$LOG")"; touch "$LOG"
log(){ printf '%s | %s\n' "$(date -Is)" "$*" | tee -a "$LOG"; }
status(){ docker exec "$CONTAINER" python -c "import json;print(json.load(open('$1')).get('status','missing'))" 2>/dev/null || echo unavailable; }
run_job(){
  local label="$1" script="$2" success_status="$3" tries=0 rc
  while (( tries < 4 )); do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || true)" != true ]]; then
      log "$label blocked: validated container is not running; not restarting it"
      return 2
    fi
    tries=$((tries+1)); log "starting $label attempt $tries/4 (resumable)"
    docker exec "$CONTAINER" bash -lc "cd '$WORKTREE' && export PYTHONPATH='$WORKTREE:/opt/openvla' && python -u '$script' --resume" >>"$LOG" 2>&1
    rc=$?
    local st; st="$(status "$OUT/policy_matrix/$success_status")"
    # success_status is a RUN_STATUS path relative to policy_matrix.
    if (( rc == 0 )); then
      log "$label command exited 0; checking persisted result"
      return 0
    fi
    log "$label returned exit=$rc; status=$st; retrying from scenario checkpoints after 30s"
    sleep 30
  done
  log "$label exceeded bounded retries; preserving all completed episodes"
  return 3
}

while [[ "$(status "$OUT/RUN_STATUS.json")" != offline_gate_calibrated_regression_only ]]; do
  log "waiting for P2 offline replay and preregistered calibration"
  sleep 20
done

matrix_status="$OUT/policy_matrix/smoke_validation.json"
fresh_smoke="$OUT/policy_matrix/smoke/Fresh_OpenVLA/RUN_STATUS.json"
if [[ "$(status "$matrix_status")" != passed || "$(status "$fresh_smoke")" != smoke_passed ]]; then
  log "refusing full matrix: both the four-arm and Fresh smoke gates must pass"
  exit 4
fi

run_job "Fresh OpenVLA nine-scenario control" \
  experiments/kv_cache/experiments/e3_global_hybrid_r5/run_p2_fresh_control.py \
  "Fresh_OpenVLA/RUN_STATUS.json" || exit $?
if [[ "$(status "$OUT/policy_matrix/Fresh_OpenVLA/RUN_STATUS.json")" != complete ]]; then
  log "Fresh control did not persist complete status; refusing selective arms"
  exit 5
fi

run_job "four-arm E3 semantic-temporal matrix (36 scenarios)" \
  experiments/kv_cache/experiments/e3_global_hybrid_r5/run_p2_semantic_temporal_matrix.py \
  "RUN_STATUS.json" || exit $?
if [[ "$(status "$OUT/policy_matrix/RUN_STATUS.json")" != complete_pending_report ]]; then
  log "Selective matrix did not persist complete_pending_report"
  exit 6
fi

log "all 45 P2 episodes complete; report generation is next"
docker exec "$CONTAINER" bash -lc "cd '$WORKTREE' && export PYTHONPATH='$WORKTREE:/opt/openvla' && python -u experiments/kv_cache/experiments/e3_global_hybrid_r5/finalize_p2_policy_matrix.py" >>"$LOG" 2>&1
rc=$?
if (( rc != 0 )); then log "P2 policy report generation failed exit=$rc; episodes preserved"; exit "$rc"; fi
log "P2 policy report generated successfully"
