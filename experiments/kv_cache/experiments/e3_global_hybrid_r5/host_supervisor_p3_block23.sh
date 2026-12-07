#!/usr/bin/env bash
# Wait for the persisted P2 matrix/report, then run P3 feature extraction and
# detector training in the already validated container. Resumes from row/epoch
# checkpoints and never restarts Docker or the policy process.
set -u
CONTAINER="${P2_CONTAINER:-trackb-v1-coco-object-20261126}"
WT="/opt/openvla/cache/worktrees/trackb-dense-grounding-v2"
PY="experiments/kv_cache/experiments/e3_global_hybrid_r5/p3_block23_gripper_detector.py"
SWAP="experiments/kv_cache/experiments/e3_global_hybrid_r5/run_p3_block23_detector_swap.py"
SELECT="experiments/kv_cache/experiments/e3_global_hybrid_r5/select_p3_reference_arm.py"
FINALIZE="experiments/kv_cache/experiments/e3_global_hybrid_r5/finalize_p3_detector_swap.py"
P2="$WT/experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse"
P3="$WT/experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector"
LOG="${P3_HOST_LOG:-$PWD/experiments/kv_cache/experiments/e3_global_hybrid_r5/worker_logs/p3_block23_supervisor.log}"
mkdir -p "$(dirname "$LOG")"; touch "$LOG"
log(){ printf '%s | %s\n' "$(date -Is)" "$*" | tee -a "$LOG"; }
json_status(){ docker exec "$CONTAINER" python -c "import json;print(json.load(open('$1')).get('$2','missing'))" 2>/dev/null || echo unavailable; }
run_resumable(){
  local label="$1" command="$2" attempt rc
  for attempt in 1 2 3; do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || true)" != true ]]; then
      log "$label blocked: validated container is not running; preserving state and waiting"
      sleep 60; attempt=$((attempt-1)); continue
    fi
    log "starting $label (attempt $attempt/3)"
    docker exec "$CONTAINER" bash -lc "cd '$WT' && export PYTHONPATH='$WT:/opt/openvla' && $command" >>"$LOG" 2>&1
    rc=$?
    if (( rc == 0 )); then log "$label completed"; return 0; fi
    log "$label failed with exit=$rc; preserving checkpoints and retrying after 30s"
    sleep 30
  done
  log "$label exhausted bounded retries; inspect output RUN_STATUS and resume command"
  return 1
}
log "P3 supervisor started; waiting for all 45 P2 episodes and the generated report"
while :; do
  matrix="$(json_status "$P2/policy_matrix/RUN_STATUS.json" status)"
  root="$(json_status "$P2/RUN_STATUS.json" closed_loop_status)"
  if [[ "$matrix" == complete && "$root" == complete ]]; then break; fi
  log "waiting on P2: matrix=$matrix closed_loop=$root"
  sleep 120
done
log "P2 complete; starting P3 native block23 detector evaluation"
run_resumable "P3 metadata/preflight validation" "python '$PY' preflight" || exit $?
run_resumable "P3 bounded exact-geometry CUDA extraction smoke" "python '$PY' extract --smoke" || exit $?
run_resumable "P3 resumable block23 feature extraction" "python -u '$PY' extract" || exit $?
run_resumable "P3 resumable gripper head training/evaluation" "python -u '$PY' train" || exit $?
gate="$(json_status "$P3/detector_comparison.json" passed_closed_loop_gate)"
log "P3 detector comparison finished; closed_loop_gate=$gate"
if [[ "$gate" == True ]]; then
  log "Block23 detector passed offline acceptance; selecting the strongest complete P2 selective arm as the matched control"
  run_resumable "P3 matched P2 arm selection" "python '$SELECT'" || exit $?
  ARM="$(docker exec "$CONTAINER" python -c "import json;print(json.load(open('$P3/matched_reference_selection.json'))['selected_arm'])")"
  CKPT="/opt/openvla/cache/datasets/semantic_temporal_kv_optimization/p3_block23_detector/checkpoints/best_dev.pt"
  COMPARISON="$P3/detector_comparison.json"
  log "P3 block23 detector swap uses matched P2 arm $ARM"
  run_resumable "P3 detector-swap live integration smoke" "python -u '$SWAP' --smoke --arm '$ARM' --detector-checkpoint '$CKPT' --detector-comparison '$COMPARISON' --output-dir '$P3/policy_swap'" || exit $?
  run_resumable "P3 nine-scenario matched detector substitution" "python -u '$SWAP' --resume --arm '$ARM' --detector-checkpoint '$CKPT' --detector-comparison '$COMPARISON' --output-dir '$P3/policy_swap'" || exit $?
  run_resumable "P3 paired detector-swap report" "python -u '$FINALIZE'" || exit $?
else
  log "Block23 detector did not pass the predeclared offline gate; no detector-swap policy sweep will be launched."
fi
log "P3 feature/head stage finished"
