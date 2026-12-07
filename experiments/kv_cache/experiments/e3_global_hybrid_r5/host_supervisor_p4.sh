#!/usr/bin/env bash
# Persistent P4 runner. It waits for the validated P2/P3 supervisors and never
# restarts Docker. Compact artifacts are published per phase; raw caches and
# checkpoints are deliberately excluded.
set -u
CONTAINER="${P2_CONTAINER:-trackb-v1-coco-object-20261126}"
HOST_WT="${TRACKB_WORKTREE:-$PWD/cache/worktrees/trackb-dense-grounding-v2}"
CTR_WT="/opt/openvla/cache/worktrees/trackb-dense-grounding-v2"
P2="$CTR_WT/experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse"
P3="$CTR_WT/experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector"
P4="$CTR_WT/experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization"
SCRIPT="experiments/kv_cache/experiments/e3_global_hybrid_r5/run_p4_execution_optimization.py"
LOG="${P4_HOST_LOG:-$PWD/experiments/kv_cache/experiments/e3_global_hybrid_r5/worker_logs/p4_execution_supervisor.log}"
REMOTE="git@github.com:dybenko1/TrackingKVinOpenVLA.git"
BRANCH="thesis/trackb-dense-grounding-v2"
mkdir -p "$(dirname "$LOG")"; touch "$LOG"
log(){ printf '%s | %s\n' "$(date -Is)" "$*" | tee -a "$LOG"; }
ctr_status(){ docker exec "$CONTAINER" python -c "import json;print(json.load(open('$1')).get('$2','missing'))" 2>/dev/null || echo unavailable; }
ctr_bool(){ docker exec "$CONTAINER" python -c "import json;print(json.load(open('$1')).get('$2',False))" 2>/dev/null || echo False; }
run_retry(){
  local label="$1" command="$2" attempt rc source_commit
  source_commit="$(git -C "$HOST_WT" rev-parse HEAD 2>/dev/null || true)"
  for attempt in 1 2 3; do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || true)" != true ]]; then
      log "$label waiting: validated container is unavailable; will not restart it"
      sleep 60; attempt=$((attempt-1)); continue
    fi
    log "starting $label attempt $attempt/3"
    docker exec "$CONTAINER" bash -lc "cd '$CTR_WT' && export PYTHONPATH='$CTR_WT:/opt/openvla' && export TRACKB_SOURCE_COMMIT='$source_commit' && $command" >>"$LOG" 2>&1
    rc=$?
    if (( rc == 0 )); then log "$label completed"; return 0; fi
    log "$label failed exit=$rc; resuming after 30s"
    sleep 30
  done
  log "$label exhausted bounded retries; output state preserved"
  return 1
}
publish_paths(){
  local label="$1"; shift
  local p
  cd "$HOST_WT" || return 2
  for p in "$@"; do
    if [[ -f "$p" ]]; then git add -f -- "$p" || return 3; fi
  done
  if git diff --cached --quiet; then log "$label: no compact changes to publish"; return 0; fi
  git commit -m "$label" >>"$LOG" 2>&1 || return $?
  local attempt
  for attempt in 1 2 3 4 5; do
    if git push "$REMOTE" "$BRANCH" >>"$LOG" 2>&1; then
      local local_sha remote_sha
      local_sha="$(git rev-parse HEAD)"
      remote_sha="$(git ls-remote "$REMOTE" "refs/heads/$BRANCH" | awk 'NR==1{print $1}')"
      if [[ "$local_sha" == "$remote_sha" ]]; then log "$label published and verified $remote_sha"; return 0; fi
      log "$label push returned but remote SHA differs local=$local_sha remote=$remote_sha"
    else log "$label push failed on attempt $attempt/5; retrying in 30s"; fi
    sleep 30
  done
  log "$label could not verify remote publication after bounded retries"
  return 4
}
log "P4 supervisor started; it waits for P2/P3 and will then run paired execution benchmarks"
while :; do
  m="$(ctr_status "$P2/policy_matrix/RUN_STATUS.json" status)"
  c="$(ctr_status "$P2/RUN_STATUS.json" closed_loop_status)"
  [[ "$m" == complete && "$c" == complete ]] && break
  log "waiting for P2: matrix=$m closed_loop=$c"
  sleep 120
done
log "P2 completed; publishing compact P2 artifacts"
publish_paths "Publish P2 semantic-temporal policy matrix" \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse/policy_matrix/SEMANTIC_TEMPORAL_POLICY_REPORT.md \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse/policy_matrix/p2_final_comparison.csv \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse/policy_matrix/configuration_summary.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse/policy_matrix/scenario_results.csv \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse/policy_matrix/per_decision_metrics.csv \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse/policy_matrix/role_protection_metrics.csv \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse/policy_matrix/projection_skip_metrics.csv \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse/policy_matrix/latency_metrics.json || log "P2 publication pending; P4 continues and will retry at final publication"
while :; do
  s="$(ctr_status "$P3/RUN_STATUS.json" status)"
  gate="$(ctr_bool "$P3/RUN_STATUS.json" passed_closed_loop_gate)"
  if [[ "$s" == complete || "$s" == failed ]]; then
    if [[ "$s" == failed || "$gate" != True ]]; then break; fi
    swap="$(ctr_status "$P3/policy_swap/RUN_STATUS.json" status)"
    [[ "$swap" == complete ]] && break
  fi
  log "waiting for P3: status=$s gate=$gate"
  sleep 120
done
log "P3 terminal state: status=$(ctr_status "$P3/RUN_STATUS.json" status), gate=$(ctr_bool "$P3/RUN_STATUS.json" passed_closed_loop_gate); publishing compact P3 artifacts"
run_retry "P4 preflight/sample freeze" "python -u '$SCRIPT' preflight" || exit 5
publish_paths "Publish P3 native block23 detector comparison" \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector/BLOCK23_GRIPPER_DETECTOR_REPORT.md \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector/dataset_identity_validation.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector/training_configuration.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector/feature_cache_validation.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector/detector_comparison.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector/detector_training_history.csv \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector/policy_swap/BLOCK23_DETECTOR_SWAP_REPORT.md \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector/policy_swap/scenario_comparison.csv || log "P3 publication pending; compact results remain local"
run_retry "P4 paired Fresh/selective O1-O3 benchmark" "python -u '$SCRIPT' benchmark --resume" || exit 6
run_retry "P4 report/final metrics" "python -u '$SCRIPT' finalize" || exit 7
publish_paths "Publish P4 runtime execution optimization" \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/KV_EXECUTION_OPTIMIZATION_REPORT.md \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/configuration.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/model_architecture.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/common_observation_manifest.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/paired_latency_benchmark.csv \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/optimization_ablation.csv \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/numerical_validation.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/figure_generation.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/o5_attention_layout_feasibility.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/theoretical_flop_savings.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/kernel_and_memory_profile.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/runtime_component_profile.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/runtime_component_profile.csv \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/figures/paired_latency_by_variant.png \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/figures/selection_component_costs.png \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P4_execution_optimization/figures/theoretical_flop_upper_bound.png \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/MASTER_EXPERIMENT_REPORT.md \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/phase_completion_summary.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/RUN_STATUS.json \
  experiments/kv_cache/outputs/semantic_temporal_kv_optimization/RESEARCH_DECISIONS.md || exit 8
log "P4 benchmark and compact artifact publication finished"
