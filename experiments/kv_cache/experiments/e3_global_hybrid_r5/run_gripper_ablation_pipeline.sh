#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2
SRC="$ROOT/experiments/kv_cache/experiments/e3_global_hybrid_r5"
OUT="$ROOT/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation"
LOG="$OUT/logs"
mkdir -p "$LOG"
exec 9>"$OUT/.pipeline.lock"
if ! flock -n 9; then echo "pipeline already active"; exit 73; fi
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
cd "$ROOT"
status() {
  python - "$OUT/RUN_STATUS.json" "$1" "$2" <<'PY'
import json,os,sys,time
p,stage,state=sys.argv[1:]
v={'status':state,'stage':stage,'updated_unix':time.time(),'resume_command':'bash /opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/experiments/e3_global_hybrid_r5/run_gripper_ablation_pipeline.sh'}
t=p+'.tmp';open(t,'w').write(json.dumps(v,indent=2)+'\n');os.replace(t,p)
PY
}
run_stage() {
  local label="$1"; shift
  status "$label" running
  echo "[$(date -Is)] START $label: $*" | tee -a "$LOG/pipeline.log"
  local n=1
  until "$@" 2>&1 | tee -a "$LOG/pipeline.log"; do
    rc=${PIPESTATUS[0]}
    echo "[$(date -Is)] ERROR $label attempt=$n rc=$rc" | tee -a "$LOG/pipeline.log"
    if (( n >= 3 )); then status "$label" failed; return "$rc"; fi
    n=$((n+1)); sleep $((n*10))
  done
  echo "[$(date -Is)] COMPLETE $label" | tee -a "$LOG/pipeline.log"
  status "$label" running
}
trap 'rc=$?; status "pipeline" failed; echo "[$(date -Is)] PIPELINE EXIT rc=$rc" | tee -a "$LOG/pipeline.log"; exit $rc' ERR
status preflight running
run_stage unit_and_syntax python -m unittest experiments.kv_cache.experiments.e3_global_hybrid_r5.test_gripper_relevance_ablation -v
run_stage alignment_and_keypoint_dataset python "$SRC/prepare_gripper_data.py"
run_stage frozen_visual_feature_cache python "$SRC/extract_gripper_features.py"
run_stage detector_train_calibrate_validate python "$SRC/train_gripper_head.py"
run_stage four_arm_cuda_smoke python "$SRC/run_gripper_relevance_ablation.py" --smoke
run_stage nine_scenario_four_arm_evaluation python "$SRC/run_gripper_relevance_ablation.py" --resume
run_stage metrics_and_report python "$SRC/finalize_gripper_relevance_ablation.py"
status publication pending
echo "[$(date -Is)] PIPELINE COMPLETE; pending source/result publication" | tee -a "$LOG/pipeline.log"
