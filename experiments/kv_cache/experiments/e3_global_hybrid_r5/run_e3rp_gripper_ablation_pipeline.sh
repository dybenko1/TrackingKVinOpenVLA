#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2
SRC="$ROOT/experiments/kv_cache/experiments/e3_global_hybrid_r5"
OUT="$ROOT/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/e3_rp_gripper_ablation"
LOG="$OUT/logs"
mkdir -p "$LOG"
exec 9>"$OUT/.pipeline.lock"
flock -n 9 || { echo 'E3-RP gripper pipeline already active'; exit 73; }
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg TRACKB_SOURCE_COMMIT=6f0efdc36f258efa21fe000c5f9749aa506d159e
cd "$ROOT"
status(){ python - "$OUT/RUN_STATUS.json" "$1" "$2" <<'PY'
import json,os,sys,time
p,stage,state=sys.argv[1:];v={'status':state,'stage':stage,'updated_unix':time.time(),'total_scenarios':27,'resume_command':'bash /opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/experiments/e3_global_hybrid_r5/run_e3rp_gripper_ablation_pipeline.sh'}
try:
 old=json.load(open(p));v.update({k:old[k] for k in ('completed_scenarios','active_arm','active_scenario','run_fingerprint') if k in old})
except Exception:pass
t=p+'.tmp';open(t,'w').write(json.dumps(v,indent=2)+'\n');os.replace(t,p)
PY
}
run_stage(){
 local label="$1";shift;local n=0;local rc=1
 while (( n<3 )); do
  n=$((n+1));status "$label" running
  echo "[$(date -Is)] START $label attempt=$n: $*" | tee -a "$LOG/pipeline.log"
  if "$@" 2>&1 | tee -a "$LOG/pipeline.log";then
   echo "[$(date -Is)] COMPLETE $label" | tee -a "$LOG/pipeline.log";return 0
  else rc=${PIPESTATUS[0]};fi
  echo "[$(date -Is)] ERROR $label attempt=$n rc=$rc; resumable retry follows" | tee -a "$LOG/pipeline.log"
  sleep $((n*15))
 done
 status "$label" failed;return "$rc"
}
trap 'rc=$?; status pipeline failed; echo "[$(date -Is)] PIPELINE EXIT rc=$rc" | tee -a "$LOG/pipeline.log"; exit $rc' ERR
python - <<'PY'
import json,os
from pathlib import Path
o=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/e3_rp_gripper_ablation')
for name in ('checkpoint_identity_validation.json','detector_compatibility_validation.json','preflight_validation.json','full_refresh_parity_validation.json','dense_substitution_validation.json','smoke_validation.json'):
 p=o/name
 if not p.is_file():raise RuntimeError(f'missing validated smoke artifact: {p}')
x=json.load(open(o/'dense_substitution_validation.json'))
if x.get('status')!='passed' or len(x.get('results',[]))!=3:raise RuntimeError('three-arm dense substitution smoke did not pass')
s=json.load(open(o/'smoke_validation.json'))
if s.get('status')!='passed':raise RuntimeError(f'CUDA smoke artifact is not passed: {s}')
PY
status preflight running
run_stage 27_scenario_resumable_evaluation python -u "$SRC/run_e3rp_gripper_ablation.py" --resume
run_stage report_and_metrics python -u "$SRC/finalize_e3rp_gripper_ablation.py"
status publication pending
echo "[$(date -Is)] EXPERIMENT COMPLETE; waiting for host publisher" | tee -a "$LOG/pipeline.log"
