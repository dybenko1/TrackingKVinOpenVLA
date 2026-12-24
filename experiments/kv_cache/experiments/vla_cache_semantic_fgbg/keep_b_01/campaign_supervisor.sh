#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/opt/openvla/cache
SRC="$ROOT/worktrees/trackb-keep-b-01"
EXP="$SRC/experiments/kv_cache/experiments/vla_cache_semantic_fgbg"
OUT="$SRC/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/keep_b_01"
VLA="$ROOT/references/vla-cache-a490988/src/openvla"
COMPAT="$EXP/compat"; CV2="$ROOT/venvs/v1-coco-eval-opencv"
FORK="$ROOT/references/transformers-2302fce58afa3a4f8461625b1394f9e9c8a7f1ea/src"
SITE="$ROOT/datasets/vla_cache_semantic_fgbg/runtime_site"
DATA="$ROOT/datasets/vla_cache_semantic_fgbg_v2_gen_01"
PY=/opt/venv/bin/python
export PYTHONPATH="$VLA:$COMPAT:$CV2:$FORK:$SITE:$SRC"
export HF_HOME="$ROOT/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LIBERO_CONFIG_PATH="$DATA/runtime/libero_config" NUMBA_CACHE_DIR="$OUT/runtime/numba_cache"
export MPLCONFIGDIR="$OUT/runtime/matplotlib" HOME="$OUT/runtime/home"
export VLA_CACHE_S1_ROOT="$ROOT/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/gripper"
export OPENVLA_ROOT=/opt/openvla VLA_SOURCE_ROOT="$VLA"
CHECKPOINT_MAP="$OUT/runtime/checkpoint_map.json"
RUN_PLAN="$OUT/run_plan.json"
STATUS="$OUT/RUN_STATUS.json"; HISTORY="$OUT/RUN_HISTORY.jsonl"; LOGDIR="$OUT/logs"
mkdir -p "$LOGDIR" "$OUT/runtime" "$LIBERO_CONFIG_PATH" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$HOME"
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
status() {
  "$PY" - "$STATUS" "$@" <<'PY'
import json,os,sys,tempfile,datetime
p,state,stage,detail,done=sys.argv[1:]
try:d=json.load(open(p))
except Exception:d={"experiment_id":"KEEP-B-01","protocol_version":"THESIS_EXPERIMENT_MANAGEMENT.md v1.1","planned_episodes":72,"completed_episodes":0}
    d.update(state=state,stage=stage,detail=detail,completed_episodes=int(done),updated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),worker_pid=int(os.environ.get('KEEPB_SUPERVISOR_PID',os.getpid())),host=os.uname().nodename)
fd,t=tempfile.mkstemp(dir=os.path.dirname(p),prefix='.status-',suffix='.tmp')
with os.fdopen(fd,'w') as f:json.dump(d,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
os.replace(t,p)
PY
  printf '{"timestamp_utc":"%s","state":"%s","stage":"%s","detail":"%s","completed_episodes":%s}\n' "$(now)" "$1" "$2" "${3//\"/\\\"}" "$4" >> "$HISTORY"
}
export KEEPB_SUPERVISOR_PID=$$
count_complete() {
  "$PY" - "$OUT/closed_loop" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); n=0
for f in p.glob('*/*/episodes/*.json'):
 try:d=json.load(open(f));n+=d.get('episode_status')=='complete' and d.get('arm') in {'V2-E3-Gripper','KEEP-B50'}
 except Exception:pass
print(n)
PY
}
trap 'rc=$?; status failed supervisor "command failed rc=$rc" "$(count_complete || echo 0)"; exit "$rc"' ERR

if [[ ! -s "$OUT/preflight/VALIDATION_REPORT.json" ]]; then
  status blocked preflight "Live V2/B50 validation record missing; closed-loop launch refused" "$(count_complete)"
  exit 20
fi
"$PY" - "$OUT/preflight/VALIDATION_REPORT.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); assert d.get('status')=='passed' and d.get('two_decision_parity') is True and d.get('b50_layer2_omission_verified') is True,d
PY
if [[ ! -s "$RUN_PLAN" ]]; then
  "$PY" "$EXP/keep_b_01/prepare_campaign.py" --manifest "$OUT/scenario_manifest.json" --out "$RUN_PLAN"
fi
if [[ ! -s "$CHECKPOINT_MAP" ]]; then
  "$PY" - "$OUT/../v2_gen_01/checkpoint_manifest.json" "$CHECKPOINT_MAP" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]))['models']; out={k:v['snapshot_path'] for k,v in m.items() if k in {'libero_spatial','libero_object','libero_goal','libero_10'}}
assert len(out)==4 and all(__import__('os').path.isfile(p+'/config.json') for p in out.values())
json.dump(out,open(sys.argv[2],'w'),indent=2);open(sys.argv[2],'a').write('\n')
PY
fi

status running closed_loop "Starting 24 balanced task-cluster runs; 72 total episodes" "$(count_complete)"
for idx in $(seq 0 23); do
  readarray -t meta < <("$PY" - "$RUN_PLAN" "$idx" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))['runs'][int(sys.argv[2])]
print(r['suite']);print(r['arm']);print(r['task_id']);print(' '.join(r['scenarios']))
PY
)
  suite="${meta[0]}"; arm="${meta[1]}"; task="${meta[2]}"; states="${meta[3]}"
  log="$LOGDIR/run_$(printf %02d $((idx+1)))_${suite}_task${task}_${arm}.log"
  complete_for_call=$("$PY" - "$OUT/closed_loop/$suite/$arm/episodes" "$task" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); task=int(sys.argv[2]); n=0
for f in p.glob(f'{task}_*.json'):
 try:n+=json.load(open(f)).get('episode_status')=='complete'
 except Exception:pass
print(n)
PY
)
  if [[ "$complete_for_call" == 3 ]]; then continue; fi
  attempt=1
  while :; do
    status running closed_loop "run=$((idx+1))/24 suite=$suite task=$task arm=$arm attempt=$attempt" "$(count_complete)"
    cmd=("$PY" -u "$EXP/v2_gen_01/gen01_runner.py" --suite "$suite" --arm "$arm" --checkpoint-map "$CHECKPOINT_MAP" --output "$OUT/closed_loop" --seed 7 --settling-steps 10)
    read -r -a scenario_list <<< "$states"
    for s in "${scenario_list[@]}"; do cmd+=(--scenario "$s"); done
    set +e
    "${cmd[@]}" >"$log.attempt$attempt" 2>&1
    rc=$?
    set -e
    done_now=$("$PY" - "$OUT/closed_loop/$suite/$arm/episodes" "$task" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); task=int(sys.argv[2]); n=0
for f in p.glob(f'{task}_*.json'):
 try:n+=json.load(open(f)).get('episode_status')=='complete'
 except Exception:pass
print(n)
PY
)
    if [[ $rc -eq 0 && "$done_now" == 3 ]]; then mv "$log.attempt$attempt" "$log"; break; fi
    if [[ $attempt -ge 3 ]]; then mv "$log.attempt$attempt" "$log.failed"; status failed closed_loop "run=$((idx+1)) failed rc=$rc completed=$done_now/3" "$(count_complete)"; exit "${rc:-3}"; fi
    mv "$log.attempt$attempt" "$log.retry$attempt"; attempt=$((attempt+1)); sleep 10
  done
  status running closed_loop "finished run=$((idx+1))/24 suite=$suite task=$task arm=$arm" "$(count_complete)"
done

done_count=$(count_complete)
if [[ "$done_count" -ne 72 ]]; then status failed ledger "expected 72 complete episode records, got $done_count" "$done_count"; exit 31; fi
status validating analysis "All 72 episodes valid; aggregating metrics and figures" "$done_count"
"$PY" -u "$EXP/keep_b_01/aggregate_keepb01.py" --root "$OUT"
status validating report "Analysis complete; report and artifact manifest generated" "$done_count"
"$PY" -u "$EXP/keep_b_01/write_keepb01_report.py" --root "$OUT"
status completed analysis "72/72 episodes and reports complete; GitHub publication status is tracked separately" "$done_count"
