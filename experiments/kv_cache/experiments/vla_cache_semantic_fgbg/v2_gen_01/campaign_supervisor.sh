#!/usr/bin/env bash
set -Eeuo pipefail

# Persistent, serial Jetson execution for V2-GEN-01 + V2-MEM-02.
# Safe to restart: runner skips only atomically completed episode records.
ROOT=/opt/openvla/cache
SRC="$ROOT/worktrees/trackb-vla-cache-semantic-fgbg-v2genmem02"
EXP="$SRC/experiments/kv_cache/experiments/vla_cache_semantic_fgbg"
GEN="$EXP/v2_gen_01"
MEM="$EXP/v2_mem_02"
OUT="$SRC/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_gen_01"
MEMOUT="$SRC/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_mem_02"
DATA="$ROOT/datasets/vla_cache_semantic_fgbg_v2_gen_01"
MODEL_CACHE=/data/models/huggingface
CONTAINER_NAME=trackb-v1-coco-object-20261126
VLA="$ROOT/references/vla-cache-a490988/src/openvla"
COMPAT="$SRC/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/compat"
CV2="$ROOT/venvs/v1-coco-eval-opencv"
FORK="$ROOT/references/transformers-2302fce58afa3a4f8461625b1394f9e9c8a7f1ea/src"
SITE="$ROOT/datasets/vla_cache_semantic_fgbg/runtime_site"
export PYTHONPATH="$VLA:$COMPAT:$CV2:$FORK:$SITE:$SRC"
export HF_HOME="$ROOT/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LIBERO_CONFIG_PATH="$DATA/runtime/libero_config" NUMBA_CACHE_DIR="$DATA/runtime/numba_cache"
export MPLCONFIGDIR="$DATA/runtime/matplotlib" HOME="$DATA/runtime/home"
export VLA_CACHE_S1_ROOT="$ROOT/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/gripper"
# gen01_runner treats OPENVLA_ROOT as the parent containing the `cache/`
# directory; ROOT itself already points at that cache directory.
export OPENVLA_ROOT=/opt/openvla VLA_SOURCE_ROOT="$VLA"
PY=/opt/venv/bin/python
STATUS="$OUT/RUN_STATUS.json"
HISTORY="$OUT/RUN_HISTORY.jsonl"
LOGDIR="$OUT/logs"
mkdir -p "$LOGDIR" "$DATA/runtime" "$LIBERO_CONFIG_PATH" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$HOME" "$MEMOUT"
write_status() {
  local state="$1" stage="$2" detail="${3:-}"
  "$PY" - "$STATUS" "$state" "$stage" "$detail" <<'PY'
import json,os,sys,tempfile,datetime
p,state,stage,detail=sys.argv[1:]
old={}
try: old=json.load(open(p))
except Exception: pass
old.update(state=state,stage=stage,detail=detail,updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),worker_pid=os.getppid(),status_writer_pid=os.getpid())
if state == 'failed': old['blockers']=[detail]
elif stage not in ('waiting_for_checkpoints','checkpoint_download','checkpoint_download_resume'): old['blockers']=[]
fd,tmp=tempfile.mkstemp(dir=os.path.dirname(p),prefix='.status-',suffix='.tmp')
with os.fdopen(fd,'w') as f: json.dump(old,f,indent=2,sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
os.replace(tmp,p)
PY
  printf '{"time":"%s","state":"%s","stage":"%s","detail":"%s"}\n' "$(date -Is)" "$state" "$stage" "$detail" >> "$HISTORY"
}
trap 'rc=$?; write_status failed supervisor "$BASH_COMMAND rc=$rc"; exit "$rc"' ERR

# LIBERO prompts on first import if this run-local config is absent. Reuse the
# already-validated runtime paths instead of allowing a noninteractive EOF.
if [[ ! -s "$LIBERO_CONFIG_PATH/config.yaml" ]]; then
  reference_config="$ROOT/datasets/v2_mem_01/runtime/libero_config/config.yaml"
  if [[ ! -s "$reference_config" ]]; then
    write_status failed libero_config "Missing run-local config and validated reference config: $reference_config"
    exit 22
  fi
  cp "$reference_config" "$LIBERO_CONFIG_PATH/config.yaml"
fi

write_status running waiting_for_checkpoints "Waiting for pinned official suite checkpoints; GPU remains idle"
download_retries=0
while :; do
  dl="$OUT/checkpoint_download_status.json"
  state=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("state","missing"))' "$dl" 2>/dev/null || echo missing)
  if [[ "$state" == complete ]]; then break; fi
  downloader_alive=$(pgrep -f 'download_suite_checkpoints.sh|huggingface-cli download openvla/openvla-7b-finetuned-libero' | wc -l || true)
  if [[ "$state" == failed || ( "$downloader_alive" -eq 0 && "$state" == downloading ) ]]; then
    if [[ "$download_retries" -ge 3 ]]; then
      write_status failed checkpoint_download "Downloader stopped with state=$state after three resumable restart attempts"
      exit 21
    fi
    download_retries=$((download_retries+1))
    write_status running checkpoint_download_resume "Restarting the pinned downloader; attempt=$download_retries (HF cache resumes partial shards)"
    bash "$GEN/download_suite_checkpoints.sh" >> "$LOGDIR/checkpoint_download_resume.log" 2>&1 &
  fi
  sleep 60
done

write_status running checkpoint_integrity "Hashing pinned shards, action stats and DINO state tensors"
if [[ ! -s "$OUT/checkpoint_manifest.json" ]]; then
  "$PY" "$GEN/build_checkpoint_manifest.py" --model-cache "$MODEL_CACHE" --output "$OUT/checkpoint_manifest.json"
fi
"$PY" "$GEN/audit_checkpoint_compatibility.py" --model-cache "$MODEL_CACHE" --output "$OUT/dino_checkpoint_compatibility.json"
"$PY" "$GEN/build_campaign_plan.py" --scenario-manifest "$OUT/scenario_manifest.json" --output "$OUT/campaign_plan.json"
"$PY" "$GEN/build_configuration.py" --scenario-manifest "$OUT/scenario_manifest.json" --output "$OUT/experiment_configuration.json"
"$PY" - "$OUT/dino_checkpoint_compatibility.json" "$OUT/checkpoint_manifest.json" <<'PY'
import json,sys
compat=json.load(open(sys.argv[1])); manifest=json.load(open(sys.argv[2]))
assert len(manifest['models']) == 4
assert all(not x['missing_keys_vs_spatial'] and not x['extra_keys_vs_spatial'] for x in compat['comparison_to_spatial'].values()), compat['comparison_to_spatial']
PY

CHECKPOINT_MAP="$OUT/checkpoint_map.json"
"$PY" - "$OUT/checkpoint_manifest.json" "$CHECKPOINT_MAP" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]))['models']
json.dump({s:v['snapshot_path'] for s,v in m.items()},open(sys.argv[2],'w'),indent=2)
PY

write_status running suite_dry_runs "Validating all four checkpoint/suite configs and 200 frozen scenarios"
for suite in libero_spatial libero_object libero_goal libero_10; do
  drylog="$LOGDIR/dry_run_${suite}.log"
  "$PY" "$GEN/gen01_runner.py" --suite "$suite" --scenario 0:0 --arm F0-Original \
    --checkpoint-map "$CHECKPOINT_MAP" --output "$OUT/preflight/dry_run" --dry-run --validate-libero \
    > "$drylog" 2>&1
  "$PY" - "$drylog" "$OUT/preflight/dry_run_${suite}.json" <<'PY'
import json,sys
t=open(sys.argv[1]).read(); i=t.find('{')
if i<0: raise RuntimeError('runner dry-run did not emit JSON')
d,_=json.JSONDecoder().raw_decode(t[i:])
json.dump(d,open(sys.argv[2],'w'),indent=2); open(sys.argv[2],'a').write('\n')
PY
done

write_status running short_live_smokes "Serially running 2-step F0/V0 and instrumented V2 parity per suite"
for suite in libero_spatial libero_object libero_goal libero_10; do
  for arm in F0-Original V0-Cache; do
    smoke_record="$OUT/preflight/live/$suite/$arm/episodes/0_0.json"
    if ! "$PY" - "$smoke_record" <<'PY'
import json,sys
try:
    d=json.load(open(sys.argv[1])); ok=d.get('episode_status')=='complete' and len(d.get('decisions',[])) >= 2
except Exception: ok=False
raise SystemExit(0 if ok else 1)
PY
    then
      "$PY" "$GEN/gen01_runner.py" --suite "$suite" --scenario 0:0 --arm "$arm" \
        --checkpoint-map "$CHECKPOINT_MAP" --output "$OUT/preflight/live" --max-decisions 2 \
        > "$LOGDIR/smoke_${suite}_${arm}.log" 2>&1
    fi
  done
  v2_validation="$OUT/preflight/live/validation/$suite/0_0.json"
  if ! "$PY" - "$v2_validation" <<'PY'
import json,sys
try:
    d=json.load(open(sys.argv[1])); ok=d.get('all_passed') and len(d.get('decisions',[]))==2
except Exception: ok=False
raise SystemExit(0 if ok else 1)
PY
  then
    "$PY" "$GEN/gen01_runner.py" --suite "$suite" --scenario 0:0 --arm V2-E3-Gripper \
      --checkpoint-map "$CHECKPOINT_MAP" --output "$OUT/preflight/live" --max-decisions 2 --parity-check \
      > "$LOGDIR/smoke_${suite}_V2-E3-Gripper.log" 2>&1
  fi
  "$PY" - "$v2_validation" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); assert d['all_passed'] and len(d['decisions'])==2
assert all(all(x['parity'].values()) for x in d['decisions'])
PY
done

write_status running campaign_preflight_passed "All suite smoke and V2 two-decision parity gates passed"
"$PY" "$GEN/build_campaign_plan.py" --scenario-manifest "$OUT/scenario_manifest.json" --output "$OUT/campaign_plan.json"

total=600
completed=0
for run_index in $(seq 1 12); do
  readarray -t run_info < <("$PY" - "$OUT/campaign_plan.json" "$run_index" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))['runs'][int(sys.argv[2])-1]
print(r['suite']); print(r['arm']); print(' '.join(r['scenario_ids']))
PY
)
  suite="${run_info[0]}"; arm="${run_info[1]}"; scenario_string="${run_info[2]}"
  read -r -a scenario_ids <<< "$scenario_string"
  log="$LOGDIR/campaign_$(printf %02d "$run_index")_${suite}_${arm}.log"
  write_status running campaign "call=$run_index/12 suite=$suite arm=$arm completed=$completed/$total"
  attempt=1
  while :; do
    set +e
    command=("$PY" -u "$GEN/gen01_runner.py" --suite "$suite" --arm "$arm" --checkpoint-map "$CHECKPOINT_MAP" --output "$OUT/closed_loop")
    for scenario in "${scenario_ids[@]}"; do command+=(--scenario "$scenario"); done
    "${command[@]}" > "$log.attempt$attempt" 2>&1
    rc=$?
    set -e
    if [[ $rc -eq 0 ]]; then mv "$log.attempt$attempt" "$log"; break; fi
    if [[ $attempt -ge 3 ]]; then mv "$log.attempt$attempt" "$log.failed"; write_status failed campaign "call=$run_index failed rc=$rc after $attempt resumable attempts"; exit "$rc"; fi
    mv "$log.attempt$attempt" "$log.retry$attempt"
    attempt=$((attempt+1))
    sleep 20
  done
  completed=$(find "$OUT/closed_loop" -path '*/episodes/*.json' -type f -print0 | xargs -0 -r grep -l '"episode_status": "complete"' | wc -l)
  write_status running campaign "call=$run_index/12 complete; counted=$completed/$total"
done

completed=$(find "$OUT/closed_loop" -path '*/episodes/*.json' -type f -print0 | xargs -0 -r grep -l '"episode_status": "complete"' | wc -l)
if [[ "$completed" -ne 600 ]]; then write_status failed episode_validation "Expected 600 complete episodes, found $completed"; exit 31; fi

write_status running analysis "Running generalization and all MEM-02 analysis families"
"$PY" "$GEN/analyze_generalization.py" --episode-root "$OUT/closed_loop" --output "$OUT/generalization_analysis"
"$PY" "$MEM/analyze_mem02_temporal.py" --memory-root "$OUT/closed_loop" --episode-root "$OUT/closed_loop" --out "$MEMOUT/temporal" --default-suite libero_spatial
"$PY" "$MEM/analyze_mem02_spatial.py" --memory-root "$OUT/closed_loop" --episode-root "$OUT/closed_loop" --out "$MEMOUT/spatial"
"$PY" "$MEM/analyze_mem02_references.py" --reference-root "$OUT/closed_loop" --output "$MEMOUT/references"
"$PY" "$GEN/build_final_reports.py" --gen-output "$OUT" --mem-output "$MEMOUT" --scenario-manifest "$OUT/scenario_manifest.json"
"$PY" - "$MEMOUT/REPORT_VALIDATION.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); assert d["valid"] and d["episodes_observed"]==600 and d["matched_scenarios_observed"]==200
PY
write_status analysis_complete reports "600 episodes, nine MEM-02 analyses, figures and reports validated; publication remains"
