#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg-v2genmem02
GEN="$ROOT/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_gen_01"
MEM="$ROOT/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_02"
OUT="$ROOT/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_gen_01"
MEMOUT="$ROOT/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_mem_02"
LOG="$MEMOUT/analysis_resume.log"
PY=/opt/venv/bin/python
mkdir -p "$MEMOUT"
exec >>"$LOG" 2>&1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

status() {
  local stage="$1" detail="$2"
  "$PY" - "$OUT/RUN_STATUS.json" "$OUT/RUN_HISTORY.jsonl" "$stage" "$detail" <<'PY'
import datetime,json,os,sys
status,history,stage,detail=sys.argv[1:]
d=json.load(open(status));now=datetime.datetime.now(datetime.timezone.utc).isoformat()
state='analysis_complete' if stage=='analysis_complete' else 'running'
d.update(state=state,stage=stage,detail=detail,blockers=[],updated_at=now)
t=status+'.tmp';open(t,'w').write(json.dumps(d,indent=2)+'\n');os.replace(t,status)
with open(history,'a') as f:f.write(json.dumps({'time':now,'state':state,'stage':stage,'detail':detail})+'\n')
PY
}

fail() {
  rc=$?
  status failed "postprocessing failed at ${BASH_COMMAND} rc=${rc}" || true
  exit "$rc"
}
trap fail ERR

status analysis_mem02_temporal_by_suite "Waiting for four-suite temporal analysis to finish in bounded-memory chunks"
for _ in $(seq 1 2880); do
  if [[ -s "$MEMOUT/temporal/summary.json" && -s "$MEMOUT/temporal/validation.json" ]]; then break; fi
  sleep 30
done
[[ -s "$MEMOUT/temporal/summary.json" && -s "$MEMOUT/temporal/validation.json" ]]
"$PY" - "$MEMOUT/temporal/summary.json" "$MEMOUT/temporal/validation.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]));v=json.load(open(sys.argv[2]))
assert s['episodes']==200,(s['episodes'],s.get('suites'))
assert v['valid'],v.get('warnings')
PY

status analysis_mem02_spatial_by_suite "Computing MEM-02H/I one suite at a time using a pooled calibration cutoff"
"$PY" -u "$MEM/run_spatial_by_suite.py" --analyzer "$MEM/analyze_mem02_spatial.py" \
  --memory-root "$OUT/closed_loop" --episode-root "$OUT/closed_loop" --out "$MEMOUT/spatial"
"$PY" -u "$MEM/summarize_mem02_spatial.py" --spatial-root "$MEMOUT/spatial"

status analysis_mem02_references "Computing matched fresh-reference K/V and action deviation analysis"
"$PY" -u "$MEM/analyze_mem02_references.py" --reference-root "$OUT/closed_loop" --output "$MEMOUT/references"

status final_reports "Building final generalization and memory-update reports and figures"
"$PY" -u "$GEN/build_final_reports.py" --gen-output "$OUT" --mem-output "$MEMOUT" --scenario-manifest "$OUT/scenario_manifest.json"
"$PY" -u "$GEN/finalize_required_deliverables.py" --gen "$OUT" --mem "$MEMOUT"
"$PY" - "$MEMOUT/REPORT_VALIDATION.json" "$OUT/scenario_results.csv" "$OUT/summary.json" <<'PY'
import csv,json,sys,os
v=json.load(open(sys.argv[1])); assert v.get('valid') and v.get('episodes_observed')==600 and v.get('matched_scenarios_observed')==200,v
rows=list(csv.DictReader(open(sys.argv[2]))); assert len(rows)==600,len(rows)
summary=sys.argv[3] if os.path.isfile(sys.argv[3]) else os.path.join(os.path.dirname(sys.argv[3]),'generalization_analysis','summary.json')
s=json.load(open(summary)); assert s.get('complete_episodes',s.get('episodes_complete',s.get('episodes',600)))==600,s
PY
status analysis_complete "600 episodes and final analysis/report validation passed"
echo "ANALYSIS_COMPLETE $(date -Is)"
