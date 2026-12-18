#!/usr/bin/env bash
set -u
ROOT=/opt/openvla/cache
SRC="$ROOT/worktrees/trackb-vla-cache-semantic-fgbg-v2genmem02"
OUT="$SRC/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_gen_01"
PUBLISH="$SRC/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_gen_01/publish_completed.sh"
REPORT_BUILDER="$SRC/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_gen_01/build_final_reports.py"
MEMOUT="$SRC/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_mem_02"
PY=/opt/venv/bin/python
LOG="$OUT/publication.log"
mkdir -p "$OUT"
exec >>"$LOG" 2>&1
for ((poll=0;poll<2880;poll++)); do
  readarray -t status_info < <("$PY" - "$OUT/RUN_STATUS.json" <<'PY'
import json,sys
try:
 d=json.load(open(sys.argv[1]));print(d.get('state','missing'));print(d.get('stage',''))
except Exception: print('missing');print('')
PY
)
  state="${status_info[0]}"; stage="${status_info[1]}"
  if [[ "$state" == analysis_complete || "$state" == publication_pending || ( "$state" == complete && "$stage" == all_analyses ) ]]; then
    echo "$(date -Is) report ready; attempting verified publication"
    if [[ ! -f "$MEMOUT/REPORT_VALIDATION.json" ]]; then
      if ! "$PY" "$REPORT_BUILDER" --gen-output "$OUT" --mem-output "$MEMOUT" --scenario-manifest "$OUT/scenario_manifest.json"; then
        echo "$(date -Is) report generation failed; will retry without rerunning episodes"
        sleep 300; continue
      fi
    fi
    if commit=$(bash "$PUBLISH" 2>&1); then
      echo "$(date -Is) remote verification passed: $commit"
      printf '{"state":"complete","stage":"published","published_commit":"%s"}\n' "$commit" > "$OUT/PUBLICATION_STATUS.json"
      exit 0
    fi
    echo "$(date -Is) publish failed: $commit"
    "$PY" - "$OUT/RUN_STATUS.json" "$commit" <<'PY'
import datetime,json,os,sys
p,msg=sys.argv[1:];d=json.load(open(p));d.update(state='publication_pending',stage='publication',detail=msg[-1500:],updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat());tmp=p+'.tmp';json.dump(d,open(tmp,'w'),indent=2,sort_keys=True);open(tmp,'a').write('\n');os.replace(tmp,p)
PY
    sleep 300
  else
    sleep 30
  fi
done
echo "$(date -Is) publication watcher reached 10-day retry limit" >> "$OUT/RUN_HISTORY.jsonl"
exit 2
