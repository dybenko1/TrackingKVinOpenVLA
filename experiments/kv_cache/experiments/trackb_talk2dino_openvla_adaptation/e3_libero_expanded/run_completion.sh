#!/usr/bin/env bash
set -Eeuo pipefail
cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2
src=experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded
out=experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded
cache=/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded
exec 8>"$cache/completion.lock"
flock -n 8
log="$out/logs/completion_$(date -u +%Y%m%dT%H%M%SZ).log"
exec >>"$log" 2>&1
run_status(){
 python - "$out/COMPLETION_STATUS.json" "$stage" "$1" "$log" <<'PY'
import json, sys, time
from pathlib import Path
path,stage,state,log=sys.argv[1:]
path=Path(path)
temporary=path.with_suffix('.tmp')
temporary.write_text(json.dumps(dict(stage=stage,state=state,log=log,updated=time.time()),indent=2)+'\n')
temporary.replace(path)
PY
}
trap 'rc=$?; if (( rc )); then run_status failed; fi' EXIT
for stage in completion_scores completion_metrics completion_legacy completion_visuals completion_runtime completion_report; do
 run_status running
 echo "[$(date -Is)] $stage"
 case "$stage" in
  completion_scores) [[ -s "$cache/completion/previous_e3_task_disjoint.npz" ]] && continue ;;
  completion_legacy) [[ -s "$out/previous_holdout_metrics.csv" ]] && continue ;;
  completion_runtime) [[ -s "$out/integrated_latency_metrics.json" ]] && continue ;;
 esac
 python -u "$src/$stage.py"
done
stage=ready_for_publication
run_status complete_pending_publication
