#!/usr/bin/env bash
set -Eeuo pipefail
cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2
src=experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded
out=experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded
cache=/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded
exec 8>"$cache/completion.lock"
flock -n 8
log="$out/logs/role_amendment_$(date -u +%Y%m%dT%H%M%SZ).log"
exec >>"$log" 2>&1
status(){
 python - "$out/COMPLETION_STATUS.json" "$1" "$2" "$log" <<'PY'
import json, sys, time
from pathlib import Path
p,stage,state,log=sys.argv[1:]
p=Path(p);t=p.with_suffix('.tmp')
t.write_text(json.dumps(dict(stage=stage,state=state,log=log,updated=time.time()),indent=2)+'\n')
t.replace(p)
PY
}
trap 'rc=$?; if (( rc )); then status role_amendment failed; fi' EXIT
status role_amendment running
python -u "$src/completion_role_audit.py"
python -u "$src/completion_role_reconcile.py"
status ready_for_publication complete_pending_publication
