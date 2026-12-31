#!/usr/bin/env bash
set -u
ROOT=${V2_TEXT_ROOT:?Set V2_TEXT_ROOT to the host path of the isolated worktree}
SRC=experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_with_text_01
OUT=experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_with_text_01
cd "$ROOT" || exit 2
LOG="$OUT/host_publication_watch.log"
mkdir -p "$OUT"
echo "[$(date -Is)] host publication watcher started" >> "$LOG"

while true; do
  state=$(python3 - "$OUT/RUN_STATUS.json" <<'PY'
import json,sys
try:
    d=json.load(open(sys.argv[1]))
    print(d.get('state','unknown'), d.get('completed_episodes',0), d.get('stage','unknown'))
except Exception:
    print('unavailable 0 unavailable')
PY
  )
  echo "[$(date -Is)] status $state" >> "$LOG"
  read -r run_state completed stage <<< "$state"
  if [[ "$run_state" == complete ]]; then
    local_sha=$(git rev-parse HEAD 2>/dev/null || true)
    remote_sha=$(git ls-remote origin refs/heads/thesis/trackb-v2-with-text-01 2>/dev/null | awk 'NR==1{print $1}' || true)
    if [[ -n "$remote_sha" && "$remote_sha" == "$local_sha" ]]; then
      echo "[$(date -Is)] report publication already verified complete at $remote_sha" >> "$LOG"
      exit 0
    fi
    echo "[$(date -Is)] local status says complete but remote is not verified (local=$local_sha remote=${remote_sha:-unavailable}); retrying" >> "$LOG"
    run_state=publication_pending
  fi
  if [[ "$run_state" == publication_pending || ( "$completed" == 144 && "$stage" == git_publication ) ]]; then
    echo "[$(date -Is)] running host-side Git publication and remote verification" >> "$LOG"
    if V2_TEXT_ROOT="$ROOT" V2_TEXT_PYTHON="$(command -v python3)" bash "$SRC/publish_results.sh" >> "$LOG" 2>&1; then
      echo "[$(date -Is)] host-side publication succeeded" >> "$LOG"
      exit 0
    fi
    echo "[$(date -Is)] publication attempt exited nonzero; will retry after 300 seconds" >> "$LOG"
  fi
  sleep 300
done
