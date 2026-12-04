#!/usr/bin/env bash
set -Eeuo pipefail
WT=/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-dense-grounding-v2
CONTAINER=trackb-v1-coco-object-20261126
OUT="$WT/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/threshold_sweep_no_task_relevance"
SRC="$WT/experiments/kv_cache/experiments/e3_global_hybrid_r5"
CONTAINER_SRC=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/experiments/e3_global_hybrid_r5
CONTAINER_OUT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/threshold_sweep_no_task_relevance
BRANCH=thesis/trackb-dense-grounding-v2
GITHUB=git@github.com:dybenko1/TrackingKVinOpenVLA.git
LOGDIR="$WT/experiments/kv_cache/experiments/e3_global_hybrid_r5/worker_logs"
mkdir -p "$LOGDIR"
exec 9>"$LOGDIR/pure_semantic_supervisor.lock"
flock -n 9 || { echo "Another pure-semantic supervisor holds the lock"; exit 73; }
if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER")" != true ]]; then
  echo "Required validated container is not running: $CONTAINER"; exit 74
fi
GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=15' git -C "$WT" ls-remote "$GITHUB" "refs/heads/$BRANCH" >/dev/null
echo "Noninteractive GitHub authentication verified at $(date -Is)"
attempt=1
while (( attempt <= 3 )); do
  echo "Attempt $attempt starting at $(date -Is)"
  set +e
  docker exec "$CONTAINER" python -u "$CONTAINER_SRC/pure_semantic_sweep.py"
  code=$?
  set -e
  if (( code == 0 )); then break; fi
  echo "Pipeline returned $code; inspect status and resume-safe artifacts before bounded retry"
  docker exec "$CONTAINER" python -c "import json,pathlib; p=pathlib.Path('$CONTAINER_OUT/RUN_STATUS.json'); print(p.read_text() if p.exists() else 'RUN_STATUS missing')" || true
  (( attempt++ ))
  sleep 20
done
if (( code != 0 )); then echo "Pipeline exhausted bounded retries; preserve outputs and inspect logs"; exit "$code"; fi
docker exec "$CONTAINER" python -c "import json,pathlib; d=json.loads(pathlib.Path('$CONTAINER_OUT/RUN_STATUS.json').read_text()); print(d); assert d.get('status')=='complete' and d.get('completed_episodes')==36"
python3 - "$WT" "$OUT" "$SRC" <<'PY'
import os, subprocess, sys
from pathlib import Path
wt, out, src = map(Path, sys.argv[1:])
os.chdir(wt)
files = [src/'e3_bg_streak5.py', src/'pure_semantic_sweep.py', src/'run_pure_semantic_supervisor.sh',
         wt/'experiments/kv_cache/experiments/adaptive_hybrid_kv_runner.py']
for p in out.iterdir():
    if p.is_file() and p.suffix.lower() in {'.md','.json','.csv'}:
        files.append(p)
for sub in ('figures','visual_gallery'):
    d=out/sub
    if d.exists():
        files.extend(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in {'.md','.png'})
files.append(wt/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/EXPERIMENT_REPORT.md')
for p in files:
    if not p.is_file(): raise FileNotFoundError(p)
    subprocess.run(['git','add','-f',str(p)],check=True)
subprocess.run(['git','diff','--cached','--check'],check=True)
if subprocess.run(['git','diff','--cached','--quiet']).returncode == 0:
    print('No staged changes to publish; artifacts already match branch')
else:
    subprocess.run(['git','commit','-m','Publish pure-semantic BG-streak threshold sweep'],check=True)
PY
GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=15' git -C "$WT" push "$GITHUB" "$BRANCH"
LOCAL=$(git -C "$WT" rev-parse HEAD)
REMOTE=$(GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=15' git -C "$WT" ls-remote "$GITHUB" "refs/heads/$BRANCH" | awk '{print $1}')
echo "local=$LOCAL remote=$REMOTE"
[[ -n "$REMOTE" && "$LOCAL" == "$REMOTE" ]]
echo "PUBLISHED AND REMOTE VERIFIED at $REMOTE ($(date -Is))"
