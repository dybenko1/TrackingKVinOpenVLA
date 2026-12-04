#!/usr/bin/env bash
set -Eeuo pipefail
HOST_WT=/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-dense-grounding-v2
CTR=trackb-v1-coco-object-20261126
CTR_WT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2
BRANCH=thesis/trackb-dense-grounding-v2
REMOTE=git@github.com:dybenko1/TrackingKVinOpenVLA.git
SRC=experiments/kv_cache/experiments/e3_global_hybrid_r5
OUT=experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5
CHILD="$OUT/bg_streak5"
LOGDIR="$HOST_WT/experiments/kv_cache/experiments/e3_global_hybrid_r5/worker_logs"
mkdir -p "$LOGDIR"
exec 9>"$LOGDIR/.bg-streak5.lock"
if ! flock -n 9; then echo "another BG-streak pipeline owns the lock"; exit 73; fi
stage=preflight
fail_status() {
  local rc=$?
  docker exec "$CTR" python -c 'import json,os,sys,time;from pathlib import Path;p=Path(sys.argv[1]);d=json.loads(p.read_text()) if p.exists() else {};d.update({"status":"failed","failed_stage":sys.argv[2],"exit_code":int(sys.argv[3]),"updated_unix":time.time(),"resume_command":"bash experiments/kv_cache/experiments/e3_global_hybrid_r5/run_bg_streak5_pipeline.sh"});t=p.with_suffix(".tmp");t.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n");os.replace(t,p)' "$CTR_WT/$OUT/bg_streak5/RUN_STATUS.json" "$stage" "$rc" || true
  echo "[FAILED] stage=$stage exit=$rc" >&2
  exit "$rc"
}
trap fail_status ERR
cd "$HOST_WT"
test "$(git branch --show-current)" = "$BRANCH"
test "$(git rev-parse HEAD)" = ba7302e398621a9760facbbf09954d8f0901b478
if GIT_TERMINAL_PROMPT=0 timeout 30 git ls-remote "$REMOTE" "refs/heads/$BRANCH" > "$LOGDIR/bg_streak5_prelaunch_remote.txt" 2>&1; then
  grep -q ba7302e398621a9760facbbf09954d8f0901b478 "$LOGDIR/bg_streak5_prelaunch_remote.txt"
else
  echo "[warning] remote DNS/auth check unavailable; continue compute and retry publication after evaluation"
fi
docker inspect -f '{{.State.Running}}' "$CTR" | grep -qx true
docker exec "$CTR" python -c 'import json;from pathlib import Path;p=Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/smoke_validation.json");d=json.loads(p.read_text());assert d["status"]=="passed" and d["steps"]==6;print("smoke gate passed",d["actual_reused_tokens"],d["bg_streak_refresh_counts"])'
stage=nine_scenario_execution
docker exec "$CTR" python -u "$CTR_WT/$SRC/e3_bg_streak5.py" --resume
stage=append_comparison_report
docker exec "$CTR" python -u "$CTR_WT/$SRC/append_bg_streak5.py"
stage=publication
docker exec "$CTR" python -c 'import json,os,sys,time;from pathlib import Path;p=Path(sys.argv[1]);d=json.loads(p.read_text());d.update({"status":"complete_pending_publication","publication_started_unix":time.time()});t=p.with_suffix(".tmp");t.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n");os.replace(t,p)' "$CTR_WT/$OUT/bg_streak5/RUN_STATUS.json"
docker exec "$CTR" python -c 'from pathlib import Path;r=Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5"); child=r/"bg_streak5";
for p in child.rglob("*.csv"):
 b=p.read_bytes(); n=b.replace(b"\r\n",b"\n");
 if n!=b:p.write_bytes(n)
for p in [r/"EXPERIMENT_REPORT.md",r/"README.md",child/"ADDENDUM.md"]:
 if p.exists():
  s=p.read_text();n=s.rstrip()+"\n";
  if n!=s:p.write_text(n)'
git add -f "$SRC/e3_bg_streak5.py" "$SRC/append_bg_streak5.py" "$SRC/run_bg_streak5_pipeline.sh" \
  "$OUT/EXPERIMENT_REPORT.md" "$OUT/README.md" "$CHILD/configuration.json" "$CHILD/smoke_validation.json" \
  "$CHILD/summary.json" "$CHILD/per_scenario_metrics.csv" "$CHILD/per_decision_metrics.csv" \
  "$CHILD/paired_comparison.csv" "$CHILD/comparison_summary.json" "$CHILD/ADDENDUM.md" "$CHILD/RUN_STATUS.json"
git diff --cached --check
if git diff --cached --name-only | grep -E '\.(npz|pt|pth|safetensors|h5|hdf5)$'; then echo 'refusing to publish cache/checkpoint data' >&2; exit 74; fi
git commit -m "Add E3 BG streak rolling refresh comparison"
ARTIFACT_COMMIT=$(git rev-parse HEAD)
GIT_TERMINAL_PROMPT=0 git push "$REMOTE" "HEAD:refs/heads/$BRANCH"
REMOTE_SHA=$(GIT_TERMINAL_PROMPT=0 git ls-remote "$REMOTE" "refs/heads/$BRANCH" | awk '{print $1}')
test "$REMOTE_SHA" = "$ARTIFACT_COMMIT"
docker exec "$CTR" python -c 'import json,os,sys,time;from pathlib import Path;p=Path(sys.argv[1]);d=json.loads(p.read_text());d.update({"status":"complete","published_artifact_commit":sys.argv[2],"remote_branch_verified":True,"publication_verified_unix":time.time()});t=p.with_suffix(".tmp");t.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n");os.replace(t,p)' "$CTR_WT/$OUT/bg_streak5/RUN_STATUS.json" "$ARTIFACT_COMMIT"
git add -f "$CHILD/RUN_STATUS.json"
git commit -m "Record verified E3 BG-streak publication status"
STATUS_COMMIT=$(git rev-parse HEAD)
GIT_TERMINAL_PROMPT=0 git push "$REMOTE" "HEAD:refs/heads/$BRANCH"
REMOTE_SHA=$(GIT_TERMINAL_PROMPT=0 git ls-remote "$REMOTE" "refs/heads/$BRANCH" | awk '{print $1}')
test "$REMOTE_SHA" = "$STATUS_COMMIT"
printf 'COMPLETE artifact_commit=%s status_commit=%s remote_sha=%s report=https://github.com/dybenko1/TrackingKVinOpenVLA/blob/%s/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/EXPERIMENT_REPORT.md\n' "$ARTIFACT_COMMIT" "$STATUS_COMMIT" "$REMOTE_SHA" "$STATUS_COMMIT"
