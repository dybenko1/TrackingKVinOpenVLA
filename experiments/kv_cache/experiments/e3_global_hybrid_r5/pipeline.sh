#!/usr/bin/env bash
set -Eeuo pipefail
HOST_WT=/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-dense-grounding-v2
CTR=trackb-v1-coco-object-20261126
CTR_WT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2
OUT="$HOST_WT/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5"
WORK_LOGS="$HOST_WT/experiments/kv_cache/experiments/e3_global_hybrid_r5/worker_logs"
BRANCH=thesis/trackb-dense-grounding-v2
REMOTE=git@github.com:dybenko1/TrackingKVinOpenVLA.git
mkdir -p "$WORK_LOGS"
exec 9>"$WORK_LOGS/.pipeline.lock"
if ! flock -n 9; then echo "another pipeline owns the lock"; exit 73; fi
stage=preflight_gate
fail_status() {
  local rc=$?
  docker exec "$CTR" python -c 'import json,os,sys,time; from pathlib import Path; p=Path(sys.argv[1]); d=json.loads(p.read_text()) if p.exists() else {}; d.update({"status":"failed","failed_stage":sys.argv[2],"exit_code":int(sys.argv[3]),"failed_unix":time.time(),"resume_command":"bash experiments/kv_cache/experiments/e3_global_hybrid_r5/pipeline.sh"}); t=p.with_suffix(".tmp"); t.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n"); os.replace(t,p)' "$CTR_WT/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/RUN_STATUS.json" "$stage" "$rc" || true
  echo "[FAILED] stage=$stage exit=$rc" >&2
  exit "$rc"
}
trap fail_status ERR
cd "$HOST_WT"
# Refuse duplicate work and confirm the expected tracked revision before doing work.
test "$(git branch --show-current)" = "$BRANCH"
test "$(git rev-parse HEAD)" = fce37b0e93398cd84c8d429e7fff0ca3f6f31bd8
# Noninteractive remote auth is checked before the persistent work starts.
GIT_TERMINAL_PROMPT=0 timeout 30 git ls-remote "$REMOTE" "refs/heads/$BRANCH" > "$WORK_LOGS/prelaunch_remote.txt"
grep -q fce37b0e93398cd84c8d429e7fff0ca3f6f31bd8 "$WORK_LOGS/prelaunch_remote.txt"
docker inspect -f '{{.State.Running}}' "$CTR" | grep -qx true
docker exec "$CTR" python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))' > "$WORK_LOGS/gpu_preflight.txt"
# Main episode runner resumes completed, fingerprint-matched cells and preserves prior artifacts.
stage=closed_loop_36_episodes
if docker exec "$CTR" python -c 'from pathlib import Path; import json; r=Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5"); fp="fc18cd20705e9125ff86c305f836e7ff3d4ee348a64561b8cb359cd3529c5aed"; xs=[json.loads(p.read_text()) for p in (r/"episodes").glob("*/*.json") if p.is_file()]; assert len(xs)==36 and all(x.get("status")=="complete" and x.get("run_fingerprint")==fp for x in xs)'; then
  echo "[reuse] all 36 complete episodes match the frozen run fingerprint; skipping policy reruns"
  docker exec "$CTR" python -c 'import json,os,sys,time; from pathlib import Path; r=Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5"); fp="fc18cd20705e9125ff86c305f836e7ff3d4ee348a64561b8cb359cd3529c5aed"; es=[json.loads(p.read_text()) for p in sorted((r/"episodes").glob("*/*.json")) if p.is_file()]; assert len(es)==36 and all(e.get("status")=="complete" and e.get("run_fingerprint")==fp for e in es); p=r/"RUN_STATUS.json"; d=json.loads(p.read_text()); d.update({"status":"episodes_complete_analysis_pending","run_fingerprint":fp,"completed_episodes":[{"arm":e["arm"],"task_id":e["task_id"],"state_id":e["state_id"],"success":e["success"],"steps":e["steps"]} for e in es],"pending_episodes":0,"active":None,"valid_episodes":36,"failed_stage":None,"exit_code":None,"finished_episodes_unix":d.get("finished_episodes_unix",time.time())}); t=p.with_suffix(".tmp"); t.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n"); os.replace(t,p)'
else
  docker exec "$CTR" python -u "$CTR_WT/experiments/kv_cache/experiments/e3_global_hybrid_r5/run.py" --mode run
fi
# Common-observation frozen replay on Fresh RGB records; no policy rollout or env.step.
stage=common_observation_replay
docker exec "$CTR" python -u "$CTR_WT/experiments/kv_cache/experiments/e3_global_hybrid_r5/common_replay.py"
# Aggregate outputs, verify all 36 cells and render deterministic diagnostics.
stage=analysis_and_report
docker exec "$CTR" python -u "$CTR_WT/experiments/kv_cache/experiments/e3_global_hybrid_r5/analyze.py"
stage=publication
docker exec "$CTR" python -c 'import json,os,sys,time; from pathlib import Path; p=Path(sys.argv[1]);d=json.loads(p.read_text());d.update({"status":"complete_pending_publication","publication_started_unix":time.time()});t=p.with_suffix(".tmp");t.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n");os.replace(t,p)' "$CTR_WT/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/RUN_STATUS.json"
# Normalize generated compact text artifacts only after execution so the validated
# runner fingerprint and completed episodes remain intact.
docker exec "$CTR" python -c 'from pathlib import Path; root=Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5");
for p in root.rglob("*.csv"):
 b=p.read_bytes(); n=b.replace(b"\r\n",b"\n");
 if n!=b: p.write_bytes(n)
for p in root.rglob("*.md"):
 s=p.read_text(); n=s.rstrip()+"\n";
 if n!=s: p.write_text(n)'
# Stage only this experiment's source and compact artifacts. Never add raw NPZs, checkpoints or caches.
git add -f \
 experiments/kv_cache/experiments/e3_global_hybrid_r5/run.py \
 experiments/kv_cache/experiments/e3_global_hybrid_r5/analyze.py \
 experiments/kv_cache/experiments/e3_global_hybrid_r5/common_replay.py \
 experiments/kv_cache/experiments/e3_global_hybrid_r5/pipeline.sh
for f in \
 EXPERIMENT_REPORT.md README.md RUN_STATUS.json summary.json experiment_configuration.json model_checkpoint_manifest.json task_query_manifest.json task_training_overlap_audit.json historical_reproduction_audit.json preflight_validation.json segmentation_parity.json deployment_query_quality_baseline.csv query_visibility_sensitivity.csv policy_parity.json cache_cycle_validation.json projection_skipping_validation.json dense_reference_validation.json oracle_isolation_validation.json diagnostic_record_validation.json diagnostic_capture_manifest.json diagnostic_sampling_manifest.json execution_order.csv run_fingerprint_manifest.json invalidated_attempts.csv scenario_results.csv paired_scenario_comparison.csv per_decision_metrics.csv projection_skip_metrics.csv cache_provenance_metrics.csv temporal_consistency_metrics.csv role_reuse_exposure_metrics.csv paired_scenario_latency.csv common_observation_replay.csv integrated_latency_metrics.json instrumented_replay_latency.json resource_metrics.json text_query_setup_metrics.json; do
  [ ! -f "$OUT/$f" ] || git add -f "$OUT/$f"
done
for f in "$OUT"/visual_gallery/README.md "$OUT"/visual_gallery/gallery_manifest.csv "$OUT"/visual_gallery/figures/*.png; do
  [ ! -f "$f" ] || git add -f "$f"
done
git diff --cached --check
# Keep bulky simulator captures, episode JSONs, and common replay score arrays local.
if git diff --cached --name-only | grep -E '\.(npz|pt|pth|safetensors|h5|hdf5)$'; then echo 'refusing to publish a dataset/checkpoint/cache artifact' >&2; exit 74; fi
git commit -m "Add E2 vs E3 global conservative Hybrid R5 evaluation"
ARTIFACT_COMMIT=$(git rev-parse HEAD)
GIT_TERMINAL_PROMPT=0 git push "$REMOTE" "HEAD:refs/heads/$BRANCH"
REMOTE_SHA=$(GIT_TERMINAL_PROMPT=0 git ls-remote "$REMOTE" "refs/heads/$BRANCH" | awk '{print $1}')
test "$REMOTE_SHA" = "$ARTIFACT_COMMIT"
docker exec "$CTR" python -c 'import json,os,sys,time; from pathlib import Path; p=Path(sys.argv[1]);d=json.loads(p.read_text());d.update({"status":"complete","publication_verified":True,"published_artifact_commit":sys.argv[2],"remote_branch_verified":True,"publication_verified_unix":time.time()});t=p.with_suffix(".tmp");t.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n");os.replace(t,p)' "$CTR_WT/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/RUN_STATUS.json" "$ARTIFACT_COMMIT"
git add -f "$OUT/RUN_STATUS.json"
git commit -m "Record verified E3 Hybrid R5 publication status"
STATUS_COMMIT=$(git rev-parse HEAD)
GIT_TERMINAL_PROMPT=0 git push "$REMOTE" "HEAD:refs/heads/$BRANCH"
REMOTE_SHA=$(GIT_TERMINAL_PROMPT=0 git ls-remote "$REMOTE" "refs/heads/$BRANCH" | awk '{print $1}')
test "$REMOTE_SHA" = "$STATUS_COMMIT"
printf 'COMPLETE artifact_commit=%s status_commit=%s remote_sha=%s report=https://github.com/dybenko1/TrackingKVinOpenVLA/blob/%s/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/EXPERIMENT_REPORT.md\n' "$ARTIFACT_COMMIT" "$STATUS_COMMIT" "$REMOTE_SHA" "$STATUS_COMMIT"
