#!/usr/bin/env bash
set -Eeuo pipefail
WT=/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-dense-grounding-v2
OUT="$WT/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/e3_rp_gripper_ablation"
PARENT="$WT/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/EXPERIMENT_REPORT.md"
BRANCH=thesis/trackb-dense-grounding-v2
REMOTE=git@github.com:dybenko1/TrackingKVinOpenVLA.git
CONTAINER=trackb-v1-coco-object-20261126
COUT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/e3_rp_gripper_ablation
export GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=15'
[[ "$(git -C "$WT" branch --show-current)" == "$BRANCH" ]] || { echo "wrong branch"; exit 2; }
python - "$OUT/RUN_STATUS.json" <<'PY'
import json,sys
p=sys.argv[1];x=json.load(open(p))
if x.get('status') not in ('complete_pending_publication','publication_pending','published'):
 raise SystemExit(f"publication refused: run status is {x.get('status')}")
PY

# Only source, compact reports/metrics, and selected PNGs are staged. Raw
# per-frame NPZs, detector/model checkpoints, caches and logs stay local.
git -C "$WT" add \
 experiments/kv_cache/experiments/e3_global_hybrid_r5/e3_bg_streak5.py \
 experiments/kv_cache/experiments/e3_global_hybrid_r5/run_e3rp_gripper_ablation.py \
 experiments/kv_cache/experiments/e3_global_hybrid_r5/validate_e3rp_dense_substitution.py \
 experiments/kv_cache/experiments/e3_global_hybrid_r5/finalize_e3rp_gripper_ablation.py \
 experiments/kv_cache/experiments/e3_global_hybrid_r5/run_e3rp_gripper_ablation_pipeline.sh \
 experiments/kv_cache/experiments/e3_global_hybrid_r5/host_supervisor_e3rp_gripper_ablation.sh \
 experiments/kv_cache/experiments/e3_global_hybrid_r5/publish_e3rp_gripper_ablation.sh
FILES=(
 "$PARENT"
 "$OUT/EXPERIMENT_REPORT.md" "$OUT/README.md" "$OUT/RUN_STATUS.json"
 "$OUT/experiment_configuration.json" "$OUT/checkpoint_identity_validation.json"
 "$OUT/detector_compatibility_validation.json" "$OUT/preflight_validation.json"
 "$OUT/full_refresh_parity_validation.json" "$OUT/dense_substitution_validation.json"
 "$OUT/smoke_validation.json" "$OUT/common_observation_comparison.csv"
 "$OUT/historical_reference_validation.json" "$OUT/configuration_summary.csv"
 "$OUT/per_scenario_metrics.csv" "$OUT/paired_scenario_outcomes.csv"
 "$OUT/per_decision_metrics.csv" "$OUT/mask_overlap_metrics.csv"
 "$OUT/projection_skip_metrics.csv" "$OUT/role_protection_metrics.csv"
 "$OUT/latency_metrics.json" "$OUT/visual_gallery/README.md"
 "$OUT/visual_gallery/common_observation_semantics.png"
 "$OUT/visual_gallery/task4_state0_component_masks.png"
)
for f in "${FILES[@]}"; do [[ -f "$f" ]] || { echo "required publish artifact missing: $f"; exit 3; }; done
git -C "$WT" add -f -- "${FILES[@]}"
if ! git -C "$WT" diff --cached --quiet; then
 git -C "$WT" -c user.name='Codex' -c user.email='codex@users.noreply.github.com' commit -m 'Add E3-RP gripper task-relevance ablation results'
fi
TARGET=$(git -C "$WT" rev-parse HEAD)
git -C "$WT" push "$REMOTE" "$BRANCH"
REMOTE_SHA=$(git -C "$WT" ls-remote --heads "$REMOTE" "refs/heads/$BRANCH" | awk 'NR==1 {print $1}')
[[ "$REMOTE_SHA" == "$TARGET" ]] || { echo "remote verification mismatch: expected $TARGET got $REMOTE_SHA"; exit 4; }
docker exec -i -u 0 "$CONTAINER" python - "$COUT/RUN_STATUS.json" "$TARGET" <<'PY'
import json,os,sys,time
p,sha=sys.argv[1:];x=json.load(open(p));x.update({'status':'published','publication':{'branch':'thesis/trackb-dense-grounding-v2','verified_remote_sha':sha,'report_path':'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/e3_rp_gripper_ablation/EXPERIMENT_REPORT.md','verified_unix':time.time()}})
t=p+'.tmp';open(t,'w').write(json.dumps(x,indent=2,sort_keys=True)+'\n');os.replace(t,p)
PY
# Publish the post-push status as a small follow-up commit. Its embedded SHA
# identifies the already verified experiment commit; the follow-up itself is
# independently verified below.
git -C "$WT" add -f -- "$OUT/RUN_STATUS.json"
if ! git -C "$WT" diff --cached --quiet; then
 git -C "$WT" -c user.name='Codex' -c user.email='codex@users.noreply.github.com' commit -m 'Record verified E3-RP ablation publication'
fi
FINAL=$(git -C "$WT" rev-parse HEAD)
git -C "$WT" push "$REMOTE" "$BRANCH"
FINAL_REMOTE=$(git -C "$WT" ls-remote --heads "$REMOTE" "refs/heads/$BRANCH" | awk 'NR==1 {print $1}')
[[ "$FINAL_REMOTE" == "$FINAL" ]] || { echo "final remote verification mismatch: expected $FINAL got $FINAL_REMOTE"; exit 5; }
echo "EXPERIMENT_COMMIT=$TARGET"
echo "FINAL_PUBLISHED_SHA=$FINAL_REMOTE"
