#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="${V2GENMEM02_CACHE_ROOT:-/opt/openvla/cache}"
SRC="$ROOT/worktrees/trackb-vla-cache-semantic-fgbg-v2genmem02"
GCODE="$SRC/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_gen_01"
MCODE="$SRC/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_02"
GOUT="$SRC/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_gen_01"
MOUT="$SRC/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_mem_02"
REMOTE=git@github.com:dybenko1/TrackingKVinOpenVLA.git
BRANCH=thesis/trackb-vla-cache-semantic-fgbg
export GIT_SSH_COMMAND="${V2GENMEM02_GIT_SSH_COMMAND:-ssh -o BatchMode=yes -o ConnectTimeout=15}"

tmp=$(mktemp -d /tmp/v2genmem02-publish.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
git -C "$tmp" init -q
# We need the branch's commit/tree as the parent, not every large historical
# blob. A blobless shallow fetch keeps publication practical for this repo.
git -C "$tmp" -c protocol.version=2 fetch --filter=blob:none --depth 1 "$REMOTE" "refs/heads/$BRANCH"
git -C "$tmp" read-tree FETCH_HEAD
git -C "$tmp" update-ref HEAD FETCH_HEAD

copy_glob() {
  local src="$1" dst="$2" pattern="$3"
  mkdir -p "$dst"
  local f
  for f in "$src"/$pattern; do
    [[ -f "$f" ]] || continue
    if [[ $(stat -c %s "$f") -ge 5000000 ]]; then
      echo "retaining large local artifact, excluding from Git publication: $f ($(stat -c %s "$f") bytes)" >&2
      continue
    fi
    cp -p "$f" "$dst/"
  done
}

GDEST="$tmp/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_gen_01"
MDEST="$tmp/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_mem_02"
copy_glob "$GCODE" "$tmp/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_gen_01" '*.py'
copy_glob "$GCODE" "$tmp/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_gen_01" '*.sh'
copy_glob "$MCODE" "$tmp/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_02" '*.py'

for name in EXPERIMENT_DESIGN.md EXECUTION_PLAN.md AGENT_ASSIGNMENTS.json RUN_STATUS.json RUN_HISTORY.jsonl \
            scenario_manifest.json data_overlap_audit.json experiment_configuration.json campaign_plan.json \
            checkpoint_manifest.json dino_checkpoint_compatibility.json IMPLEMENTATION_VALIDATION.json \
            CONFIGURATION_LINEAGE.md RUNTIME_MANIFEST.json INSTRUMENTATION_VALIDATION.md ARTIFACT_MANIFEST.json \
            DELIVERABLE_VALIDATION.json DECISION_SYNTHESIS.md GENERALIZATION_REPORT.md README.md scenario_results.csv paired_success_analysis.csv \
            per_task_summary.csv per_suite_summary.csv; do
  [[ -f "$GOUT/$name" ]] && { mkdir -p "$GDEST"; cp -p "$GOUT/$name" "$GDEST/"; }
done
copy_glob "$GOUT/generalization_analysis" "$GDEST/generalization_analysis" '*.csv'
copy_glob "$GOUT/generalization_analysis" "$GDEST/generalization_analysis" '*.json'
for f in "$GOUT"/preflight/live/validation/*/*.json; do
  [[ -f "$f" ]] || continue
  rel=${f#"$GOUT/"}; mkdir -p "$GDEST/$(dirname "$rel")"; cp -p "$f" "$GDEST/$rel"
done
find "$GOUT"/preflight/live -name RUNTIME_MANIFEST.json -type f -print0 | while IFS= read -r -d '' f; do
  rel=${f#"$GOUT/"}; mkdir -p "$GDEST/$(dirname "$rel")"; cp -p "$f" "$GDEST/$rel"
done

for name in MEMORY_ANALYSIS_REPORT.md MEMORY_UPDATE_FREQUENCY_REPORT_V2.md KV_ERROR_ANALYSIS.md \
            ACTION_DEVIATION_REPORT.md LAYER_REUSE_OPPORTUNITY.md KEEP_DESIGN_RECOMMENDATIONS.md \
            README.md combined_summary.json mem02_results_index.json REPORT_VALIDATION.json RUN_STATUS.json RUN_HISTORY.jsonl; do
  [[ -f "$MOUT/$name" ]] && { mkdir -p "$MDEST"; cp -p "$MOUT/$name" "$MDEST/"; }
done
for sub in temporal spatial references; do
  copy_glob "$MOUT/$sub" "$MDEST/$sub" '*.csv'
  copy_glob "$MOUT/$sub" "$MDEST/$sub" '*.json'
done
copy_glob "$MOUT/figures" "$MDEST/figures" '*.png'

for tree in \
  "$tmp/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_gen_01" \
  "$tmp/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_02" \
  "$GDEST" "$MDEST"; do
  [[ -d "$tree" ]] || continue
  while IFS= read -r -d '' f; do
    git -C "$tmp" add -f -- "${f#"$tmp/"}"
  done < <(find "$tree" -type f -print0)
done
git -C "$tmp" diff --cached --check
if ! git -C "$tmp" diff --cached --quiet; then
  author_name=$(git -C "$SRC" log -1 --format=%an)
  author_email=$(git -C "$SRC" log -1 --format=%ae)
  git -C "$tmp" -c user.name="$author_name" -c user.email="$author_email" \
    commit -m 'Publish V2 cross-suite and temporal memory analyses'
fi
commit=$(git -C "$tmp" rev-parse HEAD)
git -C "$tmp" push "$REMOTE" "HEAD:refs/heads/$BRANCH"
actual=$(git ls-remote --exit-code "$REMOTE" "refs/heads/$BRANCH" | cut -f1)
[[ "$actual" == "$commit" ]]
printf '%s\n' "$commit" > "$GOUT/PUBLISHED_COMMIT"
python - "$GOUT/RUN_STATUS.json" "$commit" <<'PY'
import json,sys,datetime,os
p,sha=sys.argv[1:];d=json.load(open(p));d.update(state='complete',stage='published',published_commit=sha,verified_remote_head=sha,blockers=[],updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat());tmp=p+'.tmp';json.dump(d,open(tmp,'w'),indent=2,sort_keys=True);open(tmp,'a').write('\n');os.replace(tmp,p)
PY
echo "$commit"
