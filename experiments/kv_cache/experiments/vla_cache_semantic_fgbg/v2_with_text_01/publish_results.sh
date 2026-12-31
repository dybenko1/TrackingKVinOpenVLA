#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/opt/openvla/cache/worktrees/trackb-v2-with-text-01
BRANCH=thesis/trackb-v2-with-text-01
SRC=experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_with_text_01
OUT=experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_with_text_01
cd "$ROOT"
current=$(git branch --show-current)
[[ "$current" == "$BRANCH" ]] || { echo "wrong branch: $current" >&2; exit 10; }
# The status becomes visible only if this commit is actually pushed. If push or
# independent remote verification fails, the supervisor rewrites local status
# to publication_pending and keeps that failure in RUN_HISTORY.jsonl.
/opt/venv/bin/python - "$OUT/RUN_STATUS.json" <<'PY'
import datetime,json,os,sys,tempfile
p=sys.argv[1]
d=json.load(open(p)); d.update(state='complete',stage='publication_commit',detail='All 144 episode records analyzed; final artifacts are included in this commit.',updated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
fd,t=tempfile.mkstemp(dir=os.path.dirname(p),prefix='.publish-status-',suffix='.tmp')
with os.fdopen(fd,'w') as f: json.dump(d,f,indent=2,sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
os.replace(t,p)
PY
# Explicit allowlist. Large closed-loop JSON traces, diagnostic arrays, caches,
# and logs stay local. Only concise reproducibility and result artifacts publish.
git add "$SRC"
git add -f "$OUT/EXPERIMENT_DESIGN.md" "$OUT/HISTORICAL_TEXT_REUSE_REVIEW.md" \
  "$OUT/README.md" "$OUT/experiment_configuration.json" \
  "$OUT/CONFIGURATION_LINEAGE.md" "$OUT/IMPLEMENTATION_DIFF.md" "$OUT/VALIDATION_REPORT.md" \
  "$OUT/AGENT_ASSIGNMENTS.json" "$OUT/RUN_STATUS.json" "$OUT/RUN_HISTORY.jsonl" \
  "$OUT/campaign_plan.json" "$OUT/checkpoint_map.json" "$OUT/diagnostic_manifest.json" \
  "$OUT/decision_level_metrics.csv" "$OUT/text_refresh_reuse_latency.csv" "$OUT/paired_arm_summary.csv" \
  "$OUT/per_suite_paired_summary.csv" "$OUT/HYPOTHESIS_EVIDENCE.json" \
  "$OUT/ANALYSIS_VALIDATION.json" "$OUT/summary.json" "$OUT/arm_summary.csv" \
  "$OUT/paired_arm_summary.csv" "$OUT/per_suite_summary.csv" "$OUT/per_scenario_results.csv" \
  "$OUT/paired_success_analysis.csv" "$OUT/text_diagnostic_samples.csv" \
  "$OUT/text_kv_layer_age_metrics.csv" "$OUT/COMPARATIVE_LATENCY_REPORT.md" \
  "$OUT/TEXT_KV_STABILITY_REPORT.md" "$OUT/V2_WITH_TEXT_01_MASTER_REPORT.md" "$OUT/artifact_manifest.json"
git add -f "$OUT/ACTION_DEVIATION_REPORT.md"
for f in "$OUT"/closed_loop/*/V2-*/RUNTIME_MANIFEST.json; do
  [[ -f "$f" ]] && git add -f "$f"
done
if [[ -d "$OUT/figures" ]]; then git add "$OUT/figures"; fi
git -c user.name='Codex Research Automation' -c user.email='codex-research@users.noreply.github.com' \
  commit -m 'Run V2-WITH-TEXT-01 temporal text KV reuse study'
git push -u origin "$BRANCH"
local_sha=$(git rev-parse HEAD)
remote_sha=$(git ls-remote origin "refs/heads/$BRANCH" | awk 'NR==1{print $1}')
[[ -n "$remote_sha" && "$remote_sha" == "$local_sha" ]] || { echo "remote verification failed local=$local_sha remote=$remote_sha" >&2; exit 11; }
printf 'published_commit=%s\nremote_verified=%s\n' "$local_sha" "$remote_sha"
