#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2
SRC="$ROOT/experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded"
OUT="$ROOT/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded"
CACHE=/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded
LOG="$OUT/logs/pipeline_$(date -u +%Y%m%dT%H%M%SZ).log"
mkdir -p "$OUT/logs" "$CACHE"
echo "$$" >"$OUT/pipeline_wrapper.pid"
cp "$SRC/config.json" "$OUT/configuration.json"
cp "$SRC/architecture.md" "$OUT/architecture.md"
cp "$SRC/loss_specification.md" "$OUT/loss_specification.md"
if [[ -f "$OUT/preflight_smoke_validation.json" ]]; then cp "$OUT/preflight_smoke_validation.json" "$OUT/smoke_validation.json"; fi
exec 9>"$CACHE/pipeline.lock"
if ! flock -n 9; then echo "Another E3 LIBERO expanded pipeline holds the lock" >&2; exit 73; fi
exec > >(tee -a "$LOG") 2>&1
export HF_ENDPOINT=https://hf-mirror.com
# The domestic mirror's Xet bridge can deliver slowly over cross-region links.
# huggingface_hub 0.29 defaults to a 10 s read timeout; retain resumable range
# downloads but allow a slow chunk to complete instead of repeatedly restarting.
export HF_HUB_DOWNLOAD_TIMEOUT=300
export HF_HUB_ETAG_TIMEOUT=60
export LIBERO_CACHE_DIR=/opt/openvla/cache/libero
export NUMBA_CACHE_DIR=/tmp/numba-cache-e3-libero
mkdir -p "$NUMBA_CACHE_DIR" "$LIBERO_CACHE_DIR"
write_status(){ python - "$OUT/RUN_STATUS.json" "$1" "$2" <<'PY'
import json,os,sys,time
p,stage,state=sys.argv[1:]
d={'state':state,'stage':stage,'updated_unix':time.time(),'pid':os.getpid(),'log':os.environ.get('E3_LOG','')}
t=p+'.tmp';open(t,'w').write(json.dumps(d,indent=2)+'\n');os.replace(t,p)
PY
}
export E3_LOG="$LOG"
trap 'rc=$?; if ((rc != 0)); then write_status failed failed; echo "PIPELINE_EXIT=$rc"; fi' EXIT
cd "$ROOT"
echo "E3_LIBERO_EXPANDED START $(date -Is) host=$(hostname) container=$(cat /etc/hostname)"
python -m py_compile "$SRC"/*.py
python "$SRC/test_losses.py"
python "$SRC/test_clean_parity.py"
python "$SRC/test_evaluation.py"
python "$SRC/test_pixel_union.py"
python "$SRC/test_checkpoint_resume.py"
python "$SRC/test_replay_alias.py"
python "$SRC/validate_replay_tasks.py"
if [[ ! -f "$OUT/dataset_manifest.json" ]] || ! python -c "import json,sys;sys.exit(0 if json.load(open(sys.argv[1])).get('status')=='labels_complete' else 1)" "$OUT/dataset_manifest.json"; then
  write_status prepare_libero_data running
  python "$SRC/prepare.py"
fi
write_status annotation_qa_gate running
python "$SRC/annotation_qa.py"
if [[ ! -f "$OUT/annotation_qa_review.json" ]] || ! python -c "import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if d.get('reviewed_all_new_tasks') is True and d.get('blocking_issues')==0 else 1)" "$OUT/annotation_qa_review.json"; then
  write_status waiting_annotation_qa review_required
  echo "Waiting for recorded human/engineer review of all new-task label panels before feature extraction."
  while [[ ! -f "$OUT/annotation_qa_review.json" ]]; do sleep 30; done
  python -c "import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if d.get('reviewed_all_new_tasks') is True and d.get('blocking_issues')==0 else 77)" "$OUT/annotation_qa_review.json"
fi
write_status feature_extraction running
if [[ ! -f "$CACHE/feature_manifest.json" ]] || ! python -c "import json,sys;sys.exit(0 if json.load(open(sys.argv[1])).get('status')=='complete' else 1)" "$CACHE/feature_manifest.json"; then
  python "$SRC/extract_cache.py" --batch 4
fi
write_status training running
if [[ ! -f "$CACHE/checkpoints/final.pt" ]]; then python "$SRC/train.py" --resume; else echo "Training final checkpoint already exists; resuming at evaluation stage"; fi
write_status final_evaluation running
if [[ ! -f "$OUT/summary.json" || ! -f "$OUT/per_frame_metrics.csv" ]]; then python "$SRC/evaluate_final.py"; else echo "Final evaluation artifacts already exist; skipping"; fi
write_status policy_parity_validation running
python "$SRC/policy_parity.py"
write_status report_generation running
python "$SRC/write_report.py"
write_status completed_pending_publication complete_pending_publication
echo "PIPELINE_COMPLETE $(date -Is)"
