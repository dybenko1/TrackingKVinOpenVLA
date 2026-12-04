#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2
OUT="$ROOT/experiments/kv_cache/outputs/trackb_talk2dino_siglip/v1_official_coco_object_evaluation"
EVAL="$ROOT/experiments/kv_cache/experiments/v1_official_coco_object_eval.py"
REPORT="$ROOT/experiments/kv_cache/experiments/make_v1_official_coco_report.py"
LOG="$OUT/logs"
DEPS=/opt/openvla/cache/venvs/v1-coco-eval-opencv
export PYTHONPATH="$DEPS${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$LOG"
STAGE=starting

write_status() {
  python - "$OUT/RUN_STATUS.json" "$1" "$2" <<'PY'
import json, os, sys, time
p, status, detail = sys.argv[1:]
os.makedirs(os.path.dirname(p), exist_ok=True)
tmp = p + '.tmp'
with open(tmp, 'w') as f:
    json.dump({'status': status, 'stage': detail, 'updated_unix': time.time(),
               'container': 'trackb-v1-coco-object-20261126'}, f, indent=2)
    f.write('\n'); f.flush(); os.fsync(f.fileno())
os.replace(tmp, p)
PY
}

on_error() {
  local code=$?
  trap - ERR
  write_status failed "$STAGE (exit=$code)"
  echo "FAILED stage=$STAGE exit=$code at $(date -Is)" >> "$LOG/pipeline.log"
  exit "$code"
}
trap on_error ERR

echo "V1 official COCO Object evaluation started at $(date -Is)" >> "$LOG/pipeline.log"
STAGE=prepare_dataset
write_status running "$STAGE"
python "$EVAL" prepare > "$LOG/dataset_prepare.log" 2>&1

STAGE=bounded_smoke
write_status running "$STAGE"
python "$EVAL" smoke > "$LOG/smoke.log" 2>&1

STAGE=full_5000_image_evaluation
write_status running "$STAGE"
python "$EVAL" run > "$LOG/full_evaluation.log" 2>&1

STAGE=report_generation
write_status running "$STAGE"
python "$REPORT" > "$LOG/report_generation.log" 2>&1

STAGE=complete
write_status complete "$STAGE"
echo "COMPLETE at $(date -Is)" >> "$LOG/pipeline.log"
