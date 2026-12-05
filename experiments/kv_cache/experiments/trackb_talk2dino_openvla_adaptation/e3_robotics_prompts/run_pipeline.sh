#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2
VAR="$ROOT/experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_robotics_prompts"
OUT="$ROOT/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts"
CACHE=/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_robotics_prompts
mkdir -p "$OUT/logs" "$CACHE/checkpoints"
exec >>"$OUT/logs/persistent_pipeline.log" 2>&1
status() {
  STAGE="$1" STATE="$2" DETAIL="${3:-}" python - <<'PY'
import json,os,time
p='/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts/RUN_STATUS.json'
x={'state':os.environ['STATE'],'stage':os.environ['STAGE'],'detail':os.environ['DETAIL'],'updated_unix':time.time(),'pid':os.getppid()}
open(p+'.tmp','w').write(json.dumps(x,indent=2)+'\n');os.replace(p+'.tmp',p)
PY
}
fail() { rc=$?; status "${CURRENT_STAGE:-unknown}" failed "exit=$rc line=${BASH_LINENO[0]:-?}" || true; exit "$rc"; }
trap fail ERR
CURRENT_STAGE=text_cache
python "$VAR/write_configuration.py"
status text_cache running
python "$VAR/prepare_text_cache.py"
CURRENT_STAGE=preflight
status preflight running
python "$VAR/preflight_smoke.py"
CURRENT_STAGE=training
status training running
if [[ -f "$CACHE/checkpoints/final.pt" ]]; then echo "Training final checkpoint exists; skip training resume."; elif [[ -f "$CACHE/checkpoints/latest.pt" ]]; then python "$VAR/run_training.py" --resume; else python "$VAR/run_training.py"; fi
CURRENT_STAGE=evaluation
status evaluation running
if [[ ! -f "$OUT/evaluation_summary.json" ]]; then python "$VAR/run_evaluation.py"; else echo "Evaluation summary exists; skip evaluation."; fi
CURRENT_STAGE=report
status report running
python "$VAR/write_report.py"
CURRENT_STAGE=publication
status publication complete_pending_publication
echo "[PIPELINE_COMPLETE] $(date -Is)"
