#!/usr/bin/env bash
set -Eeuo pipefail
WT=/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-dense-grounding-v2
PKG="$WT/experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_robotics_prompts"
OUT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts
LOG=/tmp/trackb_e3_robotics_historical90.log
exec >>"$LOG" 2>&1
echo "[$(date -Is)] waiting for the primary training/evaluation/publication pipeline"
while true; do
 state="$(docker exec trackb-v1-coco-object-20261126 python -c 'import json; p="/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts/RUN_STATUS.json"; print(json.load(open(p)).get("stage",""))' 2>/dev/null || true)"
 if [[ "$state" == published ]]; then break; fi
 sleep 60
done
echo "[$(date -Is)] primary pipeline published; starting 90-frame supplemental evaluation"
docker exec trackb-v1-coco-object-20261126 bash -lc 'cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2 && python experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_robotics_prompts/historical90_paired_eval.py' >>"$LOG" 2>&1
docker exec trackb-v1-coco-object-20261126 bash -lc 'cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2 && python experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_robotics_prompts/append_historical90_report.py' >>"$LOG" 2>&1
python "$PKG/publish.py" >>"$LOG" 2>&1
echo "[$(date -Is)] supplemental evaluation and publication complete"
