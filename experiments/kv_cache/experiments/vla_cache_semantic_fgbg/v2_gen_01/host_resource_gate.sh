#!/usr/bin/env bash
set -Eeuo pipefail
WORKTREE=/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg-v2genmem02
OUT="$WORKTREE/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_gen_01"
OUT_CONTAINER=/opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg-v2genmem02/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_gen_01
CONTAINER=trackb-v1-coco-object-20261126
SUPERVISOR=/opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg-v2genmem02/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_gen_01/campaign_supervisor.sh
LOG="$OUT/resource_gate.log"
mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1
echo "$(date -Is) waiting for checkpoint download and an idle Jetson GPU"
while :; do
  state=$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("state","missing"))' "$OUT/checkpoint_download_status.json" 2>/dev/null || echo missing)
  if [[ "$state" == complete ]]; then break; fi
  if ! docker exec "$CONTAINER" sh -lc "pgrep -f '[d]ownload_suite_checkpoints.sh|[h]uggingface-cli download openvla/openvla-7b-finetuned-libero' >/dev/null"; then
    echo "$(date -Is) downloader absent with status=$state; resuming pinned downloads"
    docker exec -d "$CONTAINER" sh -lc "export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_ENDPOINT=https://hf-mirror.com; exec bash '/opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg-v2genmem02/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_gen_01/download_suite_checkpoints.sh' >> '/opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg-v2genmem02/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_gen_01/logs/checkpoint_download_gate.log' 2>&1"
  fi
  sleep 60
done

# Require 20 consecutive low-engine samples and >30 GiB system RAM available.
idle=0
while (( idle < 20 )); do
  sample=$(timeout 2s tegrastats --interval 1000 2>/dev/null | tail -n 1 || true)
  gr3d=$(sed -n 's/.*GR3D_FREQ \([0-9][0-9]*\)%.*/\1/p' <<<"$sample")
  ram=$(sed -n 's/.* RAM \([0-9][0-9]*\)\/\([0-9][0-9]*\)MB.*/\1 \2/p' <<<"$sample")
  if [[ -z "$gr3d" || -z "$ram" ]]; then
    echo "$(date -Is) cannot parse host telemetry: $sample"
    sleep 15; continue
  fi
  read -r used total <<<"$ram"
  free=$((total-used))
  if (( gr3d <= 2 && free >= 30000 )); then idle=$((idle+1)); else idle=0; fi
  echo "$(date -Is) idle_samples=$idle/20 GR3D=${gr3d}% RAM_free=${free}MB"
  sleep 2
done

echo "$(date -Is) preflight passed; launching persistent serial campaign inside $CONTAINER"
docker exec -d "$CONTAINER" sh -lc "exec >> '$OUT_CONTAINER/campaign_supervisor.log' 2>&1; exec bash '$SUPERVISOR'"
sleep 3
docker exec "$CONTAINER" sh -lc "ps -eo pid,stat,etime,cmd | grep '[c]ampaign_supervisor.sh'"
echo "$(date -Is) persistent supervisor launched and verified"
