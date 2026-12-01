#!/usr/bin/env bash
set -euo pipefail
cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2
export PYTHONPATH="/opt/openvla/cache/worktrees/trackb-dense-grounding-v2:/opt/openvla${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NUMBA_CACHE_DIR=/tmp/numba-cache-slot-stage1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p /tmp/numba-cache-slot-stage1
OUT="/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1"
mkdir -p "$OUT/logs"
attempt=1
max_attempts=5
while (( attempt <= max_attempts )); do
  echo "[$(date -Is)] pipeline attempt $attempt/$max_attempts" | tee -a "$OUT/logs/pipeline.log"
  set +e
  python -u -m experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.pipeline 2>&1 | tee -a "$OUT/logs/pipeline.log"
  rc=${PIPESTATUS[0]}
  set -e
  if (( rc == 0 )); then exit 0; fi
  delay=$(( 30 * (1 << (attempt - 1)) ))
  (( delay > 600 )) && delay=600
  echo "[$(date -Is)] pipeline attempt $attempt failed exit=$rc; resumable retry in ${delay}s" | tee -a "$OUT/logs/pipeline.log"
  sleep "$delay"
  ((attempt+=1))
done
echo "[$(date -Is)] pipeline exhausted $max_attempts attempts; inspect RUN_STATUS.json and logs/pipeline.log" | tee -a "$OUT/logs/pipeline.log"
exit 1
