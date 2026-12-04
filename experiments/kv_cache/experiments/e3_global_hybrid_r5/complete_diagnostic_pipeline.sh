#!/usr/bin/env bash
set -euo pipefail
cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2
RUN_OUT=experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis
while true; do
  replay_state=$(python -c "import json; print(json.load(open('${RUN_OUT}/completion_replay_status.json')).get('status','missing'))")
  if [[ "$replay_state" == "complete" ]]; then break; fi
  if [[ "$replay_state" == "failed" ]]; then echo "cross-threshold replay failed"; exit 2; fi
  sleep 15
done
python -u experiments/kv_cache/experiments/e3_global_hybrid_r5/rolling_source_history.py --steps 2 --max-cells 1
python -u experiments/kv_cache/experiments/e3_global_hybrid_r5/rolling_source_history.py --steps 8 --resume
python -u experiments/kv_cache/experiments/e3_global_hybrid_r5/finalize_completed_diagnosis.py
