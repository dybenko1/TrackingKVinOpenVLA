#!/usr/bin/env bash
set -euo pipefail
BASE=/opt/openvla/cache
ROOT="$BASE/datasets/v2_mem_01"
SRC="$BASE/worktrees/trackb-vla-cache-semantic-fgbg"
VLA="$BASE/references/vla-cache-a490988/src/openvla"
COMPAT="$SRC/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/compat"
CV2="$BASE/venvs/v1-coco-eval-opencv"
FORK="$BASE/references/transformers-2302fce58afa3a4f8461625b1394f9e9c8a7f1ea/src"
SITE="$BASE/datasets/vla_cache_semantic_fgbg/runtime_site"
export PYTHONPATH="$VLA:$COMPAT:$CV2:$FORK:$SITE:$SRC"
export HF_HOME="$BASE/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LIBERO_CONFIG_PATH="$ROOT/runtime/libero_config" NUMBA_CACHE_DIR="$ROOT/runtime/numba_cache"
export MPLCONFIGDIR="$ROOT/runtime/matplotlib" HOME="$ROOT/runtime/home"
export VLA_CACHE_S1_ROOT="$BASE/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/gripper"
mkdir -p "$ROOT/runtime" "$ROOT/logs" "$ROOT/closed_loop" "$LIBERO_CONFIG_PATH" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$HOME"
if ! python3 - "$ROOT/smoke2/validation/V2-E3-Gripper.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert [x['decision'] for x in d['decisions']]==[0,1]
keys=('action','selector','outgoing_cache_and_attention','layer_position_rows_match_projection_rows')
assert all(all(x['parity'][k] for k in keys) for x in d['decisions'])
PY
then
  echo 'two-decision parity gate missing or failed' >&2
  exit 3
fi
printf '%s\n' '{"experiment_id":"V2-MEM-01","protocol_version":"THESIS_EXPERIMENT_MANAGEMENT.md v1.1","stage":"running","status":"running","completed_valid_episodes":0,"planned_episodes":9,"last_update":"started","blockers":[]}' > "$ROOT/RUN_STATUS.json"
echo "$(date -Is) started V2-MEM-01 nine-scenario passive replay pid=$$" >> "$ROOT/RUN_HISTORY.jsonl"
cd "$VLA"
/opt/venv/bin/python -u "$SRC/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_01/passive_runner.py" \
  --arm V2-E3-Gripper --checkpoint "$BASE/datasets/vla_cache_semantic_fgbg/openvla_checkpoint_overlay" \
  --output "$ROOT/closed_loop" --scenarios 4:0 4:1 4:2 5:0 5:1 5:2 7:0 7:1 7:2 --mem-instrument \
  > "$ROOT/logs/closed_loop.log" 2>&1 &
child=$!
while kill -0 "$child" 2>/dev/null; do
  count=$(find "$ROOT/closed_loop/episodes/V2-E3-Gripper" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l)
  printf '{"experiment_id":"V2-MEM-01","protocol_version":"THESIS_EXPERIMENT_MANAGEMENT.md v1.1","stage":"running","status":"running","worker_pid":%s,"child_pid":%s,"completed_valid_episodes":%s,"planned_episodes":9,"last_update":"%s","blockers":[]}\n' "$$" "$child" "$count" "$(date -Is)" > "$ROOT/RUN_STATUS.tmp"
  mv "$ROOT/RUN_STATUS.tmp" "$ROOT/RUN_STATUS.json"
  sleep 30
done
set +e
wait "$child"
rc=$?
set -e
count=$(find "$ROOT/closed_loop/episodes/V2-E3-Gripper" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l)
if [ "$rc" -eq 0 ] && [ "$count" -eq 9 ]; then state=complete; else state=failed; fi
printf '{"experiment_id":"V2-MEM-01","protocol_version":"THESIS_EXPERIMENT_MANAGEMENT.md v1.1","stage":"%s","status":"%s","worker_pid":%s,"completed_valid_episodes":%s,"planned_episodes":9,"return_code":%s,"last_update":"%s","blockers":[]}\n' "$state" "$state" "$$" "$count" "$rc" "$(date -Is)" > "$ROOT/RUN_STATUS.json"
echo "$(date -Is) finished state=$state episodes=$count rc=$rc" >> "$ROOT/RUN_HISTORY.jsonl"
exit "$rc"
