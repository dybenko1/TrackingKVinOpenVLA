#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/opt/openvla/cache
SRC="$ROOT/worktrees/trackb-keep-b-01"
EXP="$SRC/experiments/kv_cache/experiments/vla_cache_semantic_fgbg"
OUT="$SRC/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/keep_b_01"
VLA="$ROOT/references/vla-cache-a490988/src/openvla"
COMPAT="$EXP/compat"
CV2="$ROOT/venvs/v1-coco-eval-opencv"
FORK="$ROOT/references/transformers-2302fce58afa3a4f8461625b1394f9e9c8a7f1ea/src"
SITE="$ROOT/datasets/vla_cache_semantic_fgbg/runtime_site"
DATA="$ROOT/datasets/vla_cache_semantic_fgbg_v2_gen_01"
PY=/opt/venv/bin/python
export PYTHONPATH="$VLA:$COMPAT:$CV2:$FORK:$SITE:$SRC"
export HF_HOME="$ROOT/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LIBERO_CONFIG_PATH="$DATA/runtime/libero_config" NUMBA_CACHE_DIR="$OUT/runtime/numba_cache"
export MPLCONFIGDIR="$OUT/runtime/matplotlib" HOME="$OUT/runtime/home"
export VLA_CACHE_S1_ROOT="$ROOT/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/gripper"
export OPENVLA_ROOT=/opt/openvla VLA_SOURCE_ROOT="$VLA"
mkdir -p "$OUT/preflight/logs" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$HOME"
CHECKPOINT_MAP="$OUT/runtime/checkpoint_map.json"
mkdir -p "$(dirname "$CHECKPOINT_MAP")"
"$PY" - "$OUT/../v2_gen_01/checkpoint_manifest.json" "$CHECKPOINT_MAP" <<'PY'
import json,sys
from pathlib import Path
d=json.load(open(sys.argv[1]))['models']
m={suite:item['snapshot_path'] for suite,item in d.items() if suite in {'libero_spatial','libero_object','libero_goal','libero_10'}}
assert len(m)==4
assert all(Path(p).is_dir() and (Path(p)/'config.json').is_file() for p in m.values()),m
json.dump(m,open(sys.argv[2],'w'),indent=2);open(sys.argv[2],'a').write('\n')
print(json.dumps(m,indent=2))
PY
for arm in V2-E3-Gripper KEEP-B50; do
  log="$OUT/preflight/logs/${arm}.log"
  "$PY" -u "$EXP/v2_gen_01/gen01_runner.py" --suite libero_spatial --scenario 9:13 \
    --arm "$arm" --checkpoint-map "$CHECKPOINT_MAP" --output "$OUT/preflight/live/$arm" \
    --max-decisions 2 --parity-check >"$log" 2>&1
done
"$PY" - "$OUT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])/'preflight/live'
for arm in ('V2-E3-Gripper','KEEP-B50'):
 p=root/arm/'validation/libero_spatial/9_13.json'; d=json.load(open(p))
 assert d['arm']==arm and d['all_passed'] and len(d['decisions'])==2,d
 assert all(all(x['parity'].values()) for x in d['decisions']),d
print('Both two-decision parity replays passed.')
PY
