#!/usr/bin/env bash
set -euo pipefail
REPO=/opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg
VLA=/opt/openvla/cache/references/vla-cache-a490988/src/openvla
FORK=/opt/openvla/cache/references/transformers-2302fce58afa3a4f8461625b1394f9e9c8a7f1ea/src
COMPAT="$REPO/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/compat"
CV2=/opt/openvla/cache/venvs/v1-coco-eval-opencv
SITE=/opt/openvla/cache/datasets/vla_cache_semantic_fgbg/runtime_site
export HF_HOME=/opt/openvla/cache/huggingface
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export VLA_CACHE_CHECKPOINT=/opt/openvla/cache/datasets/vla_cache_semantic_fgbg/openvla_checkpoint_overlay
export VLA_CACHE_RUN_DIR="${VLA_CACHE_RUN_DIR:-$REPO/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg/runtime_smoke}"
export VLA_CACHE_SMOKE_IMAGE="${VLA_CACHE_SMOKE_IMAGE:-/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/images/eb3136f2c4b74471c9c8ff37.jpg}"
export LIBERO_CONFIG_PATH="$VLA_CACHE_RUN_DIR/libero_config"
export NUMBA_CACHE_DIR="$VLA_CACHE_RUN_DIR/numba_cache"
export MPLCONFIGDIR="$VLA_CACHE_RUN_DIR/matplotlib"
export HOME="$VLA_CACHE_RUN_DIR/home"
mkdir -p "$LIBERO_CONFIG_PATH" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$HOME"
if [ ! -f "$LIBERO_CONFIG_PATH/config.yaml" ]; then
  cat > "$LIBERO_CONFIG_PATH/config.yaml" <<'YAML'
assets: /opt/LIBERO/libero/libero/assets
bddl_files: /opt/LIBERO/libero/libero/bddl_files
benchmark_root: /opt/LIBERO/libero/libero
datasets: /opt/LIBERO/libero/datasets
init_states: /opt/LIBERO/libero/libero/init_files
YAML
fi
export PYTHONPATH="$VLA:$COMPAT:$CV2:$FORK:$SITE:$REPO"
cd "$VLA"
exec python -B -u "$REPO/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/live_smoke.py"
