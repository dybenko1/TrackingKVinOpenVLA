#!/usr/bin/env bash
set -euo pipefail

# Download only the three missing official OpenVLA suite checkpoints. The
# already cached Spatial model is verified by the same manifest builder.
MODEL_CACHE="${MODEL_CACHE:-/data/models/huggingface}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
# The execution supervisor normally pins all model libraries offline. This
# dedicated stage must explicitly opt into the selected checkpoint mirror.
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-/opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg-v2genmem02/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_gen_01}"
mkdir -p "$OUT_DIR"

download_one() {
  local suite="$1" revision="$2" repo="openvla/openvla-7b-finetuned-libero-$1"
  local status="$OUT_DIR/checkpoint_download_status.json"
  printf '{"state":"downloading","suite":"%s","repo":"%s","revision":"%s","endpoint":"%s"}\n' \
    "$suite" "$repo" "$revision" "$HF_ENDPOINT" > "$status.tmp"
  mv "$status.tmp" "$status"
  huggingface-cli download "$repo" --revision "$revision" --cache-dir "$MODEL_CACHE" --max-workers 2
  local snapshot="$MODEL_CACHE/models--openvla--openvla-7b-finetuned-libero-$suite/snapshots/$revision"
  test -s "$snapshot/config.json"
  test -s "$snapshot/model.safetensors.index.json"
  printf '{"state":"downloaded","suite":"%s","repo":"%s","revision":"%s","snapshot":"%s"}\n' \
    "$suite" "$repo" "$revision" "$snapshot" > "$status.tmp"
  mv "$status.tmp" "$status"
}

download_one object 287d6cfdf12d07b1449505f66d9bf3550257e9b3
download_one goal fa5ae1e7509348889295bba8e08621d8b55e9baf
download_one 10 80970322773f81baa2e22fe495d0487b93a05cfa

"${PYTHON:-/opt/venv/bin/python}" "$SCRIPT_DIR/build_checkpoint_manifest.py" \
  --model-cache "$MODEL_CACHE" --output "$OUT_DIR/checkpoint_manifest.json"
printf '{"state":"complete","manifest":"%s/checkpoint_manifest.json"}\n' "$OUT_DIR" > "$OUT_DIR/checkpoint_download_status.json.tmp"
mv "$OUT_DIR/checkpoint_download_status.json.tmp" "$OUT_DIR/checkpoint_download_status.json"
