#!/usr/bin/env bash
set -Eeuo pipefail

REPO="/home/oscar/projects/TrackingKVinOpenVLA/openvla"
WORKTREE="$REPO/cache/worktrees/trackb-dense-grounding-v2"
PKG="$WORKTREE/experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1"
CONTAINER_PKG="/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1"
OUT="$WORKTREE/experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1"
CACHE="/opt/openvla/cache/datasets/object_centric_slot_attention_stage1"
CONTAINER="trackb-v1-coco-object-20261126"
REV="b96f7216e3cff58007884656a81584c857c185ae"
TRAIN_INDICES="87,77,67,86,68,63,76,85,31,89,29,69,47,46,35,48,78,32,92,88,99,75,49,91,30,90,70"
LOG="$OUT/logs/stage1_host_pipeline.log"

mkdir -p "$OUT/logs"
exec > >(tee -a "$LOG") 2>&1
trap 'rc=$?; echo "[$(date -Is)] HOST_PIPELINE_EXIT rc=$rc line=${BASH_LINENO[0]:-unknown}"; exit "$rc"' EXIT

echo "[$(date -Is)] Stage 1 host orchestrator started pid=$$; Berkeley TFDS remains paused."
echo "[$(date -Is)] NVIDIA source=${REV} camera=image_0 indices=${TRAIN_INDICES}"

# Wait for the already-running resumable selected-shard worker. It never
# downloads another dataset source and fails closed on a checksum error.
while true; do
  state="$(docker exec "$CONTAINER" python -c 'import json;print(json.load(open("/opt/openvla/cache/datasets/object_centric_slot_attention_stage1/nvidia_image_0_selected/status.json")).get("state",""))' 2>/dev/null || true)"
  case "$state" in
    complete) echo "[$(date -Is)] selected image_0 video shards verified"; break ;;
    failed) docker exec "$CONTAINER" cat "$CACHE/nvidia_image_0_selected/status.json"; exit 2 ;;
    *) echo "[$(date -Is)] waiting for selected NVIDIA shard download state=$state"; sleep 20 ;;
  esac
done

# One separate, video-disjoint file supplies the unlabeled reconstruction
# holdout. It is not used in gradient updates or validation checkpoint choice.
echo "[$(date -Is)] downloading one image_0 heldout shard (file 044)"
docker exec "$CONTAINER" python -u "$CONTAINER_PKG/download_nvidia_video_shards.py" --camera image_0 --file-indices 44 --workers 1

echo "[$(date -Is)] planning deterministic NVIDIA train and heldout frames"
docker exec "$CONTAINER" python -u "$CONTAINER_PKG/plan_nvidia_bridge_sample.py" --mode train
docker exec "$CONTAINER" python -u "$CONTAINER_PKG/plan_nvidia_bridge_sample.py" --mode heldout --file-indices 44 --target 256

echo "[$(date -Is)] decoding BridgeData RGB sample on host FFmpeg/libdav1d"
SLOT_STAGE1_SAMPLE_MODE=train python -u "$PKG/extract_nvidia_bridge_sample.py"
SLOT_STAGE1_SAMPLE_MODE=heldout python -u "$PKG/extract_nvidia_bridge_sample.py"

# Stage the model worker as running before the persistent training/evaluation
# process starts. It will prepare LIBERO from recorded HDF5 RGB frames and only
# then launch the feature/training/evaluation pipeline.
docker exec "$CONTAINER" python -c 'import json,os,time;from pathlib import Path;p=Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1/RUN_STATUS.json");d={"state":"running","stage":"nvidia_libero_dataset_preparation","updated_unix":time.time(),"bridge_source":"nvidia/BridgeData2_LeRobot_v3@b96f7216e3cff58007884656a81584c857c185ae","bridge_camera":"observation.images.image_0","berkeley_tfds":"paused; not used","persistent_session":"stage1-nvidia-full-pipeline"};t=p.with_suffix(".json.tmp");t.write_text(json.dumps(d,indent=2)+"\\n");os.replace(t,p)'

echo "[$(date -Is)] starting complete container pipeline: dataset prep -> native feature cache -> training -> evaluation -> report"
docker exec "$CONTAINER" bash -lc "cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2 && bash experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1/pipeline.sh"

echo "[$(date -Is)] training/evaluation pipeline finished; publishing compact source, reports, metrics, and figures"
SLOT_STAGE1_WORKTREE="$WORKTREE" python3 "$PKG/publish.py"
SLOT_STAGE1_WORKTREE="$WORKTREE" python3 "$PKG/publish.py" --status-only
echo "[$(date -Is)] host orchestrator completed after publication and remote verification"
