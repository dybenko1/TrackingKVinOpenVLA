#!/bin/bash
set -eu
cd /home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg-v2genmem02
out=experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_mem_03
for n in $(seq 1 2880); do
 count=$(find "$out/derived" -name '*.npz' | wc -l)
 if [ "$count" -ge 200 ]; then
  exec python -u experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_03/grouping_analysis.py --partition "$out/partition_manifest.json" --derived "$out/derived" --output "$out/grouping_episode_metrics.csv"
 fi
 sleep 30
done
exit 1
