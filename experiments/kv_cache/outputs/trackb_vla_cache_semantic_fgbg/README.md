# VLA-Cache with E3 Semantic FG/BG Selection

This directory contains a three-condition evaluation based on the official VLA-Cache OpenVLA pipeline. The experiment changes only the initial patch-selection mechanism in the semantic condition: the official static RGB patch detector is replaced by the frozen E3 Expanded Global RAW foreground/background selector. The official task-relevance filter, layer-adaptive schedule, cache handling, and transformer execution are retained.

## Conditions

| ID | Description |
|---|---|
| V0-Fresh | Official OpenVLA policy, cache disabled |
| V0-Cache | Official VLA-Cache, including its RGB static-patch detector |
| V1-E3 | Official VLA-Cache with only the initial static-patch candidates replaced by E3-predicted background candidates |

The E3 selector uses the epoch-26 development-selected checkpoint, its original independent instruction-derived queries and seven CLIP templates, RAW sigmoid cosine probabilities, and the frozen global threshold 0.475. The OpenVLA action-policy weights are unchanged.

## Benchmark

LIBERO Spatial tasks 4, 5, and 7; initial states 0, 1, and 2; seed 7; 10 settling actions; maximum 220 policy decisions. Each condition has nine independently reset episodes. This is the established regression benchmark, not an untouched generalization set.

## Execution status

The saved-image CUDA gate passed on 2026-12-09: Fresh and E3 full-refresh decoded actions were exactly equal; E3 captured native DINO features once; the first cache call was full refresh; and both official VLA-Cache and E3 reuse reduced measured K/V projection rows at the official pruning layers. The E3 smoke reused 132 language visual positions (36 foreground, 220 semantic background candidates). Smoke-test peak allocated GPU memory was 17.14 GB. These are integration diagnostics, not policy results.

The persistent worker is now running the interleaved fixed-image latency stage, followed by the 27 closed-loop episodes (nine per condition). It runs sequentially inside the existing `trackb-v1-coco-object-20261126` container and writes progress and logs under this directory. See [`RUN_STATUS.json`](RUN_STATUS.json) and `logs/orchestrator.log`. To monitor from the host:

```bash
docker exec trackb-v1-coco-object-20261126 cat /opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg/RUN_STATUS.json
docker exec trackb-v1-coco-object-20261126 tail -f /opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg/logs/orchestrator.log
```

If the worker exits, restart safely from the host with:

```bash
docker exec -d -u 2011:2011 trackb-v1-coco-object-20261126 bash -lc 'REPO=/opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg; OUT="$REPO/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg"; python -u "$REPO/experiments/kv_cache/experiments/vla_cache_semantic_fgbg/run_matrix.py" >> "$OUT/logs/orchestrator.log" 2>&1'
```

Completed scenarios are detected and skipped on restart. An errored scenario is retried at most twice after the initial attempt; prior successful condition/scenario rows remain intact.

## Provenance

- Official VLA-Cache source: `siyuhsu/vla-cache` at `a4909880573868dee2769343d52e793c0341678b` (Apache-2.0).
- Required Transformers fork revision: `siyuhsu/transformers` at `2302fce58afa3a4f8461625b1394f9e9c8a7f1ea`.
- E3 checkpoint: `/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt`, SHA-256 `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4`.
- OpenVLA source revision used by E3 validation: `962318cec55ac10993ff0f5f43eda9a270b4c873`.

Large model checkpoints, datasets, and reference source trees remain outside Git in the established local cache.
