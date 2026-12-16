# V3 configuration lineage

V3-E3-Gripper-NonAdaptive inherits the validated V2-E3-Gripper policy at `0889080716028aa808af65c3321018e8d4939c57`, architecture verification at `0fb07408fec0fbc91da62870277c279ea0e240b2`, and the closed-loop measurement contract and published historical references at `9c4742931c65b8dff8b36e6872745b59d62a757e`.

| Item | Pinned identity |
|---|---|
| OpenVLA Spatial checkpoint revision | `962318cec55ac10993ff0f5f43eda9a270b4c873` |
| VLA-Cache upstream base | `a4909880573868dee2769343d52e793c0341678b` |
| VLA-Cache Transformers fork | `2302fce58afa3a4f8461625b1394f9e9c8a7f1ea` |
| E3 Expanded Global RAW epoch 26 SHA-256 | `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4` |
| Gripper checkpoint SHA-256 | `89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f` |
| E3 probability threshold | 0.475 |
| Runtime | Existing Jetson Orin container `trackb-v1-coco-object-20261126`; BF16 with inherited manual attention fallback |

The only scientific intervention replaces progressive entropy-based pruning with full eligible reuse at layer zero, using the existing compaction and cache-write path. F0, V0 and V2 measurements come from the parent publication. The nine V3 episodes use the same task/state protocol on a later run, so timing and behavior comparisons are paired by scenario and are historical.
