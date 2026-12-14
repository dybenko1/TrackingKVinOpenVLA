# V2-VERIFY-01 · Configuration lineage

Independent architecture review · Agent 1

| Configuration | Reference | Inherited and added mechanisms |
|---|---|---|
| V0-Cache | Official base `a4909880573868dee2769343d52e793c0341678b`; published experiment `7897c131ebbbc111066f15b9c27352a8f94f4a9c` | Upstream RGB stability, layer-15 relevance, entropy scheduling, hidden-state pruning and positional K/V update. Research overlay adds scenario/measurement controls. |
| V1-E3 | V0-Cache, same publication | `e3_runtime.py`, `e3_selector.py`, `integration.py` and `patches/apply_integration.py` replace RGB stability with epoch-26 E3 Expanded Global RAW sigmoid cosine at 0.475, using the passive final-block DINO hook. |
| V2-E3-Gripper | V1-E3 parent `7897c131ebbbc111066f15b9c27352a8f94f4a9c`; publication `0889080716028aa808af65c3321018e8d4939c57` | `gripper_runtime.py` adds frozen S1. Updates to the hook and overlay eliminate detected 3×3 gripper positions before unchanged relevance filtering and drop prior K/V on invalid detection. Runner and smoke/replay tools record intervention evidence. |

OpenVLA Spatial snapshot `962318cec55ac10993ff0f5f43eda9a270b4c873`. E3 SHA-256 `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4`. S1 SHA-256 `89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f`, cutoff `0.10108617693185806`. Shared regression scope comprises tasks 4, 5 and 7, states 0–2, seed 7, ten settling steps and horizon 220.

## Executed source evidence

The saved V0/V1 smoke and V2 positive/fallback smoke identify loaded forward paths. The V2 container `trackb-v1-coco-object-20261126` ran Orin, Torch 2.6.0 and Transformers 4.47.0. Current container inspection reproduced all eight V2 manifest hashes. The VLA checkout is at the expected base, with a patched working tree. Three matched runtime file hashes below use prefix `/opt/openvla/cache/references/vla-cache-a490988/src/openvla/`.

| V2 runtime file | SHA-256 |
|---|---|
| `experiments/robot/libero/run_libero_eval.py` | `c4e10c59bfcfa6f7daa8c320eebcef741c2d124a50f6372bc98eafbe541deb40` |
| `experiments/robot/openvla_utils.py` | `583234bd1d9bba2570d824c7e9fc720e4da24838ec639a6ca734ad3381893b37` |
| `prismatic/extern/hf/modeling_prismatic.py` | `d99f23bbd9bd21bccbcdec681b1772d3bbd27cbbfb084bdfe5137dac55c7d680` |

The mounted Transformers source has no separate Git metadata. File comparison corroborates the declared base `2302fce58afa3a4f8461625b1394f9e9c8a7f1ea`. Mounted files under `/opt/openvla/cache/references/transformers-2302fce58afa3a4f8461625b1394f9e9c8a7f1ea/src/transformers/` exactly match the pinned upstream bytes:

| Fork file | SHA-256 |
|---|---|
| `models/llama/modeling_llama.py` | `8ba89a545ade3f3ee3176fea6c68f61ba36fcf988b1a4b3dadd570fc011c3547` |
| `cache_utils.py` | `c0954c7675ca8d9e4f52a5a7f2bf81e28c52985d47490418cdf481b4a056e422` |
| `generation/utils.py` | `e651b104d1cfbacf3b0af4d19e3d89c8d0c3d004aa5ed3e19c363d685ba929c3` |

Historical V0/V1 `runtime_provenance.json` records code commit `3b49b647dd25267c4d70c7fb9d27eae53980046c` and the overlay digest, without digests for every loaded function or checkpoint shard. V2 `runtime_manifest.json` records parent HEAD because it ran from a changed worktree and was committed after execution. Keep manifests and smoke paths with publication SHAs; HEAD alone does not identify runtime code. For each future accepted change, add the parent, loaded paths and file digests, model identities, effective parameters and any shape, backend or cache effects to this record.

## V2-VERIFY-01 execution record

The lead applied THESIS_EXPERIMENT_MANAGEMENT.md v1.1 from Box, coordinated the two independent reviewers in parallel, verified mounted source and checkpoints through read-only Docker commands, and reviewed the three documents for publication. Agent 1 owned the architecture and lineage reports. Agent 2 owned the selector report. The verification reused historical CUDA smoke and matched-input timing evidence.

The lead reran the five focused unittest modules listed in the V2 `logs/unit_tests.log` using `/opt/venv/bin/python -B -m unittest` inside the established container. All 13 CPU tests passed in 0.153 seconds. There were no new GPU calls, timing matrices or episodes. The output directory was not writable by the host user, so publication used a temporary local checkout of the same V2 commit. The documentation commit contains only these three reports.
