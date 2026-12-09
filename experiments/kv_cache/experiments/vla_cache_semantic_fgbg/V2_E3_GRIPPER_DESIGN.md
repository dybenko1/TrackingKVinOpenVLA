# V2-E3-Gripper — Execution Plan (THESIS Experiment Management v1.1)

## Identity and scope

- Experiment ID: `VLA-CACHE-SEMANTIC-FGBG-V2-GRIPPER-20261209`.
- Parent: V1-E3 at commit `7897c131ebbbc111066f15b9c27352a8f94f4a9c`.
- Control: the already completed V1-E3 arm, E3 Expanded Global RAW epoch 26 at probability threshold 0.475, with the existing VLA-Cache task relevance and entropy-adaptive layer schedule.
- Treatment: V2-E3-Gripper, identical settings plus the frozen historical S1 gripper keypoint head and its 3×3 patch protection. It removes those protected patches from E3 background candidates before the unmodified VLA-Cache ranking. No other selector, cache, model or policy changes are intended.
- Regression matrix: LIBERO Spatial tasks 4, 5, 7 × initial states 0, 1, 2; seed 7; 10 settling actions; horizon 220; nine V2 episodes. V0-Fresh, V0-Cache and V1-E3 historical episodes remain unchanged and are paired by task/state for interpretation.
- T2: 36 actual, distinct saved policy observations, four consecutive frames from each of the nine existing S1 LIBERO Spatial episodes. Compare V0-Fresh, V0-Cache, V1-E3 and V2-E3-Gripper in rotating interleaved order. Each cached arm starts with a newly measured full refresh and carries its returned K/V through the next three distinct saved observations. Also measure a rebuilt-anchor/same-image check for each sequence and arm. No simulator or policy rollout is used in T2.
- T4: nine closed-loop V2 episodes only. Existing V0/V1 results are historical regression references. There are zero planned new V0/V1 episodes, so the budget is 9 episodes. T2 contains 144 aged-replay calls, 36 rebuilt-anchor/same-image calls, and 7 excluded warmup calls (187 total executions, 180 recorded); T4 adds up to 1,980 policy decisions (9 × 220), ending early on successes as in the existing runner.

## Frozen parameters and provenance

- OpenVLA LIBERO Spatial checkpoint revision `962318cec55ac10993ff0f5f43eda9a270b4c873`; policy weights unchanged.
- E3 Expanded Global RAW epoch 26, threshold `0.475`, SHA-256 `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4`.
- Historical S1 detector head/checkpoint; expected checkpoint SHA-256 `89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f`; confidence threshold and head implementation read from its immutable manifest.
- Native block-24 feature tap, normalized `[1,256,1024]` patches; no added DINO pass. Row-major patch `p` maps to VLA-Cache language position `p+1`.
- 224×224 policy image path, existing center crop, frozen CLIP/query cache, previous attention from layer 15, official VLA-Cache task relevance and entropy-adaptive layer schedule, original cache management and action decoding.
- Only intervention: subtract valid 3×3 detector mask from E3 semantic background before upstream task relevance. Historical S1 invalid-confidence behavior is a full refresh; it clears reuse controls and drops the incoming cache before the LLM call.

## Reused implementation and ownership

- `integration.py`: passive E3 block-24 capture, selection trace, token mapping, gripper subtraction and invariant checks.
- `e3_runtime.py` / `e3_selector.py`: frozen query and E3 score path.
- `gripper_runtime.py`: verifies and loads the existing S1 detector without training.
- `patches/apply_integration.py`: idempotent overlay on the pinned VLA-Cache `openvla_utils.py` and its existing model source; the latter only implements the declared full-refresh fallback.
- `patches/apply_runner_patch.py`: idempotently adds the V2 arm and telemetry to the already patched official runner.
- `live_smoke.py`: live model/action/actual K/V projection validation.
- `matched_latency_v2.py`: paired saved-observation timing with cache aging.
- Pinned VLA-Cache revision: `a4909880573868dee2769343d52e793c0341678b`; Transformers fork: `2302fce58afa3a4f8461625b1394f9e9c8a7f1ea`.
- Agent work already completed before integration: S1 detector source/provenance recovery; V1 cache integration-point audit; V1 latency-outlier audit. These were independent and executed concurrently; no further agent task is needed for the sequential GPU run. Lead owns shared integration, execution, results and publication.

## Gates and run order

1. Verify parent commit, frozen checkpoint hashes, S1 manifest, container/dependencies, actual runner source, and current GPU/process availability.
2. Run unit/patch tests in the authorized container.
3. Run the bounded live smoke: Fresh vs V1 E3 full refresh exact decoded-action parity; one DINO block-24 capture per observation; a valid-confidence gripper-protected reuse decision; actual K/V rows omitted; and invalid detector fallback to full refresh.
4. Run paired T2 after smoke passes. Exclude only declared warmups; include refresh and reuse. Record median/mean/P95 and arm-paired differences by observation, plus detector/selector timings and actual projection rows.
5. Run nine V2 T4 episodes in order with scenario-boundary restartability. Preserve every error and retry; do not overwrite V0/V1 artifacts.
6. Aggregate scenario- and decision-level metrics, compare to the parent, write report, validate artifact completeness, then commit/publish and verify the remote SHA.

## Acceptance and stopping

- Correctness gate: action parity on full refresh; detector coordinate/patch mapping; no protected token in reusable positions; cache/source state valid; invalid detection refreshes all visual K/V; actual K/V skip counters confirm implementation. Any failure blocks T2/T4 until repaired and revalidated.
- Behavioral acceptance is not automatic: report V2 relative to V1 6/9 and historical Fresh/Cache 7/9. Preferred target is ≥8/9. A ≥1-episode increase is informative but not sufficient by itself for acceptance.
- Efficiency acceptance requires measured end-to-end improvement relative to comparable Fresh on T2/T4, with full-refresh samples included, and useful reuse remaining. Candidate counts alone do not qualify. Report paired per-observation and per-scenario latency, median/P95 and uncertainty; retain outliers.
- Reject or mark pending if behavioral reliability worsens, effective K/V reuse collapses, or latency gains are absent/uncertain. Stop on failed integrity gate, nonrecoverable runtime issue, or three bounded scenario restarts; preserve valid completed episodes.

## Progress/publication artifacts

Outputs are isolated under `experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/`. `RUN_STATUS.json` and append-only `RUN_HISTORY.jsonl` expose current local execution status. Logs, source input hashes, per-decision records and per-episode results remain separate from the V1 parent. The final report and compact validation/results are published after validation; no large checkpoints or datasets are committed. Current scope does not claim independent generalization from the established nine-scenario regression matrix.

## Actual commands

Container: `trackb-v1-coco-object-20261126`; branch worktree mounted at `/opt/openvla/cache/worktrees/trackb-vla-cache-semantic-fgbg`.

```bash
python -B -m unittest experiments.kv_cache.experiments.vla_cache_semantic_fgbg.test_v2_gripper_selector experiments.kv_cache.experiments.vla_cache_semantic_fgbg.test_e3_selector experiments.kv_cache.experiments.vla_cache_semantic_fgbg.test_projection_monitor experiments.kv_cache.experiments.vla_cache_semantic_fgbg.patches.test_apply_integration experiments.kv_cache.experiments.vla_cache_semantic_fgbg.patches.test_apply_runner_patch
VLA_CACHE_GRIPPER_SMOKE=1 bash experiments/kv_cache/experiments/vla_cache_semantic_fgbg/run_smoke.sh
python -u experiments/kv_cache/experiments/vla_cache_semantic_fgbg/matched_latency_v2.py
VLA_CACHE_CONDITION=V2-E3-Gripper VLA_CACHE_RUN_DIR=experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/closed_loop python -u /opt/openvla/cache/references/vla-cache-a490988/src/openvla/experiments/robot/libero/run_libero_eval.py --model_family openvla --pretrained_checkpoint /opt/openvla/cache/datasets/vla_cache_semantic_fgbg/openvla_checkpoint_overlay --task_suite_name libero_spatial --center_crop True --num_trials_per_task 3 --num_steps_wait 10 --seed 7 --use_wandb False
```
