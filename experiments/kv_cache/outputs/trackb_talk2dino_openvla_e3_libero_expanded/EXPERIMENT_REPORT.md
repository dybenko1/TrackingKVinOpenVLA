# E3 Expanded LIBERO-only — Joint Block-24 and Talk2DINO MLP Fine-Tuning

## Run status

- State: **complete** (published).
- Replay compatibility: 18/18 planned task identities passed three-state replay checks.
- Annotation manifest SHA-256: `43e07d27307b60456efa1a93fece1fcd90afbfd30d54706ee57c007ba940aa21`.
- Training rows: 16000 (8000 regenerated Stage 1 rows + 8000 new rows).
- Split counts: `{"demo_holdout": 768, "development": 1152, "task_disjoint_final": 576, "train_new": 8000, "train_old": 8000}`.
- Feature rows: 18496; training rows: 16000.

## Model and training

- Trainable components: OpenVLA DINOv2 block 24 (index 23) and original Talk2DINO projection MLP only (12,598,272 + 1,574,912 = 14,173,184 parameters).
- Frozen: DINOv2 blocks 1–23, patch/position/register embeddings, final LayerNorm, CLIP ViT-B/16, OpenVLA projector and Llama.
- Initialization: block 24 from OpenVLA revision `962318cec55ac10993ff0f5f43eda9a270b4c873`; projection from E2 epoch 9, SHA-256 `236f6ab9a3456e544fee8a37e20f0593be914f4d7527033f907656cf38819bb9`.
- Objective: 0.35 role-balanced independent-query category loss + 0.45 task-union foreground/background loss + 0.20 normalized feature-preservation loss. Details and reductions are in `loss_specification.md`.
- Selection: RAW is primary; CLEAN is calibrated independently as a secondary map. Development floors are pooled FG recall ≥98%, BG precision ≥99.5%, and visible-frame role recall ≥98% manipulated, ≥95% destination, ≥90% fixture.
- Development role-floor measurability: `{"roles": {"destination_object": {"measurable": true, "positive_patch_mass": 5505.333984375}, "manipulated_object": {"measurable": true, "positive_patch_mass": 5866.83203125}, "task_fixture": {"measurable": true, "positive_patch_mass": 16974.025390625}}, "selection_handling": "unmeasurable role floors are reported unresolved and excluded from threshold feasibility; no absent label is treated as negative", "unmeasurable_roles": []}`. Unmeasurable role floors remain unresolved and are excluded from feasibility; they are never treated as negative labels.
- No policy rollouts, COCO/BridgeData training, Slot Attention, or KV-cache changes.

## Dataset and annotation integrity

- Existing 8,000 Stage 1 training images were relabeled from their paired recorded simulator states; prior feature tensors were reused only after the OpenVLA revision, block-23 sequence shape, precision and token ordering matched.
- New training/dev/demo-holdout data are split by complete demonstrations; six task identities are held out from all E3 optimization and checkpoint selection.
- The historical 30-development/60-evaluation benchmark remains separate and is not used for selection. The 8,000 older Stage 1 rows share task identities with prior work and are not represented as pristine task-disjoint generalization data.
- Annotation contracts preserve per-query validity, semantic role and instance IDs. Ambiguous/missing labels are excluded; role unions are pixel-unioned before fractional 16×16 pooling.
- Label validation: 18496 rows, mean valid fraction 100.00%, train/final task overlap `[]`.
- Pixel-union audit: `pixel_union_audit.json` reports both the legacy rolewise-max oracle discrepancy and the stricter pixel-union-vs-role-sum residual. Cross-role occupancy in one 16×16 cell is reported as an expected legacy undercount, not relabeled as missing pixels.
- The supplementary replay audit records same-state RGB and instance-ID checks; the salad-dressing differences are canonicalized as name aliases only, with recorded XML and HDF5 left unchanged.

## Training

- Epochs completed: 30 of 30; early stopping: False.
- Development-selected checkpoint: epoch 26, map raw, threshold 0.429.
- Best-checkpoint path: `/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt`; SHA-256 `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4`.
- Epoch-zero checkpoint SHA-256: `2ec000b3757aa1ad87db04d0ba521c2de84b875795ddb00ea8c1cdadba96b301`.
- Initial parity and reversible-gradient audit: `/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded/initialization_diagnostics.json`.
- Partial step-50/125 development events are eligible checkpoint candidates but do not consume early-stopping patience.

- Final total training loss: 0.15784.
- Training loop time recorded in the CSV: 6.59 hours. This excludes preflight, discarded work before resume, and end-of-epoch evaluation.

![Training losses and development metrics](figures/training_and_development.png)

## Task-disjoint final evaluation

Thresholds were chosen using development rows only and frozen before reading final-task metrics. Values are pooled fractional 16×16 occupancy; mean-visible-frame role recall and individual-instance metrics are separately available in `role_metrics.csv`.

| Component combination | Epoch/source | Map | Threshold | FG recall | BG precision | BG coverage | BG IoU |
|---|---|---|---:|---:|---:|---:|---:|
| adapted_block__e2_mlp | 26 | clean | 0.388 | 99.04% | 99.57% | 51.86% | 66.95% |
| adapted_block__e2_mlp | 26 | raw | 0.399 | 99.07% | 99.58% | 51.30% | 66.24% |
| adapted_block__expanded_mlp | 26 | clean | 0.416 | 98.98% | 99.62% | 62.11% | 80.21% |
| adapted_block__expanded_mlp | 26 | raw | 0.429 | 98.93% | 99.60% | 62.33% | 80.47% |
| original_block__e2_mlp | 26 | clean | 0.404 | 99.20% | 99.56% | 42.15% | 54.44% |
| original_block__e2_mlp | 26 | raw | 0.417 | 98.98% | 99.45% | 43.12% | 55.59% |
| original_block__expanded_mlp | 26 | clean | 0.438 | 97.58% | 99.04% | 58.39% | 74.66% |
| original_block__expanded_mlp | 26 | raw | 0.451 | 97.73% | 99.10% | 58.09% | 74.35% |

- Final rows: 576 from task-disjoint final demonstrations.
- The historical paired benchmark is not presented as untouched evaluation. These measurements do not prove closed-loop policy success or safe KV reuse.

## Interpretation

- Joint adaptation increased RAW background coverage by 19.21 percentage points over the matched epoch-zero configuration.
- At the frozen RAW threshold, manipulated-object recall changed from 98.98% to 94.26%, and destination recall changed from 93.65% to 98.81%. Per-role values are mean over visible frames.
- The adapted model reached 98.93% foreground recall and 99.60% background precision. Background coverage was 62.33%; the 70–75% stretch target was unmet.

## Individual role protection

| RAW model | Role | Mean visible-frame union recall | Own-query recall | Completely missed instances | Valid instances |
|---|---|---:|---:|---:|---:|
| original_block__e2_mlp | manipulated_object | 98.98% | 97.92% | 6 | 567 |
| original_block__e2_mlp | destination_object | 93.65% | 93.29% | 1 | 381 |
| original_block__e2_mlp | task_fixture | 99.10% | 99.07% | 0 | 192 |
| original_block__e2_mlp | robot_arm | 99.97% | 99.92% | 0 | 576 |
| original_block__e2_mlp | robot_gripper | 99.94% | 99.13% | 0 | 576 |
| original_block__e2_mlp | robot_mount | 99.05% | 88.57% | 0 | 288 |
| adapted_block__expanded_mlp | manipulated_object | 94.26% | 89.72% | 38 | 567 |
| adapted_block__expanded_mlp | destination_object | 98.81% | 98.38% | 18 | 381 |
| adapted_block__expanded_mlp | task_fixture | 99.38% | 99.36% | 0 | 192 |
| adapted_block__expanded_mlp | robot_arm | 99.46% | 99.32% | 0 | 576 |
| adapted_block__expanded_mlp | robot_gripper | 99.04% | 96.68% | 0 | 576 |
| adapted_block__expanded_mlp | robot_mount | 99.15% | 93.65% | 1 | 288 |

Paired mean per-frame changes by task and demonstration are available in [paired_task_demo_metrics.csv](paired_task_demo_metrics.csv). These averages use a different aggregation than the pooled results above.

## OpenVLA policy preservation

- Validation artifact: `/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded/policy_parity_validation.json`.
- Status: `passed`.

## Runtime measurements

- See [latency_metrics.json](latency_metrics.json) for per-observation synchronized measurements and memory peaks.
- Cached FP32 sidecar and scoring measurements are component costs. The policy latency comparison measures block substitution without attached segmentation scoring.

- On Orin, an extra block plus attention and scoring averaged 3.89 ms. Scoring on captured features averaged 2.20 ms. Peak CUDA allocation was 14.23 GiB, including the loaded policy.

## Reproducibility and limitations

- Checkpoints and large caches remain in local ignored storage; source files, compact summaries and provenance are intended for publication.
- This experiment evaluates object/category and task-relative FG/BG supervision on LIBERO only. It does not establish general COCO grounding or KV-cache safety.
- Report only completed stages. Missing evaluation/parity sections mean those steps have not completed.

## Completion audit

The pinned source for the expanded LIBERO demonstrations is `yifengzhu-hf/LIBERO-datasets` at `f13aa24a3da8c43c7225569f28c562979fa0e35a`. See the [published manifest](dataset_manifest_public.json) and [frozen split provenance](test_task_manifest.json).

This update uses the existing checkpoints and images. The previously published 576-frame test, the historical benchmark, and the 336-frame holdout have already been inspected. The 768-frame demonstration holdout is evaluated with thresholds frozen from the 1,152 development images.

- [Consolidated metrics](consolidated_evaluation_metrics.csv) and [historical 30/60 benchmark](historical_benchmark_metrics.csv).
- [Previous 336-frame holdout](previous_holdout_metrics.csv) and [new 768-frame demonstration holdout](demonstration_holdout_metrics.csv).
- [Paired RGB and query panels](visual_evaluation/README.md), [object miss audit](failure_analysis_report.md), [direct cosine feature drift](feature_drift_metrics.csv), and [simulator-label audit](annotation_validation.json).
- [Frozen threshold audit](calibration_comparison.json), [integrated timings](integrated_latency_metrics.json), and [integrated policy parity](policy_parity_validation.json).

### Metrics and paired results

Predicted background coverage is (TN + FN) / valid patch mass. Correct background mass fraction is TN / valid patch mass. Pooled fractional counts weight each patch by its fractional validity and foreground occupancy. Mean per-frame metrics weight each defined frame equally. Binary metrics require validity >0.5 and foreground occupancy ≥0.5.

Pooled role recall divides summed protected role mass by summed visible role mass. Mean visible-frame recall averages each frame’s role recall. The earlier role CSV accidentally duplicated the pooled statistic in both columns. Published aggregate results remain in the earlier table, with independently calculated metrics in the completion CSV. An own-query miss and a union miss have different definitions: another query can protect a pixel even if its designated query misses.

| Split | RAW model | Threshold | FG recall | BG precision | BG coverage | BG IoU | Mean manipulated role recall | Own-query manipulated misses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| demo_holdout | e2 | 0.417 | 99.36% | 99.55% | 33.65% | 43.76% | 98.90% | 3 |
| demo_holdout | epoch26 | 0.429 | 99.42% | 99.79% | 65.01% | 84.78% | 98.05% | 1 |
| demo_holdout | global | 0.409 | 99.79% | 99.91% | 57.50% | 75.16% | 99.33% | 0 |
| demo_holdout | role_specific | 0.394 / 0.434 | 99.42% | 99.78% | 61.21% | 79.81% | 99.26% | 0 |
| demo_holdout | previous_e3 | 0.376 | 99.51% | 99.56% | 26.52% | 34.51% | 99.47% | 0 |
| task_disjoint | e2 | 0.417 | 98.98% | 99.45% | 43.12% | 55.59% | 99.24% | 6 |
| task_disjoint | epoch26 | 0.429 | 98.93% | 99.60% | 62.33% | 80.47% | 95.09% | 38 |
| task_disjoint | global | 0.409 | 99.72% | 99.88% | 54.98% | 71.35% | 98.52% | 7 |
| task_disjoint | role_specific | 0.394 / 0.434 | 99.20% | 99.69% | 59.64% | 77.13% | 98.60% | 0 |
| task_disjoint | previous_e3 | 0.376 | 99.35% | 99.54% | 33.01% | 42.64% | 99.48% | 3 |
| historical_benchmark | e2 | 0.43747949600219727 | 98.17% | 99.56% | 63.17% | 74.03% | — | — |
| historical_benchmark | previous_e3 | 0.405007004737854 | 95.98% | 99.03% | 63.30% | 73.50% | — | — |
| historical_benchmark | epoch26 | 0.429 | 97.63% | 99.51% | 73.42% | 85.92% | — | — |
| historical_benchmark | global | 0.409 | 99.18% | 99.81% | 65.00% | 76.51% | — | — |
| historical_benchmark | role_specific | 0.394 / 0.434 | 98.36% | 99.63% | 67.81% | 79.55% | — | — |
| previous_holdout | e2 | 0.43747949600219727 | 98.26% | 99.53% | 64.23% | 77.12% | — | — |
| previous_holdout | previous_e3 | 0.405007004737854 | 98.24% | 99.50% | 61.74% | 74.10% | — | — |
| previous_holdout | epoch26 | 0.429 | 98.10% | 99.54% | 72.25% | 86.73% | — | — |
| previous_holdout | global | 0.409 | 99.29% | 99.81% | 64.37% | 77.67% | — | — |
| previous_holdout | role_specific | 0.394 / 0.434 | 98.28% | 99.57% | 70.29% | 84.44% | — | — |

Historical thresholds chosen on the 30-image development partition appear as historical_dev30 in the CSV. The historical and previous holdout masks retain their legacy oracle semantics. Original Meta predictions were reused on the 90-frame benchmark. No claim is made about original Meta on splits without compatible saved scores.
E2 and E3 epoch zero share the original block and E2 projection, so the matched E2 row is the initialization comparison. Oracle rows classify at 50% occupancy; they can score below one when evaluated with fractional labels.

### Protection and object misses

Calibration searched global thresholds and a bounded pair of thresholds for manipulated queries versus all other queries. Both choices used development only. The test results measure the frozen thresholds. Failure counters from the published report refer to the designated-query misses; union failures are reported independently.

![Development threshold trade-off](figures/threshold_calibration.png)

[Legacy role metrics](legacy_role_diagnostics.csv) · [Legacy task and demo metrics](legacy_task_demo_metrics.csv). Legacy query or role unions are never interpreted as disjoint instances.

[Expanded task and demo results](expanded_task_demo_metrics.csv) · [Worst observations](worst_observations.csv) · [RAW query-visibility sensitivity](runtime_query_visibility_sensitivity.csv). The sensitivity table applies the same thresholds to all real slots, including queries with annotated absence.

- global: 0.409 manipulated / 0.409 other. Development mean manipulated recall 99.53%, coverage 57.24%.
- role_specific: 0.394 manipulated / 0.434 other. Development mean manipulated recall 99.54%, coverage 60.88%.
- Epoch-26 own-query misses for manipulated_object: 38. Counts by task: {'KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet_and_close_it': 38}.
  Of these misses, 38 occupy fewer than four patch equivalents, and 0 coincide with recorded gripper contact.
- Epoch-26 own-query misses for destination_object: 18. Counts by task: {'KITCHEN_SCENE2_stack_the_black_bowl_at_the_front_on_the_black_bowl_in_the_middle': 18}.
  Of these misses, 18 occupy fewer than four patch equivalents, and 0 coincide with recorded gripper contact.

On the inspected task-disjoint split, role-specific calibration changed mean manipulated-object recall from 99.24% for E2 to 98.60% and coverage from 43.12% to 59.64%. Role-specific calibration did not establish equal manipulated-object protection under every split and metric.
Contact is checked in the recorded MuJoCo state. Patch overlap with the gripper and visible area are separate measures of image proximity and size. Partial occlusion and manipulation phase are unresolved where the recorded observation cannot verify them. The score maps and query winners describe the failure patterns without establishing their causes.

### Runtime and policy parity

Real deterministic OpenVLA forward calls with passive final-block capture. The adapted block replaces the original final block for those calls, and projected text is cached. Every observation passed bitwise parity for block 23, fused features, projector output and decoded action.

| Mode | End-to-end median (ms) | p95 (ms) | Paired increment median (ms) | Peak allocated (GiB) |
| --- | --- | --- | --- | --- |
| e2_clean | 838.42 | 842.33 | 3.47 | 14.28 |
| e2_raw | 835.52 | 839.64 | 0.56 | 14.28 |
| e3_clean | 843.15 | 846.38 | 8.55 | 14.28 |
| e3_global | 840.29 | 844.04 | 5.18 | 14.28 |
| e3_raw | 840.87 | 845.79 | 5.64 | 14.28 |
| e3_roles | 839.93 | 842.81 | 5.16 | 14.28 |
| fresh | 835.13 | 838.85 | 0.00 | 14.28 |

Runtime supplies all actual query slots without the simulator visibility filter used in the offline evaluation. The latency experiment verifies integration and policy parity. It does not validate deployable segmentation accuracy with unfiltered queries.

### Research recommendation

Retain E2 as the primary segmentation reference. Conservative E3 is promising for coverage, but the final evidence does not establish equivalent protection of manipulated objects across tasks, complete misses and query protocols. The measurements support a later controlled experiment; they do not establish safe KV reuse or closed-loop success.
## Mandatory role protection and checkpoint selection audit

[Corrected role distributions](role_protection_audit.csv) · [Checkpoint audit](checkpoint_selection_audit.json) · [Descriptive operating points](matched_operating_points_audit.csv) · [Partial protection gallery](visual_evaluation/partial_protection.md).

Selection originally used equal-weight visible-frame means inside the threshold sweep. Only final role reporting duplicated a pooled statistic. The historical checkpoint tie-break used own-query misses, including unavailable queries. The alternative uses final-foreground-union instance misses.

The epoch-26 RAW threshold 0.429 passed the original development eligibility floors. Replaying the original choice across existing checkpoints selected epoch26 at 0.429. Using the corrected union tie-break selected epoch26 at 0.429. The 50/125 event records remain available, while their individual weights are no longer present.

| Model | Role | Pooled | Visible-frame mean | Visible-instance mean | Own query miss | Missing query | Union instance miss | Union role-frame miss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| e2 | manipulated_object | 99.0% | 99.2% | 99.2% | 6 | 0 | 0 | 0 |
| e2 | destination_object | 93.6% | 95.6% | 95.6% | 1 | 0 | 0 | 0 |
| e2 | task_fixture | 99.1% | 99.0% | 99.0% | 0 | 0 | 0 | 0 |
| epoch26 | manipulated_object | 94.3% | 95.1% | 95.1% | 38 | 0 | 0 | 0 |
| epoch26 | destination_object | 98.8% | 96.0% | 96.0% | 18 | 0 | 0 | 0 |
| epoch26 | task_fixture | 99.4% | 99.3% | 99.3% | 0 | 0 | 0 | 0 |

Matched operating points are descriptive on already examined evaluation images. None of their thresholds was used for selection.
Stages such as approaching or grasping were not inferred from a single saved view. See paired-state physical contact in the failure audit.

[Audited frozen checkpoint on both legacy benchmarks](audited_checkpoint_legacy_metrics.csv).
