# E3 Expanded LIBERO-only — Joint Block-24 and Talk2DINO MLP Fine-Tuning

## Run status

- State: **complete_pending_publication** (completed_pending_publication).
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

- Source: `` at revision ``.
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

- Block 23, fused visual features, projector outputs and deterministic actions matched bit for bit on 3 saved observations from libero_10. The replacement block executed once per observation.

## Runtime measurements

- See [latency_metrics.json](latency_metrics.json) for per-observation synchronized measurements and memory peaks.
- Cached FP32 sidecar and scoring measurements are component costs. The policy latency comparison measures block substitution without attached segmentation scoring.

- On Orin, an extra block plus attention and scoring averaged 3.89 ms. Scoring on captured features averaged 2.20 ms. Peak CUDA allocation was 14.23 GiB, including the loaded policy.

## Reproducibility and limitations

- Checkpoints and large caches remain in local ignored storage; source files, compact summaries and provenance are intended for publication.
- This experiment evaluates object/category and task-relative FG/BG supervision on LIBERO only. It does not establish general COCO grounding or KV-cache safety.
- The saved final comparison covers the new task-disjoint split. There is no new paired result here for the historical 60-frame evaluation or the 768-frame demonstration holdout.
- The report includes training curves. Paired RGB mask galleries and a separate end-to-end timing measurement with integrated RAW/CLEAN scoring are still missing.
- Report only completed stages. Missing evaluation/parity sections mean those steps have not completed.
