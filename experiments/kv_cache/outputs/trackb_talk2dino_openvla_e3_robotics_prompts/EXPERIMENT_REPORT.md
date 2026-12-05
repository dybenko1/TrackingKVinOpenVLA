# E3 Robotics-Prompt Adaptation

## Status

The report is generated only after training and the available offline evaluation stages complete. Missing or unavailable splits are identified explicitly. Git publication is handled separately by the host supervisor.

## Experiment integrity

The only intended changed variable is the CLIP prompt bank: seven original templates became three role-routed robotics templates. Visual features, image IDs, labels, splits, query identities/order, model architecture, initialization, loss, optimizer, schedule, and original checkpoint selection code are shared. Training used no new rollouts.

## Development-selected thresholds

| Variant | RAW threshold | CLEAN threshold | Best epoch |
|---|---:|---:|---:|
| original_e3 | 0.429 | 0.416 | 26 |
| robotics_prompts | 0.429 | 0.417 | 26 |

## Evaluation summary

| Split | Variant | FG recall | BG precision | BG coverage | BG IoU |
|---|---|---:|---:|---:|---:|
| development | original_e3 | 0.9941 | 0.9978 | 0.6481 | 0.8457 |
| development | robotics_prompts | 0.9942 | 0.9979 | 0.6475 | 0.8451 |
| demo_holdout | original_e3 | 0.9942 | 0.9979 | 0.6501 | 0.8478 |
| demo_holdout | robotics_prompts | 0.9942 | 0.9979 | 0.6494 | 0.8468 |
| task_disjoint_final | original_e3 | 0.9893 | 0.9960 | 0.6233 | 0.8047 |
| task_disjoint_final | robotics_prompts | 0.9887 | 0.9958 | 0.6283 | 0.8108 |

## Fixed-threshold comparisons

The complete paired RAW/CLEAN results for thresholds 0.409, 0.429, 0.430, 0.450, 0.475, and 0.500 are in [`threshold_sweep.csv`](threshold_sweep.csv) and [`original_vs_robotics_comparison.csv`](original_vs_robotics_comparison.csv). They include both fractional-occupancy metrics and binary-token per-frame metrics. Development-selected calibration is reported separately above and is frozen for both holdout splits.

## Text embedding analysis

See [`text_embedding_analysis.json`](text_embedding_analysis.json) for embedding agreement, role-wise differences, prompt counts and CLIP timing. The seven-to-three reduction applies to initial text preparation; per-frame visual grounding still projects one embedding per query and computes the same patch-query similarities.

## Runtime and compatibility

See [`environment_versions.json`](environment_versions.json). The existing container emits the OpenVLA warning that it expects Transformers 4.40.1/tokenizers 0.19.1 while the validated container has Transformers 4.49.0/tokenizers 0.21.0. No dependency was changed for this experiment; the reference E3 and prompt-only run use the same container.

## Data alignment status

The exact E3 dataset, masks, and geometry were reused unchanged. The inherited training audit reports the replay RGB/masks aligned after same-state replay, 18/18 task replay checks passed, and the reviewed annotation panels had no evident orientation/crop mismatch. This ablation does not alter or repair those annotations. See [`training_data_alignment_status.json`](training_data_alignment_status.json).

## Paired figures

- [demo_holdout_00_paired.png](visual_gallery/demo_holdout_00_paired.png) — demo_holdout, libero_10/KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it, demo demo_18, frame 0.
- [demo_holdout_01_paired.png](visual_gallery/demo_holdout_01_paired.png) — demo_holdout, libero_10/LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket, demo demo_35, frame 224.
- [demo_holdout_02_paired.png](visual_gallery/demo_holdout_02_paired.png) — demo_holdout, libero_10/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it, demo demo_39, frame 197.
- [demo_holdout_03_paired.png](visual_gallery/demo_holdout_03_paired.png) — demo_holdout, libero_90/KITCHEN_SCENE4_put_the_wine_bottle_on_the_wine_rack, demo demo_29, frame 194.
- [demo_holdout_04_paired.png](visual_gallery/demo_holdout_04_paired.png) — demo_holdout, libero_90/KITCHEN_SCENE9_turn_on_the_stove_and_put_the_frying_pan_on_it, demo demo_46, frame 110.
- [demo_holdout_05_paired.png](visual_gallery/demo_holdout_05_paired.png) — demo_holdout, libero_90/LIVING_ROOM_SCENE1_pick_up_the_tomato_sauce_and_put_it_in_the_basket, demo demo_36, frame 28.
- [demo_holdout_06_paired.png](visual_gallery/demo_holdout_06_paired.png) — demo_holdout, libero_90/KITCHEN_SCENE7_put_the_white_bowl_on_the_plate, demo demo_4, frame 13.
- [demo_holdout_07_paired.png](visual_gallery/demo_holdout_07_paired.png) — demo_holdout, libero_90/KITCHEN_SCENE3_put_the_moka_pot_on_the_stove, demo demo_12, frame 134.
- [task_disjoint_final_00_paired.png](visual_gallery/task_disjoint_final_00_paired.png) — task_disjoint_final, libero_90/LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray, demo demo_9, frame 0.
- [task_disjoint_final_01_paired.png](visual_gallery/task_disjoint_final_01_paired.png) — task_disjoint_final, libero_90/LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray, demo demo_14, frame 45.
- [task_disjoint_final_02_paired.png](visual_gallery/task_disjoint_final_02_paired.png) — task_disjoint_final, libero_90/KITCHEN_SCENE2_stack_the_black_bowl_at_the_front_on_the_black_bowl_in_the_middle, demo demo_19, frame 117.
- [task_disjoint_final_03_paired.png](visual_gallery/task_disjoint_final_03_paired.png) — task_disjoint_final, libero_90/STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy, demo demo_24, frame 26.
- [task_disjoint_final_04_paired.png](visual_gallery/task_disjoint_final_04_paired.png) — task_disjoint_final, libero_90/LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate, demo demo_41, frame 60.
- [task_disjoint_final_05_paired.png](visual_gallery/task_disjoint_final_05_paired.png) — task_disjoint_final, libero_90/LIVING_ROOM_SCENE2_pick_up_the_orange_juice_and_put_it_in_the_basket, demo demo_36, frame 23.
- [task_disjoint_final_06_paired.png](visual_gallery/task_disjoint_final_06_paired.png) — task_disjoint_final, libero_90/KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet_and_close_it, demo demo_24, frame 85.
- [task_disjoint_final_07_paired.png](visual_gallery/task_disjoint_final_07_paired.png) — task_disjoint_final, libero_90/KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet_and_close_it, demo demo_12, frame 183.

## Limitations

Task-disjoint and demo-holdout scores are offline segmentation metrics, not closed-loop policy success. Spatial labels and their previously documented alignment status are inherited unchanged from E3; this prompt-only experiment does not repair geometry.

## Historical paired 90-frame benchmark


The existing benchmark supplied the exact saved RGB frames, task queries, oracle masks, and demonstration-level split, but no native block-23 tensors. To complete the paired comparison, a separate evaluation-only FP16 block-23 shard was extracted from those saved RGB frames using the same OpenVLA image processor and revision. No labels, training rows, or checkpoints were changed. Both checkpoints used the same feature shard. This is a documented narrow deviation from the original instruction to regenerate only the CLIP text cache; it did not affect training or model selection.

Thresholds were selected using the 30 development images only and then frozen for the 60 demonstration-disjoint evaluation images. The table reports RAW pooled fractional occupancy. Fixed-threshold and per-frame metrics are in [`historical90_paired_per_frame.csv`](historical90_paired_per_frame.csv); extraction provenance is in [`historical90_features_manifest.json`](historical90_features_manifest.json).

| Variant | Dev threshold | Eval FG recall | Eval BG precision | Eval BG coverage | Eval BG IoU |
|---|---:|---:|---:|---:|---:|
| original_e3 | 0.404 | 0.9934 | 0.9984 | 0.6224 | 0.7330 |
| robotics_prompts | 0.403 | 0.9939 | 0.9985 | 0.6180 | 0.7281 |

Role recalls (same evaluation frames):

- **original_e3**: context_object 0.6481, destination_object 0.9826, manipulated_object 0.9963, robot_arm 0.9962, robot_gripper 0.9996, robot_mount 0.9807, task_fixture 1.0000.
- **robotics_prompts**: context_object 0.6642, destination_object 0.9846, manipulated_object 0.9963, robot_arm 0.9963, robot_gripper 0.9996, robot_mount 0.9833, task_fixture 1.0000.

The separate `historical_benchmark_validation.json` now records this supplemental paired result. This benchmark remains a previously inspected regression set, not untouched test data.

## Historical paired 90-frame benchmark


The existing benchmark supplied the exact saved RGB frames, task queries, oracle masks, and demonstration-level split, but no native block-23 tensors. To complete the paired comparison, a separate evaluation-only FP16 block-23 shard was extracted from those saved RGB frames using the same OpenVLA image processor and revision. No labels, training rows, or checkpoints were changed. Both checkpoints used the same feature shard. This is a documented narrow deviation from the original instruction to regenerate only the CLIP text cache; it did not affect training or model selection.

Thresholds were selected using the 30 development images only and then frozen for the 60 demonstration-disjoint evaluation images. The table reports RAW pooled fractional occupancy. Fixed-threshold and per-frame metrics are in [`historical90_paired_per_frame.csv`](historical90_paired_per_frame.csv); extraction provenance is in [`historical90_features_manifest.json`](historical90_features_manifest.json).

| Variant | Dev threshold | Eval FG recall | Eval BG precision | Eval BG coverage | Eval BG IoU |
|---|---:|---:|---:|---:|---:|
| original_e3 | 0.404 | 0.9934 | 0.9984 | 0.6224 | 0.7330 |
| robotics_prompts | 0.403 | 0.9939 | 0.9985 | 0.6180 | 0.7281 |

Role recalls (same evaluation frames):

- **original_e3**: context_object 0.6481, destination_object 0.9826, manipulated_object 0.9963, robot_arm 0.9962, robot_gripper 0.9996, robot_mount 0.9807, task_fixture 1.0000.
- **robotics_prompts**: context_object 0.6642, destination_object 0.9846, manipulated_object 0.9963, robot_arm 0.9963, robot_gripper 0.9996, robot_mount 0.9833, task_fixture 1.0000.

The separate `historical_benchmark_validation.json` now records this supplemental paired result. This benchmark remains a previously inspected regression set, not untouched test data.
