# E3 Global @0.475 — Gripper Protection and Task-Relevance Ablation

## Experimental status

Completed 36 episodes across four configurations and 4707 policy decisions. This is a nine-scenario regression benchmark; each configuration follows its own diverging closed-loop trajectory.

## Results

| Configuration | Success | Mean steps | Semantic FG | Actual KV reuse | Mean latency |
|---|---:|---:|---:|---:|---:|
| baseline | 7/9 | 137.2 | 23.0% | 55.6% | 1547.7 ms |
| gripper | 8/9 | 129.4 | 23.3% | 54.8% | 1538.8 ms |
| relevance20 | 7/9 | 140.7 | 24.0% | 48.8% | 1537.4 ms |
| combined | 9/9 | 115.7 | 22.3% | 49.4% | 1544.0 ms |

Actual reuse includes the initial full-refresh decision. Selective-only reuse and true omitted K/V projection rows are in `configuration_summary.csv` and `projection_skip_metrics.csv`.

## Scenario-level paired outcomes

| Task/state | Baseline | Gripper | Relevance 20% | Combined |
|---|---:|---:|---:|---:|
| 4/0 | fail (220) | success (135) | success (124) | success (128) |
| 4/1 | success (134) | success (141) | fail (220) | success (145) |
| 4/2 | fail (220) | success (138) | success (130) | success (128) |
| 5/0 | success (108) | success (104) | success (114) | success (96) |
| 5/1 | success (100) | success (94) | success (98) | success (95) |
| 5/2 | success (94) | success (94) | success (91) | success (94) |
| 7/0 | success (94) | success (98) | fail (220) | success (117) |
| 7/1 | success (115) | fail (220) | success (114) | success (109) |
| 7/2 | success (150) | success (141) | success (155) | success (129) |

Recovered and regressed baseline cells are identified in `paired_scenario_outcomes.csv`. Because trajectories diverge after actions differ, these are scenario-level outcome changes, not proof that one protection mechanism caused a recovery.

## Detector and overhead

Detector architecture, frozen checkpoint hash, development-calibrated confidence threshold, held-out center error, exact/within-one-patch localization, fallback rate and 30 alignment overlays are in `detector_manifest.json`, `detector_validation.json`, and `detector_validation_overlays/`. The detector shares the already-required OpenVLA DINO feature capture and does not run a second visual backbone. The primary paper describes a lightweight ResNet Faster R-CNN keypoint detector trained on manually labeled OXE plus simulator-labeled LIBERO frames; this experiment adapts the agent-centric keypoint-and-3×3 idea but trains a small heatmap head over the already available frozen policy features instead. See [Oat-VLA paper, §3.2 and §7.1](https://arxiv.org/abs/2509.23655).

## Interpretation limits

Do not infer causal recovery from a single changed scenario: the four arms are independent rollouts and their later observations diverge. The detector protection arm is compared against the same fixed E3 threshold and BG-streak-5 policy. The attention arm changes only the protection fraction from 10% to 20% of currently eligible semantic background.

Historical E3 Global BG-streak-5 @0.475 was reported as 6/9 success, 54.99% actual reuse, 23.8% mean semantic FG coverage and approximately 1544 ms mean latency, with failures at task 4/states 0 and 2 and task 7/state 2. Historical task-level comparisons are recorded in `paired_scenario_outcomes.csv`; treat them as regression context because trajectories diverge and timing comparability may differ.

Projection-row omissions measure avoided K/V rows, not net speedup. Latency includes selection and policy inference; compare current four arms by equal-scenario-weighted paired deltas.

## Visual diagnostics

[Browse the gallery](visual_gallery/README.md).

## Reproduction

Run the persistent pipeline script `run_gripper_ablation_pipeline.sh` from the worktree. The pipeline is resumable at dataset, detector and episode boundaries.


## Detector validation and mechanism interpretation

The independent detector has 264,705 parameters (3.19 MB checkpoint). On its held-out demonstration split it achieved 2.09 px mean / 1.49 px median / 6.10 px P95 center error, 82.2% exact-patch accuracy, and 100% within-one-patch accuracy at the development-frozen confidence threshold. The 3×3 region contained the ground-truth center in all held-out examples. During closed-loop evaluation, detector fallback forced a full refresh 6 times in the gripper arm and 5 times in the combined arm; these fallbacks are included in reuse and latency totals. Mean complete selection overhead was 4.85 ms for gripper and 5.40 ms for combined, versus 1.66 ms in baseline.

The 3×3 region covered a mean 54.3% of visible gripper area and 58.8% of manipulated-object area in the gripper arm; in combined these were 53.7% and 58.3%. Some labeled gripper/object area therefore remained outside the region. Measured area exposure to reuse was 5.04% for gripper / 3.31% for manipulated objects in the gripper arm and 3.98% / 2.18% in combined. These are offline oracle-aligned diagnostics, not guarantees for unseen frames.

- **Gripper arm:** 8/9 versus the contemporaneous baseline's 7/9, with 0.78 percentage points less all-decision reuse. It recovered the baseline's task 4 states 0 and 2 and task 7 state 2, while regressing task 7 state 1.
- **20% relevance arm:** 7/9, unchanged success count versus baseline, while reuse fell by 6.83 percentage points. It recovered task 4 states 0 and 2, but regressed task 4 state 1 and task 7 state 0.
- **Combined arm:** 9/9, with 6.24 percentage points less reuse than baseline. It recovered the three cells that failed in the historical 6/9 reference and had no failure against the current 7/9 control.

The contemporaneous baseline is 7/9, not the historical 6/9: task 7/state 2 succeeded in this run but failed historically. The old baseline is regression context, not a matched trajectory. The combined arm had the strongest observed task outcome and retained 49.4% actual reuse, but mean inference latency remained about 1.54 s/decision. With nine scenarios per arm and diverging closed-loop trajectories, results are suggestive rather than causal; they do not establish statistical significance or net acceleration.
