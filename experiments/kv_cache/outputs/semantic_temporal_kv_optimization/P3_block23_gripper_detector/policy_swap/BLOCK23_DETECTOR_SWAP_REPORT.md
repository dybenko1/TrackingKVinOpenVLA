# P3 — Native block-23 gripper detector substitution

**Status: completed matched regression comparison.** This changes only the gripper detector feature source/head. The semantic model, threshold, task-relevance fraction, temporal feature gate, BG-streak policy, OpenVLA weights and simulator configuration are inherited from the selected P2 arm.

## Detector validation

- Selected development confidence threshold: `0.095754`.
- Held-out block-23 detector: 100.000% within-one-patch center accuracy; 100.000% accepted detections; median error 1.25px, P95 5.57px.
- Predeclared paired comparability gate: **passed**; checkpoint SHA-256 `409c019073aea74bb7dd8a75883ae7fee8e19857aa7a512757452a5912ae4e3b`.
- The detector input is captured at the existing block-24 pre-hook, i.e. OpenVLA native block 23. It adds no DINO block or second backbone. The target dataset provides center points, not pixel-level gripper masks; full-area occupancy coverage is unavailable.

## Closed-loop comparison

- P2 original detector arm `S1_semantic_gripper_tr20`: **9/9** success, 49.48% mean scenario reuse, 1625.13 ms equal-scenario mean decision latency.
- P3 native block-23 detector: **5/9** success, 49.08% mean scenario reuse, 1924.49 ms equal-scenario mean decision latency.
- Paired mean latency change: +299.36 ms/decision; fallback 0/1477 decisions (0.00%).

| Scenario | Original detector | Block-23 detector | Original steps | Block-23 steps | Reuse Δ | Latency Δ ms |
|---|---:|---:|---:|---:|---:|---:|
| task4/state0 | success | success | 128 | 122 | -0.62% | +351.63 |
| task4/state1 | success | success | 145 | 141 | -0.04% | +378.75 |
| task4/state2 | success | success | 128 | 129 | +1.62% | +383.36 |
| task5/state0 | success | success | 96 | 105 | +0.60% | +390.58 |
| task5/state1 | success | fail | 95 | 220 | -0.58% | +396.79 |
| task5/state2 | success | success | 94 | 100 | +0.21% | +329.05 |
| task7/state0 | success | fail | 117 | 220 | -0.94% | +115.62 |
| task7/state1 | success | fail | 109 | 220 | -1.77% | +4.71 |
| task7/state2 | success | fail | 129 | 220 | -2.07% | +343.76 |

## Interpretation

- The paired unit is task/state/seed, not an identical trajectory: a changed detector can change actions and subsequent observations.
- The table compares one selected P2 arm against its P2 episode records. It does not establish generalization beyond the nine regression cells.
- Detector latency is reported separately in `detector_comparison.json`; full policy latency includes all sidecar work. Reuse is not evidence of speedup by itself.

## Artifacts

- `scenario_comparison.csv` contains paired scenario outcomes and latency/reuse deltas.
- `../detector_comparison.json` contains held-out detector metrics, confidence calibration, parameter count, checkpoint size and head-only latency.
- `../paired_heldout_overlays/` contains deterministic held-out RGB coordinate overlays.
- P3 detector checkpoint path (local only): `/opt/openvla/cache/datasets/semantic_temporal_kv_optimization/p3_block23_detector/checkpoints/best_dev.pt`.
- Comparison CSV SHA-256: `ce38ad98007a49a0343cbe7c2ffc07074374ac6b8d32e2be837593e09e9001f4`.

