# P1 — E3 vs E3-RP Temporal Comparison

## Dataset and method

Scored 2 consecutive saved policy RGB observations from complete A/E3 and B/E3-RP trajectories, totaling 1 within-trajectory pairs. Both frozen models were evaluated on each same RGB sequence. One native OpenVLA DINO forward produced a shared block-23 sequence; the model-specific frozen block 24 and MLP were then applied. Thresholds were fixed at 0.430, 0.450, 0.475, 0.500. No training or policy rollouts were run.

## Source-pipeline parity

Original E3 at 0.475 matched saved semantic foreground masks on 2/2 source frames; reconstructed BG-streak/gripper refresh masks matched 2/2. A mismatch invalidates source-policy reuse simulation for those frames and is retained in [`source_mask_parity_validation.json`](source_mask_parity_validation.json).

## Temporal metrics

See [`per_trajectory_summary.csv`](per_trajectory_summary.csv) for equal-unit trajectory summaries and [`temporal_mask_metrics.csv`](temporal_mask_metrics.csv) for each consecutive pair. Metrics include FG/BG proportions, FG→BG and BG→FG transitions, persistence, flip rate, matched-proportion independent-random expected flip rate, chance-adjusted agreement, retention and temporal FG IoU. `per_frame_metrics.csv` includes score/coverage and simulated BG-streak-5 reuse counts.

## Interpretation

A temporal mask that is stable is not necessarily correct; object motion can legitimately change patch labels. The random baseline preserves each pair’s foreground proportions but assumes independent classifications. Adjacent frame pairs are correlated, so statistical inference is reported by complete trajectories, not by pretending every pair is an independent trial.

### Spatial annotation limitation

Oracle role annotations were excluded. The saved policy RGB values were hash-verified and are the actual 224×224 inputs, but instance/oracle geometry was not independently replayed and overlaid in this phase. Consequently manipulated-object, destination, fixture, robot-arm and gripper recall are unavailable here. See [`spatial_alignment_validation.json`](spatial_alignment_validation.json).

### Limits

This comparison uses the existing regression scenarios and is not an independent generalization set. BG streak duration is classifier duration, not duration of *incorrect* background labeling. No model weights, cache behavior or policy outputs were changed.
