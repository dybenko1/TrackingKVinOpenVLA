# P1 — E3 vs E3-RP Temporal Comparison

## Dataset and method

Scored 2717 consecutive saved policy RGB observations from complete A/E3 and B/E3-RP trajectories, totaling 2699 within-trajectory pairs. Both frozen models were evaluated on every same RGB frame. One native OpenVLA DINO forward produced a shared block-23 sequence, then each model's frozen block 24 and MLP scored it. Fixed thresholds: 0.430, 0.450, 0.475, 0.500. No training or policy rollouts were run.

## Results

| Model | Threshold | Mean FG coverage | Observed flip | Random expected flip | FG retention | BG retention | Temporal FG IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| original_e3 | 0.430 | 0.501 | 0.024 | 0.483 | 0.977 | 0.975 | 0.955 |
| original_e3 | 0.450 | 0.322 | 0.014 | 0.427 | 0.978 | 0.989 | 0.956 |
| original_e3 | 0.475 | 0.226 | 0.013 | 0.341 | 0.972 | 0.991 | 0.941 |
| original_e3 | 0.500 | 0.134 | 0.015 | 0.229 | 0.946 | 0.991 | 0.895 |
| e3_robotics_prompts | 0.430 | 0.515 | 0.024 | 0.482 | 0.977 | 0.973 | 0.955 |
| e3_robotics_prompts | 0.450 | 0.328 | 0.015 | 0.432 | 0.978 | 0.989 | 0.956 |
| e3_robotics_prompts | 0.475 | 0.230 | 0.014 | 0.346 | 0.972 | 0.991 | 0.942 |
| e3_robotics_prompts | 0.500 | 0.138 | 0.015 | 0.236 | 0.948 | 0.991 | 0.899 |

Values are equal-weight means across complete trajectories. Details are in [`temporal_mask_metrics.csv`](temporal_mask_metrics.csv), [`per_trajectory_summary.csv`](per_trajectory_summary.csv), [`per_position_temporal_metrics.csv`](per_position_temporal_metrics.csv), [`bg_streak_duration.csv`](bg_streak_duration.csv), and [`inter_model_mask_comparison.csv`](inter_model_mask_comparison.csv). Browse the [temporal sequence gallery](TEMPORAL_GALLERY.md).

## Important source-mask parity limitation

For 2717 frames from their matching source arm/model, recomputed global scores had mean MAE 0.000225781; thresholded semantic masks had mean IoU 0.996081, with exact binary matches on 2147/2717. The earlier FP16-score selector replay matched actual fresh masks on only 1324/2717 frames. The current FP32 pass does not replay every stateful selector component, so no derived reuse coverage, role exposure, or faithful BG-streak replay is claimed. See [`source_mask_parity_validation.json`](source_mask_parity_validation.json).

The temporal classification metrics are direct comparisons from each model’s consistent shared-inference score sequence; they do not depend on replaying the BG-streak selector. The equivalent-proportion independent-random baseline is descriptive, not a significance test.

## Interpretation

Observed flip rates below the equivalent-proportion random reference indicate temporal persistence beyond independent labels. This is not evidence of segmentation accuracy: object motion can legitimately change patch labels. Both models are compared on identical RGB sequences; the source set remains an inspected regression benchmark, not independent generalization.

## Spatial annotation limitation

Oracle role annotations were excluded. The saved 224×224 policy RGB inputs were hash-verified, but instance/oracle geometry was not independently replayed and overlaid. Manipulated-object, destination, fixture, arm and gripper recall are unavailable. See [`spatial_alignment_validation.json`](spatial_alignment_validation.json).

## Limits

Adjacent frame pairs are correlated; trajectory means are the primary aggregation. BG-run duration means repeated classifier labels, not verified erroneous-background duration. No weights, cache policy or policy outputs were changed.
