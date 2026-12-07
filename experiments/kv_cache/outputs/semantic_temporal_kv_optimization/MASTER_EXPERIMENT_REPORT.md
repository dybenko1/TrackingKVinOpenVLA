# Master report — Semantic-temporal OpenVLA K/V reuse

## Current state

P0 and P1 are complete and published. P2 source-aligned offline replay and exploratory gate calibration are complete. The persistent, contemporaneous P2 policy matrix is running; it contains nine Fresh and 36 selective episodes. P3 dataset/provenance preflight has passed and will begin only after P2 finishes. P4 remains pending. No end-to-end result is available yet.

## P0 — Numerical parity

Dense substitution matched Fresh prefill logits on 108/108 observations; reused source K/V rows were bitwise exact. Complete six-token action sequences matched on 100/108. BF16 row-shape projection errors were materially larger than same-input FP32 errors. This residual remains a confound for behavioral attribution. See [P0 report](P0_numerical_parity/NUMERICAL_PARITY_REPORT.md).

## P1 — E3 versus E3-RP temporal masks

Both frozen models were measured on identical RGB frames through one shared DINO pass. E3-RP showed no consistent temporal advantage. At threshold 0.475, trajectory-equal mean FG coverage was 22.56% for E3 and 22.97% for E3-RP; mean temporal FG IoU was 0.9415 and 0.9416. Role metrics remain withheld where spatial alignment was not validated. See [P1 report](P1_temporal_model_comparison/TEMPORAL_COMPARISON_REPORT.md).

## P2 — Source-aligned drift and K/V error

Nine historical regression trajectories provided 54 target observations and 8,923 reused source-target token pairs. Source maps were exact on all replayed frames; replayed action-token sequences matched on all 1,342 frames. The preregistered exploratory rule selected normalized block23 feature similarity with cosine threshold 0.97: it rejected 95.30% of upper-decile high-error pairs while retaining 79.26% of historical reuse candidates. These are offline regression-calibrated diagnostics, not independent validation, safety evidence or action outcomes. See [offline P2 report](P2_semantic_temporal_reuse/SEMANTIC_TEMPORAL_REUSE_REPORT.md).

The Fresh control is running first, followed by the four selective arms. Results will be appended to [P2 policy report](P2_semantic_temporal_reuse/policy_matrix/SEMANTIC_TEMPORAL_POLICY_REPORT.md) after all 45 episodes complete.

## P3 — Block23 gripper detector

Dataset preflight passed: one-to-one identity joins for 6,920 rows, unchanged demonstration-disjoint 5,000/1,152/768 splits, and 4,891/1,126/752 valid keypoints. The old block23 cache is not reused for feature values because it came from 128px source images without the final policy rotation/crop. P3 will extract features from the saved exact 224px policy RGB. Training/evaluation has not started. See `P3_block23_gripper_detector/dataset_identity_validation.json`.

## P4 — Runtime optimization

Pending P2 and profiling. No latency gain is claimed from projection-row skips.
