# Master report — Semantic-temporal OpenVLA K/V reuse

## Current state

P0–P4 pipeline reached terminal status; P3 status is `complete`. See the linked phase reports for methods, numerical caveats, episode results, detector gate and paired runtime measurements. The experiment does not establish deployment safety or generalization beyond its evaluated regression data.

## P0 — Numerical parity

Dense substitution matched Fresh prefill logits on 108/108 observations; reused source K/V rows were bitwise exact. Complete six-token action sequences matched on 100/108. BF16 row-shape projection errors were materially larger than same-input FP32 errors. This residual remains a confound for behavioral attribution. See [P0 report](P0_numerical_parity/NUMERICAL_PARITY_REPORT.md).

## P1 — E3 versus E3-RP temporal masks

Both frozen models were measured on identical RGB frames through one shared DINO pass. E3-RP showed no consistent temporal advantage. At threshold 0.475, trajectory-equal mean FG coverage was 22.56% for E3 and 22.97% for E3-RP; mean temporal FG IoU was 0.9415 and 0.9416. Role metrics remain withheld where spatial alignment was not validated. See [P1 report](P1_temporal_model_comparison/TEMPORAL_COMPARISON_REPORT.md).

## P2 — Source-aligned drift and K/V error

Nine historical regression trajectories provided 54 target observations and 8,923 reused source-target token pairs. Source maps were exact on all replayed frames; replayed action-token sequences matched on all 1,342 frames. The preregistered exploratory rule selected normalized block23 feature similarity with cosine threshold 0.97: it rejected 95.30% of upper-decile high-error pairs while retaining 79.26% of historical reuse candidates. These are offline regression-calibrated diagnostics, not independent validation, safety evidence or action outcomes. See [offline P2 report](P2_semantic_temporal_reuse/SEMANTIC_TEMPORAL_REUSE_REPORT.md).

The 45-episode policy matrix is complete: Fresh OpenVLA 8/9; the four selective arms scored 7/9, 9/9, 8/9 and 7/9, respectively. The best observed regression cell was S1 (semantic + gripper, 20% attention), with 9/9 success and 49.37% actual reuse, at 1623 ms mean latency. These are previously used regression scenarios, not blind evaluation. See the [P2 policy report](P2_semantic_temporal_reuse/policy_matrix/SEMANTIC_TEMPORAL_POLICY_REPORT.md).

## P3 — Block23 gripper detector

The block23 detector passed the declared localization gate, but its matched policy swap scored 5/9 versus 9/9 for the original block24 detector. Reuse was similar (49.08% versus 49.48%), while mean latency was about 299 ms/decision higher. P4 therefore retained the original block24 detector; the new detector was not selected. See the [P3 report](P3_block23_gripper_detector/BLOCK23_GRIPPER_DETECTOR_REPORT.md) and `P3_block23_gripper_detector/policy_swap/BLOCK23_DETECTOR_SWAP_REPORT.md`.

## P4 — Runtime optimization

Completed on 36 fixed observations from the selected P2 arm. The O1+O2+O3 combination preserved action tokens exactly against the selective reference and reduced its mean latency by 88.17 ms (95% scenario-bootstrap CI: −89.10 to −87.28 ms). Its mean was 1413.23 ms versus 1416.24 ms for Fresh in this replay, so this does not establish a meaningful end-to-end advantage over Fresh or closed-loop benefit. O4 was rejected because it was slower and failed exact action parity on 4/36 observations. See the [P4 report](P4_execution_optimization/KV_EXECUTION_OPTIMIZATION_REPORT.md) and `P4_execution_optimization/numerical_validation.json`.
