# Master report — Semantic-temporal OpenVLA K/V reuse

## Current state

P0 numerical audit and P1 E3/E3-RP temporal mask analysis are complete. P2 source-aligned temporal gating, P3 block-23 gripper detector, and P4 runtime optimization have not yet completed. Do not interpret this as an end-to-end result.

## P0

Selective projection has a reproducible numerical residual: dense substitution matched Fresh prefill logits on 108/108; reused source K/V rows were bitwise exact; complete six-token action sequences matched only 100/108. BF16 row-shape projection errors were materially larger than same-input FP32 errors. See [P0 report](P0_numerical_parity/NUMERICAL_PARITY_REPORT.md).

## P1

The temporal comparison used both frozen model configurations on identical saved RGB frames, with a single shared native DINO pass. E3-RP did not show a consistent temporal advantage over E3. At threshold 0.475 the trajectory-equal mean FG coverage was 22.56% for E3 and 22.97% for E3-RP; mean temporal FG IoU was 0.9415 and 0.9416, respectively. Reuse replay and oracle role metrics are withheld because stateful selector parity and RGB/oracle alignment were not validated. See [P1 report](P1_temporal_model_comparison/TEMPORAL_COMPARISON_REPORT.md).

## Remaining phases

P2 must establish source-aligned feature drift and a development-only gate before its 45 paired policy episodes. P3 is gated on offline block-23 detector quality. P4 profiles and tests isolated runtime optimizations and only runs additional closed-loop scenarios if validated latency improves.
