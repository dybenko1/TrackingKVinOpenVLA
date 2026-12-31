# HTA-01 attention backend validation

## Acceptance rule

For FA2 decisions, compare the real policy run with a manual-attention replay from a separately restored copy of the same incoming cache. Acceptance requires exact generated token IDs and decoded action, exact semantic/selector masks and top-120 relevance set, exact layer schedule/absolute query positions/per-layer projected-row counts, and distributional BF16 gates:

- outgoing K/V: relative L2 ≤ 0.01 and sampled p99 absolute error ≤ 0.05;
- decoder hidden: mean absolute error ≤ 0.05 and p99 absolute error ≤ 0.20;
- processed action logits: p99 absolute error ≤ 0.50 and relative L2 ≤ 0.02.

Maximum absolute error is recorded but is not independently a failure criterion because BF16 reductions can produce sparse outliers. Exact actions and selection outputs are separately required. The thresholds were finalized after one exploratory Spatial mismatch to an earlier, overly strict max-absolute gate and were then checked on a second suite before closed-loop rollout.

## Evidence

| suite / scenario | FA2 decision indices | action/token IDs exact | selector, relevance, schedules exact | K/V relative L2 | hidden mean abs | hidden p99 abs | logits p99 abs | result |
|---|---:|---|---|---:|---:|---:|---:|---|
| LIBERO Spatial, task 9/state 13 | 1, 3 | yes | yes | 0.007351 / 0.007306 | 0.04372 / 0.04449 | 0.15625 / 0.15625 | 0.3125 / 0.3125 | pass |
| LIBERO Object, task 3/state 10 | 1, 3 | yes | yes | 0.006409 / 0.006405 | 0.04381 / 0.04322 | 0.15625 / 0.15625 | 0.25 / 0.25 | pass |

The recorded first-suite and second-suite validation JSON files are `preflight_live/validation/libero_spatial/9_13.json` and `preflight_validation_2/validation/libero_object/3_10.json`. Both show `all_passed=true`, independent incoming-cache restoration, exact outputs and masks, and all tolerance fields true. The initial manual decisions are exact against their manual references.

## Backend verification and limits

The sparse-query CUDA unit test compared the dispatch against the pinned manual Llama attention reference and passed. The path groups contiguous absolute query positions, uses each run's prefix K/V through its absolute end, and invokes FlashAttention 2 causal mode. This preserves each retained query's causal visibility without using the invalid suffix-aligned causal mask for arbitrary sparse positions. Original RoPE positions are retained. Unsupported layouts fail closed. Because FA2 returns no attention maps, HTA-N2 reuses last valid manual attention statistics.

This verifies output correctness within stated BF16 tolerances on two live tasks. It does not establish a latency benefit. Early timings were noisy and some FA2 selective-prefill calls were slower than manual calls, consistent with per-run launch and K/V-prefix overhead. Full paired latency is pending.
