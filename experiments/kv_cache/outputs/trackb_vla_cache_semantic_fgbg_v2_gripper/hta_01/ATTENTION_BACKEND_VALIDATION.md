# HTA-01 attention backend validation

## Acceptance and scope

The sparse CUDA dispatch was compared with the pinned manual Llama attention implementation. Tests verified contiguous and noncontiguous absolute query positions, causal visibility, original RoPE positions and fail-closed handling for unsupported layouts. The live bounded smoke cases passed the distributional BF16 gates for K/V, hidden states and processed logits, with exact selector masks, top-120 relevance, layer schedules, absolute positions and projected-row counts.

The experiment did not impose exact decoded action-token identity as a universal gate. Discrete token changes can result from small BF16/backend numerical differences. We retain those changes as outcomes. The accepted numeric bounds are K/V relative L2 ≤0.01 and sampled p99 absolute ≤0.05; hidden mean absolute ≤0.05 and p99 ≤0.20; processed-logit p99 absolute ≤0.50 and relative L2 ≤0.02.

## Completed campaign evidence

- 72/72 episode-arm records completed, with zero supervisor errors.
- 186 cloned-cache manual-reference observations and 184 next-step counterfactuals were analyzed.
- In accepted sampled backend comparisons, selector/relevance masks and schedules remained exact. Mean outgoing K/V relative L2 was 0.006996, p95 0.007797, and mean sampled p99 absolute error 0.03897.
- Action-token identity differed in 24/186 (12.9%) same-input FA2/manual reference pairs. Continuous action L2 difference had median 0, p95 0.0792, maximum 0.1879. Thus numerical tolerances passed, while universal exact token/action parity did not.
- In 22/184 (12.0%) next-step stale-versus-fresh attention counterfactuals, decoded outputs differed. Their action L2 p95 was 0.1088, max 0.6540. This is a cloned-cache counterfactual diagnostic, not an observed rollout replacement.

The preflight JSON is `preflight_validation_summary.json`. Detailed observations are in `staleness_reference_metrics.csv` and `next_step_counterfactual_metrics.csv`.

## Interpretation

The production selector, cache policy, schedule and absolute token positions were not changed. FA2 was semantically integrated within the tested numerical bounds, but its fragmented sparse dispatch was much slower in this runtime. Backend correctness is not evidence of acceleration.
