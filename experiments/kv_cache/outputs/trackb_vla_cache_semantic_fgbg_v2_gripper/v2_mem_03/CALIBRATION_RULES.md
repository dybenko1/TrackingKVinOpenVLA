# MEM-03A calibration rule (frozen before result inspection)

Primary candidates use eligible-background streak. Compute calibration task-equal static coverage (static eligible patches divided by 256 decisions), next-decision eligibility loss among known next selectors, and next-decision feature-change frequency with frozen diagnostic threshold. Among candidates with both eligibility loss <= 2% and feature-change frequency <= 5%, select the smallest streak whose coverage is within one percentage point of the highest feasible coverage. If no candidate meets both limits, do not select a unique threshold; report Pareto alternatives. These guardrails are engineering choices, not validated safety limits. Do not revise after viewing assessment. Report semantic streak separately and all objectives, including early-layer opportunities.

## Frozen rules for the remaining workstreams

These rules were added after baseline reconstruction and before generating/inspecting partition-level B, C or D result summaries. Assessment results are descriptive only and cannot retune these choices.

### MEM-03B granularity

Report the complete calibration Pareto surface over management-unit count, fully static coverage, group-trigger frequency and stable-member invalidation. Recommend a coarser unit only if it is Pareto-superior to individual-patch management on the measured logical metrics. If all coarser options trade fewer units for more collateral invalidation, retain 1×1 for the first implementation; physical allocation and GPU speed are unmeasured.

### MEM-03C early-layer admission

Preserve exact V2 per-layer budgets in KEEP-A and validate nested row sets in KEEP-B. Among B values 0/25/50/75/100, select the largest calibration value whose episode-equal P95 source-relative feature drift for retained rows is no greater than KEEP-A's corresponding P95 and whose exact structural invariants pass. This is a conservative diagnostic screening rule, not proof of K/V safety; report all alternatives and do not claim latency or success. If none above zero qualifies, select B=0 (KEEP-A).

### MEM-03D statistics recycling

Require exact N=1 reproduction on every reconstructable selective decision first. Then, among N>1, select the largest calibration interval only if the interval has zero missed eligible current-relevance patches on every reconstructable calibration decision and all schedule/causality checks pass. This intentionally strict no-exposure rule supports a conservative KEEP-C starting point; it does not establish attention-runtime savings. Otherwise retain N=1 and report longer intervals as exposure trade-offs. Report schedule-only, relevance-only and combined results separately.

No assessment outcomes may be used to alter these rules. These rules do not make historical frozen-input counterfactuals equivalent to deployed behavior.
