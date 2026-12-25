# KEEP-B-01 — Early-Layer KV Reuse

## Executive summary

Contemporaneous closed-loop comparison of V2-E3-Gripper and KEEP-B50 on the frozen 36-scenario manifest, 72 new episodes total. The intervention changes only layer-2 reuse admission.

| Metric | V2 | KEEP-B50 | Difference |
|---|---:|---:|---:|
| Successful episodes | 29/36 | 31/36 | +2 |
| Success rate | 80.6% | 86.1% | +5.6% |
| Mean full policy call | 932.805 ms | 935.112 ms | 2.307 ms |
| P95 full policy call | 951.638 ms | 948.008 ms | -3.630 ms |
| Mean Llama prefill loop | 200.729 ms | 199.293 ms | -1.437 ms |
| K/V projection row omission | 33.6% | 35.1% | +1.5% |
| Reusable visual tokens/decision | 115.054 | 116.637 | 1.583 |

Paired task/state results: 5 KEEP-B50 wins, 3 losses, 28 ties. Scenario-weighted paired mean policy-call change is 1.453 ms (10,000 task-cluster bootstrap 95% CI [-2.241, 5.590] ms). This is a regression benchmark, not formal noninferiority or generalization evidence.

## Hypotheses

| ID | Finding | Assessment |
|---|---|---|
| H1 — more actual omitted rows | K/V omission change +1.51%; see layer table. | Supported |
| H2 — lower prefill latency | Paired prefill delta -1.062 ms, CI [-1.441, -0.576]. | Supported directionally |
| H3 — lower complete policy latency | Paired mean-call delta 1.453 ms, CI [-2.241, 5.590]. | Supported directionally |
| H4 — practically comparable success | Net difference +2/36; screen allowed at most one net loss. | Within screen |
| H5 — acceptable KV/action behavior | 209 bounded same-input references; see KV report. | Sampled evidence reported, not a safety guarantee |

Decision: **promising on this development benchmark**. Do not promote automatically. Independently evolving cache state can change later schedules and action trajectories.

## Exact R2 definition and treatment

Let C be the existing V2-ordered eligible candidates, n=|C|, and p the native layer-2 schedule. V2's target is |R2|=max(1,int(p*n)), and R2 is the prefix C[:|R2|]. KEEP-B50 takes floor(0.50*(n-|R2|)) candidates from the remaining ordered suffix. The expanded target is |R2| plus that count. Layers 0–1 and the V2 ordering remain unchanged. The selected set remains nested at subsequent pruning boundaries until the unchanged adaptive schedule catches up. Native and effective schedules, added IDs, and actual per-layer K/V row counts are recorded separately.

## Latency interpretation

Primary complete-call latency is the synchronized policy action call measured identically in both arms during real episodes. Llama prefill and subsequent decode timing are separate diagnostics. Same-input full-refresh references run outside that timed call but increase episode wall time, so `episode_wall_seconds_including_diagnostics` is not policy latency. Earlier MEM-03C row counts were counterfactual, not measured acceleration. Configured SDPA requests attention outputs and falls back to the pinned implementation's manual attention path in both arms.

## Figures

- [Success by suite](figures/success_by_suite.svg)
- [K projection row omission by layer](figures/k_projection_omission_by_layer.svg)
- [Mean policy call latency](figures/mean_policy_call_latency.svg)
- [Mean prefill latency](figures/mean_prefill_latency.svg)
- [Paired scenario latency delta](figures/paired_scenario_latency_delta.svg)
- Sampled K/V error by layer: `figures/k_relative_error_*.svg`, `figures/v_relative_error_*.svg`.

## Reproducibility

Scenario IDs are frozen in `scenario_manifest.json`; execution order is in `run_plan.json`. Runtime and source hashes are in `RUNTIME_MANIFEST.json`. The worker serially executes 24 task/arm clusters and resumes from complete episode JSON records. Large episode and NPZ artifacts remain local; `artifact_manifest.json` lists compact artifacts and local raw-artifact retrieval paths.
