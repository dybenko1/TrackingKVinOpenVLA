# Phase B — Level 1 True In-Place K/V Cache

## Experimental matrix

Each of four arms completed all nine established LIBERO Spatial regression scenarios (tasks 4/5/7 × states 0/1/2, seed 7, 10 settling actions, horizon 220). Means below give equal weight to each scenario.

| Arm | Success | Mean steps | Actual reuse, all decisions | Reuse, selective decisions | Mean policy latency | K rows skipped | V rows skipped | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| B0_Fresh | 8/9 | 127.8 | 0.00% | 0.00% | 853.2 ms | 0 | 0 | task7/state2 |
| B1_S1_reference | 9/9 | 115.7 | 49.48% | 49.92% | 990.0 ms | 4,210,240 | 4,210,240 | None |
| B2_S1_P4_O1O2O3 | 8/9 | 125.8 | 49.26% | 49.68% | 880.8 ms | 4,520,288 | 4,520,288 | task7/state2 |
| B3_S1_true_inplace | 8/9 | 125.8 | 49.32% | 49.75% | 968.8 ms | 4,530,464 | 4,530,464 | task7/state2 |

## Scenario-matched latency against Fresh

Pairing is by task/state label, not identical observations: closed-loop trajectories can diverge. Treat this as a regression comparison rather than a controlled paired-observation timing test.

| Arm | Scenario pairs | Mean scenario latency Δ vs Fresh | Scenarios faster than Fresh |
|---|---:|---:|---:|
| B1_S1_reference | 9 | 136.9 ms | 0/9 |
| B2_S1_P4_O1O2O3 | 9 | 27.7 ms | 0/9 |
| B3_S1_true_inplace | 9 | 115.6 ms | 0/9 |

## Interpretation

True in-place updates were evaluated in live closed-loop episodes with the existing S1 selector and projection-row monitors. This is stronger evidence than replaying fixed masks, but arms can diverge after actions; these are scenario-matched regression outcomes, not identical trajectories.

B3 eliminated measured full-cache capture copy bytes, but its equal-scenario mean policy latency remained above Fresh. Removing cache copies did not demonstrate net inference acceleration. Actual K/V projection-row skipping is a computation count, not itself a speedup claim. Component timings are not additive to end-to-end latency.

## Validation and artifacts

- `preflight_validation.json` — selector/checkpoint/spatial gates.
- `live_smoke_validation.json` — six-step CUDA cache ownership and action-parity smoke.
- `cache_ownership_validation.json` and `rolling_cache_provenance_validation.json` — derived structural checks over the live smoke and all B3 records.
- `paired_latency_benchmark.csv` — same task/state means; trajectories may diverge.
- `memory_comparison.csv` and `runtime_component_profile.csv` — measured episode memory and instrumented decision-component timings.
- `closed_loop_results.csv` — all 36 episode summaries.
- `episodes/` — local episode-level records; large diagnostic data remain local.
