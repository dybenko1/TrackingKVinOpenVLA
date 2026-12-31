# HTA-01 comparative latency report

Complete policy-call latency is the primary measured latency. Paired comparison uses the 36 matched task/state scenarios, averaging decisions within each scenario before calculating the treatment-minus-control difference. The task-cluster bootstrap resamples task identities within each suite and retains all three states per selected task.

| Quantity | HTA-Control | HTA-N2 | Difference / interpretation |
|---|---:|---:|---|
| Episodes successful | 29/36 (80.6%) | 26/36 (72.2%) | −8.3 percentage points |
| Equal-scenario-weighted policy call mean | 1120.7 ms | 1690.5 ms | +569.8 ms paired mean; 95% task-cluster bootstrap CI +471.2 to +655.5 ms |
| Mean reusable visual tokens per decision | 115.02 / 256 | 116.15 / 256 | +1.13 tokens, about +0.44 percentage points reuse |
| Mean omitted K/V projection rows | 33.59% | 33.88% | +0.29 percentage points, no corresponding speedup |
| Paired scenario outcomes | — | 3 wins, 6 losses, 27 ties | Treatment did not preserve outcomes uniformly |

The bootstrap interval for success-rate difference was [−22.2, +8.3] percentage points. It includes zero and is too wide to establish either a difference or practical equivalence.

## HTA-N2 decision backend breakdown

| Backend | Decisions | Mean call | Median | P95 | Mean prefill | Mean decode | FA2 attention calls per decision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Manual | 3,920 | 991.6 ms | 946.9 ms | 1153.4 ms | 212.8 ms | 651.5 ms | 0 |
| FlashAttention 2 | 3,906 | 2335.7 ms | 2167.7 ms | 2285.6 ms | 1238.4 ms | 977.0 ms | 1300.9 |

The FA2 treatment calls were about 2.35× the mean manual calls under this sparse-position implementation. Grouping causal query runs while supplying each run's required K/V prefix preserved semantics but incurred substantial launch and prefix-processing overhead. This identifies the implementation bottleneck; it does not imply FA2 is generally slower.

Episode wall time includes cloned-cache diagnostic reference replays and is not a production latency measure. Projection-row omission and token reuse are also not latency savings by themselves. Measurements are specific to the pinned Jetson Orin/container/runtime.
