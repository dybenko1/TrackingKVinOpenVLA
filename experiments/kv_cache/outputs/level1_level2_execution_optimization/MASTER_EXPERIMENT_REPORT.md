# OpenVLA — In-Place K/V, Hidden-State Skipping and Temporal Execution

## Completion status

All four phases completed their required evaluation gates. The benchmark uses the established nine LIBERO Spatial task/state scenarios and is a regression study, not a blind generalization test.

## Phase A — Numerical precision

See [Phase A report](A_precision_followup/PRECISION_FOLLOWUP_REPORT.md). The report separates same-observation numerical agreement from aged-cache diagnostics and does not select a runtime based only on latency.

## Phase B — True in-place Level 1

See [Phase B report](B_level1_true_inplace/LEVEL1_EXECUTION_REPORT.md). Four arms were evaluated on all 36 episodes.

## Phase C — Hidden-state skipping

See [Phase C report](C_level2_hidden_state_skipping/LEVEL2_HIDDEN_STATE_SKIPPING_REPORT.md). C1 and C2 each completed the nine-scenario matrix after passing the live rectangular-attention smoke.

## Phase D — Temporal-aware execution

See [Phase D report](D_temporal_adaptive_execution/TEMPORAL_ADAPTIVE_EXECUTION_REPORT.md). Selection is explicitly regression-calibrated; any candidate rollouts were gated by source-specific offline evidence.

## Unified results

| Configuration | Success | Mean steps | Actual K/V reuse | Hidden-state query reduction | Prefill latency | Mean full-policy latency | P95 episode-mean latency | Peak GPU memory | Interpretation source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B0_Fresh | 8/9 | 127.8 | 0.00% | 0.00% | — | 853.2 ms | 853.5 ms | 1.63624e+10 bytes | contemporary Phase B closed-loop |
| B1_S1_reference | 9/9 | 115.7 | 49.48% | 0.00% | — | 990.0 ms | 995.5 ms | 1.60749e+10 bytes | contemporary Phase B closed-loop |
| B2_S1_P4_O1O2O3 | 8/9 | 125.8 | 49.26% | 0.00% | — | 880.8 ms | 887.6 ms | 1.63657e+10 bytes | contemporary Phase B closed-loop |
| B3_S1_true_inplace | 8/9 | 125.8 | 49.32% | 0.00% | — | 968.8 ms | 976.0 ms | 1.57508e+10 bytes | contemporary Phase B closed-loop |
| C1_cutoff6 | 7/9 | 146.0 | 49.13% | 35.62% | — | 972.6 ms | 1,156.4 ms | 1.57311e+10 bytes | contemporary Phase C closed-loop; scenario trajectories diverge |
| C2_progressive | 8/9 | 141.8 | 49.35% | 33.04% | — | 958.5 ms | 1,074.9 ms | 1.57284e+10 bytes | contemporary Phase C closed-loop; scenario trajectories diverge |
| D1_alpha_0.75 | 7/9 | 140.0 | 49.65% | — | — | 966.1 ms | — | — bytes | Phase D regression matrix; separate trajectory, selected on tasks 4/5 diagnostics |
| D2_combined | 8/9 | 141.4 | 49.23% | — | — | 1,006.0 ms | — | — bytes | Phase D regression matrix; separate trajectory, selected on tasks 4/5 diagnostics |

Latency compares separate run arms under the same Jetson/container, model and evaluation settings, but closed-loop paths can diverge. A matched end-to-end speedup is claimed only if the contemporaneous paired timing evidence supports it. Projection rows skipped, FLOP estimates and measured latency remain distinct.

## Reproduction and provenance

Frozen configuration, source hashes, phase summaries and compact tables are stored in this directory. Per-decision logs, simulator trajectories, feature caches and model checkpoints remain in local cache storage and are not published.
