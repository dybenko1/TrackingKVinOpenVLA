# Phase A — Numerical Precision Follow-up

## Design

Four predeclared execution modes were compared on the same 36 saved observations. Each observation/mode was measured three times in randomized order after one excluded warm-up call. This is a bounded numerical and latency follow-up, not a new closed-loop policy benchmark.

## Results

| Mode | Mean selective latency | Paired Δ vs fresh (95% scenario CI) | Per-decision exact action agreement | Logit MAE | First-token JS |
|---|---:|---:|---:|---:|---:|
| A0_bf16_native | 1,503.7 ms | 103.5 ms ([97.5, 109.4]) | 75.00% | 0.07519 | 0.00195 |
| A1_fp32_runtime_conversion | 1,661.9 ms | 261.7 ms ([237.9, 274.3]) | 72.22% | 0.13385 | 0.00195 |
| A2_no_reduced_bf16_reduction | 1,501.5 ms | 101.4 ms ([96.2, 105.3]) | 66.67% | 0.12834 | 0.00267 |
| A3_bucketed_padded | 1,508.4 ms | 108.2 ms ([102.5, 112.6]) | 72.22% | 0.07822 | 0.00161 |

The paired latency difference is selective execution minus the contemporaneous fresh-source call on each saved input. A negative value means faster for that observation. The interval resamples nine task/state clusters, not individual repeats.

## Aged-cache cases

The saved aged-cache diagnostic contains 32 mode-case rows across 8 previously divergent observations. These are reported separately from same-observation measurements.

| Mode | Cases | Mean source age | Exact action agreement | Logit MAE | First-token JS | Selective latency | Δ vs fresh |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0_bf16_native | 8 | 2.09082 | 0.00% | 1.46403 | 0.145712 | 1,498.3 ms | 97.2 ms |
| A1_fp32_runtime_conversion | 8 | 2.09082 | 0.00% | 1.5072 | 0.154643 | 1,642.7 ms | 241.6 ms |
| A2_no_reduced_bf16_reduction | 8 | 2.09082 | 0.00% | 1.48678 | 0.149069 | 1,525.1 ms | 124.0 ms |
| A3_bucketed_padded | 8 | 2.09082 | 0.00% | 1.46302 | 0.149151 | 1,502.8 ms | 101.7 ms |

These aged-cache measurements preserve their source-step maps and compare selective inference against Fresh on the same target observations. They diagnose drift/numerical divergence; they do not estimate general task-level accuracy.

## Decision

No precision mode is selected from latency alone. BF16 remains the policy runtime reference unless the measured accuracy/runtime trade-off supports a change. This experiment does not modify model weights.

## Artifacts

- `repeated_latency_recheck.csv` — raw repeated measurements.
- `phase_a_repeated_latency_summary.csv` — per-mode repeated-measurement summary.
- `aged_cache_divergent_cases.csv` — raw aged-cache cases.
- `aged_cache_summary.csv` — compact aged-cache summary by precision mode.
- `preflight_validation.json` — source and shape checks.
