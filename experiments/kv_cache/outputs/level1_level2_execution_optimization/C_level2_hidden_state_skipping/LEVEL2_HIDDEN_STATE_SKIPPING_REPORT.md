# Phase C — Level 2 Hidden-State Skipping

## Validation

The live C0/C1/C2 six-decision CUDA smoke status was `passed`. It checks zero-removal parity, action-token shape/range, in-place cache transactions and progressive boundaries. See `validation/rectangular_attention_validation.json` for per-schedule details.

## Closed-loop results

C1 and C2 each completed nine scenarios. Means give equal weight to task/state scenarios.

| Schedule | Success | Mean steps | Reuse all decisions | Hidden query reduction | Estimated total matmul FLOPs saved vs Fresh | Mean policy latency | K rows skipped | V rows skipped | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| C1_cutoff6 | 7/9 | 146.0 | 49.13% | 35.62% | 36.97% | 972.6 ms | 5,262,048 | 5,262,048 | task4/state1;task5/state1 |
| C2_progressive | 8/9 | 141.8 | 49.35% | 33.04% | 34.85% | 958.5 ms | 5,145,888 | 5,145,888 | task5/state2 |

## Interpretation

Hidden-state row reduction changes the computation and is not mathematically required to reproduce S1 actions for nonzero removal. The C0 zero-removal control is the implementation parity check. FLOP estimates use recorded active Q rows, full K/V context, and actual projection widths; measured policy latency remains the deployment metric.

## Artifacts

- `hidden_state_schedule_comparison.csv` — per-scenario outcomes.
- `layerwise_compute_metrics.csv` — estimates from actual recorded row shapes.
- `layerwise_active_rows.csv` — layer-by-layer execution counts.
- `figures/layerwise_active_queries.png` — active hidden rows by layer.
- `figures/layerwise_matmul_reduction.png` — estimated layerwise matmul reduction from actual tensor row counts.
- `episodes/` — detailed local trajectories.
