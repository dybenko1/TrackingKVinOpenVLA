# E3 Global BG-streak-5 — Pure Semantic Threshold Sweep

**Status: COMPLETE** — four thresholds × nine LIBERO Spatial scenarios (36 episodes). Task relevance and gripper protection were disabled; no model was trained and the policy/cache methodology was not otherwise changed.

## Executive result

| Threshold | Success with TR | Success without TR | Reuse with TR | Reuse without TR | Reuse gain | Latency Δ (ms) | recovered / lost |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.430 | 7/9 | 7/9 | 35.1% | 40.0% | +4.9 pp | +3.9 | 1 / 1 |
| 0.450 | 7/9 | 7/9 | 49.7% | 54.0% | +4.3 pp | -2.4 | 1 / 1 |
| 0.475 | 6/9 | 5/9 | 55.0% | 61.2% | +6.2 pp | +0.6 | 2 / 3 |
| 0.500 | 8/9 | 5/9 | 62.2% | 68.4% | +6.2 pp | +13.2 | 0 / 3 |

The table is paired by task/state, but the runs have separate closed-loop trajectories. Historical task-relevance runs are not contemporaneous controls. Latency differences are descriptive, not a controlled speedup claim. Projection row omissions alone do not establish acceleration.

## Protocol and validation

- Checkpoints: pinned E3 Expanded epoch-26 block-24/projection checkpoint, frozen CLIP text tower, and original OpenVLA LIBERO Spatial policy.
- Four external probability thresholds: 0.430, 0.450, 0.475, 0.500. The scoring function and semantic query manifest are unchanged.
- Foreground: maximum existing query score `sigmoid(cosine) >= threshold`. Pure-semantic refresh: `FG OR BG-streak-due`; every background patch refreshes after five consecutive BG observations. No attention map is extracted or ranked. No gripper-specific protection exists.
- R5-derived rolling per-token cache, full Q computation, actual K/V projection skipping, same mask across 32 layers, initial full refresh, task/state matrix, seed 7, 10 settling actions, horizon 220.
- CUDA smoke: six decisions at 0.430 passed. Attention-protected count was zero on all six decisions; K/V projection-row omissions matched; initial action-token IDs exactly matched the saved task4/state0 task-relevance run. Finalization additionally checks initial action-token parity for all 36 threshold/scenario cells; see `initial_action_parity.csv`.
- Existing bounded dense-reference validation was checked and linked in preflight. Runtime selection and cache assembly use the existing implementation with attention diagnostics disabled.

## Per-threshold summary

| Threshold | Success with TR | Success without TR | Reuse with TR | Reuse without TR | Reuse gain | Latency Δ (ms) | recovered / lost |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.430 | 7/9 | 7/9 | 35.1% | 40.0% | +4.9 pp | +3.9 | 1 / 1 |
| 0.450 | 7/9 | 7/9 | 49.7% | 54.0% | +4.3 pp | -2.4 | 1 / 1 |
| 0.475 | 6/9 | 5/9 | 55.0% | 61.2% | +6.2 pp | +0.6 | 2 / 3 |
| 0.500 | 8/9 | 5/9 | 62.2% | 68.4% | +6.2 pp | +13.2 | 0 / 3 |


### Semantic classification and projection work

| Threshold | Mean semantic FG patches | Mean FG coverage | Mean BG coverage | Mean BG-streak refresh patches | K rows skipped | V rows skipped |
|---:|---:|---:|---:|---:|---:|---:|
| 0.430 | 128.7/256 | 50.3% | 49.7% | 23.8 | 4,244,192 | 4,244,192 |
| 0.450 | 86.6/256 | 33.8% | 66.2% | 32.4 | 5,496,736 | 5,496,736 |
| 0.475 | 60.9/256 | 23.8% | 76.2% | 37.6 | 7,780,000 | 7,780,000 |
| 0.500 | 38.5/256 | 15.1% | 84.9% | 41.9 | 8,384,192 | 8,384,192 |

## Paired scenario results

| τ | Task/state | With TR | Pure semantic | Outcome | Reuse TR | Reuse pure | Δ reuse (pp) | Δ steps | Δ latency (ms) |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| 0.430 | 4/0 | failure | success | recovered | 33.9% | 34.3% | +0.5 | -87 | -23.9 |
| 0.430 | 4/1 | failure | failure | same | 35.2% | 41.3% | +6.1 | +0 | +8.7 |
| 0.430 | 4/2 | success | success | same | 35.0% | 37.5% | +2.5 | +3 | +9.8 |
| 0.430 | 5/0 | success | success | same | 41.2% | 46.1% | +4.9 | +0 | +11.2 |
| 0.430 | 5/1 | success | failure | lost | 40.1% | 41.5% | +1.4 | +118 | +35.7 |
| 0.430 | 5/2 | success | success | same | 38.4% | 41.6% | +3.2 | -13 | +3.1 |
| 0.430 | 7/0 | success | success | same | 35.4% | 42.1% | +6.7 | +40 | +16.9 |
| 0.430 | 7/1 | success | success | same | 35.2% | 40.7% | +5.5 | -3 | +28.4 |
| 0.430 | 7/2 | success | success | same | 28.3% | 35.0% | +6.7 | -54 | -9.3 |
| 0.450 | 4/0 | success | success | same | 50.3% | 55.7% | +5.4 | -1 | +7.9 |
| 0.450 | 4/1 | failure | failure | same | 50.0% | 53.3% | +3.4 | +0 | +13.4 |
| 0.450 | 4/2 | success | success | same | 50.7% | 56.0% | +5.3 | +3 | +8.4 |
| 0.450 | 5/0 | failure | success | recovered | 54.4% | 59.7% | +5.3 | -117 | -21.8 |
| 0.450 | 5/1 | success | success | same | 52.7% | 58.8% | +6.1 | -2 | +7.7 |
| 0.450 | 5/2 | success | success | same | 53.2% | 58.5% | +5.3 | +3 | +10.3 |
| 0.450 | 7/0 | success | failure | lost | 43.5% | 46.8% | +3.2 | +123 | +33.3 |
| 0.450 | 7/1 | success | success | same | 45.0% | 49.1% | +4.1 | +6 | -43.4 |
| 0.450 | 7/2 | success | success | same | 44.0% | 47.8% | +3.8 | +6 | -5.8 |
| 0.475 | 4/0 | failure | success | recovered | 55.0% | 64.2% | +9.2 | -82 | -63.1 |
| 0.475 | 4/1 | success | failure | lost | 57.2% | 61.9% | +4.7 | +86 | +23.7 |
| 0.475 | 4/2 | failure | success | recovered | 56.1% | 63.3% | +7.2 | -84 | -25.6 |
| 0.475 | 5/0 | success | failure | lost | 59.3% | 65.2% | +5.9 | +112 | +83.5 |
| 0.475 | 5/1 | success | failure | lost | 59.1% | 65.1% | +5.9 | +120 | +56.1 |
| 0.475 | 5/2 | success | success | same | 58.5% | 65.1% | +6.6 | +1 | +9.6 |
| 0.475 | 7/0 | success | success | same | 51.6% | 53.3% | +1.7 | +84 | -50.2 |
| 0.475 | 7/1 | success | success | same | 52.1% | 58.4% | +6.3 | +14 | +8.7 |
| 0.475 | 7/2 | failure | failure | same | 50.0% | 54.7% | +4.6 | +0 | +17.1 |
| 0.500 | 4/0 | success | failure | lost | 62.1% | 64.8% | +2.7 | +97 | +30.2 |
| 0.500 | 4/1 | failure | failure | same | 60.8% | 64.9% | +4.1 | +0 | +9.0 |
| 0.500 | 4/2 | success | failure | lost | 62.0% | 68.6% | +6.6 | +48 | +18.7 |
| 0.500 | 5/0 | success | failure | lost | 64.0% | 69.7% | +5.7 | +116 | +35.5 |
| 0.500 | 5/1 | success | success | same | 63.4% | 70.6% | +7.2 | +51 | +29.1 |
| 0.500 | 5/2 | success | success | same | 63.1% | 70.5% | +7.4 | +18 | +58.0 |
| 0.500 | 7/0 | success | success | same | 62.5% | 68.5% | +6.0 | -95 | -15.1 |
| 0.500 | 7/1 | success | success | same | 62.2% | 69.1% | +7.0 | +11 | -20.8 |
| 0.500 | 7/2 | success | success | same | 61.9% | 68.8% | +6.9 | +0 | +4.6 |


## Figures

![Success versus threshold](figures/success_vs_threshold.png)

![Effective reuse versus threshold](figures/reuse_vs_threshold.png)

![Success versus effective reuse](figures/success_vs_reuse.png)

![Latency versus effective reuse](figures/latency_vs_reuse.png)

![Per-scenario success](figures/scenario_success_comparison.png)
## Findings and caveats

The best observed pure-semantic configuration under the predeclared ordering (success, then actual reuse, then latency) was **0.450**: 7/9 successes and 54.0% effective reuse. This is only the best among nine regression scenarios, not evidence of generalization.

The core question is whether task-relevance protection is useful. Use the paired table to inspect recovered/lost task-state outcomes and measured reuse differences; do not infer that removing attention caused an individual success/failure without controlled action-level interventions. Lower thresholds can change both semantic foreground and later BG-streak schedules, so observed reuse gains are measured from actual decisions rather than computed as the prior attention percentage.

Latency: pure-semantic overall mean 1542.42 ms, median 1537.22 ms, P95 1617.14 ms; initial full-refresh mean 1477.24 ms; selective-decision mean 1542.84 ms. The prior runs were measured separately under the same configured runtime, so latency deltas are indicative only. Attention sidecar/ranking overhead in this primary path is zero by design; normal OpenVLA self-attention remains enabled.

No oracle role metric is reported here: the recent audit found unresolved orientation/crop alignment for those optional labels. The primary closed-loop experiment does not depend on those labels. Per-decision RGB, simulator state, semantic scores/masks, streaks, fresh/reuse masks, source steps, generated tokens, policy/environment actions and SHA-256 values are stored under `diagnostic_records/` locally; large arrays are intentionally not included in the compact publication.

This is the established nine-cell regression benchmark, not an independent holdout. No specific reused patch is claimed to cause a failure.

## Reproduction

```bash
python experiments/kv_cache/experiments/e3_global_hybrid_r5/pure_semantic_sweep.py
```

To resume safely, rerun the same command. Completed threshold summaries with matching fingerprints are retained; incomplete scenarios resume from their validated scenario outputs.
