# Phase D — Temporal-Aware Refresh and Layer Ordering

## Source-specific replay

Replayed the saved S1 arm on 9 task/state trajectories and 1041 saved observations. Saved action tokens matched in 1041/1041 observations; attention-selection masks matched in 1032/1032 selective decisions. No simulator actions were applied.

The older P2 K/V error CSV was audited and excluded as an S1 source: its target frames align to a different cache arm. D recomputed source-specific errors from S1. Full details are in `legacy_kv_error_provenance_audit.json` and `S1_source_aligned_kv_token_errors.csv`.

## D1 budget-matched relevance/drift ranking

Development evidence uses tasks 4 and 5 only; task 7 is excluded from selection. These established scenarios were previously examined, so this is regression calibration, not independent validation.

| Alpha | Decisions | Mean optional refresh budget | Mean reuse | Dev error mass captured | Remaining sampled temporal K/V error |
|---:|---:|---:|---:|---:|---:|
## Execution recovery

The orchestration wrapper recorded a resumable failure during offline summary aggregation. The source-aligned replay was preserved; None-safe aggregation was corrected and offline analysis was rerun from the saved replay artifacts. Candidate smoke tests and scenario matrices then completed. The original wrapper status is retained in phase_d_pipeline_status.json for provenance.

| 1.0 | 680 | 39.12 | 49.80% | 0.00% | 0.165755 |
| 0.75 | 680 | 39.12 | 49.80% | 14.72% | 0.155423 |
| 0.5 | 680 | 39.12 | 49.80% | 37.63% | 0.130231 |
| 0.25 | 680 | 39.12 | 49.80% | 48.24% | 0.115564 |
| 0.0 | 680 | 39.12 | 49.80% | 50.35% | 0.114519 |

## D2 layer removal ordering

At each fixed C2 boundary, nested removal orderings have the same removal budget. Lower temporal K/V error among tokens removed at the first boundary means lower measured drift among rows omitted earlier; it does not establish lower action error.

| Ordering | Boundary | Cumulative removed | Mean removed temporal K/V error | Mean remaining error | Top-decile error recall |
|---|---:|---:|---:|---:|---:|
| attention_only | 2 | 25.00% | 0.124867 | 0.166913 | 13.52% |
| attention_only | 6 | 50.00% | 0.137377 | 0.175464 | 32.63% |
| attention_only | 9 | 75.00% | 0.146986 | 0.184726 | 60.35% |
| attention_only | 11 | 100.00% | 0.156383 | — | 100.00% |
| drift_only | 2 | 25.00% | 0.0957315 | 0.176664 | 0.52% |
| drift_only | 6 | 50.00% | 0.109308 | 0.204625 | 2.01% |
| drift_only | 9 | 75.00% | 0.124058 | 0.25468 | 7.01% |
| drift_only | 11 | 100.00% | 0.156383 | — | 100.00% |
| combined | 2 | 25.00% | 0.0900084 | 0.17864 | 0.00% |
| combined | 6 | 50.00% | 0.108631 | 0.205166 | 1.58% |
| combined | 9 | 75.00% | 0.128751 | 0.240113 | 23.78% |
| combined | 11 | 100.00% | 0.156383 | — | 100.00% |

## Candidate decision

D1: `run_one_D1_candidate` (selected alpha `0.75`).

D2: `run_one_D2_candidate` (selected ordering `combined`).

Candidate gate values and per-scenario evidence are in `candidate_selection.json`. At most one candidate per mechanism proceeds to a six-step CUDA smoke and then the nine-scenario regression matrix.

## Limitations

The saved trajectories and task 4/5 development signals were previously examined. The analysis is regression-calibrated. Temporal K/V error is not action error, and neither attention nor drift establishes causality. No new threshold or model-weight changes were made.

## Artifacts

- `S1_source_aligned_kv_token_errors.csv` — recomputed S1-specific sampled errors.
- `refresh_priority_ablation.csv` and `layer_ordering_ablation.csv` — detailed offline comparisons.
- `candidate_selection.json` and `candidate_outcomes.json` — frozen candidate gate and any live results.
