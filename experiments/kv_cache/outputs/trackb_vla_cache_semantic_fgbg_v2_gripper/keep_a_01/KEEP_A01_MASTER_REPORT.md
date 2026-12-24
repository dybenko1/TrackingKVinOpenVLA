# KEEP-A-01 — Persistence-Prioritized Visual KV Memory

## Scope and implementation

V2-E3-Gripper is the frozen control. KEEP-A1 (S=1) and KEEP-A3 (S=3) only reorder eligible background KV-reuse candidates. E3 scores, gripper protection, layer-15 task relevance, candidate population, adaptive schedule, integer budget, cache lifecycle, model and action decoding remain inherited. Selection is persistent streak descending, row-major for ties; nonqualified candidates retain the V2 order.

The benchmark uses 12 deterministically selected tasks (three per suite) and three states each. V2 is historical; only 72 KEEP-A episodes were newly run.

## Results

| Configuration | Success | Mean reusable visual tokens/decision | K/V row omission | Mean policy latency (ms) |
|---|---:|---:|---:|---:|
| V2 | 29/36 (80.6%) | 115.0 | 33.6% | 993.2 |
| KEEP-A1 | 25/36 (69.4%) | 116.0 | 33.9% | 987.9 |
| KEEP-A3 | 29/36 (80.6%) | 116.1 | 34.0% | 942.3 |

Paired success differences: KEEP-A1: -11.1% success risk difference (task-cluster bootstrap 95% [-19.4%, +0.0%]); KEEP-A3: +0.0% success risk difference (task-cluster bootstrap 95% [-11.1%, +13.9%]). These intervals resample tasks within suite and retain all three states per task; they are descriptive, not formal noninferiority claims.

## Hypothesis assessment

- **H1, persistence improves K/V reliability:** compare sparse independent-reference relative K/V errors in `kv_reliability_summary.csv` and `kv_error_by_persistence.csv`. Means (source-age pooled only where age cells exist): `{"KEEP-A1/incoming_key_relative_l2": 0.1792408603308315, "KEEP-A1/incoming_value_relative_l2": 0.42648683246312385, "KEEP-A1/outgoing_key_relative_l2": 0.24862271494505533, "KEEP-A1/outgoing_value_relative_l2": 0.6642021580920855, "KEEP-A3/incoming_key_relative_l2": 0.17910718814783227, "KEEP-A3/incoming_value_relative_l2": 0.42617271339817026, "KEEP-A3/outgoing_key_relative_l2": 0.24587693678955724, "KEEP-A3/outgoing_value_relative_l2": 0.6590713948214053, "V2/incoming_key_relative_l2": 0.18257451467766747, "V2/incoming_value_relative_l2": 0.4330561745640179, "V2/outgoing_key_relative_l2": 0.2602739456937967, "V2/outgoing_value_relative_l2": 0.68649215564989}`. This evidence is limited to sampled reference events and does not prove persistence is a reliable proxy for every token.
- **H2, computational parity:** supported at the validated boundary arithmetic and per-decision mask geometry level. Per-layer rows and candidate populations remain separately recorded.
- **H3, S=3 conservatism:** evaluate age-stratified errors and reuse counts; any reduction in K/V error must be weighed against candidate/reuse coverage.
- **H4, success preservation:** KEEP-A1 paired risk difference -11.1%; KEEP-A3 paired risk difference +0.0%. The −5 pp reference margin is descriptive only.
- **H5, practical efficiency:** measured full policy-call latency is reported separately from row omission. No latency improvement is claimed from projection counts alone.

## Limits

Only 36 scenario identities per arm were evaluated. Tasks are clustered (three per suite); historical trajectories are not identical after action divergence. K/V error and action comparison are available only where an independent reference sample exists; action rows are matched only for identical saved RGB and robot-state inputs. This is a regression benchmark, not broad LIBERO generalization.

## Detailed artifacts

See `CLOSED_LOOP_SUCCESS_REPORT.md`, `PERSISTENCE_SELECTION_ANALYSIS.md`, `KV_RELIABILITY_REPORT.md`, `LATENCY_REPORT.md`, `per_suite_summary.csv`, `per_task_summary.csv`, `paired_success_analysis.csv`, `per_layer_reuse_metrics.csv`, `kv_error_by_persistence.csv`, `action_deviation_summary.csv`, `matched_action_analysis.csv`, `validation_decision_ledger.csv`, and `figures/`. Raw per-step arrays remain local and are indexed by checksums in `ARTIFACT_MANIFEST.json`.
