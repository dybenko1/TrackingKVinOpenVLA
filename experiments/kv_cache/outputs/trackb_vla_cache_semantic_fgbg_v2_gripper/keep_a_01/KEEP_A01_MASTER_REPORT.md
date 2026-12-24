# KEEP-A-01 — Persistence-Prioritized Visual KV Memory

## Scope and implementation

V2-E3-Gripper is the frozen control. KEEP-A1 (S=1) and KEEP-A3 (S=3) reorder eligible background KV-reuse candidates. E3 scores, gripper protection, layer-15 task relevance, candidate population, adaptive scheduling code, cache lifecycle, model and action decoding are inherited. The strict matched-input audit found that realized layer budgets changed when the adaptive schedule responded to changed cache contents. Selection is persistent streak descending, row-major for ties; nonqualified candidates retain the V2 order.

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
- **H2, computational parity:** internal selector arithmetic and observed masks passed, while strict per-layer budget equality against V2 failed on identical saved inputs. See the final matched-input audit below.
- **H3, S=3 conservatism:** KEEP-A3 matched V2's total successes and slightly increased measured reuse. The realized layer budgets changed, so these outcomes do not isolate the persistence selector under a fixed budget.
- **H4, success preservation:** KEEP-A1 paired risk difference -11.1%; KEEP-A3 paired risk difference +0.0%. The −5 pp reference margin is descriptive only.
- **H5, practical efficiency:** measured full policy-call latency is reported separately from row omission. No latency improvement is claimed from projection counts alone.

## Limits

Only 36 scenario identities per arm were evaluated. Tasks are clustered (three per suite); historical trajectories are not identical after action divergence. K/V error and action comparison are available only where an independent reference sample exists; action rows are matched only for identical saved RGB and robot-state inputs. This is a regression benchmark, not broad LIBERO generalization.

## Detailed artifacts

See `CLOSED_LOOP_SUCCESS_REPORT.md`, `PERSISTENCE_SELECTION_ANALYSIS.md`, `KV_RELIABILITY_REPORT.md`, `LATENCY_REPORT.md`, `per_suite_summary.csv`, `per_task_summary.csv`, `paired_success_analysis.csv`, `per_layer_reuse_metrics.csv`, `kv_error_by_persistence.csv`, `action_deviation_summary.csv`, `matched_action_analysis.csv`, `validation_decision_ledger.csv`, and `figures/`. Raw per-step arrays remain local and are indexed by checksums in `ARTIFACT_MANIFEST.json`.


## Final interpretation and strict budget audit

The episode ledger contains 36 V2 references, 36 KEEP-A1 episodes and 36 KEEP-A3 episodes. The exact candidate population and each treatment's observed processed mask passed the internal per-decision selector arithmetic checks across 14,565 decisions.

The stricter comparison against V2 does not pass. Among decisions with identical saved RGB and robot state, KEEP-A1 had 3,518 changed per-layer K/V row counts across 12,352 layer cells (28.5%). KEEP-A3 had 3,182 changed counts across 12,992 cells (24.5%). The saved adaptive layer schedules also differ at those matched inputs. This means exact V2 compute-budget parity was not achieved. The intervention changed the cache content, and the inherited entropy-adaptive schedule then produced different layer budgets. Closed-loop and latency differences therefore cannot isolate candidate ordering under a fixed compute budget.

### Closed-loop and latency findings

V2 succeeded on 29/36 scenarios (80.6%). KEEP-A1 succeeded on 25/36 (69.4%), with 2 paired wins and 6 losses. KEEP-A3 succeeded on 29/36 (80.6%), with 5 wins and 5 losses. The task-cluster bootstrap interval for KEEP-A1's success difference was -19.4 to 0.0 percentage points. KEEP-A3's interval was -11.1 to +13.9 points. These are descriptive intervals from a small benchmark.

The measured K/V row reuse was 33.59% for V2, 33.86% for KEEP-A1 and 33.95% for KEEP-A3. Mean selector overhead was 16.22 ms for KEEP-A1 and 16.02 ms for KEEP-A3. Paired scenario mean policy-call latency was +28.3 ms for KEEP-A1 (task-cluster bootstrap 95% interval +3.3 to +56.4 ms) and -55.4 ms for KEEP-A3 (95% interval -59.5 to -51.6 ms). KEEP-A3 was faster in all 36 paired scenarios. Since layer budgets changed, these latency differences are measured outcomes, not a clean causal estimate of persistence ordering.

### KV reliability and action comparisons

For KEEP-A3's sparse reference samples, reused entries in the persistent-priority group had mean outgoing relative L2 errors of 0.247 for K and 0.663 for V. The eligible fallback group had 0.133 for K and 0.354 for V, with much smaller sample counts. This direction does not support the claim that the persistence group was more reliable. KEEP-A1 has no eligible fallback group because S=1 qualifies every eligible candidate, so its persistence effect cannot be separated from candidate eligibility. These measurements are sparse and descriptive.

There were 792 saved identical-input action comparisons across both treatments. KEEP-A1 matched action-token IDs in 350/386 observations (90.7%). KEEP-A3 matched them in 370/406 (91.1%). The historical V2 decision artifacts do not contain continuous action vectors, so per-dimension continuous action deltas are unavailable. The CSV records per-dimension token-ID deltas. In the separate fresh-reference samples, correlations between reused outgoing K/V error and maximum action deviation were small (Pearson r from 0.079 to 0.135 across the four configuration/metric pairs, 105 samples each). This does not establish that K/V error is harmless.

### Hypothesis decisions

- **H1, persistence improves K/V reliability, not supported.** Available KEEP-A3 group means are higher for the persistent-priority entries than for the eligible fallback entries. KEEP-A1 has no within-eligible fallback group.
- **H2, exact computational parity, failed.** The strict matched-input layer-row audit found the mismatches above, despite the internal selector-mask arithmetic checks passing.
- **H3, S=3 temporal conservatism, inconclusive.** KEEP-A3 retained the V2 success count and had slightly more measured reuse, but its changed layer schedules prevent attribution to persistence ordering alone.
- **H4, success preservation, mixed.** KEEP-A1 regressed by four successes. KEEP-A3 matched V2 overall with broad uncertainty and suite-level changes.
- **H5, practical efficiency, inconclusive.** KEEP-A3 had lower measured latency, while both selectors added about 16 ms. Because compute schedules differed, latency cannot be attributed to the ordering intervention under a fixed budget.

### Recommendation

Do not treat KEEP-A1 or KEEP-A3 as a validated fixed-budget parent for KEEP-B. Keep V2 as the supported parent until the adaptive schedule can be held to a matched budget trace and this control requirement is validated before any new closed-loop run. No KEEP-B run is launched by this analysis.
