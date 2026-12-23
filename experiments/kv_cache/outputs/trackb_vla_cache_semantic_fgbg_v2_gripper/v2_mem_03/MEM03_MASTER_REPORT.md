# V2-MEM-03 — Final offline memory characterization

## Executive finding

MEM-03 closes the standalone offline characterization phase over the existing V2 campaign. It identifies a conservative sequence of architectural candidates; it does not validate an implemented KEEP cache, prove KV safety, demonstrate policy noninferiority, or demonstrate end-to-end acceleration.

| Workstream | Frozen-input decision | Evidence |
|---|---|---|
| A — static/dynamic | S=1 selected by pre-frozen calibration rule; S=3/5 remain persistence/coverage alternatives | [`STATIC_DYNAMIC_CLASSIFICATION.md`](STATIC_DYNAMIC_CLASSIFICATION.md) |
| B — granularity | Individual 1×1 patch management for initial KEEP; no physical grouping benefit measured | [`MEMORY_GRANULARITY_REPORT.md`](MEMORY_GRANULARITY_REPORT.md) |
| C — early-layer reuse | KEEP-B admission B50 by frozen calibration P95 drift rule; all B values remain reported | [`EARLY_LAYER_REUSE_OPPORTUNITY.md`](EARLY_LAYER_REUSE_OPPORTUNITY.md) |
| D — relevance/schedule recycling | N=1 for initial KEEP-C; longer intervals expose missed relevance and do not prove latency benefit | [`RELEVANCE_ENTROPY_RECYCLING.md`](RELEVANCE_ENTROPY_RECYCLING.md) |

## Campaign, partition, and validation

The shared deterministic partition has 40 task identities and 200 episodes: 20 calibration and 20 assessment tasks, five per suite per partition. MEM-03C processed 200 episodes, 42376 policy decisions, and 296632 seven-policy rows. C invariants: baseline processed rows, KEEP-A budgets, B0 identity, nested reuse, mandatory protection, source ages/source steps, B100 admission, monotonic B, and valid step indices; total failures=0. Retained-row drift quantiles were separately replayed and checked against 296632 policy row vectors.

| Integrity check | Result |
|---|---|
| C row and selection invariants | PASS |
| C summary | PASS |
| Retained-row source-drift quantile replay | PASS |
| D schedule and N=1 reproduction | PASS; 627960 rows |
| B grouping coverage/invariants | PASS; 7,200 episode-threshold-group records |
| Focused CPU test suite | See `unit_test_results.json`; no model execution |

The full source-to-derived exact parity audit is recorded separately in `derived_exact_parity.json`; its result is included in `ANALYSIS_VALIDATION.json` before publication. The shared split is retrospective; assessment partitions were already part of V2 analysis and are not untouched final validation.

## Decision table

| Field | KEEP-A | KEEP-B | KEEP-C |
|---|---|---|---|
| Candidate configurations | S∈{1,2,3,5,10,20}; preserve V2 row counts | B∈{0,25,50,75,100}% of persistent eligible layer-2 remainder | N∈{1,2,3,5,10} for relevance, schedule, combined |
| Calibration evidence | Frozen criterion chooses S=1; S=3/5 trade coverage for persistence | Task-equal episode P95 source drift vs KEEP-A | N=1 exact reproduction; longer N increasingly misses current relevance |
| Assessment evidence | Shared retrospective partition, descriptive only | Reported separately; not used for selection | Direction agrees, but not untouched validation |
| Recommended configuration | S=1 diagnostic candidate | B50 provisional | N=1 |
| Remaining uncertainty | Behavior changes under deployed cache | Actual KV error/action/success and measured speed absent | Real attention/schedule overhead absent |
| Required next validation | Live paired cache/task evaluation | Independent K/V row parity, source tracking, paired task outcomes | Backend-compatible instrumentation and measured per-decision latency |

## Corrections and validity scope

The first MEM-03C writer placed the per-policy append outside the policy loop. That partial output is retained only as an implementation audit and is excluded from every reported estimate. The first resume attempt also keyed episodes by basename rather than `(suite, episode)`, so repeated names across suites inflated progress counters and omitted suite-specific identities. The final corrected ledger was repaired against the full manifest and exact 42,376 derived decision set; it contains one row for each decision-policy pair. Its invariant report, not stale progress JSON, is authoritative.

The source-to-derived parity audit compares all 17 required arrays, including exact dtype, shape, and values, for every source decision in all 200 episodes; derived NPZ checksums are recorded individually. The retained-row drift replay keys on `(suite, episode, step, policy)` and checks every saved per-layer omission vector before computing any episode quantile. It deduplicates repeated `(source step, token)` feature-distance calculations and carries exact layer-row multiplicities through NumPy-linear weighted percentiles. This suite-qualified key is necessary because identical episode basenames occur across suites. Earlier basename-colliding quantile output, if present, is not used.

The first generated C comparison table grouped repeated task numbers across LIBERO suites while the frozen selection used `(suite, task)` correctly. The report aggregation was corrected to suite-qualified task identities; B50 remains the selected calibration candidate, and the corrected report table now reproduces the selection JSON's task-equal values. This was a reporting-only correction.

MEM-03D initially used FP64 budget multiplication, which differed by one reused row at two decisions from the runtime's FP32 multiply-then-truncate convention. The corrected analysis uses runtime FP32 semantics and validates N=1 on all reconstructable schedules. The 200 initial and 312 recorded fallback decisions without schedules are excluded from interval comparisons rather than imputed.

## Quantities and limitations

**Historical measurements:** 600 benchmark episodes exist in V2-GEN-01; 200 instrumented V2 episodes with 42,376 decision records and 603 matched Fresh references are used here. MEM-03 does not rerun the policy. MEM-02 direct K/V error observations apply only to sampled reference layers and baseline V2 executions.

**Exact frozen-input counterfactuals:** C reconstructs processed-row counts and source ages/source decisions under the stated KEEP selection rules. D reconstructs reuse/relevance schedule bookkeeping under saved inputs. B groups logical patch indices. These do not reflect representations or actions from an actually executed alternative policy.

**Derived/diagnostic quantities:** DINO source-relative feature distance is not K/V error. Sequence-shape boundary counts and projection FLOP counts are not measured kernel time. No counterfactual KV tensors, counterfactual K/V errors, GPU latency, closed-loop success, or noninferiority estimate is produced.

## Reproducibility and artifacts

See [`REPRODUCTION.md`](REPRODUCTION.md), `CONFIGURATION_LINEAGE.md`, `DATA_AVAILABILITY_AND_LIMITATIONS.md`, `partition_manifest.json`, `ARTIFACT_PROVENANCE_INVENTORY.json`, `ANALYSIS_VALIDATION.json`, and `RUN_HISTORY.jsonl`. Event-level source/derived arrays and the large C/D event tables remain in local ignored storage; compact summaries are published with checksums and retrieval instructions in `ARTIFACT_MANIFEST.md`.

## Recommended architecture sequence

1. Implement KEEP-A membership reordering with the frozen V2 row budget, current protections, dense layers 0–1, persistent semantic state, and individual patch positions. 2. Add only the calibration-selected KEEP-B early-layer budget as a controlled increment, preserving nesting and computing savings from every layer's actual sequence length. 3. Evaluate KEEP-C at N=1 baseline first; only test recycled statistics if the runtime can preserve causal attention semantics and show measured overhead savings. 4. Treat KV reliability enhancement as a separate stage after real alternative K/V errors and action deviations are measured.

No grouped KV storage, inference architecture change, KEEP runtime code, or new robotic evaluation is included in MEM-03.

## Principal numerical results

### MEM-03A — Static/dynamic classification

| Measure (task equal) | S=1 calibration | S=1 assessment | S=3 calibration | S=3 assessment |
|---|---:|---:|---:|---:|
| Eligible static coverage / all patches | 45.85% | 46.92% | 43.76% | 44.87% |
| Next-decision eligible retention | 98.35% | 98.53% | 98.77% | 98.90% |
| Next-decision feature-change frequency | 2.82% | 2.65% | 2.31% | 2.21% |
| Processed static eligible rows/layer-2 decision | 49.94 | 50.92 | 48.31 | 49.28 |

S=1 is the frozen-rule selection and treats currently eligible background as static. S=3 has less coverage but higher next-decision retention and lower feature-change frequency. Full threshold alternatives and task-cluster intervals are in the A report.

### MEM-03B — Memory-management granularity

| S=1 grouping | Units/pair | Fully static patches/pair (calibration) | Stable members invalidated/pair (calibration) | Assessment static patches/pair | Assessment collateral invalidations/pair |
|---|---:|---:|---:|---:|---:|
| 1×1 | 256 | 116.6 | 0.0 | 119.4 | 0.0 |
| 1×2 | 128 | 79.4 | 36.7 | — | 38.5 |
| 1×4 | 64 | 37.7 | 77.5 | — | — |
| 2×2 | 64 | 47.0 | 68.6 | — | — |
| 4×4 | 16 | 2.3 | 112.3 | 0.8 | 116.8 |
| Adaptive | 220.3 | 116.6 | 1.5 | 220.0 | 1.5 |

The trade-off does not establish a physical cache or speed benefit; the recommendation is individual patches because fixed coarser groups invalidate stable members and no measured metadata savings exist.

### MEM-03C — Early-layer reuse

The complete corrected C ledger has 200 episodes, 42376 decisions, and 296632 rows (seven policies per decision). The frozen calibration rule selected B50. Exact per-layer work and task-equal drift/age tables are linked in the C report. These are frozen-input counterfactuals; no alternative K/V tensor or policy output was executed.

### MEM-03D — Relevance and schedule recycling

| Refresh interval N | Combined missed eligible patches/decision (calibration) | Decisions with zero misses | Δ omitted rows/decision vs V2 |
|---:|---:|---:|---:|
| 1 | 0.00 | 100.0% | 0.0 |
| 2 | 0.46 | 76.0% | −5.0 |
| 3 | 0.72 | 65.1% | −9.9 |
| 5 | 1.10 | 53.1% | −19.5 |
| 10 | 1.82 | 40.2% | −40.8 |

Schedule-only recycling changed omitted rows only slightly and had no positive extra omission in the tested frozen schedule. Combined longer intervals weaken relevance protection. N=1 is recommended for first KEEP-C pending measured runtime overhead.

## Figure index

MEM-03 figures: [static coverage/persistence](figures/static_coverage_persistence.png), [static Pareto trade-off](figures/static_pareto_tradeoff.png), [granularity trade-off](figures_mem03/mem03b_granularity_tradeoff.svg), [recycling trade-off](figures_mem03/mem03d_recycling_tradeoff.svg), [layer-wise early reuse](figures_mem03/mem03c_early_layer_row_opportunity.svg), [additional omission versus drift](figures_mem03/mem03c_source_drift_tradeoff.svg).

Carried forward from MEM-02 (historical V2/F0 evidence): [four-suite success](../v2_mem_02/figures/gen01_success_by_suite.png), [40-task heatmap](../v2_mem_02/figures/gen01_40_task_heatmap.png), [paired wins/losses](../v2_mem_02/figures/gen01_paired_wins_losses.png), [feature update frequency](../v2_mem_02/figures/mem02a_update_frequency.png), [background persistence](../v2_mem_02/figures/mem02b_background_persistence.png), [age and drift](../v2_mem_02/figures/mem02c_age_feature_drift.png), [age versus K/V error](../v2_mem_02/figures/mem02d_age_vs_kv_error.png), [drift versus K/V error](../v2_mem_02/figures/mem02d_feature_drift_vs_kv_error.png), [action versus cache error](../v2_mem_02/figures/mem02e_action_vs_cache_error.png), [layer reuse opportunity](../v2_mem_02/figures/mem02f_layer_reuse_opportunity.png), [semantic transitions](../v2_mem_02/figures/mem02g_semantic_transitions.png), [spatial granularity](../v2_mem_02/figures/mem02h_spatial_granularity.png), [relevance persistence](../v2_mem_02/figures/mem02i_relevance_persistence.png), [schedule persistence](../v2_mem_02/figures/mem02i_schedule_persistence.png). These are inherited measurements, not new MEM-03 outcomes.
