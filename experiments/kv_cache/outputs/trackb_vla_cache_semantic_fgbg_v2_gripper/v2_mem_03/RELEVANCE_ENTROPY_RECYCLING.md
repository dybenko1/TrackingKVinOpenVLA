# MEM-03D — Relevance and adaptive-schedule recycling

## Method and data availability

This CPU-only counterfactual reuses recorded V2 foreground, gripper, background-candidate masks, top-120 relevance rankings, adaptive reuse proportions, layer processed-row masks and fallback/full-refresh records. Relevance and schedule state are modeled independently for `N ∈ {1,2,3,5,10}`; the combined condition recycles both. Episode initialization, recorded forced full refreshes, recorded fallbacks and unavailable relevance reset the local statistics state. No missing schedule is replaced with zero or future data.

### Causal indexing

The saved `task_relevance_top120` at decision *t* is the ranking consumed by that decision, derived from attention available before that prefill; it is not the attention newly produced by the current prefill. For `N=2`, the first selective decision (D2) seeds from the saved D2 consumed ranking (D1 attention), D3 retains that same ranking, and D4 updates from the saved D4 consumed ranking (D3 attention). Thus attention captured at D3 first affects D4. Full refresh, fallback, or unavailable relevance resets the state and restarts this sequence. The same decision-indexed interval is applied to the recorded adaptive schedule, and N=1 is checked against all recorded boundaries.

The full output has 627,960 decision-mechanism rows: 41,864 reconstructable selective decisions × five intervals × three mechanisms. Across the 42,376 total decision records, 200 schedule-less records are initial full refreshes, 312 are recorded fallback full refreshes, and zero other missing schedules remain unexplained.

## Baseline reproduction gate

The first implementation compared schedule proportions in FP64, while the V2 runtime computes the multiplication in FP32 before integer truncation. Two decisions (LIBERO-10 task 9/state 42, decisions 128 and 133) therefore differed by one reused row from layer 6 onward. The analysis was corrected to the runtime FP32 arithmetic. It now reproduces candidate membership, selector positions, protected rows and all 32 processed-row masks exactly on all 41,864 decisions with saved schedules. Four focused CPU tests also pass.

At interval 1, all three mechanisms reproduce the saved baseline across 125,592 rows (41,864 × 3), with no relevance misses, membership changes, omitted-row differences or layer-vector differences.

## Calibration exposure and row counts

Values below pool 20,639 reconstructable calibration decisions. Relevance-miss columns count eligible patches per decision. `Δ omitted rows` is counterfactual omitted patch-layer rows minus the recorded V2 omitted patch-layer rows; negative values mean the frozen-input policy omits fewer rows.

| N | Relevance-only missed eligible mean / P95 / max | Decisions with zero missed eligible | Schedule-only Δ omitted rows/decision | Combined Δ omitted rows/decision |
|---:|---:|---:|---:|---:|
| 1 | 0 / 0 / 0 | 100.0% | 0.0 | 0.0 |
| 2 | 0.46 / 3 / 11 | 76.0% | ~0.0 | -5.0 |
| 3 | 0.72 / 3 / 12 | 65.1% | -0.2 | -9.9 |
| 5 | 1.10 / 5 / 13 | 53.1% | -0.2 | -19.5 |
| 10 | 1.82 / 6 / 18 | 40.2% | -0.4 | -40.8 |

The assessment partition showed the same direction. For combined recycling, mean missed eligible patches were 0, 0.47, 0.73, 1.13 and 1.86 for N=1/2/3/5/10; the zero-miss decision share declined from 100% to 75.0%, 63.9%, 51.7% and 38.5%. Combined Δ omitted rows were 0, -4.7, -9.3, -18.6 and -39.6 per decision. Thus stale relevance weakens protection and does not create additional reuse in these frozen-input schedules; stale schedule statistics alone produce small reductions in omitted rows.

Schedule-only recycling has no missed current relevance by construction because relevance is refreshed. It changes reuse budgets/membership from stale recorded proportions; no positive extra omissions were found at these intervals. This analysis does not establish the attention tensors or optimized backend work that a deployed implementation could omit.

## Decision

Under the frozen calibration rule, retain **N=1** for initial KEEP-C: it is the only interval with zero missed eligible current-relevance patches on every reconstructable calibration decision, and it exactly reproduces V2. Longer intervals are exposure measurements, not approved operational settings. No attention latency benefit is measured here. The assessment agrees descriptively but was not used to choose the interval.

## Limitations

Recorded consumed rankings are held as frozen counterfactual collection outcomes. A deployed policy with different attention execution, hidden states, actions or cache contents could produce different future rankings and schedules. The analysis does not reconstruct raw attention/entropy tensors, measure backend compatibility or latency, execute neural models, estimate counterfactual K/V error, or establish closed-loop task success. The 512 schedule-less records are excluded from interval counterfactuals and classified using recorded initialization/fallback metadata.

Machine-readable evidence: `mem03d_corrected/mem03d_partial_validation.json`, `mem03d_corrected/mem03d_summary_validation.json`, `mem03d_corrected/mem03d_recycling_summary.csv`, and the local event table `mem03d_corrected/mem03d_relevance_exposure.csv`.
