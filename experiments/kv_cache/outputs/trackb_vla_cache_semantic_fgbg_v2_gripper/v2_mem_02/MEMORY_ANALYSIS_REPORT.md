# V2-MEM-02 — Temporal cache-memory behavior

Passive records cover **200 V2 episodes** and **42376 decisions**. They include native DINO features, semantic categories, current relevance ranking, per-layer processed-token masks, source ages, RGB inputs, actions and sampled independent fresh references. The selector and cache policy were not modified by instrumentation.

## A–C and G: patch and layer temporal behavior

The frozen feature-drift cutoff is 0.05570436269044876 cosine distance. Metrics are observational and describe token-level updates, semantic transitions, background persistence, and age-associated feature drift. They do not establish segmentation correctness or safe KV reuse.

![Update frequency](figures/mem02a_update_frequency.png)

![Background persistence](figures/mem02b_background_persistence.png)

![Layer source drift](figures/mem02c_source_drift_by_layer.png)

| Category | Task-equal mean feature update rate | Pooled rate |
|---|---:|---:|
| BACKGROUND | 2.74% | 2.32% |
| FOREGROUND | 13.22% | 9.70% |
| GRIPPER | 29.27% | 23.22% |
| RELEVANT_BACKGROUND | 2.67% | 2.34% |
| UNKNOWN | 1.60% | 1.52% |

## D–F: sampled direct fresh-reference diagnostics

The runner captured **603 matched decision samples** (at most four per episode; fixed decisions plus the first aged/high-drift event when present). It directly compares incoming reused K/V before overwrite, outgoing retained K/V after the decision, and a fresh full-refresh reference under the same observation and instruction. It separately records action-vector and action-token deviations and whether the active cache remained unchanged during the reference call.

Action-deviation rows: 603. Fixed and event-triggered sample counts: 592 and 200. Per-layer K/V error rows: 751998. Layer-group reuse-opportunity rows: 40.

![Observed reuse by layer group](figures/mem02f_reuse_opportunity.png)

Action-logit margins are unavailable because the validated generation call does not request scores; generation was left unchanged. Direct-reference differences are observational and do not prove that a cached representation caused a policy error or success. The frozen 0.05 relative-L2 bin is descriptive only, not a safety threshold.

## H–I: spatial grouping and refresh interval counterfactuals

Compact summaries aggregate 14171136 group-event rows and 211880 decision-interval rows; full event-level tables remain local. These are offline counterfactuals, not executed cache policies.

![Group counterfactual](figures/mem02h_group_counterfactual.png)

![Refresh-interval drift](figures/mem02i_refresh_interval_drift.png)

## Scope limitations

The temporal analyses do not distinguish legitimate object motion from representation noise without stable object tracks or paired segmentation truth. Bootstrap intervals cluster by task, not by patch or decision. Action-logit confidence margins were not captured. No claims of KV correctness, task success causation, or inference acceleration follow from these diagnostics.


## Detailed requested reports

See [update frequency](MEMORY_UPDATE_FREQUENCY_REPORT_V2.md), [K/V errors](KV_ERROR_ANALYSIS.md), [action deviations](ACTION_DEVIATION_REPORT.md), [layer reuse opportunity](LAYER_REUSE_OPPORTUNITY.md), and [KEEP-inspired recommendations](KEEP_DESIGN_RECOMMENDATIONS.md).
