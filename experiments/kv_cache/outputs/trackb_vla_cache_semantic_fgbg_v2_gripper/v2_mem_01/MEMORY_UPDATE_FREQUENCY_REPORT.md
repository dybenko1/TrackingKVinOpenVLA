# V2-MEM-01 — Temporal visual-memory update analysis

## Outcome

The passive instrumented replay completed all nine predeclared LIBERO Spatial regression scenarios: **8/9 succeeded**, with **1,186 policy decisions** and valid records for all 9 episodes. The two-decision instrumented-versus-uninstrumented parity gate passed before this replay (see [validation](INSTRUMENTATION_VALIDATION.md)). No model, selector, cache lifecycle, or policy architecture was changed.

The primary feature-change cutoff was **0.055704 cosine distance**, calibrated as the 95th percentile on task initial-state 0 only. States 1–2 are the held-out portion of this small regression matrix. Episode, not individual patch/decision, is the resampling unit for intervals.

## Episode outcomes

| Task/state | Outcome | Decisions | Episode wall time (s) |
|---|---:|---:|---:|
| 4/0 | success | 138 | 157.7 |
| 4/1 | success | 158 | 216.0 |
| 4/2 | success | 127 | 142.8 |
| 5/0 | success | 107 | 122.1 |
| 5/1 | success | 94 | 106.9 |
| 5/2 | success | 88 | 101.4 |
| 7/0 | horizon | 220 | 323.1 |
| 7/1 | success | 129 | 153.6 |
| 7/2 | success | 125 | 163.6 |

These nine scenarios are a regression set, not an independent task-generalization sample.

## MEM-01A — Feature update frequency by semantic class

A patch is counted as feature-changed when its consecutive-observation cosine distance exceeds the state-0 cutoff. The category is taken from the previous observation. Rates below are equal-episode-weighted held-out values; the interval is episode-cluster bootstrap.

| Previous semantic class | Changed-observation rate | 95% episode bootstrap interval | Held-out episodes |
|---|---:|---:|---:|
| GRIPPER | 39.3% | 37.4–42.1% | 6 |
| FOREGROUND | 17.1% | 13.2–21.2% | 6 |
| RELEVANT_BACKGROUND | 3.1% | 2.6–3.6% | 6 |
| BACKGROUND | 3.8% | 3.5–4.2% | 6 |

![](figures/mem01a_heldout.svg)

## MEM-01B — Background streak persistence

Among patches classified as background at the previous decision, this reports the fraction still labeled background at the next decision and the probability that their DINO feature changes above the calibrated cutoff. Unknown bootstrap/fallback labels are excluded from the persistence denominator. The observed retention rises with streak length; this is temporal persistence, not evidence that the label is correct or that its cached K/V is safe.

| Prior consecutive-background streak | Still background next step | Feature-change probability | Patch-transition pairs |
|---|---:|---:|---:|
| 1 | 89.0% | 15.4% | 2418 |
| 2 | 93.6% | 13.2% | 2141 |
| 3-4 | 95.1% | 10.9% | 3878 |
| 5-9 | 97.0% | 7.0% | 7750 |
| 10+ | 98.9% | 2.4% | 69656 |

![](figures/mem01b_background_retention.svg)

## MEM-01C — Cache age and feature drift

Mean age is the pre-decision age derived from the preceding record's post-decision source age. A newly recomputed position has age 0. Feature distance from source compares current passive DINO features with the DINO feature captured when the token's source was last updated; it is a **drift proxy**, not a direct measurement of stale per-layer K/V error. Means are weighted by available patch-layer samples for held-out states.

| Previous semantic class | Mean K/V source age (decisions) | Feature distance from source | Consecutive feature distance |
|---|---:|---:|---:|
| GRIPPER | 0.000 | 0.066 | 0.066 |
| FOREGROUND | 0.000 | 0.031 | 0.031 |
| RELEVANT_BACKGROUND | 0.000 | 0.011 | 0.011 |
| BACKGROUND | 33.364 | 0.191 | 0.012 |

![](figures/mem01c_age_by_layer.svg)

Held-out spatial views: [mean consecutive feature drift](figures/mem01_spatial_mean_consecutive_feature_drift_heldout.svg), [semantic-category persistence](figures/mem01_spatial_semantic_category_persistence_heldout.svg), [per-token refresh frequency](figures/mem01_spatial_kv_refresh_frequency_heldout.svg), and [mean cache age](figures/mem01_spatial_mean_kv_age_heldout.svg). The refresh map averages over all held-out decisions, including initial refreshes/fallbacks; it is not conditioned on class.

## MEM-01D — Changed features versus actual recomputation

Counts are patch-layer-decision observations, stratified by the semantic class at the preceding observation. “Changed reused” means the passive DINO feature crossed the development-calibrated cutoff while the corresponding visual position was not processed at that layer. This is a diagnostic mismatch, **not measured K/V output error**.

| Previous class | Changed + recomputed | Changed + reused | Changed entries recomputed | All layer entries recomputed |
|---|---:|---:|---:|---:|
| GRIPPER | 80,832 | 0 | 100.0% | 99.9% |
| FOREGROUND | 187,298 | 4,830 | 97.5% | 99.0% |
| RELEVANT_BACKGROUND | 45,254 | 8,570 | 84.1% | 98.1% |
| BACKGROUND | 20,008 | 86,552 | 18.8% | 18.2% |

![](figures/mem01d_changed_recomputed.svg)

## MEM-01E — Spatial grouping counterfactual

For each tile size, a hypothetical group refresh is triggered when any member with valid consecutive feature data exceeds the calibrated cutoff. The table reports the equal-episode fraction of valid tile-decisions triggered and the mean count of stable members that would be refreshed as amplification. It is a tiled invalidation counterfactual; the experiment did not implement or run a grouped cache policy. Groups with no finite drift are excluded from trigger denominators.

| Group size | Changed-group fraction | 95% episode bootstrap interval | Stable members refreshed per group decision |
|---|---:|---:|---:|
| 1x1 | 7.3% | 6.4–8.3% | 0.000 |
| 2x2 | 13.9% | 12.8–15.1% | 0.266 |
| 4x4 | 24.8% | 23.2–26.6% | 2.808 |

![](figures/mem01e_grouping.svg)

Neighboring-patch feature changes are compared with a per-decision independence baseline. Pairs with an unavailable feature distance are excluded.

| Split | Observed adjacent co-change | Independence expectation | Excess | Valid adjacent pairs |
|---|---:|---:|---:|---:|
| calibration | 3.0% | 0.7% | 2.4% | 221,760 |
| heldout | 4.4% | 1.0% | 3.4% | 343,200 |

![](figures/mem01e_neighbor_cooccurrence.svg)

## Interpretation and limitations

The background category has substantially lower adjacent feature-change rates than gripper/foreground classes, and long background streaks are highly label-persistent in this scenario set. However, background tokens also accumulate much older source ages than semantic foreground tokens. A minority of background patch-layer observations crossed the feature-drift cutoff while not being processed; this identifies cases worth direct K/V-output comparison, but does not establish harmful cache error. The gripper and foreground classes are refreshed frequently by the existing policy, so their low reported ages reflect the policy's behavior rather than inherent feature stability.

The experiment observes only nine LIBERO Spatial task/state combinations and one frozen policy/configuration. Objects and camera content legitimately move; a DINO feature change can be meaningful motion or nuisance variation. Conversely, stable DINO features do not prove stable downstream K/V. MEM-01E is a counterfactual, not measured runtime behavior. These results do not establish cache correctness, task success generalization, or KV-reuse safety. Ground-truth correspondence of semantic categories is inherited from V2-E3-Gripper's frozen selector, not separately revalidated here.

## Reproducibility

- Frozen parent: V2-E3-Gripper, E3 Expanded epoch-26 and gripper checkpoint; checksums/configuration are in [configuration lineage](CONFIGURATION_LINEAGE.md) and [runtime provenance](RUNTIME_MANIFEST.json).
- Instrumentation parity evidence: [two-decision comparison](INSTRUMENTATION_VALIDATION.json).
- Analyzer validation: [validation.json](validation.json); all 1,186 decision NPZs joined to episode ledgers with zero warnings.
- Machine summaries: [summary.json](summary.json), [scenario results](scenario_results.csv), and compact A–E CSVs.
- Full patch/layer tables and raw NPZ records remain in local persistent storage and are intentionally not committed. `LOCAL_ARTIFACT_MANIFEST.json` records the raw-array aggregate checksum and SHA-256 of a detailed per-file manifest kept in the ignored `local_only/` subdirectory.
- Analysis entry points: [passive runner](../../../../../experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_01/passive_runner.py), [observer](../../../../../experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_01/passive_observer.py), [analyzer](../../../../../experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_01/analyze_mem01.py), [report builder](../../../../../experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_01/build_mem01_report.py), and [CPU validation test](../../../../../experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_01/test_analyze_mem01.py).
