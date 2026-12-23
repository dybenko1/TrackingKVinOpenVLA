# MEM-03B — Memory management granularity

## Scope and definitions

This is an offline logical grouping analysis over the frozen 200-episode V2 set (100 calibration, 100 assessment). It uses the MEM-01 consecutive feature-change diagnostic threshold `0.05570436269044876`. Groups are formed from source-decision static, currently eligible background; transitions/protection changes and feature changes are evaluated at the following observation. These results do not measure physical cache allocation, kernel behavior, latency, task success, or a deployed grouped cache.

The six policies are 1×1, 1×2, 1×4, 2×2, 4×4 and aligned adaptive subdivision. Fixed groups cover all 256 row-major positions. Adaptive groups retain an all-static 4×4 region, else an all-static 2×2 region, else singleton patches. Source membership is held through the next transition before regrouping. Invalid/unknown next observations are excluded from transition-trigger denominators.

## Validation

The episode table contains 7,200 rows (200 episodes × six streak thresholds × six groupings), no missing episodes, and exact 256-patch coverage on every valid pair. Fixed units are exactly 256/128/64/64/16 for 1×1/1×2/1×4/2×2/4×4. Adaptive grouping is nonoverlapping and complete. The 1×1 condition has zero collateral invalidation, as required. See `grouping_validation.json` and `grouping_episode.validation.json`.

## Calibration results

Rates below are pooled per consecutive known pair. “Stable members invalidated” counts group members that are not themselves changed/protected/ineligible but are invalidated because another member triggers the group.

| Streak S | Grouping | Units/pair | Fully static patches/pair | Triggered groups/pair | Stable members invalidated/pair |
|---:|---|---:|---:|---:|---:|
| 1 | 1×1 | 256.0 | 116.6 | 141.4 | 0.0 |
| 1 | 1×2 | 128.0 | 79.4 | 89.1 | 36.7 |
| 1 | 1×4 | 64.0 | 37.7 | 54.7 | 77.5 |
| 1 | 2×2 | 64.0 | 47.0 | 52.5 | 68.6 |
| 1 | 4×4 | 16.0 | 2.3 | 15.9 | 112.3 |
| 1 | Adaptive | 220.3 | 116.6 | 141.2 | 1.5 |
| 3 | 1×1 | 256.0 | 111.9 | 141.4 | 0.0 |
| 3 | 1×2 | 128.0 | 75.7 | 89.1 | 36.7 |
| 3 | 1×4 | 64.0 | 35.7 | 54.7 | 77.5 |
| 3 | 2×2 | 64.0 | 44.5 | 52.5 | 68.6 |
| 3 | 4×4 | 16.0 | 2.1 | 15.9 | 112.3 |
| 3 | Adaptive | 222.2 | 111.9 | 141.2 | 1.0 |
| 5 | 1×1 | 256.0 | 108.1 | 141.4 | 0.0 |
| 5 | 1×2 | 128.0 | 72.9 | 89.1 | 36.7 |
| 5 | 1×4 | 64.0 | 34.1 | 54.7 | 77.5 |
| 5 | 2×2 | 64.0 | 42.6 | 52.5 | 68.6 |
| 5 | 4×4 | 16.0 | 2.0 | 15.9 | 112.3 |
| 5 | Adaptive | 223.7 | 108.1 | 141.3 | 0.8 |

Assessment followed the same pattern. At S=1, 1×1 yielded 119.4 fully static patches/pair and zero collateral invalidation; adaptive used 220.0 units/pair and invalidated 1.5 otherwise stable patches/pair; 1×2 used 128 units and invalidated 38.5 stable patches/pair; 4×4 used 16 units but only 0.8 fully static patches/pair and invalidated 116.8 stable members/pair. S=3 and S=5 preserved this ordering.

## Architectural decision

The Pareto trade-off is explicit: coarser fixed groups lower the number of units but sharply reduce fully static group coverage and increase collateral invalidation. Adaptive grouping retains most of 1×1's static coverage while lowering unit count by roughly 14%, at the cost of about 1–1.5 stable-patch invalidations per pair and some membership churn. None is Pareto-superior to 1×1 because 1×1 has zero collateral invalidation and no implementation has measured the physical metadata or latency benefit of grouping.

**Recommendation: use individual 1×1 patch management for the first KEEP implementation.** Keep aligned adaptive grouping as an optional later implementation ablation only if a real grouped index/cache implementation can demonstrate a measured benefit. Do not interpret logical unit reduction as GPU acceleration.

## Limitations

The test uses frozen recorded observations and V2-derived feature-change statistics. A deployed policy can alter representations and future actions. Group lifetimes are not treated as object lifetimes. Fixed-grid grouping churn is trivially zero because its topology is fixed; adaptive churn is a change in source-decision group signatures. No physical grouped storage was implemented.
