# V2-E3-Gripper — VLA-Cache + E3 Semantic FG/BG

**Status:** nine fixed LIBERO Spatial episodes and the matched saved-observation benchmark completed. Research acceptance remains pending review.

Start with [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md), then inspect [configuration_passport.json](configuration_passport.json), [validation.json](validation.json), [summary.json](summary.json), and [scenario_comparison.csv](scenario_comparison.csv).

| Arm | Success | Actual K/V projection-row reuse | Mean policy latency |
|---|---:|---:|---:|
| Historical Fresh | 7/9 | 0% | 1014.2 ms |
| Historical V0-Cache | 7/9 | 24.3% | 916.8 ms |
| Historical V1-E3 | 6/9 | 34.8% | 919.0 ms |
| V2-E3-Gripper | 7/9 | 34.8% | 917.3 ms |

V2 adds about 1.5 ms of detector work per observation. The preferred 8/9 success target was not met; its success count matches historical Fresh and is one higher than V1-E3. The nine scenarios are a regression benchmark, not generalization data.

## Reproducibility artifacts

- [Per-scenario results](scenario_results.csv) and [paired historical comparison](scenario_comparison.csv)
- [Decision-level metrics](decision_metrics.csv) and the source [JSONL](closed_loop/decision_metrics.jsonl)
- [Matched timing summary](matched_latency_v2.json) and [180 paired timing records](matched_latency_v2_records.jsonl)
- [Runtime provenance](runtime_manifest.json) and [historical latency outlier audit](historical_latency_audit.json)
- [Positive detector smoke](integration_smoke/live_smoke_validation.json) and [forced fallback smoke](fallback_smoke/live_smoke_validation.json)
- [Unit-test log](logs/unit_tests.log), [closed-loop log](logs/closed_loop_v2.log), [run status](RUN_STATUS.json), and [execution history](RUN_HISTORY.jsonl)
- [V1-to-V2 source diff](SOURCE_DIFF.md)

The frozen E3 epoch-26 checkpoint and S1 detector remain local; their SHA-256 identities are recorded in the passport and runtime manifest. No model weights, demonstration data, or feature caches are published.
