# MEM-03A — Static and eligible-background streaks

The pre-frozen calibration rule selects **S=1**. Under this choice, “static” means currently eligible background; it does not require persistence across two or more decisions. S=3 and S=5 provide alternatives with higher next-decision retention and lower feature-change frequency, at the cost of coverage. These are offline diagnostics, not evidence of safe KV reuse.

| Task-equal measure | Calibration S=1 | Assessment S=1 | Calibration S=3 | Assessment S=3 |
|---|---:|---:|---:|---:|
| Static eligible coverage of all 256 patches | 45.85% | 46.92% | 43.76% | 44.87% |
| Next-decision eligibility retention, conditional on known selector | 98.35% | 98.53% | 98.77% | 98.90% |
| Next-decision feature changes, conditional on known observation | 2.82% | 2.65% | 2.31% | 2.21% |
| Currently processed static eligible rows at layer index 2 per decision | 49.94 | 50.92 | 48.31 | 49.28 |

For S=1, suite-stratified task-cluster bootstrap 95% intervals are 44.49–47.14% for calibration coverage and 45.32–48.52% for assessment coverage; eligibility loss intervals are 1.43–1.89% and 1.37–1.58%, respectively. These are retrospective task-level intervals on previously studied data.

Semantic streak uses the E3 foreground classification, including frames with a full cache refresh. Eligible streak additionally requires exclusion of gripper and task-relevance protection; selector-unknown observations invalidate eligible streaks. Next-decision eligibility retention excludes selector-unknown positions from its denominator. The saved category value 255 on background during refresh is not treated as known eligibility. Next-step membership is evaluated only after the current decision's membership is established. Episode boundaries reset streaks. Feature changes use the frozen cosine-distance threshold 0.05570436269044876.

[Threshold summary](static_summary.csv/static_threshold_summary.csv) includes pooled, episode-equal, task-equal and per-suite values. [Pareto table](static_summary.csv/static_pareto.csv) records dominance for coverage, retention, feature change and layer-2 opportunity. [Task-cluster intervals](static_summary.csv/static_cluster_uncertainty.csv) use 2,000 suite-stratified task resamples. [Episode counts](static_episode.csv) include separate next-step foreground, gripper, relevance and unknown counts. [Frozen selection rule](CALIBRATION_RULES.md) was written before assessment review.

![Coverage and persistence](figures/static_coverage_persistence.png)

![Coverage and feature-change tradeoff](figures/static_pareto_tradeoff.png)
