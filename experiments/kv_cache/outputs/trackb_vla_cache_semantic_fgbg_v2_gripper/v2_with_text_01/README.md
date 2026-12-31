# V2-WITH-TEXT-01

This directory contains the controlled four-arm temporal text-token K/V reuse experiment. The full run is driven by the exact 36-scenario KEEP-B-01 manifest, repeated across V2-Control, L5, L10 and L20 for 144 new closed-loop episodes. The GPU worker runs one model process at a time and resumes from atomic completed episode JSON records.

## Current run status

`RUN_STATUS.json` is updated during execution and `RUN_HISTORY.jsonl` records stage transitions. `worker_logs/supervisor.log` and the per-group logs contain complete stdout/stderr. `campaign_plan.json`, `diagnostic_manifest.json`, and `experiment_configuration.json` freeze the run. Large raw episode records and diagnostic NPZ files stay on persistent local storage. Compact metrics and figures are published after validation.

## Monitor from a terminal

```bash
docker exec trackb-v1-coco-object-20261126 cat \
  /opt/openvla/cache/worktrees/trackb-v2-with-text-01/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_with_text_01/RUN_STATUS.json
docker exec trackb-v1-coco-object-20261126 tail -f \
  /opt/openvla/cache/worktrees/trackb-v2-with-text-01/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_with_text_01/worker_logs/supervisor.log
```

The detached worker PID is in `worker_pid.txt`. If the worker stops after an interruption, the episode ledger is retained and the same supervisor can be relaunched inside the existing container. It skips already completed episode records and continues the remaining groups.

## Primary and diagnostic outputs

- `per_scenario_results.csv`, `per_suite_summary.csv`, `arm_summary.csv`, and `paired_success_analysis.csv` contain the matched behavioral/latency comparison.
- `text_kv_layer_age_metrics.csv` contains per-layer K/V stability values.
- `text_diagnostic_samples.csv` records matched fresh-text action comparisons, scene-feature drift, semantic-mask changes, task-relevance changes and visual schedule changes.
- `figures/` contains success, latency and text-drift comparisons.
- `artifact_manifest.json` records checksums and local retrieval paths for compact and raw files.

The episode set is a regression benchmark. Skipped projection rows are not treated as latency gains, and nonsignificant paired differences are not described as equivalence.
