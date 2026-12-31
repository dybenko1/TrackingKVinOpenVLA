# HTA-01

This directory contains the fixed manual/FlashAttention 2 alternation experiment. The closed-loop worker is persistent and writes results as episodes finish.

## Live monitoring

From the Jetson host account:

```bash
tmux ls
tmux attach -t hta01
cat /opt/openvla/cache/worktrees/trackb-hta-01/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/hta_01/RUN_STATUS.json
tail -f /opt/openvla/cache/worktrees/trackb-hta-01/experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/hta_01/logs/supervisor.log
```

Episode completion is recorded under `closed_loop/<suite>/<arm>/episodes/<task>_<state>.json`. Detailed per-decision observer records are kept alongside it in the local experiment storage. Logs are split by suite and arm under `logs/`.

`PROGRESS.json` is refreshed every 30 seconds by the CPU-only `hta01-progress` tmux session. It reports verified completed episode JSONs and the latest decision-level memory artifact from the active/most recent scenario. `RUN_STATUS.json` is updated at suite/arm job boundaries by the supervisor.

## Reproduction

The persistent command is:

```bash
python -u experiments/kv_cache/experiments/vla_cache_semantic_fgbg/hta_01/run_campaign.py \
  --root experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/hta_01
```

The worker is designed to skip valid completed episodes and serialize GPU jobs. See `RUNTIME_MANIFEST.json`, `EXPERIMENT_DESIGN.md`, `CONFIGURATION_LINEAGE.md`, and `EXECUTION_PLAN.md` for frozen conditions and provenance. Final summaries will be generated only after the 72-episode ledger is complete.
