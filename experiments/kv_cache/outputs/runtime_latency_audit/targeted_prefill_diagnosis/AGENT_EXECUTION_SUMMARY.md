# Agent execution summary

Agent 1 reviewed B2/B3 cache paths. It found the manager-only paired benchmark retains the +94.75 ms B3 penalty with attention capture disabled; thus attention cannot explain that particular comparison. The per-operation cache timing remains unmeasured. The source diagnosis is in `LEVEL1_CACHE_EXECUTION_DIAGNOSIS.md`.

Agent 2 prepared the profiler instrumentation design in `agent2_work/LEVEL2_INSTRUMENTATION_DESIGN.md`; the lead ran the GPU profiles serially. Model-level evidence covers 15 profiles: Fresh/B3/C2 capture-on and B3/C2 capture-off across three observations. No model code or production cache implementation was modified.

Raw Chrome traces remain in container `/tmp/targeted_prefill_traces` and `/tmp/targeted_prefill_traces_capture_off`; they are intentionally excluded from Git. Compact operator and kernel evidence is published in this directory. No training, rollout, dependency change, system setting, checkpoint or policy change occurred. The diagnostic is complete with causal limitations explicitly retained.
