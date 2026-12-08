# Level 2 profiler runner

`profile_prefill_ops.py` adds diagnostic instrumentation around the existing matched Fresh/B3/C2 call path. It leaves production runner files untouched. The ranges include each decoder layer, input and post-attention normalization, Q/K/V/O projections, MLP projections, rectangular-mask creation, cache index-copy updates, C2 pruning, and the layer-15 relevance calculation. PyTorch profiler exports operator shapes, CPU and CUDA operator timing, memory fields, and a Chrome trace for each selected sample/configuration.

The initial bounded set uses matched samples 0, 17, and 35. Use `--capture-attention enabled` for the primary production-path trace. `disabled` is available for a diagnostic ablation. Profiler trace times are intrusive and must not be reported as production latency.

## Preflight

Run from the worktree root inside the existing container, without `--execute`, to check sample selection and paths:

```bash
python experiments/kv_cache/outputs/runtime_latency_audit/targeted_prefill_diagnosis/agent2_work/profile_prefill_ops.py \
  --manifest experiments/kv_cache/outputs/runtime_latency_audit/shared_benchmarks/matched_sample_manifest.json \
  --output experiments/kv_cache/outputs/runtime_latency_audit/targeted_prefill_diagnosis/profiler_traces \
  --sample-indices 0,17,35
```

## Serialized GPU run

The lead must run one command at a time in the validated container. From the worktree root:

```bash
python experiments/kv_cache/outputs/runtime_latency_audit/targeted_prefill_diagnosis/agent2_work/profile_prefill_ops.py \
  --manifest experiments/kv_cache/outputs/runtime_latency_audit/shared_benchmarks/matched_sample_manifest.json \
  --output experiments/kv_cache/outputs/runtime_latency_audit/targeted_prefill_diagnosis/profiler_traces \
  --sample-indices 0,17,35 \
  --modes Fresh,B3,C2 \
  --capture-attention enabled \
  --execute
```

This produces nine `sample_NNN_{fresh,b3,c2}.json` Chrome traces, nine `*_operators.csv` tables, and `RUN_STATUS.json`. Add `--capture-attention disabled` in a separate serialized run for the diagnostic ablation. Start with this three-observation set. Expand only if the operator timing variation warrants it.
