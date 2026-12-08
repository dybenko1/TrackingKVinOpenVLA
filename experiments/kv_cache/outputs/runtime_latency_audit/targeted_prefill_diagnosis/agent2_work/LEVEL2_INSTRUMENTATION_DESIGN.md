# Level 2 prefill instrumentation design

## Capability findings

The validated container exposes PyTorch 2.6.0 with CUDA 12.8 and `torch.cuda.is_available() == True`. `torch.profiler.supported_activities()` reports CPU and CUDA activities, and `torch.cuda.nvtx` imports. Nsight Compute CLI 2025.1.0 and the CUPTI shared library are installed. The container lookup did not find `nsys` or `tegrastats`. The lead separately reports a successful `ncu --set basic` BF16 GEMM capture with eight counter passes and a bounded `torch.profiler` CUDA trace. This establishes that bounded operator and kernel profiling are feasible in the existing container. It does not establish that every production kernel can be profiled with counters or that system-wide traces are available.

## Source path and observable operation groups

`HiddenStateSkipContext` patches each of the 32 existing Llama decoder layer forwards in `hidden_state_skip.py`. The core forward is at lines 307–404. It exposes the relevant operation groups directly:

| Group | Code path | Existing dimensions or state |
|---|---|---|
| Input norm | `module.input_layernorm(hidden_states)` | `active_len × hidden_size` |
| Q projection and RoPE | `q_proj`, position selection, `apply_rotary_pos_emb` | Q uses every active row |
| Fresh K/V selection and projection | membership mask, `nonzero`, `index_select`, `k_proj`, `v_proj`, RoPE | rows = CLS + selected visual + language |
| Cache update | `storage.update` or clone plus `index_copy_`; then `past_key_value.update` | full K/V sequence stays present |
| Rectangular mask | `make_rectangular_causal_mask` | `[batch, 1, active_len, full_length]` |
| Attention | Transformers `ALL_ATTENTION_FUNCTIONS['sdpa']` | Q rows = active length, K/V rows = full prefill length |
| Output projection | reshape/contiguous and `o_proj` | active rows |
| Post-attention norm and MLP | post norm, gate/up/down projections | active rows |
| Progressive compaction | `prune_after_layer` after each layer | C2 boundaries after zero-based layers 2, 6, 9, 11 |
| Relevance capture | layer 15 `active_attention_relevance` | extra float32 QK, softmax, then 256 scores copied to CPU |

For B3, `AdaptiveRollingKVSkip` implements the same normal decoder block operations while its `InPlaceRollingKVCache.update()` performs `source.index_copy_()` at line 103. B2 uses its ping-pong/cache-index implementation in the Level 1 runner. The prior matched benchmark files contain aggregate times and per-call projected row counts, but they do not time these individual operations.

## Proposed measurement layers

### Production-style timing

Retain the existing matched harness timing boundary around one `fast_policy_call_with_ids()` invocation, with CUDA synchronization only at the full-call edges. Do not run an intrusive profiler in the same sample used for production latency. Use the previous 36-image manifest, same observation, prompt, fixed mask, cache anchor and model. Restore cache state outside each measured call. Pair Fresh, B3 and C2 in randomized order. Keep one fixed mask and previous relevance per observation, as the prior audit did. Run capture-enabled production variants for the principal table. Run capture-disabled arms only as labeled diagnostics.

### PyTorch operator trace

Use `torch.profiler.profile(activities=[CPU, CUDA], record_shapes=True, profile_memory=True, with_stack=False)` for a separate one-observation trace per mode. Add `record_function` ranges at the existing Llama layer wrapper boundaries and around the following custom sections: input norm, Q projection/RoPE, K/V select/projection, cache update and merge, rectangular mask construction, SDPA, output projection, post norm/MLP, layer-15 relevance, and C2 pruning. A benchmark-only monkeypatch/context manager should wrap functions and module forwards and restore all originals in `finally`. Avoid adding permanent production code or enabling stack traces across all 32 layers.

The existing regular modules allow named module hooks around `q_proj`, `k_proj`, `v_proj`, `o_proj`, norms, and MLP projections. PyTorch's CUDA activity timeline can associate these with launched kernels. The profile should report CPU operator self/inclusive time and CUDA kernel time as different columns. A CPU launch interval can overlap device execution, so CPU and CUDA durations must not be summed.

Collect a short trace for Fresh, B2, B3 and C2. On C2, annotate actual active rows and full K/V rows on each layer range using `NestedHiddenStateSchedule.active`. Inspect profiler export for `aten.index_select`, `aten.isin`, `aten.nonzero`, `aten.index_copy_`, `aten.clone`, attention/matmul calls, and CUDA kernel names. Validate trace overhead by timing the same fixed observation with profiler disabled and enabled, with identical warmup. This overhead comparison describes trace intrusion, not a corrected production latency.

### Nsight Compute kernel follow-up

Use `ncu --set basic` only on short targeted invocations. Select representative GEMMs and SDPA launches by NVTX range or kernel launch ordinal after identifying launch names from the PyTorch trace. Do not profile the complete 32-layer call with full metric sets, because replay passes distort wall time and may be lengthy. Capture a small set of actual launch dimensions and kernel names from one early, middle, and late layer for Fresh, B3, and C2. Report the exact kernel and collected metric names. Treat metric availability as device-dependent. Counter replay durations are diagnostic and must not be compared with production wall latency.

`nsys` was not found in the container. If absent on the host too, PyTorch profiler plus targeted NCU are the available tools. `tegrastats` was not found in the container lookup. The lead should check host access separately, since the container image may not include the Jetson host utility. Do not change system settings to obtain it.

## Operation accounting and aggregation

Each row in `operator_latency.csv` should include configuration, observation ID, layer, operation group, active query rows, full context rows, fresh K/V rows, input/output shapes, dtype, strides, CPU self time, CUDA kernel time, call count, and profiling mode. Preserve the raw profiler trace locally, then publish only compact tables and a trace provenance record if the trace itself is large.

Each C2 pruning boundary should report CPU and CUDA range timing separately, removed/retained rows, and the following layer compute-group time. This permits a measured comparison of compaction cost against subsequent projection work without asserting additivity across overlapping operations.

GEMM throughput should use profiler-reported actual shapes and exact architecture widths. Record FLOPs as estimates and effective TFLOP/s from profiler CUDA duration. Label the latter as an effective per-kernel rate, not hardware utilization. Nsight counter-derived Tensor Core use or bandwidth should appear only if those named counters were successfully collected.

For SDPA, record the called Transformers interface (`sdpa`), profiler-observed aten operator names, and actual CUDA kernel names separately. The source alone confirms only the SDPA interface. Do not infer the dispatched kernel from that interface.

## Constraints and unresolved measurements

No model-level profiling was executed by this workstream. The lead's bounded NCU GEMM and PyTorch-profiler smoke confirm tool availability, but they do not yet identify Llama operation costs, C2 kernel dispatch, compaction costs, per-layer times, or profiler overhead. No values for those quantities are claimed here. The prior 239.25/317.77/311.72 ms Fresh/B3/C2 prefill events remain the matched baseline to compare against, with B2's 251.23 ms collected in a separate paired run.
