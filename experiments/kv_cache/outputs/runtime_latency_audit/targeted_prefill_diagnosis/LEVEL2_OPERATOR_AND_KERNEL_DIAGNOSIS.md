# Level 2 operator and kernel diagnosis

## Evidence

The bounded model profile covers samples 0, 17 and 35: capture-on Fresh/B3/C2 and capture-off B3/C2. `operator_latency.csv` includes operator shape aggregates, CPU/CUDA self and total fields; `layerwise_prefill_latency.csv` contains layer/projection ranges; `hidden_state_compaction_latency.csv` and `gpu_range_summary.csv` retain C2 pruning evidence. Production paired measurements remain in `../shared_benchmarks/matched_prefill_c2_calls.csv`.

Actual CUDA matrix kernels were observed, including BF16 `ampere_bf16_s16816gemm...` variants, along with elementwise, memcpy and launch events. The export does not reliably link each CUDA kernel launch to the input shape or projection op, so effective GEMM throughput, Tensor Core utilization, occupancy and bandwidth are unavailable. SDPA operators and `_flash_attention_forward` appear in traces; no unambiguous launch correspondence establishes whether C2 dispatches a different attention backend.

Across the three C2 traces, profiler aggregates show 128 `aten::isin` calls (28.70 ms CPU self), 608 `aten::index_select` calls (39.48 ms CPU self; 32.64 ms CUDA self), 115 `aten::nonzero` calls (20.69 ms CPU self; 3.25 ms CUDA self), and 104 `hidden.c2_prune_after_layer` ranges (13.40 ms CPU self and 35.05 ms GPU range duration). These scopes overlap. They show nontrivial instrumentation-visible compaction activity, not a production latency budget. This run does not establish whether compaction costs more than later projection/MLP work saved.

## Paired production result

| Mode | Mean wall | Mean Llama prefill |
|---|---:|---:|
| Fresh | 852.582 ms | 239.246 ms |
| B3 | 939.493 ms | 317.774 ms |
| C2 | 928.535 ms | 311.719 ms |

C2−Fresh is +75.953 ms wall and +72.473 ms prefill; C2−B3 is −10.958 ms wall and −6.056 ms prefill. These are subsystem/whole-call deltas, not operation-level causes. Prior audit verified physical row skipping and estimated 34.85% fewer matmul FLOPs, but per-projection production savings were not measured here.

## Conclusions

1. Specific components causing C2's +72.47 ms prefill gap remain unresolved.
2. Physical active-row reduction is verified by prior evidence; measured Q/O/MLP savings are not.
3. Compaction is repeated and visible in the profiler, but production cost and savings balance are unknown.
4. Rectangular masks/remapping exist; actual SDPA backend change is unproven.
5. C2 is modestly faster than B3 in matched prefill and still slower than Fresh.
6. Next evidence: operation-shaped CUDA/NVTX correlation for Q/K/V/O/MLP/SDPA, active-row counts per layer, per-boundary prune cost versus next-layer compute, and matched capture on/off timings.
