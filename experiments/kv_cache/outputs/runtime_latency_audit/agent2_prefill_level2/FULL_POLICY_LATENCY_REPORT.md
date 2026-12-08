# Full-Policy Latency and Level 2 Prefill Audit

## Evidence scope

This is an evidence-first audit of the saved Phase B/C run artifacts and the executed Level 2 source. The subagent source-audit workstream did not run GPU measurements. The lead subsequently accessed the validated Jetson container through the approved elevated Docker path and completed matched GPU timing runs; those results are summarized at the end of this report. Intrusive per-operator timing and actual dispatched SDPA/GEMM kernel identification remain unavailable. Existing closed-loop end-to-end values are retained as measured historical results, not recomputed.

## Full-policy results recovered

| Configuration | Mean end-to-end policy decision | Status |
|---|---:|---|
| B0 Fresh | 853.17 ms | Measured Phase B closed-loop |
| B1 S1 reference | 990.03 ms | Measured Phase B closed-loop |
| B2 O1+O2+O3 | 880.84 ms | Measured Phase B closed-loop |
| B3 true in-place | 968.79 ms | Measured Phase B closed-loop |
| C2 progressive | 958.55 ms | Measured Phase C closed-loop |

These are policy-decision latencies in separately executed closed-loop arms. Once actions diverge, later observations differ; scenario pairing does not imply identical input streams. No saved artifact decomposes these end-to-end times into the requested vision, selector, prefill, decoding, or simulator components. `full_policy_component_latency.csv` records the whole-decision values and explicitly marks the missing pieces. Do not add component estimates to claim an additive timing budget.

C2 is 105.38 ms (12.35%) slower than B0 Fresh on the reported mean; C2 is 10.24 ms (1.06%) lower than B3. The latter comparison is a closed-loop arm mean, not a matched-observation isolated prefill speedup.

## What the implementation proves about physical work

`hidden_state_skip.py` patches the existing 32 decoder layers during prefill. It selects active hidden rows, computes Q for all active rows, computes K/V projections only for mandatory fresh positions (visual rows selected for refresh plus CLS/language rows), keeps the full K/V sequence as attention context, and then applies the progressive removal schedule to hidden rows after the configured layers. The C2 schedule removes cumulative 25%, 50%, 75%, and 100% of eligible reuse candidates after zero-based blocks 2, 6, 9, and 11. Original positions and RoPE indices are retained; the rectangular causal mask uses absolute query positions. The model configuration is required to report the Transformers `sdpa` interface.

Saved layerwise shape records verify physical row reductions for Q/output/MLP and K/V. For C2, mean active query rows per layer over the recorded run are 288.95 at layers 0–2, 257.09 at layers 3–6, 225.25 at layers 7–9, 193.63 at layers 10–11, and 162.03 at layers 12–31. Mean attention K/V context remains 288.9 rows throughout; per-layer min/max active query rows vary with prompt length and selector mask. See `layerwise_prefill_latency.csv` and the copied exact-shape FLOP table. This supports actual row skipping; it does not establish the speed or kernel efficiency of the reduced operations.

The Phase C report records C2 at 33.04% hidden-query reduction and 34.85% estimated total matmul-FLOP reduction versus Fresh. The estimate is derived from recorded tensor rows/projection widths and includes modeled attention matmuls. It is not a measured GPU-operation saving and is not interchangeable with end-to-end latency.

## Why FLOP savings do not yet explain latency

**Confirmed:** C2 runs the same BF16 policy runtime as B3, keeps the complete K/V key context, performs dynamic `index_select`/`torch.isin` row compaction and per-layer row remapping, constructs a rectangular causal mask, and explicitly calls the Transformers SDPA interface. Those operations remain even when fewer query rows are processed. Nonvisual text and mandatory visual rows remain active, and autoregressive decode calls still execute.

**Not measured:** CUDA kernel launch overhead, actual Tensor Core utilization, GEMM throughput at reduced row sizes, memory bandwidth, backend dispatch inside PyTorch SDPA, attention-mask kernel choice, or component overlap. Therefore it is not established that any of these is the reason C2 fails to beat Fresh. The plausible mechanisms must remain hypotheses until the requested profiler run is performed.

The source manually computes layer-15 query-to-visual relevance from the assembled full K context: it repeats K heads, performs a float32 QK matmul and softmax, transfers the 256 scores to CPU, and records `capture_ms` with host `perf_counter`. This is additional selection work and likely synchronizes at the device-to-host conversion, but that recorded host interval is not a CUDA-event isolated timing. It is not safe to treat it as precise GPU attention cost.

## Does hidden-state skipping accelerate Llama prefill?

It demonstrably reduces the number of active hidden rows at specified layers and omits selected K/V projection rows. The available evidence cannot answer whether total Llama prefill time falls: there is no synchronized prefill-only timing. End-to-end C2 is 12.35% slower than Fresh, while C2 is approximately 1.06% lower than B3, so neither end-to-end difference isolates prefill.

The main interpretation supported today is narrower: saved arithmetic estimates do not guarantee lower latency because full context attention, mandatory rows, dynamic compaction/remapping, and fixed work remain; reduced-shape kernel efficiency is unknown.

## Minimum follow-up measurement

The minimum decisive run is an exclusive-GPU, matched-observation benchmark on saved B3 observations (roughly 36 across the nine scenarios), with identical prompts, BF16 model/runtime, selector masks and source K/V snapshots. Restore cache state outside timed regions. Measure B3 and C2 in balanced order with warmup and repeated synchronized wall timing; capture prefill-only boundaries separately from generation. Use CUDA events for selected operations and one intrusive profiler trace per configuration (not for production latency). Record the dispatched SDPA/GEMM kernels, GPU clocks/temperature/power/memory, PyTorch/Transformers versions, decode-call count, and per-layer operation scopes. Report paired medians/means/P95 and profiler overhead. A separate live-selector pass is needed only if selection overhead cannot be reconstructed from production records.

An intrusive profiler run remains future work; it is not blocked by the Docker socket issue. Matched production-style timing ran in the validated container. Jetson telemetry did not expose utilization or memory statistics, and no clock/temperature trace was captured. No worker or unrelated process was terminated.

## Recommendations (diagnostic, not implemented)

1. Profile and reduce row-compaction/indexing overhead at the C2 boundaries, because those are confirmed operations whose cost is currently unmeasured.
2. Profile reduced-row GEMMs and the actual SDPA kernel dispatch before changing the schedule; no kernel inefficiency has yet been demonstrated.
3. Measure layer-15 relevance capture separately, including its device-to-host synchronization, and evaluate whether existing cached scores can be reused without changing semantics.

No B2+C2 combined configuration was implemented. Whether C2 should build on B2 or B3 cannot be settled from these artifacts; C2 currently inherits B3 in-place storage. A matched B2/B3/C2 prefill benchmark is needed before selecting that base.

## Artifact index

- `full_policy_component_latency.csv`: recovered policy-decision means; all unrecorded components are marked unavailable.
- `llama_prefill_component_latency.csv`: requested operations explicitly marked not measured.
- `layerwise_prefill_latency.csv`: summarized measured active-row/context shapes, not times.
- `flop_accounting_from_recorded_shapes.csv`: copied shape-derived estimates.
- `attention_backend_comparison.csv`: distinguishes the Transformers SDPA interface from unknown dispatched CUDA kernels.


## New matched Fresh/B2/B3/C2 timing evidence

See `../matched_input_latency_benchmark.csv` and `../paired_latency_deltas.csv`. Matched Fresh/B3/C2 prefill events are 239.25/317.77/311.72 ms; the separate B2-only matched prefill run measured 251.23 ms. B1 prefill remains unavailable. These are one Llama-forward event durations with hooks, not exclusive operator timings. C2 remains slower than Fresh in full-policy wall latency on this matched workload despite modestly lower prefill time than B3.
