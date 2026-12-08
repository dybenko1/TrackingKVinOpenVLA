# OpenVLA targeted prefill and kernel diagnosis

**Status: completed diagnostic with unresolved causal attribution.** No production optimization, model edit, training run, or closed-loop policy experiment was performed.

## Executive findings

1. **Level 1, B2 versus B3:** the matched manager-only benchmark reproduces B3 as **94.75 ms slower** than B2 (36 observations × 5 repetitions), with attention capture disabled in both. Task-relevance capture therefore cannot explain that measured gap. Cache operations were not individually isolated under production-equivalent timing, so the cause remains unknown. In-place storage itself is not proven responsible: snapshot ownership, copies, scatter, validation and transaction behavior also differ.
2. **Level 2, C2 prefill:** on the capture-enabled 36-observation paired run, C2 is **72.47 ms slower than Fresh in prefill**, and **6.06 ms faster than B3**. Its wall latency is +75.95 ms versus Fresh. This places the main measured difference in prefill, but does not attribute it to an individual operator.
3. **Compaction work is visible, not yet causal:** profiler traces show repeated `isin`, `index_select`, `nonzero` and pruning. These profiler measurements overlap and are intrusive; they cannot be subtracted from later compute or treated as production cost.
4. **Real kernels were observed:** CUDA traces include BF16 Ampere GEMM variants and attention operators. Kernel-to-projection-shape and SDPA-to-launch correspondence was not resolved. Effective GEMM throughput, Tensor Core utilization, bandwidth, occupancy and whether C2 changes the SDPA backend remain unavailable.
5. **Recommended bases:** B2 remains the measured Level 1 latency reference. C2-on-B3 remains the Level 2 row-skipping candidate, not a latency winner. Neither justifies a production change before the missing controlled measurements.

## Matched production timing

| Comparison | Wall delta | Llama prefill delta | Protocol |
|---|---:|---:|---|
| B2 − Fresh | +13.92 ms | +11.98 ms | B2 separate paired run, 36 observations × 3 |
| B3 − B2 | +94.75 ms | not jointly measured | manager-only, 36 observations × 5, capture off |
| B3 − Fresh | +86.91 ms | +78.53 ms | Fresh/B3/C2 paired run, capture on, 36 × 3 |
| C2 − B3 | −10.96 ms | −6.06 ms | Fresh/B3/C2 paired run, capture on, 36 × 3 |
| C2 − Fresh | +75.95 ms | +72.47 ms | Fresh/B3/C2 paired run, capture on, 36 × 3 |

Capture-on paired means: Fresh 852.582 ms wall / 239.246 ms prefill; B3 939.493 / 317.774; C2 928.535 / 311.719. B2 was measured separately at 866.501 / 251.227 ms. The comparison uses rebuilt same-observation full-refresh anchors, not aged rolling-cache replay.

## Profiler evidence and limits

Fifteen model-level traces cover samples 0, 17 and 35: Fresh/B3/C2 with capture on and B3/C2 with capture off. The source sample-manifest SHA-256 is `3436ba3e38245efd1cad2e9811a40a7adbf156874b82b27d7abe400a30f7077f`. The B3/C2 capture on/off runs are intrusive profiler controls, not production wall-timing controls; the missing B2 capture-on arm means the full B2/B3 2×2 timing ablation is still incomplete.

Capture-on profiler trace spans averaged 1.377 s Fresh, 1.985 s B3 and 2.333 s C2. These are substantially slower than production calls and show profiler intrusion; they are not policy latency estimates or valid correction factors. CPU self, CUDA self, inclusive NVTX ranges and trace wall time overlap and must not be added.

Across the three C2 traces, profiler aggregates include 128 `aten::isin` calls (28.70 ms CPU self), 608 `aten::index_select` calls (39.48 ms CPU self / 32.64 ms CUDA self), 115 `aten::nonzero` calls (20.69 ms CPU self / 3.25 ms CUDA self), and 104 `hidden.c2_prune_after_layer` ranges (13.40 ms CPU self / 35.05 ms GPU range duration). These differently scoped profiler quantities are not a causal production budget. They establish repeated work but not whether compaction costs more than subsequent compute saved.

The matched capture on/off operator tables reveal the task-relevance sidecar signature: for B3, each enabled sample has an extra QK `aten::matmul`/`aten::bmm` on the text-query rows against the assembled K sequence, followed by softmax and reduction; C2 also records `attention.layer15_relevance`. B3’s three extra QK BMMs total about 1.03 ms CUDA profiler duration across three traces (plus small softmax/reduction events); C2’s custom relevance range reports about 21.0 ms CUDA total across three traces, an inclusive intrusive range. These are profiler-only diagnostics, not production capture latency. Device-to-host and synchronization effects are not independently isolated. Actual CUDA launches include `ampere_bf16_s16816gemm...` variants, but the export does not unambiguously link launches to `aten::mm` shapes or specific SDPA calls. The exact attention backend comparison remains unresolved.

## Level 1 conclusions

- No individual operation explains the measured B3 slowdown; only whole-call B2/B3 latency was isolated.
- In-place cache storage cannot be blamed independently from the other implementation differences.
- Cache preparation, copying, index construction, scatter, validation, allocation, and synchronization have no production-equivalent operation timings. Earlier copy-byte estimates are modeled traffic, not measured DRAM traffic.
- The manager-only B2/B3 comparison has capture disabled, ruling out attention capture as the cause of that particular gap. The new profile added capture-off B3/C2 controls and observed the extra relevance ops above, but the large differences in intrusive trace wall spans are noisy and cannot be interpreted as capture latency. B2 was not available as a selectable arm in this profiler harness, so the full B2/B3 capture-on/off timing control remains incomplete.
- The requested fully matched B2/B3 capture-on/off 2×2 control is incomplete. The profiler harness supports Fresh/B3/C2; the bounded capture-off follow-up covered B3/C2 only. Historical capture component numbers remain non-additive.
- B2 is the measured Level 1 latency candidate, not a causally validated design winner.

## Level 2 conclusions

- C2's particular contributors to the +72.47 ms prefill residual remain unresolved.
- Physical active-row reduction and the prior 34.85% estimated matmul-FLOP reduction were verified in the preceding audit. This run did not measure per-projection production savings or reduced-row GEMM efficiency.
- C2 repeatedly compacts hidden states; its production cost versus later compute savings is unavailable.
- Rectangular masks and remapping are in the implementation, but the profile does not prove a different SDPA backend.
- C2 is 6.06 ms faster than B3 in the paired prefill result but remains 72.47 ms slower than Fresh.

## Next measurements, ranked by measured discrepancy

1. **B2/B3 cache manager:** capture-on/off matched observations, masks and cache state; separate host timing for index/signature/transaction work and CUDA events for clone/copy/scatter. This addresses the largest measured Level 1 delta (+94.75 ms).
2. **C2 operator-to-kernel correlation:** record per-layer active rows, full K/V rows, projection shapes and launches for Q/K/V/O/MLP/SDPA; compare each prune boundary with the following computation. This addresses the +72.47 ms C2−Fresh prefill gap.
3. **Attention capture:** matched capture-on/off across all comparable arms, separating attention-score computation, materialization, CPU transfer and synchronization. Historical capture measurements were non-additive.

These are measurement priorities, not claims that the relevant code is already identified as the cause. No production changes should be selected based on profiler self-time sums.

## Figures

- ![Production timing](figures/01_production_means.svg)
- ![Measured latency deltas](figures/02_delta_attribution.svg)
- ![Compaction diagnostic](figures/03_compaction_diagnostic.svg)
- ![Profiler intrusion](figures/04_profile_intrusion.svg)
- ![Kernel evidence limits](figures/05_kernel_shape_evidence.svg)
- ![Layerwise active-row evidence limits](figures/06_layerwise_rows_latency.svg)
- ![Compaction versus savings evidence limits](figures/07_compaction_vs_savings.svg)

## Provenance

See `runtime_environment.json`, `RUN_STATUS.json`, `evidence_manifest.json`, `agent2_work/README.md`, and `agent2_work/profile_prefill_ops.py`. The validated container was `trackb-v1-coco-object-20261126`, image `openvla-talk2dino-siglip:20261116`. OpenVLA resolved revision and checkpoint hash are recorded there. Transformers 4.49.0/tokenizers 0.21.0 ran although the model source expects 4.40.1/0.19.1; the warning is retained as a limitation. No system settings or dependencies were changed.
