# OpenVLA — Runtime Latency Diagnostic Audit

## Executive status

The evidence-first audit and bounded matched GPU timing runs are complete in the validated Orin container. The agent shell itself could not access `/var/run/docker.sock`, but the approved elevated Docker path worked. Matched Fresh/B2/B3 and Fresh/B3/C2 runs were executed serially with no competing container workload. Intrusive per-operator/kernel profiling and live hardware telemetry remain unavailable. The first C2 attempts exposed and fixed double-entry, host/container-path, and CSV-field-union bugs; failed attempts did not yield reportable measurements.

## Main findings

### Fresh discrepancy: ~1.4 s versus 853 ms

These measurements are **not established as comparable**. Phase A's 1,400.16 ms is a same-observation Fresh reference used in a bounded saved-observation precision comparison; Phase B's 853.13 ms is synchronized policy latency averaged over 1,150 decisions in nine live episodes. Phase B's timer includes input preparation, one predict/generate call, action decoding and cache checks, with simulator stepping outside the timer. Source/runtime revisions, timer boundaries, warmups, thermal state, instrumentation, and full decode behavior have not been shown equivalent across Phase A and Phase B. Therefore the 547 ms numerical difference is not an attributable speedup; its measured causal contributions remain unknown.

### Full-policy latency and Level 1

| Arm | Mean policy latency | Reuse | Notes |
|---|---:|---:|---|
| B0 Fresh | 853.13 ms | 0% | 1,150 Phase B decisions |
| B1 S1 reference | 990.03 ms | 49.48% | Closed-loop reference |
| B2 O1+O2+O3 | 880.84 ms | 49.26% | 8/9 success |
| B3 true in-place | 968.79 ms | 49.32% | 8/9 success |
| C2 progressive | 958.55 ms | 49.35% | 8/9; 33.04% hidden-query reduction; 34.85% estimated matmul-FLOP reduction vs Fresh |

B3 is 87.95 ms slower than B2 in these scenario-weighted closed-loop means despite eliminating the measured full-cache snapshot-copy volume (B2: 171.5 GB; B3: 0). These are not a matched B2/B3 execution-only comparison. The existing component profile reports B2 attention-capture host timings of 30.80 ms (refresh) and 72.33 ms (reuse), versus B3 3.38 and 2.05 ms, while B2 has lower E2E latency. The component rows are explicitly non-additive and their attribution anomaly is unresolved; they must not be used as an additive explanation.

### Level 2: what is physically skipped and what is unknown

Saved shape records and source confirm that C2 reduces active query/hidden rows and K/V projection rows at progressive boundaries while preserving the full K/V context. The recorded schedule progressively compacts active rows after blocks 2, 6, 9 and 11; row counts continue downward in later layers. This verifies physical row exclusion in the implemented projection/MLP paths, not a measured runtime benefit for Llama prefill.

C2's 34.85% figure is a shape-derived matmul-FLOP estimate, not measured GPU work or latency. C2 end-to-end latency is 105.38 ms (12.35%) above B0 and 10.24 ms (1.06%) below B3, but neither comparison isolates prefill. The saved source calls the Transformers SDPA interface; it does not preserve the actual dispatched Jetson CUDA kernel. GEMM utilization, kernel choice, attention-mask cost, cache merge/compaction cost, per-layer prefill latency, and operation overlap are unmeasured.

## New matched measurements

Two bounded runs reused 36 saved RGB/mask inputs (4 per task/state cell), with five randomized repeats for Fresh/B2/B3 manager timing and three repeats for Fresh/B3/C2 prefill timing and a separate B2-only paired prefill run. All modes shared the saved observations and fixed masks. A fresh full-prefill K/V anchor was rebuilt outside the measured window and restored per call. This is an execution microbenchmark, not a replay of aged rolling-cache trajectories. C2 used previous-frame layer-15 relevance computed outside timing; selector/relevance preparation cost is excluded. The C2 harness captured one Llama prefill CUDA-event interval and synchronized full-policy wall latency.

| Matched run / arm | N | Mean wall ms | Median ms | P95 ms | Mean Llama prefill event ms |
|---|---:|---:|---:|---:|---:|
| Fresh/B2/B3 manager run — Fresh | 180 | 857.35 | 856.92 | 864.73 | see paired prefill run below |
| Fresh/B2/B3 manager run — B2 | 180 | 868.97 | 865.33 | 886.41 | see B2-only paired prefill below |
| Fresh/B2/B3 manager run — B3 | 180 | 963.73 | 960.92 | 981.61 | not captured by this runner's initial hook |
| Fresh/B3/C2 prefill run — Fresh | 108 | 852.58 | 851.52 | 858.87 | 239.25 |
| Fresh/B3/C2 prefill run — B2 | 108 | 866.50 | 864.06 | 880.46 | 251.23 |
| Fresh/B3/C2 prefill run — B3 | 108 | 939.49 | 936.42 | 955.04 | 317.77 |
| Fresh/B3/C2 prefill run — C2 | 108 | 928.54 | 905.67 | 1,006.22 | 311.72 |

The B2-only prefill run paired to the same 36 Fresh observations yielded B2−Fresh +13.92 ms wall and +11.98 ms prefill. In the C2 run, paired B3−Fresh was +86.91 ms wall / +78.53 ms prefill; C2−Fresh was +75.95 / +72.47 ms; and C2−B3 was −10.96 / −6.06 ms. These paired values characterize this rebuilt-anchor workload only. C2 was modestly faster than B3 in this sample, but remained slower than Fresh; this does not establish general end-to-end acceleration.

Caveat: the manager-only B2/B3 run disabled attention capture to isolate cache manager behavior, while the C2 comparison retained the B3/C2 relevance capture path and fixed the saved mask. Consequently, compare B2 manager-only figures with the C2 selector-inclusive figures cautiously; they do not isolate storage alone. The C2-run B3 versus C2 comparison is the closest matched Level-2 contrast.

## Answers to the requested questions

1. **Why did Fresh fall from ~1,400 ms to 853 ms?** The cause is not established. The observed numbers use different demonstrated measurement populations/scopes; no source-grounded, matched decomposition explains the difference.
2. **Are they comparable?** Not on current evidence.
3. **Measured Llama prefill latency?** On the matched runs: Fresh 239.25 ms, B2 251.23 ms, B3 317.77 ms and C2 311.72 ms. B1 prefill was not measured. B2 was captured in a separate paired run; B3/C2/Fresh were measured together. These are CUDA-event durations for the Llama forward prefill only, with hook overhead, not a per-operation layer decomposition.
4. **Dominant policy components?** No valid additive component decomposition is available. End-to-end means are available; nested component profiles are non-additive.
5. **Why is B3 slower than B2?** The 87.95 ms difference is observed but not isolated. Removal of snapshot-copy traffic alone did not predict E2E latency; remaining execution-path differences and measurement noise have not been controlled in a matched run.
6. **Does C2 physically execute fewer rows?** Yes, according to recorded active tensor dimensions and source. It maintains full K/V context; skipped FLOPs are estimates from those shapes.
7. **Why do estimated FLOPs not yield E2E speedup?** The supported answer is that estimated matmul work is not total runtime. Fixed vision/generation work, full-context attention, compaction/remapping and cache/mask work remain. Which cost dominates is unknown.
8. **Are attention or GEMM kernels responsible?** No evidence identifies either. SDPA interface is known; dispatched kernel and GEMM utilization are not.
9. **Three evidence-based next optimizations:** (i) measure and then reduce dynamic row compaction/index/remapping; (ii) profile and then optimize the actual reduced-row GEMM and SDPA dispatch; (iii) isolate task-relevance attention capture including device-to-host synchronization. These are diagnostic priorities, not demonstrated bottlenecks.
10. **Should Level 2 build on B2 or B3?** Not established. C2 currently inherits B3. Run a matched B2/B3/C2 prefill benchmark before selecting a base.

## Recommended next implementation experiment

Do not select a new base or claim acceleration yet. The minimum decisive next step is an exclusive-GPU matched-input benchmark on the Jetson: same saved observations, prompts, BF16 checkpoint/runtime, masks, source K/V snapshots and restored cache state; balanced B2/B3/C2 order; warmups; synchronized production boundaries; prefill-only timing; and a separate intrusive profile recording actual SDPA/GEMM kernels and per-layer operations. Include B0 in the same timing contract to resolve Fresh. Record temperature, clocks, power mode, memory, dependency versions, decode calls and timer definitions. Do not synchronize after every operation for the production timing result.

## Limitations and evidence links

- Fresh and Level 1 evidence: [Agent 1 Fresh audit](agent1_baseline_level1/FRESH_LATENCY_DISCREPANCY_REPORT.md), [Agent 1 Level 1 audit](agent1_baseline_level1/LEVEL1_EXECUTION_DIAGNOSIS.md).
- Full-policy and Level 2 evidence: [Agent 2 full-policy report](agent2_prefill_level2/FULL_POLICY_LATENCY_REPORT.md), [Agent 2 Level 2 diagnosis](agent2_prefill_level2/LEVEL2_PREFILL_DIAGNOSIS.md).
- Existing source experiment: commit `4325502a8b08272e280f944cc62297176654814a`.
- No new model, selector, cache policy or production implementation was changed.
