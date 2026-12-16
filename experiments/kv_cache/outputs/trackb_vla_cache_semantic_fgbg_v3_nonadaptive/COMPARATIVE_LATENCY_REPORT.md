# V3-NONADAPTIVE-01 — Uniform visual K/V reuse

Nine new V3 episodes on LIBERO Spatial. F0, V0 and V2 are historical measurements from the same scenario matrix at commit `9c4742931c65b8dff8b36e6872745b59d62a757e`.
All means in the table weight scenarios equally. The CSVs include pooled means, medians, P95, counts and matched-scenario bootstrap intervals.

| Metric | F0-Original | V0-Cache | V2-E3-Gripper | V3-NonAdaptive |
|---|---:|---:|---:|---:|
| Success | 9/9 | 7/9 | 8/9 | 8/9 |
| Prefill decoder loop (ms) | 253.94 | 208.15 | 190.39 | 183.48 |
| Auxiliary layer-loop hook (ms) | 253.94 | 209.2 | 190.81 | 181.94 |
| Subsequent decoding (ms) | 566.86 | 630.3 | 629.74 | 634.96 |
| Complete policy call (ms) | 899 | 949 | 930.79 | 914.97 |
| Paper action frequency (Hz) | 1.1039 | 1.0476 | 1.0669 | 1.0863 |
| Control loop frequency (Hz) | 1.0398 | 0.98947 | 1.0057 | 1.0231 |
| Visual K/V rows omitted (fraction) | 0 | 0.27128 | 0.39223 | 0.45869 |
| Hidden rows omitted (fraction) | 0 | 0.24033 | 0.34741 | 0.40639 |
| Estimated prefill FLOPs | 3.7869e+12 | 2.8769e+12 | 2.4712e+12 | 2.2483e+12 |
| K/V rows computed | 18,496 | 14,051 | 12,070 | 10,981 |
| K/V rows omitted | 0 | 4,444.6 | 6,426.4 | 7,515.1 |
| Active hidden rows | 9,248 | 7,025.7 | 6,034.8 | 5,490.4 |
| Omitted hidden rows | 0 | 2,222.3 | 3,213.2 | 3,757.6 |

## V3 versus V2

| Metric | Difference (V3 − V2) | Reduction | Speedup | Paired 95% interval |
|---|---:|---:|---:|---:|
| policy_latency_ms | -15.82 ms | 1.70% | 1.017× | [-41.48, +11.20] ms |
| paper_prefill_cuda_ms | -6.91 ms | 3.63% | 1.038× | [-13.23, +0.06] ms |
| common_decoder_loop_cuda_ms | -8.87 ms | 4.65% | 1.049× | [-14.93, -2.20] ms |
| subsequent_decode_cuda_ms | +5.22 ms | -0.83% | 0.992× | [-12.66, +23.97] ms |

| Task/state | F0 | V0 | V2 | V3 |
|---|---|---|---|---|
| 4/0 | Success (144) | Success (140) | Success (138) | Success (132) |
| 4/1 | Success (137) | Success (146) | Success (158) | Horizon (220) |
| 4/2 | Success (129) | Horizon (220) | Success (127) | Success (124) |
| 5/0 | Success (100) | Success (103) | Success (107) | Success (106) |
| 5/1 | Success (94) | Success (97) | Success (94) | Success (99) |
| 5/2 | Success (89) | Success (86) | Success (88) | Success (86) |
| 7/0 | Success (123) | Success (111) | Horizon (220) | Success (119) |
| 7/1 | Success (124) | Success (149) | Success (129) | Success (119) |
| 7/2 | Success (199) | Horizon (220) | Success (125) | Success (128) |

## Research findings

Visual K/V reuse changed from 39.2% to 45.9% (+6.6 percentage points).
Hidden row reduction changed from 34.7% to 40.6% (+5.9 percentage points).
Estimated prefill matmul work changed from 2.471 to 2.248 TFLOPs (-9.0%).
V3's complete policy call was +15.97 ms (+1.78%) relative to historical F0.
Task success changed from 8/9 to 8/9. The scenario table identifies recoveries and regressions.

![Observed visual K/V reuse across 32 decoder layers](per_layer_reuse.svg)

The native prefill timer includes V3 layer-zero compaction. The auxiliary hook starts after that compaction, so its interval excludes work included by the native timer. F0 uses FlashAttention 2. V2 and V3 use the same inherited manual attention fallback. Cross-run differences also include trajectory and resource conditions. V3 checks uniform per-layer row counts after each timed call, so measured control-loop frequency includes that host check. Nine regression scenarios cannot establish task equivalence or necessity on other tasks.

![Prefill decoder loop (ms)](paper_prefill_cuda_ms.svg)

![Subsequent decoding (ms)](subsequent_decode_cuda_ms.svg)

![Complete policy call (ms)](policy_latency_ms.svg)
