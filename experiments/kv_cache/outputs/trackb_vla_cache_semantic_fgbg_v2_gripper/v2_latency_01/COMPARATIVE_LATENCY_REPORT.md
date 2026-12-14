# V2-LATENCY-01 — Comparative closed-loop latency

All 27 episodes completed on the fixed LIBERO Spatial regression matrix.
Each displayed latency and compute value weights the nine scenarios equally.
See the CSVs for decision counts, pooled mean, median, P95 and paired scenario uncertainty.
The arms follow their own closed-loop trajectories.

| Metric | F0-Original | V0-Cache | V2-E3-Gripper |
|---|---:|---:|---:|
| Task success | 9/9 | 7/9 | 8/9 |
| Paper-scope prefill-loop CUDA elapsed (ms) | 254 | 208 | 190 |
| Auxiliary hook interval (ms) | 254 | 209 | 191 |
| Subsequent decoding CUDA span (ms) | 567 | 630 | 630 |
| Historical policy latency (ms) | 899 | 949 | 931 |
| Paper-defined action frequency (Hz) | 1.1 | 1.05 | 1.07 |
| Visual K/V reuse fraction across all layers | 0 | 0.271 | 0.392 |
| Hidden row reduction fraction | 0 | 0.24 | 0.347 |
| Measured control loop frequency (Hz) | 1.04 | 0.989 | 1.01 |
| Estimated prefill FLOPs | 3.79e+12 | 2.88e+12 | 2.47e+12 |
| Omitted prefill K/V rows per decision | 0 | 4.44e+03 | 6.43e+03 |
| Omitted prefill hidden rows per decision | 0 | 2.22e+03 | 3.21e+03 |

## Relative latency

A negative paired difference favors the treatment. Intervals resample the nine scenario pairs.
The reported paper comparison is 51.91 to 31.83 ms (38.7% lower), and 4.23 to 4.59 Hz.
These external numbers are hardware and protocol specific.

| Metric | Control | Treatment | Reduction | Speedup | Paired difference in ms (95% interval) |
|---|---|---|---:|---:|---:|
| policy_latency_ms | F0-Original | V0-Cache | -5.56% | 0.947× | 49.99 [30.97, 73.95] |
| paper_prefill_cuda_ms | F0-Original | V0-Cache | 18.03% | 1.220× | -45.79 [-49.82, -40.64] |
| common_decoder_loop_cuda_ms | F0-Original | V0-Cache | 17.62% | 1.214× | -44.74 [-48.89, -39.69] |
| subsequent_decode_cuda_ms | F0-Original | V0-Cache | -11.19% | 0.899× | 63.44 [50.41, 81.51] |
| policy_latency_ms | F0-Original | V2-E3-Gripper | -3.54% | 0.966× | 31.79 [21.51, 43.57] |
| paper_prefill_cuda_ms | F0-Original | V2-E3-Gripper | 25.03% | 1.334× | -63.55 [-65.40, -61.39] |
| common_decoder_loop_cuda_ms | F0-Original | V2-E3-Gripper | 24.86% | 1.331× | -63.14 [-64.98, -60.98] |
| subsequent_decode_cuda_ms | F0-Original | V2-E3-Gripper | -11.09% | 0.900× | 62.88 [55.69, 71.16] |
| policy_latency_ms | V0-Cache | V2-E3-Gripper | 1.92% | 1.020× | -18.20 [-35.79, -2.80] |
| paper_prefill_cuda_ms | V0-Cache | V2-E3-Gripper | 8.53% | 1.093× | -17.76 [-21.62, -14.80] |
| common_decoder_loop_cuda_ms | V0-Cache | V2-E3-Gripper | 8.79% | 1.096× | -18.39 [-22.16, -15.27] |
| subsequent_decode_cuda_ms | V0-Cache | V2-E3-Gripper | 0.09% | 1.001× | -0.55 [-13.28, 10.49] |

## Measured effects

V2 versus V0 on the native upstream prefill timer changed by -17.76 ms (scenario-paired 95% interval -21.62 to -14.80 ms).
V2 versus V0 on the full policy timer changed by -18.20 ms (scenario-paired 95% interval -35.79 to -2.80 ms).
V2 versus official OpenVLA on the released-code prefill scope changed by -63.55 ms (scenario-paired 95% interval -65.40 to -61.39 ms).
V2 versus official OpenVLA on the full policy timer changed by +31.79 ms (scenario-paired 95% interval +21.51 to +43.57 ms).

| Task/state | F0 | V0 | V2 |
|---|---|---|---|
| 4/0 | Success | Success | Success |
| 4/1 | Success | Success | Success |
| 4/2 | Success | Horizon | Success |
| 5/0 | Success | Success | Success |
| 5/1 | Success | Success | Success |
| 5/2 | Success | Success | Success |
| 7/0 | Success | Success | Horizon |
| 7/1 | Success | Success | Success |
| 7/2 | Success | Horizon | Success |

## Interpretation

The narrow decoder-loop metric excludes vision, selection, final normalization, vocabulary projection and later action tokens. Changes in this interval affect only part of the full policy call. The primary comparison uses the native fork event delta for V0 and V2 and the matching logical layer-loop hook interval for F0. The auxiliary hook span on the cache fork additionally includes the synchronization and logging after the native end event. Its difference from the native timer is reported as a sensitivity check and is not attributed to extra model work.
Backend differences between official OpenVLA and the cache fork affect latency attribution. Review the runtime manifests before attributing a cross-backend difference to token pruning alone.
The nine scenarios characterize regressions, and equal success counts cannot establish equivalence. An OFT transfer would require a fresh timing and closed-loop comparison under its own action head and generation path.

[Paper timing verification](PAPER_LATENCY_MEASUREMENT_VERIFICATION.md)

![Paper-scope prefill-loop CUDA elapsed (ms)](paper_prefill_cuda_ms.svg)
![Auxiliary hook interval (ms)](common_decoder_loop_cuda_ms.svg)
![Subsequent decoding CUDA span (ms)](subsequent_decode_cuda_ms.svg)
![Historical policy latency (ms)](policy_latency_ms.svg)
