# Recommended next implementation (diagnosis only)

No production optimization was implemented.

- **Level 1 base:** keep B2 as the latency reference/candidate: 868.97 ms versus B3 963.73 ms in the 36-observation × 5-repeat manager-only comparison. The 94.75 ms gap is not operation-decomposed; do not infer that ping-pong storage is intrinsically better.
- **Level 2 base:** retain C2-on-B3 as the row-skipping candidate, not a latency winner: 311.72 ms prefill, 6.06 ms faster than B3 and 72.47 ms slower than Fresh.
- Do not combine B2 cache storage with C2 until a correctness and matched performance test exists.

## Ranked next measurements

1. Paired B2/B3 capture on/off on identical observations, masks and cache state; isolate clone/copy/scatter and validation/transaction operations with host and CUDA-event timing. This addresses the largest measured delta (+94.75 ms).
2. Correlate C2 active rows and per-layer operation shapes with CUDA launches for Q/K/V/O/MLP/SDPA; compare each compaction boundary against the following computation. This addresses +72.47 ms C2−Fresh prefill.
3. Capture on/off B2/B3/C2 control that separates attention score computation, score materialization, CPU transfer and synchronization. Historical capture timings were non-additive.

These are measurement proposals; no cause is asserted before those controls.
