# Level 1 cache execution diagnosis

## Scope

This source audit uses the published runtime audit at `e4cc321d29ace1d7c13ccd47333ae10511436f8a`, its 36-input matched benchmark, and the B2/B3 implementation. No GPU work was run in this workstream. The existing matched B2/B3 result disabled attention capture in both arms, so it isolates their cache-manager path under a common fixed mask and rebuilt full-refresh anchor. It does not replay aged rolling-cache trajectories.

## Execution-path matrix

| Operation | B2, P4/O1/O2/O3 | B3, true in-place | Diagnostic implication |
|---|---|---|---|
| Prefill cache capture | `ShallowPrefillSnapshot(clone_cache=True)` deep-clones the full prefill K/V cache during the timed policy call. | `clone_cache=False` stores shallow references to K/V tensors. | B3 removes the capture copy but changes cache ownership and aliasing. |
| Selective cache destination | Persistent two-buffer pool, initialized with two `empty_like` tensors per layer/K or V. | Updates the persistent source tensor directly. | B2 alternates buffers. B3 preserves the cache tensor storage identity. |
| Full source copy per update | `destination.copy_(source)` followed by selected-row `index_copy_`. | No full tensor copy. Calls `source.index_copy_` at selected rows. | B2 has full-buffer read/write traffic each merge. B3 trades that for in-place scatter writes and source mutation. |
| Index handling | Positions converted to device `long`; bounds optionally checked. The arm also enables cached-index and production-check changes. | Positions converted to device `long`; min/max, uniqueness, source identity, tensor shape and storage signature are checked. | These checks and index construction can synchronize when scalar tensor values are read on host. Their measured cost is unknown. |
| Commit / ownership | Ping-pong output becomes next source after merging. | Transaction validates K and V writes over 32 layers, checks storage signature and commits only after successful policy inference. | B3's transaction bookkeeping and per-layer checks are additional execution differences. Cost is unknown. |
| Decode cache | `fast_policy_call_with_ids` checks prefill cache is not extended by action decoding. | Same single-generation helper; shallow prefill snapshot is distinct from generation's cache list. | Decode semantics are shared, though captured object ownership differs. |

Source locations are `p4_execution_optimization.py` lines 26–59 for B2 copy/merge, `inplace_kv_cache.py` lines 50–125 for B3 signatures and transactions, `run_level1_live.py` lines 29–33 and 414 for arm definitions and semantics, and `fast_inference.py` lines 40–65 and 157–227 for prefill capture and synchronized policy timing.

## Existing measured evidence

The closed-loop Phase B scenario-weighted means were B2 880.84 ms and B3 968.79 ms, a B3 penalty of 87.95 ms. Both achieved 8/9 and approximately 49.3% reuse. B2 recorded 171.53 GB of full-cache capture copy bytes while B3 recorded zero. These are live episode means where later observations may diverge.

The matched manager-only benchmark used the same 36 saved observations and fixed masks, rebuilt a full-refresh anchor per sample, restored it outside timing, and ran five randomized repeats. Means were Fresh 857.35 ms, B2 868.97 ms and B3 963.73 ms. The paired B3 minus B2 difference was +94.75 ms mean and +95.19 ms median. Attention capture was disabled in both selective arms. Thus attention capture cannot explain this particular manager-only gap. The measurement still includes the whole policy call, not isolated cache operations.

The matched prefill run measured Fresh 239.25 ms, B3 317.77 ms, and C2 311.72 ms. A separate B2 run measured 251.23 ms with paired Fresh 239.25 ms. B2 and B3 prefill were not measured together under one capture-enabled protocol, so these values do not isolate cache manager cost.

## What the measurements support

The measured result is that B3's complete fixed-mask policy path is slower than B2 under the manager-only protocol despite avoiding full-cache snapshot and merge copies. This establishes that removing copy volume alone does not guarantee lower latency. It does not establish that in-place storage itself causes the slowdown.

No per-operation timings exist for cache preparation, full-buffer copy, index creation, `index_select`, `index_copy_`, transaction checks, allocator activity, or synchronization. No actual memory-traffic counters were recorded. The 171.53 GB value is a byte-count accounting of full-cache copies, not measured DRAM traffic or time.

The old component profile's attention-capture rows, B2 30.80 ms refresh / 72.33 ms reuse versus B3 3.38 / 2.05 ms, are marked non-additive. The manager-only benchmark disabled capture in both arms, so these values cannot explain its +94.75 ms paired B3 penalty. The discrepancy in old capture attribution remains unresolved without a same-run capture-on/off 2×2 measurement and CUDA-event/host timing comparison.

## Answers to Level 1 questions

1. **Which measured operations explain B3's slowdown?** None are individually isolated. Only the complete manager-only policy-call difference is measured.
2. **Is in-place storage responsible?** The evidence does not isolate that. B3 also changes snapshots, update mechanics, validation, ownership checks and transaction handling.
3. **Cache-management latency?** Not directly measured. We have end-to-end differences, copy-byte counts and structural operation counts only.
4. **Attention capture and synchronization?** Not measured in the matched manager run because capture was disabled. Historical capture values are non-additive and anomalous.
5. **Current Level 1 latency candidate?** B2 remains the measured latency candidate. It is not proven to be the better next architecture because the B2/B3 difference is not decomposed and B2 copies substantial cache data.
6. **Unavailable measurements?** Individual cache op timings, actual memory bandwidth, device-side synchronization attribution, capture-on/off B2/B3 paired timings, and common-protocol B2/B3 prefill intervals.

## Minimal diagnostic measurements

The necessary follow-up is a small matched 2×2 B2/B3 by attention-capture on/off benchmark, using the same observations, prompts, fixed masks, restored anchor caches, warmup and balanced repetitions. Report wall time and Llama prefill time. Add CUDA events around B2 full-buffer copy and row scatter, B3 row scatter and transaction work, plus index construction. Keep host-side validation time separately instrumented because tensor scalar checks may synchronize. Run a separate copy/index microbenchmark with the actual K/V shapes and layouts. These measurements should use only the existing 36 inputs or a smaller representative subset and must not alter production semantics.
