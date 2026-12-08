# Agent 1 — Level 1 Execution Diagnosis (Evidence-First)

## Results and storage paths

The Phase B report gives B2 at 880.837 ms and B3 at 968.785 ms, a scenario-weighted difference of **87.948 ms**. Both report 8/9 success; B2/B3 reuse is 49.26%/49.32%. B3 skips slightly more K/V rows and records zero full-cache capture-copy bytes, versus 171.53 GB reported for B2. The live closed-loop paths are scenario-matched, not identical-observation timing experiments; trajectories may diverge.

## Execution-path findings

- **B1 reference:** reference rolling merge with an owned/deep prefill snapshot. The recorded capture-copy metric is 157.84 GB across the matrix.
- **B2 optimized:** P4 ping-pong buffers plus O1/O2/O3 optimizations, cached indices, and owned prefill snapshots. Recorded capture-copy metric is 171.53 GB. It is the fastest selective Level-1 arm in the completed regression matrix.
- **B3 true in-place:** shallow prefill cache list snapshot, retaining tensor storage, then transactional `index_copy_` writes into persistent K/V tensors. Source checks ensure all 32 layers and K/V are written, and the rolling cache tensor identity is preserved. Successful-step full-cache capture copy bytes are zero.

These differences confirm that removing snapshot copies alone was insufficient to reduce measured policy latency. They do **not** show which other operation caused B3's 87.95 ms gap.

## Component profile anomaly

`runtime_component_profile.csv` reports attention-capture means of 30.80 ms refresh / 72.33 ms selective for B2 versus 3.38 / 2.05 ms for B3. These are attributed component measurements and are explicitly marked non-additive. The run-level end-to-end values do not support treating those figures as exclusive additive costs. Until the timer placement, synchronization, and aggregation paths are compared line-by-line, the anomaly is unverified instrumentation attribution rather than a confirmed B2 compute cost.

## Confirmed versus plausible causes

**Confirmed:** B3's storage strategy removes measured full-cache capture copies; B2 and B3 still use different cache managers/update paths; B3 has lower reported peak memory; B2 is faster in the episode matrix.

**Plausible, unmeasured:** B3's per-layer `index_copy_` writes, transaction validation/signature checks, cache-list ownership checks, allocator behavior, or cache/tensor memory traffic may erase the copy savings. Kernel launches/synchronization could also matter. No per-op profile currently isolates these mechanisms.

**Not supported yet:** asserting that `index_copy_` or any single storage operation accounts for all 87.95 ms.

## Matched execution measurement (completed)

We ran the validated container serially over 36 saved exact RGB/mask pairs (4 per scenario), with 5 randomized repeats per Fresh/B2/B3. Each trial restored a clone of a common fresh-prefill anchor outside the synchronized wall timer. No aged rolling K/V snapshots were saved, so this is a manager-execution microbenchmark, not a production aged-cache replay.

| Arm | Mean wall | Median | P95 |
|---|---:|---:|---:|
| Fresh | 857.35 ms | 856.92 ms | 864.73 ms |
| B2 | 868.97 ms | 865.33 ms | 886.41 ms |
| B3 | 963.73 ms | 960.92 ms | 981.61 ms |

Paired B3−B2 = 94.75 ms mean / 95.19 ms median; B2−Fresh = 11.63 ms; B3−Fresh = 106.38 ms. These numbers are from this rebuilt-anchor run and must be kept separate from historical closed-loop means. The manager comparison disables attention capture to isolate cache-update behavior; it does not attribute the gap to a specific operation.

CUDA prefill timing was later added for B2 with a corrected `inputs_embeds` event hook: B2 was 251.23 ms mean; paired Fresh from the same manifest was 239.25 ms, +11.98 ms. The B2/B3 manager run did not capture prefill events for its first pass; B3 prefill is measured in the separate relevance-enabled C2 run at 317.77 ms and is not a like-for-like B2 prefill comparison. Cache assembly/update, attention capture, and individual storage operation contributions remain unisolated.

## Recommendation

Do not select B3 as a latency win on the basis of zero copy bytes. Retain B2 as the current measured Level-1 latency candidate while investigating cache-update costs under matched inputs. This is an engineering recommendation, not a claim of B2/B3 causal isolation.
