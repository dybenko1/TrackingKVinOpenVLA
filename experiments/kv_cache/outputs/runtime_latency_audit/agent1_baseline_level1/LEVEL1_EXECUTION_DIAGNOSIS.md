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

## Minimum decisive measurement and access blocker

Use the same saved observations, identical masks, and identical source K/V snapshots for B2 and B3. Restore cache state outside the timed region; randomized repeated order; synchronized policy-call boundary; report paired deltas. Separately time cache assembly/update and attention capture without adding per-operation global synchronization to production latency. Current session cannot run this: Docker access is denied at `/var/run/docker.sock`, and local NVIDIA initialization fails with NvRm/Nvmap errors. No unrelated process was stopped and no benchmark was launched.

## Recommendation

Do not select B3 as a latency win on the basis of zero copy bytes. Retain B2 as the current measured Level-1 latency candidate while investigating cache-update costs under matched inputs. This is an engineering recommendation, not a claim of B2/B3 causal isolation.
