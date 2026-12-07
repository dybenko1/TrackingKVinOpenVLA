# P2 temporal-gate offline selection rule

Frozen before the source-aligned K/V replay is aggregated:

- Candidate feature spaces: native block 23, E3 block 24, native SigLIP, fused, projected.
- Candidate cosine thresholds: 0.90, 0.95, 0.97, 0.98, 0.99, 0.995.
- Analysis unit: a reused token at its logged K/V source and a later sampled target observation.
- Total error: maximum of K and V per-layer mean relative-L2 error for the total source-to-current difference.
- High-error candidate: total error at or above the pooled 90th percentile across sampled reused token/source/target pairs.
- Selection: maximize retained candidate reuse subject to rejecting at least 95% of high-error candidates. If infeasible, maximize the harmonic mean of high-error rejection recall and retained reuse. Ties prefer lower incremental feature-acquisition cost where measured, then feature-space order as implemented in `analyze_p2_kv_error.py`.

No gate threshold is selected from temporal feature drift alone. The threshold is an offline diagnostic candidate, not a safety guarantee. Available records are the nine historical regression scenarios; absent separate development trajectories, calibration and any later nine-scenario comparison are not independent or blind.

The P0 selective-vs-dense action-token residual remains in force. The gate experiment must use one numerical implementation consistently and report exact numerical parity only where measured.
