# P4 — K/V execution optimization

**Evaluation type:** fixed-observation offline replay; no actions were applied to LIBERO. The common RGB inputs and masks are from the completed selected P2/P3 arm. For each observation the source snapshot is a Fresh cache from that same observation; this isolates execution behavior and is not a replay of aged rolling cache values.

Selected policy: `S1_semantic_gripper_tr20` with detector `original_e3_block24`. Observations: 36.

## Paired runtime results

| Variant | N | Mean ms | Median ms | P95 ms | Δ vs selective | Δ vs Fresh | Speedup vs Fresh | Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Fresh_OpenVLA | 36 | 1416.24 | 1400.18 | 1450.06 | — | — | 0.0 | baseline |
| selective_reference | 36 | 1501.39 | 1495.86 | 1522.05 | 0.0 | 85.15150619361384 | -0.06012496074439505 | True |
| O1_persistent_buffers | 36 | 1498.95 | 1492.27 | 1523.33 | -2.448604749925241 | 82.70290144368862 | -0.058396015819650614 | True |
| O2_cached_indices | 36 | 1480.35 | 1473.83 | 1508.52 | -21.043637197484113 | 64.10786899612974 | -0.04526617647883953 | True |
| O3_fast_validated_merge | 36 | 1460.90 | 1457.97 | 1476.51 | -40.49167700873955 | 44.6598291848743 | -0.031534033825385666 | True |
| O4_fused_kv_projection | 36 | 1569.85 | 1563.93 | 1593.59 | 68.45160931320774 | 153.6031155068216 | -0.1084582258482359 | False |
| O1_O2_O3_combined | 36 | 1413.23 | 1409.17 | 1431.63 | -88.16666735273662 | -3.0151611591228025 | 0.002128986960231588 | True |
| O1_O2_O3_O4_combined | 36 | 1463.66 | 1458.74 | 1482.12 | -37.7327246667981 | 47.41878152681575 | -0.03348211329772889 | False |

## O4 projection and O5 attention-layout audits

O4 fused selected-row K/V projection was benchmarked as a separate variant; it concatenates the frozen K/V weights at execution time, so the measured latency includes that cost and it retains no duplicate persistent projection weights. Action-token parity and paired latency acceptance are reported in `numerical_validation.json` and `optimization_ablation.csv`.
O5 finding: The active Transformers attention interface consumes dense K/V tensors and DynamicCache stores dense per-layer tensors. No installed paged/segmented K/V attention backend is exposed by this policy path. Avoiding full assembled K/V materialization would require a separate attention-kernel implementation, outside this bounded optimization experiment.
No custom paged-attention kernel was introduced. This is a backend feasibility decision, not a claim that paged K/V is impossible in other runtimes.

## Interpretation limits

The benchmark retains the same OpenVLA model, image processor, generation routine, semantic mask and attention-capture setting across selective variants. It disables the intrusive projection-row monitor during primary timing and validates projection rows and source preservation after each timed forward. P2's saved detector, temporal-gate and selection timings remain separate; this replay does not rerun detector or temporal selection.
Only an optimization that preserves exact action-token output relative to the selective reference and demonstrates a robust paired latency reduction should be retained. The machine-readable decision is in `numerical_validation.json`. Persistent buffers consume additional memory; the measured implementation is not a KV-storage redesign.

See `paired_latency_benchmark.csv`, `optimization_ablation.csv`, `runtime_component_profile.csv`, `o5_attention_layout_feasibility.json`, `configuration.json`, and `common_observation_manifest.json` for the exact comparison and provenance.
Figures: `figures/paired_latency_by_variant.png`, `figures/selection_component_costs.png` (when available), and `figures/theoretical_flop_upper_bound.png`.
The runtime breakdown combines end-to-end paired timing with selection/sidecar component measurements imported from P2. It does not claim an additive full per-kernel decomposition; GPU/CPU substage profiling remains a limitation where instrumentation was not collected.
