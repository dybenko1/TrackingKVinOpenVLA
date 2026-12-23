# MEM-03C — Early-layer reuse opportunity

All values here come from an exact deterministic replay over frozen V2 records. They describe counterfactual row counts, source metadata, and DINO feature distances under unchanged inputs; they are not measured K/V error, latency, policy success, or actual counterfactual model execution.

Validation: 200 episodes, 42376 decisions, 296632 policy rows; zero invariant failures. The 7 policies are V2, KEEP-A, and KEEP-B admission B0/B25/B50/B75/B100. The counterfactual summary is valid=True; retained-row quantile replay is valid=True with 296632 row vectors checked.

## Frozen KEEP-B selection

Selection used calibration tasks only: choose the largest B in {0, 25, 50, 75, 100} whose task-equal mean of episode-level retained layer-patch source-drift P95 is no higher than KEEP-A. Selected **B50**. Assessment data was not used for selection. Assessment numbers below are retrospective shared-partition results, not independent validation.

| Partition | Policy | Additional omitted hidden-state rows/decision vs V2 | Source age mean | Source age P95 | Task-equal mean episode source-drift P95 |
|---|---|---:|---:|---:|---:|
| calibration | KEEP_A | 0.000 | 67.173 | 162.990 | 0.50419 |
| calibration | B0 | 0.000 | 67.173 | 162.990 | 0.50419 |
| calibration | B25 | 48.399 | 67.264 | 163.120 | 0.50255 |
| calibration | B50 | 98.854 | 67.262 | 163.250 | 0.50158 |
| calibration | B75 | 148.268 | 67.130 | 163.280 | 0.50479 |
| calibration | B100 | 394.124 | 65.142 | 162.400 | 0.60687 |
| assessment | KEEP_A | 0.000 | 68.022 | 165.820 | 0.49977 |
| assessment | B0 | 0.000 | 68.022 | 165.820 | 0.49977 |
| assessment | B25 | 49.447 | 68.108 | 166.000 | 0.49815 |
| assessment | B50 | 100.833 | 68.082 | 166.108 | 0.49775 |
| assessment | B75 | 151.216 | 67.947 | 166.190 | 0.50002 |
| assessment | B100 | 405.929 | 65.886 | 165.190 | 0.59880 |

## Per-layer computational accounting

The complete per-layer row table is [`mem03c_per_layer_row_counts.csv`](mem03c_smoke2/mem03c_per_layer_row_counts.csv); sequence-length distributions and alignment-bin crossings are in [`mem03c_layer_workload.csv`](mem03c_smoke2/mem03c_layer_workload.csv). K and V projection rows are reported separately and are not added together as hidden-state savings. Only K/V linear projection FLOPs are estimated; full-context attention and Q work remain. The estimates do not predict Jetson latency.

For B admission, earlier-layer admissions may add hidden-state rows omitted at layers 2–5. Where the per-layer counts return to the KEEP-A budget, later-layer omission is membership substitution, not additional compute reduction. See [`mem03c_accounting_summary.csv`](mem03c_smoke2/mem03c_accounting_summary.csv) and the plotted layer curves.

## Recommendation and uncertainty

The frozen rule selects B50. This is a feature-drift-constrained offline operating point only; it is not evidence that that admission preserves K/V representations or closed-loop behavior. The unselected B values show the trade space in [`mem03c_task_policy_summary.csv`](mem03c_smoke2/mem03c_task_policy_summary.csv), [`mem03c_episode_drift_quantiles.csv`](mem03c_smoke2/mem03c_episode_drift_quantiles.csv), and [`mem03c_task_cluster_bootstrap.csv`](mem03c_smoke2/mem03c_task_cluster_bootstrap.csv). A controlled KEEP-B closed-loop evaluation must still measure actual K/V error, action behavior, and latency before adoption.

![Layer-wise additional omitted rows](figures_mem03/mem03c_early_layer_row_opportunity.svg)

![Omissions versus retained-row drift](figures_mem03/mem03c_source_drift_tradeoff.svg)
