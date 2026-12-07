# P2 — Source-aligned temporal K/V replay

Status: **offline replay and exploratory gate calibration complete**. This is not closed-loop policy evaluation.

## Data and replay fidelity

- Historical E3 trajectories: 9/9; sampled targets: 54/54.
- Reused source-target token pairs measured: 8,923.
- Exact source-step map: 1342/1342 frames.
- Exact replayed action-token sequences: 1342/1342 frames (replay fidelity only; not counterfactual gate agreement).

Each selected trajectory was reconstructed from the exact saved policy RGB and logged fresh masks. For each reused token, the report separates historical context error `stored_K/V(s) − Fresh_K/V(s)` from temporal change `Fresh_K/V(s) − Fresh_K/V(t)`, and verifies the additive decomposition. The source map must exactly match the recorded per-token source steps. No actions were applied to a simulator.

## Feature-space prediction

| Feature | Mean cosine | Spearman: drift vs total K/V error | Spearman: drift vs temporal K/V error | AUC for top-decile total error |
|---|---:|---:|---:|---:|
| block23 | 0.9695 | 0.8577 | 0.8662 | 0.9746 |
| e3_block24 | 0.9777 | 0.8563 | 0.8644 | 0.9726 |
| siglip | 0.9867 | 0.5436 | 0.5343 | 0.8286 |
| fused | 0.9722 | 0.8575 | 0.8654 | 0.9753 |
| projected | 0.9662 | 0.8561 | 0.8660 | 0.9772 |

## Frozen offline gate candidate

- Selected feature: **block23**.
- Cosine threshold: **0.970**.
- High-error rejection recall: 0.953.
- Retained historical reuse candidates: 0.793.
- Selection rule: Maximum retained candidate reuse subject to >=95% rejection recall for top-decile total K/V error; ties prefer earlier feature-space order then lower refresh threshold.

The gate refreshes a current semantic/gripper background token when its cosine similarity to the visual feature stored at that token’s actual K/V source step is below the selected threshold. It does not use only the immediately preceding frame. Existing attention ranking and BG-streak-5 semantics remain unchanged. This candidate must be implemented and validated before any policy episode.

## Limitations

- Only the nine historical regression scenarios were available for calibration. This is not independent development or held-out evidence; later closed-loop comparisons on these same scenarios are regression comparisons.
- The “high error” label is the pooled upper decile of maximum K/V total relative-L2 error, a preregistered exploratory target rather than a deployment safety threshold.
- Candidate thresholds were selected from the frozen grid {0.90, 0.95, 0.97, 0.98, 0.99, 0.995}; no optical flow, tracking, or simulator oracle enters the gate.
- Offline feature drift does not prove action safety or closed-loop success. Counterfactual attention-output and action-logit effects are not inferred from K/V error alone.
- P0 measured residual differences between selective and dense-substitution execution. This remains a confound for subsequent action comparisons and is described in the numerical-parity report.
- P2 temporal-gate threshold calibration is not an independent test, and the nine-scenario comparison cannot establish generalization.

## Artifacts

- `kv_replay_validation.json`: replay coverage, hashes, and validation scope.
- `source_aligned_kv_token_errors.csv`: per reused token/source/target K/V decompositions and feature similarities.
- `kv_error_prediction_metrics.csv`: correlation and AUC summary by candidate feature.
- `temporal_gate_threshold_metrics.csv` and `temporal_gate_calibration.json`: fixed-grid operating points and preregistered selection.
- `kv_replay_trajectory_summary.csv`: scenario-level replay fidelity.
- Large native feature arrays remain in local ignored cache storage.

Replay-validation SHA-256: `1ca96bc8d532c8e9051570cfebd0c12f98ff8a3a44c5ee2eddc69c855bd9e2c0`.
