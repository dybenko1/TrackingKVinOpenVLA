# P2 — Semantic-temporal K/V reuse policy evaluation

**Status: completed regression evaluation.** The nine LIBERO Spatial cells are a previously used regression benchmark, not a blind holdout. Each arm follows its own trajectory; scenario differences are paired by task/state/seed, not identical trajectories.

## Configuration

- Original E3 Expanded epoch-26 semantic checkpoint; RAW sigmoid cosine threshold 0.475.
- Frozen gripper detector and existing 3×3 mask; BG-streak-5; rolling per-token K/V source.
- Source-aligned temporal feature: `block23` at cosine threshold `0.97`.
- Four selective arms: attention protection disabled or 20%, each with temporal gating disabled or enabled; plus contemporaneous Fresh OpenVLA.
- Same task IDs 4/5/7, initial states 0/1/2, seed 7, 10 settling actions and horizon 220.
- The temporal gate refreshes only eligible semantic/gripper BG whose current feature differs from its actual stored K/V source below the frozen threshold. Fresh K/V source steps and feature source steps were checked at every decision.

## Results

| Configuration | Success | Mean steps | Actual visual reuse | Mean latency (ms) | Temporal feature / tau |
|---|---:|---:|---:|---:|---|
| Fresh OpenVLA | 8/9 | 127.8 | 0.00% | 1397.02 | — |
| S0_semantic_gripper_tr0 | 7/9 | 149.1 | 60.52% | 1553.99 | block23 / 0.970 |
| S1_semantic_gripper_tr20 | 9/9 | 115.7 | 49.37% | 1623.43 | block23 / 0.970 |
| T0_semantic_temporal_gripper_tr0 | 8/9 | 135.2 | 55.82% | 1906.61 | block23 / 0.970 |
| T1_semantic_temporal_gripper_tr20 | 7/9 | 142.6 | 44.88% | 1923.83 | block23 / 0.970 |

## Interpretation constraints

- The contemporaneous Fresh arm includes the projection-row monitor; its timings are compared only within this run and are not directly equated to historical timing.
- The temporal gate was calibrated on the same nine historical regression trajectories because no separate offline trajectories were available. The policy outcomes therefore remain regression results, not independent validation.
- P0 showed that selective projection and dense substitution are not fully action-equivalent: exact decoded action tokens agreed on 100/108 observations. This numerical residual is a confound for behavior attribution and remains disclosed.
- Reuse percentage and omitted K/V projection rows are not equivalent to end-to-end acceleration. Reported latency includes the complete policy call.
- This evaluates the combined policy; outcomes cannot isolate causal effects of individual tokens or mechanisms.

## Artifacts

- `p2_final_comparison.csv`: compact five-configuration summary.
- `scenario_results.csv`, `per_decision_metrics.csv`, `role_protection_metrics.csv`, `projection_skip_metrics.csv`: complete episode and decision metrics.
- Per-arm episode JSON and aligned diagnostic NPZ files are local ignored artifacts under each arm directory.
- `RUN_STATUS.json` records completion. Raw datasets and checkpoints are not published.

- Final comparison SHA-256: `fae60a2c186f06fe6b2af58cb0bd1ee13d583915f14b788f51754dfecdbe45ec`.
