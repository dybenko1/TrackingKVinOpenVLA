# E3 Global Conservative vs E2 in Hybrid R5

## Executive summary

Contemporaneous evaluation across nine LIBERO Spatial task/state cells and four arms (36 valid closed-loop episodes). Run fingerprint: `fc18cd20705e9125ff86c305f836e7ff3d4ee348a64561b8cb359cd3529c5aed`. This is a regression benchmark, not an independent holdout. The intervention compares complete E2 and E3 systems and does not isolate block-24 training causally.

| Arm | Success | Mean steps | Reuse coverage (all decisions) | KV rows omitted | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|
| fresh | 8/9 | 127.8 | 0.0% | K 0; V 0 | 1408.42 |
| oracle_r5 | 9/9 | 122.7 | 35.8% | K 3,238,272; V 3,238,272 | 1495.75 |
| e2_r5 | 8/9 | 123.2 | 8.9% | K 810,176; V 810,176 | 1514.85 |
| e3_global_r5 | 7/9 | 138.6 | 12.3% | K 1,260,896; V 1,260,896 | 1519.94 |


Full refresh decisions contribute zero actual reuse. “KV rows omitted” counts actual projection rows skipped across all 32 decoder layers. It does not imply end-to-end acceleration.

## Configuration and provenance

- OpenVLA revision: `962318cec55ac10993ff0f5f43eda9a270b4c873`; native OpenVLA DINOv2 ViT-L/14-reg4; policy uses block 23; E3 semantic branch swaps only block 24 and executes it once.
- E2: epoch 9, RAW probability threshold 0.417, SHA-256 `236f6ab9a3456e544fee8a37e20f0593be914f4d7527033f907656cf38819bb9`.
- E3: expanded development-selected epoch 26, RAW probability threshold 0.409, SHA-256 `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4`.
- CLIP ViT-B/16 text encoder SHA-256 `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`; seven-template ensemble; instruction-derived independent queries, including absent/occluded query slots at runtime.
- Fixed R5 refresh every five decisions, immutable independent full-refresh cache source, top 10% layer-15 task-relevance among current semantic background, full Q and true K/V projection skipping in 32 layers. No V2, CLEAN, PAMR, threshold tuning, or alternate cache policy.
- Exact task instructions, initial-state hashes, frozen query manifest, training-overlap audit and execution order are separate artifacts. E2/E3 training contains task/category overlap; see `task_training_overlap_audit.json`. Benchmark initial-state IDs do not trace to HDF5 demonstration IDs.

## Preflight and correctness

See `preflight_validation.json`, `policy_parity.json`, `segmentation_parity.json`, `cache_cycle_validation.json`, `dense_reference_validation.json`, and `diagnostic_record_validation.json`. The preflight must be fingerprint matched to the episodes. Full-refresh policy parity, RAW score parity and live R5 dense-reference outcomes are reported there.

## Preflight and numerical parity

The bounded dense-reference check required deterministic action-token equality for Oracle, E2 and E3, and exact equality of reused K/V rows with their immutable refresh-source tensors. BF16 logits used the predeclared tolerance `rtol=0.005, atol=0.5`; maximum absolute difference was 0.484375 for Oracle and 0 for E2/E3. The Oracle delta reflects BF16 GEMM row-shape differences between full-row and selected-row projection. This is a bounded integration check, not bitwise logit parity over the full rollout. See `dense_reference_validation.json`.

## Behavior and paired cells

See `scenario_results.csv` and `paired_scenario_comparison.csv` for every task/state and arm. Arms start from the same named initial state, then follow separate policy-dependent trajectories; results are paired by task/state, not by identical post-divergence frames. Historical Fresh/Oracle figures are in `historical_reproduction_audit.json` and are context, not substitutes for contemporaneous arms.

## Reuse, role exposure, provenance, and time

- Effective reuse and semantic-background-to-reuse conversion use the denominators in `summary.json`.
- Actual K and V projection skip totals and their denominator are in `projection_skip_metrics.csv`.
- Fractional role exposure is in `role_reuse_exposure_metrics.csv`; it is an overlap diagnostic, not evidence that a particular stale token caused a failure.
- Source step, generation and age per decision are in `cache_provenance_metrics.csv`; within-run semantic mask changes are in `temporal_consistency_metrics.csv`.
- Primary timing starts after the simulator observation exists and includes policy image transform, policy call (including semantic selection and refresh attention capture), and action decode. It excludes simulator oracle labeling, environment step, diagnostics I/O and one-time per-task text encoding. See `integrated_latency_metrics.json` and paired scenario timing. Any missing synchronization or incompatible historical timing makes a speedup claim inconclusive. Projection savings alone are not speedup.

## Deployment-query baseline and common observations

The frozen deployment-query quality diagnostic on the initial settled observation is in `deployment_query_quality_baseline.csv`; this uses GT only for analysis and does not filter runtime queries. A saved-record common-observation replay and the resulting `common_observation_replay.csv` are produced as a separate instrumented analysis stage. They are not live policy timing or closed-loop outcomes.

## Invalidated attempts

`invalidated_attempts.csv` lists preflight-only diagnostic records superseded after a 224x224 policy-RGB versus 256x256 raw-image validator mismatch. They are not included as primary episodes. No valid failed policy outcome is discarded or retried until success.

## Interpretation

Compare E2 and E3 on success overlap, per-cell steps, actual reused tokens, K/V rows, manipulation/destination exposure, common-observation replay and per-action latency. This experiment cannot establish that E3's trained block 24 alone caused any difference, cannot establish universal cache safety, and cannot claim inference speedup without trustworthy end-to-end latency evidence. Further evaluation is justified only if behavioral preservation and measured runtime trade-offs warrant it; report failures and unresolved measurement limitations without changing frozen thresholds or cache rules.

## Reproduction

Run `python run.py --mode preflight` followed by `python run.py --mode run` in the validated `trackb-v1-coco-object-20261126` container from the experiment worktree. The run entry point refuses to proceed unless a passing preflight matches the exact fingerprint. `analyze.py` aggregates saved episode artifacts without rerunning the policy. Large per-decision NPZ diagnostics remain in local ignored storage; only compact reports, metrics and selected figures are published.

---

## Addendum — E3 Global rolling cache with five-step background streak refresh

This is an additional configuration; the original four-arm results above are retained unchanged. The run uses the same E3 epoch-26 block/MLP, CLIP prompt setup, threshold 0.409, OpenVLA revision, seed 7, 220-step horizon, and nine task/state cells. It begins with one independent full refresh. Thereafter it refreshes current semantic foreground every decision and refreshes a background token on its fifth consecutive BG classification since that token's latest recomputation; the streak resets for a refreshed token. Remaining K/V rows use rolling latest-computed provenance. The 10% task-relevance protection is retained, ranked from the previous decision's layer-15 scores computed from assembled Q/K; current attention scores affect only the next decision. This carries task relevance forward without an R5 full refresh, but is a temporal-attention difference from R5 and is disclosed as such.

### Results

| Configuration | Success | Mean steps | Reuse coverage (all decisions) | K rows skipped | V rows skipped | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Fresh (previous run) | 8/9 | 127.8 | 0.0% | 0 | 0 | 1408.42 |
| E2 R5 (previous run) | 8/9 | 123.2 | 8.9% | 810,176 | 810,176 | 1514.85 |
| E3 Global R5 (previous run) | 7/9 | 138.6 | 12.3% | 1,260,896 | 1,260,896 | 1519.94 |
| E3 Global BG-streak-5 (new run) | 9/9 | 117.7 | 12.9% | 1,122,336 | 1,122,336 | 1537.05 |

The refresh rule produced **9 full refresh decisions** (one initial full refresh per episode) and **1059 policy decisions**. Per-token background streak refreshes averaged **6.63 tokens/decision**. K/V row omissions are projection work avoided, not proof of end-to-end speedup.

### Per-cell comparison (scenario-paired, not same trajectories)

| Task/state | BG-streak-5 | E3 R5 | E2 R5 | Fresh |
|---|---:|---:|---:|---:|
| 4/0 | success (125) | success (119) | success (127) | success (140) |
| 4/1 | success (139) | success (141) | fail (220) | success (145) |
| 4/2 | success (126) | success (132) | success (139) | success (130) |
| 5/0 | success (102) | success (96) | success (102) | success (105) |
| 5/1 | success (91) | success (96) | success (95) | success (89) |
| 5/2 | success (79) | fail (220) | success (91) | success (90) |
| 7/0 | success (135) | success (99) | success (110) | success (111) |
| 7/1 | success (118) | success (124) | success (106) | success (120) |
| 7/2 | success (144) | fail (220) | success (119) | fail (220) |

### Interpretation and limitations

The comparison reuses the established nine-cell regression benchmark and is not a blind holdout. Arms share task, initial state and seed, but their actions cause post-initial trajectories to diverge. Interpret success and step differences as scenario-level comparisons, not matched-frame causal effects. Timing also includes this implementation's rolling and attention work; compare only with caution. Full per-decision metrics and configuration are in `bg_streak5/`. No training or checkpoint changes were made.

Configuration, smoke validation, per-scenario metrics, paired table, summary and durable run status are stored in `bg_streak5/`.

---

---

## Addendum — E3 BG-streak-5 foreground-threshold comparison

This additive comparison tests the five requested external FG probability thresholds under the rolling BG-streak-5 policy. The table also includes Fresh, E2 R5, and E3 Global R5 from their prior run, plus the 0.409 BG-streak-5 baseline. The prior-run controls were not rerun. The E3 score remains `sigmoid(cosine)`; only the classification comparison changes. A patch is semantic FG when the maximum score across the task's queries is at least the listed threshold. Each threshold has its own independent nine-scenario run directory. FG/BG fractions are unavailable for Fresh because it has no semantic classifier; em dashes are used rather than inferred values.

### Results

| Configuration | FG threshold | Mean FG patches / 256 | FG classified | BG classified | Success | Mean steps | Actual reuse | K/V rows skipped | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fresh, previous run | — | — | — | — | 8/9 | 127.8 | 0.00% | 0 / 0 | 1408.42 |
| E2 R5, previous run | 0.417 | 224.1 | 87.5% | 12.5% | 8/9 | 123.2 | 8.92% | 810,176 / 810,176 | 1514.85 |
| E3 Global R5, previous run | 0.409 | 211.8 | 82.7% | 17.3% | 7/9 | 138.6 | 12.34% | 1,260,896 / 1,260,896 | 1519.94 |
| E3 Global BG-streak-5, original threshold run | 0.409 | 211.3 | 82.5% | 17.5% | 9/9 | 117.7 | 12.94% | 1,122,336 / 1,122,336 | 1537.05 |
| E3 Global BG-streak-5 threshold 0.430 | 0.430 | 132.2 | 51.6% | 48.4% | 7/9 | 143.3 | 35.10% | 3,709,568 / 3,709,568 | 1530.32 |
| E3 Global BG-streak-5 threshold 0.450 | 0.450 | 79.8 | 31.2% | 68.8% | 7/9 | 138.3 | 49.69% | 5,068,224 / 5,068,224 | 1529.10 |
| E3 Global BG-streak-5 threshold 0.475 | 0.475 | 61.0 | 23.8% | 76.2% | 6/9 | 145.0 | 54.99% | 5,878,912 / 5,878,912 | 1544.42 |
| E3 Global BG-streak-5 threshold 0.500 | 0.500 | 35.2 | 13.7% | 86.3% | 8/9 | 139.8 | 62.23% | 6,412,992 / 6,412,992 | 1534.57 |
| E3 Global BG-streak-5 threshold 0.525 | 0.525 | 16.2 | 6.3% | 93.7% | 5/9 | 163.1 | 67.53% | 8,120,928 / 8,120,928 | 1538.80 |

The predicted FG/BG columns are classification proportions averaged over each run's policy decisions. They are not segmentation accuracy. The actual reuse column includes the attention-protection and fifth-consecutive-BG refresh rules, so it is not equal to predicted BG percentage. K/V row omissions are projection work avoided and do not by themselves establish end-to-end acceleration.

### Protocol and limitations

Each threshold uses the established tasks 4, 5, and 7 with initial states 0, 1, and 2, seed 7, horizon 220, frozen checkpoints, task prompts, rolling cache semantics, top-10% attention protection, and BG streak limit 5. Closed-loop trajectories can diverge, so comparisons are scenario-paired, not identical-frame causal comparisons. This is the established regression benchmark, not a blind holdout. No training or model/checkpoint modification was performed.

Per-threshold full metrics are under `bg_streak5/threshold_sweep/threshold_0pXXX/`; aggregate machine-readable results are in `threshold_sweep/summary.json`, `threshold_summary.csv`, and `per_scenario_metrics.csv`.

## Addendum — Mechanistic failure diagnosis

The bounded mechanistic diagnosis is **complete with documented limitations**. See [`failure_diagnosis/DIAGNOSTIC_REPORT.md`](failure_diagnosis/DIAGNOSTIC_REPORT.md), [`failure_diagnosis/README.md`](failure_diagnosis/README.md), [`failure_diagnosis/RUN_STATUS.json`](failure_diagnosis/RUN_STATUS.json), and the cross-threshold, teacher-forced, role-grounding, and source-history metrics. The evaluation adds same-observation replays, per-query frozen-model scoring on 216 saved observations, historical-source K/V interventions, exact source/temporal drift cross terms, and visual comparisons. Query omissions affect semantic masks, but task-success effects remain inconclusive; source-time/temporal K/V discrepancies are measured, while attention-feedback corrections show no consistent action-error benefit. Fixture-specific oracle masks and per-frame manipulation-phase labels are unavailable. No training, new policy-controlled rollouts, or production cache changes were made.


## Addendum — E3 Global BG-streak-5 pure-semantic threshold sweep

The isolated pure-semantic BG-streak-5 sweep is complete: four thresholds (0.430/0.450/0.475/0.500), with task relevance and gripper protection disabled, across the same nine LIBERO Spatial task/state scenarios. See [`bg_streak5/threshold_sweep_no_task_relevance/EXPERIMENT_REPORT.md`](bg_streak5/threshold_sweep_no_task_relevance/EXPERIMENT_REPORT.md) and its paired comparison CSV. The historical task-relevance runs are not contemporaneous controls; latency differences are descriptive. No model training, policy-weight changes or oracle-mask-dependent selection was used.


## Addendum — E3 @0.475 gripper-protection and task-relevance ablation

The four-arm regression experiment completed all 36 episodes (nine task/state scenarios per arm). Full report: [`bg_streak5/gripper_relevance_ablation/EXPERIMENT_REPORT.md`](bg_streak5/gripper_relevance_ablation/EXPERIMENT_REPORT.md); compact metrics and configuration are in that directory. The current rerun baseline was 7/9, differing from the historical 6/9 because task 7/state 2 succeeded this time.

| Arm | Success | Mean steps | Actual reuse, all decisions | Mean latency |
|---|---:|---:|---:|---:|
| Baseline: 10% relevance | 7/9 | 137.2 | 55.61% | 1547.7 ms |
| Gripper 3×3 + 10% relevance | 8/9 | 129.4 | 54.83% | 1538.8 ms |
| 20% relevance | 7/9 | 140.7 | 48.78% | 1537.4 ms |
| Combined gripper + 20% relevance | 9/9 | 115.7 | 49.37% | 1544.0 ms |

Detector fallback caused 6 full-refresh decisions in the gripper arm and 5 in combined. Complete selection overhead was 4.85 ms and 5.40 ms respectively. The combined arm had the highest observed success but sacrificed 6.24 percentage points of reuse versus contemporaneous baseline. Since the benchmark is small and trajectories diverged, this is not causal evidence; none of the arms demonstrated net inference acceleration. All prior results remain preserved.

<!-- E3-RP-GRIPPER-ABLATION:START -->

## E3-RP gripper / task-relevance ablation

Three new 9-scenario regression arms were evaluated with the frozen threshold 0.475, the existing gripper head, and BG-streak-5 rolling K/V. The historical original-E3 + gripper + TR20% reference was not rerun.

| Configuration | Success | Mean steps | Semantic FG | Actual reuse | Mean latency |
|---|---:|---:|---:|---:|---:|
| Historical original E3 + gripper + TR20% | 9/9 | 115.7 | 22.3% | 49.4% | 1544.0 |
| A_original_e3_gripper_tr0 | 7/9 | 149.1 | 23.8% | 60.4% | 1553.6 |
| B_robotics_prompts_gripper_tr0 | 7/9 | 152.8 | 23.0% | 61.2% | 1553.4 |
| C_robotics_prompts_gripper_tr20 | 6/9 | 150.9 | 25.2% | 47.7% | 1556.9 |

This is a scenario-paired regression comparison, not a blind holdout; historical trajectories were collected earlier and are not contemporaneous. See `bg_streak5/e3_rp_gripper_ablation/EXPERIMENT_REPORT.md` for checkpoint provenance, preflight, per-scenario outcomes, actual K/V projection skipping, latency and limitations.

<!-- E3-RP-GRIPPER-ABLATION:END -->
