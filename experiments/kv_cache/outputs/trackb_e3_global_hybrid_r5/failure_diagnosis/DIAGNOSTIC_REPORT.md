# Mechanistic Diagnosis of Selective Visual KV Reuse Failures

**Status: COMPLETE WITH DOCUMENTED LIMITATIONS.** The bounded required replays, role-score evaluation, and interventions are complete. Remaining unavailable measurements are itemized in `RUN_STATUS.json` and `diagnostic_data_gaps.csv`; this is not a full-population causal estimate.

## Executive summary

- **A — Incomplete semantic queries: partially supported.** Task 4 omits cabinet/drawer and Task 5 omits ramekin. On 216 saved frames, diagnostic query expansion raised pooled task-role union recall at threshold 0.409 from 87.9% to 97.2%, but increased mean protected foreground coverage from 83.2% to 92.2%. At 0.475, recall rose only 3.6%→6.6%; at 0.500 it stayed about 1.9%. The missing fixtures have no dedicated oracle role masks; selected query/action interventions do not establish task-success benefit.
- **B — Contextual inconsistency: mechanistically observed, behavioral cause inconclusive.** Recomputed-token hidden-state MAE versus Fresh rises from 0.00683 in LLM layers 0–7 to 0.21009 in 24–31. In rolling reuse rows, final-layer-group mean source-context K/V MAE is 0.0202/0.0180 while temporal-drift MAE is 0.2426/0.2161. The exact vector cross term is negative there, indicating average partial cancellation. B1 historical-source replacement changed decoded error by zero in six cells; B2 current-Fresh all-layer injection modestly reduced mean translation/rotation discrepancy by 0.01181/0.00421. This is not task-success evidence.
- **C — Attention feedback: distortion measured; harmful effect unsupported by this bounded evidence.** Attention rankings are highly correlated but the protected set changes. Previous-step Fresh-attention and sequential attention comparisons did not show consistent error reduction; scenario-clustered intervals include zero. Teacher-forced JS increases with threshold (0.00504, 0.05968, 0.07566 for full-vocabulary JS at 0.409/0.475/0.500).
- No new policy-controlled actions were applied. Greater Fresh agreement is not proof of better task success. See the completion addendum and `RUN_STATUS.json` for counts and remaining measurement limitations.

## Provenance and reconstruction

- Worktree reference HEAD: `5ed18e746185944b5c2b7da57fd50c9c31e62fbf`. Parent published commits: four-arm R5 `ba7302e398621a9760facbbf09954d8f0901b478`, BG-streak `24b6582918c5736b5e0dd3c4a533314e2d187922`, threshold sweep `1e90fca5f88b4697a8851401a06e1e4e00929c7f`.

- Reconstructed trajectories: 18/18 complete; step counts match in 18/18; initial settled RGB and simulator state exactly match the retained four-arm R5 captures for 18/18. Source BG-streak records lack per-frame RGB/state checksums, so whole-sequence identity to the historical BG-streak run cannot be claimed. The initial CPU-only attempt failed because the LIBERO instance renderer requires EGL; the corrected replay ran with the existing EGL device and no OpenVLA policy inference.

- Data was replayed offline; no new policy-controlled simulator rollout, training, threshold tuning, or cache-policy change was performed.

- Recorded-action deterministic self-replay: `complete`; state hashes exact in 18/18, full RGB hashes exact in 15/18, terminal flags match in 18/18 comparable episodes. RGB mismatches do not coincide with simulator-state mismatches in this self-replay; these are checks against reconstructed captures, not original BG-streak RGB hashes.

## Selected historical episode outcomes

| Threshold | Task/state | Success | Decisions | Mean actual reused visual tokens |
|---|---:|---:|---:|---:|
| 0.409 | 4/0 | success | 125 | 9.7% |
| 0.409 | 4/1 | success | 139 | 13.8% |
| 0.409 | 4/2 | success | 126 | 12.4% |
| 0.409 | 7/2 | success | 144 | 9.9% |
| 0.409 | 7/0 | success | 135 | 16.7% |
| 0.409 | 5/2 | success | 79 | 10.2% |
| 0.475 | 4/0 | failure | 220 | 55.0% |
| 0.475 | 4/1 | success | 134 | 57.2% |
| 0.475 | 4/2 | failure | 220 | 56.1% |
| 0.475 | 7/2 | failure | 220 | 50.0% |
| 0.475 | 7/0 | success | 94 | 51.6% |
| 0.475 | 5/2 | success | 94 | 58.5% |
| 0.500 | 4/0 | success | 123 | 62.1% |
| 0.500 | 4/1 | failure | 220 | 60.8% |
| 0.500 | 4/2 | success | 172 | 62.0% |
| 0.500 | 7/2 | success | 137 | 61.9% |
| 0.500 | 7/0 | success | 210 | 62.5% |
| 0.500 | 5/2 | success | 80 | 63.1% |

These are outcomes from the already completed threshold experiments, included to define the selected reversal/degradation/control cells. They are not the outcome of the diagnostic counterfactuals.

## A — Semantic query coverage and effective reuse exposure

The frozen task manifest extracts generic “bowl” for the black-bowl instructions. Task 4 omits the instruction-named cabinet and drawer; Task 5 omits the ramekin. Task 7 explicitly queries the stove. This is evidence of a lexical mapping gap, not proof those objects were semantically missed.

| Threshold | Role | Equal-cell mean of pooled role occupancy in actual reuse |
|---|---|---:|
| 0.409 | manipulated_objects | 10.7% |
| 0.409 | destination_objects | 24.8% |
| 0.409 | robot_arm | 3.4% |
| 0.409 | robot_gripper | 4.4% |
| 0.409 | robot_mount | 4.9% |
| 0.475 | manipulated_objects | 55.3% |
| 0.475 | destination_objects | 68.3% |
| 0.475 | robot_arm | 60.2% |
| 0.475 | robot_gripper | 53.9% |
| 0.475 | robot_mount | 47.3% |
| 0.500 | manipulated_objects | 73.1% |
| 0.500 | destination_objects | 66.4% |
| 0.500 | robot_arm | 68.7% |
| 0.500 | robot_gripper | 69.5% |
| 0.500 | robot_mount | 60.9% |

The role statistic is the per-scenario ratio of fractional oracle role occupancy that landed in the actual logged K/V reuse set, averaged equally over the six selected cells. It is not semantic recall, object tracking, or evidence of causation. The reconstructed role masks report zero valid fractional mass for `task_relevant_fixtures` and `task_relevant_objects`; those roles are therefore not interpretable here. The row-level data and exposure by source age are in `effective_role_exposure.csv` and `transition_source_age_metrics.csv`.

The BG-streak JSON lacks semantic foreground token identities. Frozen inference therefore recomputed per-query and semantic-union score maps on the saved RGB frames; historical attention/streak attribution is read from the original decision records/replays rather than inferred from those rescored masks. On the selected frozen step-1 Task 4 frames, adding cabinet/drawer phrases expanded FG by 40–60 cells, 36–56 of which had been reused under the original query set. Across those added cells, 47–54 had zero occupancy in the available seven role masks; the role set does not label cabinet/drawer, so this cannot identify whether those predictions protect the omitted fixture or unrelated image content. In the selected Task 5 step-1 frame, adding `ramekin` changed no FG cell. `query_intervention_metrics.csv` gives all 16 score-map variants.

## B — Dense reference and bounded representation comparison

- Bounded diagnostic matrix status: `complete`, 18/18 cases. Each case is one predeclared adjacent observation pair: full Fresh source at step 0, recorded BG-streak freshness mask at step 1.

- The production selective projection and dense-project-then-substitute reference use the same current hidden states, mask, source rows, position indices, and backend. The row substitution/indexing logic is aligned, but BF16 projection results are not numerically identical when GEMM row counts differ; see `rolling_dense_equivalence_metrics.csv`. This validates the assembly path within the measured numerical tolerance, not historical cache correctness for all episodes.

- The first bounded case projected 254 K rows/layer and 254 V rows/layer while keeping Q at 292 rows/layer; the recorded visual partition was 218 refreshed and 38 reused. The maximum selective-vs-dense assembled-cache K/V difference was zero. A SHA-256 of source cache content was unchanged across the call.

- Selective and dense-project-then-substitute paths agree on action tokens in most cells, but BF16 K/V projections show shape-dependent numerical differences: reducing the projected row count changes GEMM shape/rounding. At thresholds 0.409/0.475/0.500, action tokens match between the two paths in 6/6, 6/6, and 5/6 cells; max per-layer K/V absolute differences reach 0.0/0.375/0.25 for K and 0.0/0.1797/0.1953 for V. This is not an exact numerical-equivalence result. The full-Fresh K/V reference yields exact Fresh logits by construction and does not isolate the causal contribution of stale versus context-dependent rows.

Per-layer token-weighted L2 errors are in `layerwise_kv_error_metrics.csv`. They use feature-tensor norms and should not be interpreted as a physical action error. Fresh recomputed rows become context-dependent after earlier layers; the one-step test establishes a mechanism-consistent discrepancy but not the historical magnitude of multi-generation source-context error. The full-Fresh cache reference is not evidence that current-Fresh substitution causally fixes selective reuse, because it reconstructs the Fresh cache path. `layerwise_hidden_state_metrics.csv`, historical-source B1/B2/B3 substitutions, and multi-generation source-history replay are reported in the completion addendum. These are bounded interventions, not a full factorial evaluation.

## C — Attention distortion and limits

The bounded check computes layer-15 text-query-to-visual-key relevance from the same observation with (i) selective assembled Q/K and (ii) fully Fresh Q/K, using the Stage 3C query positions, RoPE, SDPA-compatible causal/padding mask, scaling and head/query aggregation. The first case had Pearson 0.9984, Spearman 0.9933, relative L2 4.96%, normalized JS 0.000668, with almost identical total visual attention mass (0.189736 vs 0.189632). The small JS and high rank correlation suggest modest score distortion in that one pair. The addendum separately measures exact top-10% protection-set and final refresh-mask changes over the sequential fixed-observation replay.

Four cross-Q/K score combinations are exported in `attention_qk_counterfactual_metrics.csv` for 18 cells. The step-2 C0/C1/C2 and matched-random matrix has 144 condition rows across 12 fixed observation cells; see `attention_intervention_metrics.csv`. These are single-decision frozen-observation tests, not sequential attention feedback. The evaluated conditions use identical final reuse counts per cell, so this matrix tests token choice at a fixed budget, not budget changes.

Decoded translation, rotation and gripper discrepancies are reported in separate units/columns; they are not collapsed into a mixed-unit scalar. The following comparison is descriptive and equally weights scenario/threshold cells; random controls are averaged within their three seeded draws.

| Condition | Cells/draws | Exact action-token matches | Mean translation MAE | Mean rotation MAE | Mean gripper absolute difference |
|---|---:|---:|---:|---:|---:|
| C0 previous assembled attention | 12 | 3/12 draws/cells | 0.047871 | 0.011883 | 0.000000 |
| C1 previous Fresh attention | 12 | 5/12 draws/cells | 0.036667 | 0.010022 | 0.000000 |
| C2 current Fresh attention (oracle lag removal) | 12 | 3/12 draws/cells | 0.064668 | 0.014206 | 0.000000 |
| C3 random, C0 budget | 12 | 11/36 draws/cells | 0.066917 | 0.010834 | 0.000000 |

The aggregate hides threshold-dependent reversals. The rows below compare the same six cells separately at each threshold; C3 averages three fixed seeds within each cell. Reuse budgets match within each cell, and the same seeded random masks are repeated under C0/C1/C2 labels when their added-token budgets coincide, so those labels are not independent random samples.

| Threshold | Condition | Cells/draws | Exact action-token agreement | Translation MAE | Rotation MAE | Gripper difference |
|---|---|---:|---:|---:|---:|---:|
| 0.475 | C0 assembled | 6/6 | 2/6 | 0.015005 | 0.011968 | 0.000000 |
| 0.475 | C1 previous Fresh | 6/6 | 2/6 | 0.037162 | 0.012701 | 0.000000 |
| 0.475 | C2 current Fresh | 6/6 | 1/6 | 0.059893 | 0.018693 | 0.000000 |
| 0.475 | C3 matched random, C0 budget | 6/18 | 4/18 | 0.053612 | 0.012294 | 0.000000 |
| 0.500 | C0 assembled | 6/6 | 1/6 | 0.080737 | 0.011798 | 0.000000 |
| 0.500 | C1 previous Fresh | 6/6 | 3/6 | 0.036171 | 0.007343 | 0.000000 |
| 0.500 | C2 current Fresh | 6/6 | 2/6 | 0.069444 | 0.009720 | 0.000000 |
| 0.500 | C3 matched random, C0 budget | 6/18 | 7/18 | 0.080222 | 0.009374 | 0.000000 |

## Hypothesis evidence assessment

| Hypothesis | Assessment | Quantitative evidence | Remaining evidence needed |
|---|---|---|---|
| A: incomplete queries | **Partially supported** for query omissions and score-map sensitivity; effect on failures remains inconclusive. | Task 4 omits cabinet/drawer and Task 5 omits ramekin. Across 216 frames, query expansion changes task-role recall/FG coverage from 87.9%/83.2% to 97.2%/92.2% at tau .409; gains are small at .475 and absent at .500. Role-targeted refresh does not consistently beat matched random or high-attention refresh. | Fixture-specific instance masks and a separately approved closed-loop query-modified evaluation. |
| B: contextual inconsistency | **Mechanistically observed; contribution to task failures inconclusive.** | Recomputed-token hidden MAE rises from .00683 (layers 0–7) to .21009 (24–31). At final layers, rolling source-context K/V MAE is .0202/.0180 vs temporal drift .2426/.2161; exact 2-dot averages are -4.2479/-3.6624. B1 changes decoded errors by 0/6 cells; B2 improves translation/rotation discrepancy in 1/6 cells by .07088/.02524. | Broader scenario evidence with validated task outcomes; no permanent layer- or age-adaptive policy is justified by this sample. |
| C: attention feedback | **Distortion observed; harmful feedback not supported consistently.** | Rankings are highly correlated, but protection sets differ. Across 372 paired sequential decisions, previous Fresh attention has no consistent benefit and clustered intervals include zero. Teacher-forced full-vocabulary JS increases .00504→.05968→.07566 as threshold moves .409→.475→.500. | A separate, pre-registered closed-loop validation if attention feedback is proposed as a corrective mechanism. |

## Earlier status at initial publication (superseded by completion addendum)

This paragraph records the state at the initial publication and is superseded by the completion addendum below. The updated `RUN_STATUS.json` and `diagnostic_data_gaps.csv` identify completed bounded stages and the remaining unavailable measurement (explicit per-frame grasp/contact phase labels).

The source records support precise role exposure but did not persist per-query maps or historical attention vectors; frozen-model per-query maps have now been recomputed for the saved RGB replay. The original BG-streak per-frame checksums are absent. Transformer/tokenizer versions in the validated container differ from the older pinned versions expected by model metadata (4.49.0/0.21.0 vs 4.40.1/0.19.1); no dependency was changed. All outcomes are exploratory and the six scenario cells are not a population sample.

## Reproduction and artifact index

- `artifact_inventory.json`, `reconstruction_validation_corrected.json`, `replay_determinism_validation.json`, `diagnostic_configuration.json`, `run_fingerprints.json`.
- `selected_scenario_outcomes.csv`, `effective_role_exposure.csv`, `scenario_role_exposure_summary.csv`, `transition_source_age_metrics.csv`.
- `rolling_dense_reference_validation.json`, `rolling_dense_equivalence_metrics.csv`, `layerwise_kv_error_metrics.csv`, `action_divergence_metrics.csv`, `attention_distortion_metrics.csv`, `attention_qk_counterfactual_metrics.csv`, `attention_intervention_metrics.csv`, `diagnostic_data_gaps.csv`.
- `query_intervention_metrics.csv` contains the frozen score-map query variants.
- `visual_gallery/README.md` contains six representative paired RGB/oracle-role/reuse overlays; `visual_gallery/gallery_manifest.csv` records their source hashes.

The 16 query variants were score-map-only. The 12 C0/C1/C2 cases and matched random draws were one-step, fixed-observation action diagnostics. No task actions were applied to LIBERO for these counterfactuals. Do not interpret this report as a final causal diagnosis.


### Multi-cell bounded comparison (scenario cells weighted equally)

| Threshold | Fresh/reused tokens | Selective = dense-substitute action tokens | Selective = Fresh action tokens | Full-Fresh K/V reference = Fresh logits | Mean JS (selective vs Fresh logits) | Median attention rank ρ |
|---|---:|---:|---:|---:|---:|---:|
| 0.409 | 45.3 / 210.7 | 6/6 | 5/6 | 6/6 | 0.01158 | 0.9984 |
| 0.475 | 192.8 / 63.2 | 6/6 | 3/6 | 6/6 | 0.08752 | 0.9941 |
| 0.500 | 208.3 / 47.7 | 5/6 | 2/6 | 6/6 | 0.10019 | 0.9930 |

### Layerwise K/V errors (mean over available scenario cells; tensor L2 is descriptive)

| Threshold | Layer | Tensor | Group | Context error L2 | Temporal drift L2 | Mean cosine distance |
|---|---:|---|---|---:|---:|---:|
| 0.409 | 0 | K | recomputed | 0.0000 | 0.0000 | -0.000000 |
| 0.409 | 0 | K | reused | 0.0000 | 2.4446 | 0.007778 |
| 0.409 | 0 | V | recomputed | 0.0000 | 0.0000 | -0.000000 |
| 0.409 | 0 | V | reused | 0.0000 | 0.2251 | 0.024532 |
| 0.409 | 1 | K | recomputed | 0.1271 | 0.0000 | 0.000004 |
| 0.409 | 1 | K | reused | 0.0000 | 3.5635 | 0.003754 |
| 0.409 | 1 | V | recomputed | 0.0128 | 0.0000 | 0.000006 |
| 0.409 | 1 | V | reused | 0.0000 | 0.8252 | 0.030390 |
| 0.409 | 7 | K | recomputed | 0.6364 | 0.0000 | 0.000020 |
| 0.409 | 7 | K | reused | 0.0000 | 9.7834 | 0.005413 |
| 0.409 | 7 | V | recomputed | 0.2943 | 0.0000 | 0.000071 |
| 0.409 | 7 | V | reused | 0.0000 | 5.8679 | 0.036527 |
| 0.409 | 15 | K | recomputed | 1.8106 | 0.0000 | 0.000167 |
| 0.409 | 15 | K | reused | 0.0000 | 15.0736 | 0.010411 |
| 0.409 | 15 | V | recomputed | 1.1423 | 0.0000 | 0.000660 |
| 0.409 | 15 | V | reused | 0.0000 | 9.7899 | 0.059548 |
| 0.409 | 23 | K | recomputed | 2.6228 | 0.0000 | 0.000270 |
| 0.409 | 23 | K | reused | 0.0000 | 17.7581 | 0.010555 |
| 0.409 | 23 | V | recomputed | 2.0557 | 0.0000 | 0.001321 |
| 0.409 | 23 | V | reused | 0.0000 | 14.0014 | 0.079421 |
| 0.409 | 31 | K | recomputed | 4.0622 | 0.0000 | 0.000805 |
| 0.409 | 31 | K | reused | 0.0000 | 22.1143 | 0.021183 |
| 0.409 | 31 | V | recomputed | 3.4617 | 0.0000 | 0.003883 |
| 0.409 | 31 | V | reused | 0.0000 | 18.6127 | 0.115937 |
| 0.475 | 0 | K | recomputed | 0.0469 | 0.0000 | 0.000005 |
| 0.475 | 0 | K | reused | 0.0000 | 1.9015 | 0.005091 |
| 0.475 | 0 | V | recomputed | 0.0033 | 0.0000 | 0.000004 |
| 0.475 | 0 | V | reused | 0.0000 | 0.1693 | 0.013324 |
| 0.475 | 1 | K | recomputed | 0.1792 | 0.0000 | 0.000008 |
| 0.475 | 1 | K | reused | 0.0000 | 2.6980 | 0.001973 |
| 0.475 | 1 | V | recomputed | 0.0177 | 0.0000 | 0.000011 |
| 0.475 | 1 | V | reused | 0.0000 | 0.6182 | 0.016411 |
| 0.475 | 7 | K | recomputed | 1.0618 | 0.0000 | 0.000065 |
| 0.475 | 7 | K | reused | 0.0000 | 7.3368 | 0.003047 |
| 0.475 | 7 | V | recomputed | 0.5137 | 0.0000 | 0.000220 |
| 0.475 | 7 | V | reused | 0.0000 | 4.3750 | 0.018819 |
| 0.475 | 15 | K | recomputed | 3.5248 | 0.0000 | 0.000793 |
| 0.475 | 15 | K | reused | 0.0000 | 11.9869 | 0.006975 |
| 0.475 | 15 | V | recomputed | 2.3076 | 0.0000 | 0.002639 |
| 0.475 | 15 | V | reused | 0.0000 | 7.6596 | 0.033361 |
| 0.475 | 23 | K | recomputed | 5.4517 | 0.0000 | 0.001555 |
| 0.475 | 23 | K | reused | 0.0000 | 16.7480 | 0.009690 |
| 0.475 | 23 | V | recomputed | 4.4012 | 0.0000 | 0.005511 |
| 0.475 | 23 | V | reused | 0.0000 | 13.0316 | 0.061513 |
| 0.475 | 31 | K | recomputed | 8.1885 | 0.0000 | 0.004102 |
| 0.475 | 31 | K | reused | 0.0000 | 21.1670 | 0.019418 |
| 0.475 | 31 | V | recomputed | 7.1768 | 0.0000 | 0.017649 |
| 0.475 | 31 | V | reused | 0.0000 | 17.9241 | 0.108677 |
| 0.500 | 0 | K | recomputed | 0.0515 | 0.0000 | 0.000006 |
| 0.500 | 0 | K | reused | 0.0000 | 1.9425 | 0.005505 |
| 0.500 | 0 | V | recomputed | 0.0038 | 0.0000 | 0.000005 |
| 0.500 | 0 | V | reused | 0.0000 | 0.1716 | 0.013801 |
| 0.500 | 1 | K | recomputed | 0.1944 | 0.0000 | 0.000009 |
| 0.500 | 1 | K | reused | 0.0000 | 2.7455 | 0.002033 |
| 0.500 | 1 | V | recomputed | 0.0189 | 0.0000 | 0.000012 |
| 0.500 | 1 | V | reused | 0.0000 | 0.6258 | 0.016614 |
| 0.500 | 7 | K | recomputed | 1.1824 | 0.0000 | 0.000085 |
| 0.500 | 7 | K | reused | 0.0000 | 7.5196 | 0.003160 |
| 0.500 | 7 | V | recomputed | 0.5618 | 0.0000 | 0.000262 |
| 0.500 | 7 | V | reused | 0.0000 | 4.4739 | 0.019135 |
| 0.500 | 15 | K | recomputed | 3.9044 | 0.0000 | 0.001023 |
| 0.500 | 15 | K | reused | 0.0000 | 12.1212 | 0.007096 |
| 0.500 | 15 | V | recomputed | 2.5359 | 0.0000 | 0.003157 |
| 0.500 | 15 | V | reused | 0.0000 | 7.7425 | 0.033587 |
| 0.500 | 23 | K | recomputed | 6.2500 | 0.0000 | 0.002174 |
| 0.500 | 23 | K | reused | 0.0000 | 16.9380 | 0.010022 |
| 0.500 | 23 | V | recomputed | 5.0939 | 0.0000 | 0.007209 |
| 0.500 | 23 | V | reused | 0.0000 | 13.1766 | 0.062032 |
| 0.500 | 31 | K | recomputed | 9.2811 | 0.0000 | 0.005605 |
| 0.500 | 31 | K | reused | 0.0000 | 21.3615 | 0.019940 |
| 0.500 | 31 | V | recomputed | 8.1713 | 0.0000 | 0.022929 |
| 0.500 | 31 | V | reused | 0.0000 | 18.0860 | 0.110194 |

### Frozen score-map query variants

| Task/state | Variant | Added FG tokens | Added tokens in baseline reuse | Extra-role occupancy (patch equivalents) | Added zero-role tokens |
|---|---|---:|---:|---|---:|
| 4/0 | add_wooden_cabinet | 55 | 51 | `{"destination_objects": 0.20408163964748383, "manipulated_objects": 0.0, "robot_arm": 0.6173469424247742, "robot_gripper": 0.5612244606018066, "robot_mount": 2.3979592323303223, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 49 |
| 4/0 | add_drawer | 45 | 41 | `{"destination_objects": 0.20408163964748383, "manipulated_objects": 0.0, "robot_arm": 0.0, "robot_gripper": 0.04591836780309677, "robot_mount": 1.4642856121063232, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 43 |
| 4/0 | add_both_omitted | 60 | 56 | `{"destination_objects": 0.20408163964748383, "manipulated_objects": 0.0, "robot_arm": 0.6173469424247742, "robot_gripper": 0.5612244606018066, "robot_mount": 2.3979592323303223, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 54 |
| 4/0 | replace_bowl_with_black_bowl | 2 | 2 | `{"destination_objects": 0.0, "manipulated_objects": 0.0, "robot_arm": 0.0, "robot_gripper": 0.0, "robot_mount": 0.0, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 2 |
| 4/1 | add_wooden_cabinet | 55 | 50 | `{"destination_objects": 0.2142857015132904, "manipulated_objects": 0.0, "robot_arm": 0.6020408272743225, "robot_gripper": 0.40816327929496765, "robot_mount": 0.9489796161651611, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 49 |
| 4/1 | add_drawer | 40 | 36 | `{"destination_objects": 0.0, "manipulated_objects": 0.0, "robot_arm": 0.010204081423580647, "robot_gripper": 0.0, "robot_mount": 0.9489796161651611, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 38 |
| 4/1 | add_both_omitted | 57 | 52 | `{"destination_objects": 0.2142857015132904, "manipulated_objects": 0.0, "robot_arm": 0.6020408272743225, "robot_gripper": 0.40816327929496765, "robot_mount": 0.9489796161651611, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 51 |
| 4/1 | replace_bowl_with_black_bowl | 2 | 2 | `{"destination_objects": 0.0, "manipulated_objects": 0.0, "robot_arm": 0.0, "robot_gripper": 0.0, "robot_mount": 0.0, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 2 |
| 4/2 | add_wooden_cabinet | 54 | 50 | `{"destination_objects": 0.6020408272743225, "manipulated_objects": 0.0, "robot_arm": 0.4234693646430969, "robot_gripper": 0.6122449040412903, "robot_mount": 1.4642856121063232, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 47 |
| 4/2 | add_drawer | 44 | 40 | `{"destination_objects": 0.06122449040412903, "manipulated_objects": 0.0, "robot_arm": 0.005102040711790323, "robot_gripper": 0.0, "robot_mount": 0.9642857313156128, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 42 |
| 4/2 | add_both_omitted | 57 | 53 | `{"destination_objects": 0.6020408272743225, "manipulated_objects": 0.0, "robot_arm": 0.4234693646430969, "robot_gripper": 0.6122449040412903, "robot_mount": 1.4642857313156128, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 50 |
| 4/2 | replace_bowl_with_black_bowl | 4 | 4 | `{"destination_objects": 0.0, "manipulated_objects": 0.0, "robot_arm": 0.0, "robot_gripper": 0.0, "robot_mount": 0.0, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 4 |
| 7/2 | replace_bowl_with_black_bowl | 1 | 1 | `{"destination_objects": 0.0, "manipulated_objects": 0.0, "robot_arm": 0.0, "robot_gripper": 0.0, "robot_mount": 0.0, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 1 |
| 7/0 | replace_bowl_with_black_bowl | 1 | 0 | `{"destination_objects": 0.0, "manipulated_objects": 0.0, "robot_arm": 0.0, "robot_gripper": 0.0, "robot_mount": 0.0, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 1 |
| 5/2 | add_ramekin | 0 | 0 | `{"destination_objects": 0.0, "manipulated_objects": 0.0, "robot_arm": 0.0, "robot_gripper": 0.0, "robot_mount": 0.0, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 0 |
| 5/2 | replace_bowl_with_black_bowl | 1 | 0 | `{"destination_objects": 0.0, "manipulated_objects": 0.0, "robot_arm": 0.0, "robot_gripper": 0.0, "robot_mount": 0.0, "task_relevant_fixtures": 0.0, "task_relevant_objects": 0.0}` | 1 |

## Addendum — Mechanistic failure diagnosis

This supplement adds the completed fixed-observation sequential attention comparison, exact bounded protection-set accounting, and bounded single-decision query/role refresh interventions. At the time of that supplement, several stages were still outstanding. They were completed in the completion addendum below; the final status is `COMPLETE_WITH_DOCUMENTED_LIMITATION`.

### Sequential previous-Fresh attention comparison

At each decision, both conditions process the same saved RGB observation and compare their free-running seven-token action against a separate fully Fresh forward on that exact observation. Each condition owns its cache and streak. The `rolling_previous_fresh_attention` branch uses Fresh attention from the preceding observation for the next selector; the baseline uses preceding assembled attention. No action is applied to the simulator. Thresholds use their own recorded observation sequences, so results are paired within threshold and are not cross-threshold paired.

| FG threshold | Attention history | Scenario cells | Mean reuse tokens | Token agreement with same-frame Fresh | Translation MAE | Rotation MAE |
|---:|---|---:|---:|---:|---:|---:|
| 0.475 | rolling_assembled_attention | 6 | 148.7 | 51.6% | 0.02658 | 0.00766 |
| 0.475 | rolling_previous_fresh_attention | 6 | 148.7 | 50.5% | 0.02760 | 0.00748 |
| 0.500 | rolling_assembled_attention | 6 | 161.6 | 40.9% | 0.03853 | 0.00966 |
| 0.500 | rolling_previous_fresh_attention | 6 | 161.9 | 42.5% | 0.03849 | 0.00987 |

The analysis contains 768 frame-condition rows and 372 paired selective decisions across six scenario cells per threshold. Scenario-cluster bootstrap intervals for the mean paired translation-error reduction (`previous Fresh` minus `assembled`) were approximately [-0.00381, 0.00182] at 0.475 and [-0.00784, 0.00791] at 0.500. Both intervals include zero. This bounded fixed-sequence result does not support a consistent action-error benefit from replacing assembled attention with previous-step Fresh attention. Agreement with Fresh is not task correctness.

Outputs: `sequential_attention_feedback_metrics.csv`, `sequential_attention_feedback_summary.json`, `common_sequence_replay_metrics.csv`, and `first_divergence_summary.csv`.

### Exact protection-set overlap

For every selective decision, the current semantic foreground and streak-due set are held fixed. The reported comparison ranks the current background using (a) the condition’s previous attention and (b) same-frame Fresh attention. Thus this isolates attention ranking on a common current mask; it is a same-frame counterfactual and not an additional policy run. Values below first average decisions within each scenario cell, then weight six scenario cells equally.

| Threshold | Attention history | Cells | Attention protected-set Jaccard | Protected tokens changed | Final refresh-mask Jaccard | Final mask tokens changed | Fresh ranking adds / removes refreshes |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.475 | rolling_assembled_attention | 6 | 0.779 | 5.4 | 0.942 | 4.7 | 2.1 / 2.6 |
| 0.475 | rolling_previous_fresh_attention | 6 | 0.857 | 3.4 | 0.961 | 3.1 | 1.5 / 1.6 |
| 0.500 | rolling_assembled_attention | 6 | 0.759 | 6.5 | 0.910 | 5.7 | 2.5 / 3.1 |
| 0.500 | rolling_previous_fresh_attention | 6 | 0.836 | 4.2 | 0.937 | 3.8 | 1.8 / 2.0 |

Per-decision counts are in `attention_protection_overlap.csv`. Since previous-Fresh and assembled scores are applied to the same current foreground and streak mask, any change in the union refresh mask is attributable to the protected-background ranking under the recorded top-10% rule.

### Query-conditioned and oracle-role single-decision actions

Each variant branches independently from the same step-0 Fresh cache, uses the same step-1 saved observation, and is evaluated against a same-frame fully Fresh action reference. It does not mutate another condition or apply actions in LIBERO. Query encodings use the frozen CLIP text tower, original seven templates and frozen E3 projection. Role refreshes only add currently reused patches with positive fractional occupancy; random and high-attention controls receive equal additional-token budgets.

| Query variant | Cells | Mean extra refreshed tokens | Mean translation MAE | Mean rotation MAE | Exact Fresh token matches |
|---|---:|---:|---:|---:|---:|
| query_add_cabinet_drawer | 2 | 42.0 | 0.02296 | 0.00482 | 1/2 |
| query_add_drawer | 2 | 30.0 | 0.02296 | 0.00482 | 1/2 |
| query_add_ramekin | 1 | 0.0 | 0.00000 | 0.00000 | 1/1 |
| query_add_wooden_cabinet | 2 | 39.5 | 0.02296 | 0.00482 | 1/2 |
| query_replace_bowl_black_bowl | 4 | 1.2 | 0.02602 | 0.00442 | 2/4 |

| Targeted role refresh | Scenario cells | Translation error reduction vs matched random | Cells better than random | Translation error reduction vs high-attention | Cells better than high-attention |
|---|---:|---:|---:|---:|---:|
| all_task_roles | 4 | -0.00451 | 1/4 | -0.01454 | 0/4 |
| destination_objects | 4 | 0.00381 | 1/4 | -0.01549 | 1/4 |
| manipulated_objects | 4 | 0.00899 | 2/4 | 0.01052 | 1/4 |
| robot_arm | 4 | 0.00880 | 2/4 | -0.00306 | 1/4 |
| robot_gripper | 4 | 0.01529 | 2/4 | 0.00747 | 2/4 |
| robot_mount | 4 | 0.00611 | 1/4 | -0.00401 | 1/4 |

These are selected, bounded one-step action diagnostics, not rollout outcomes. The cell count and role-mask availability are small; a positive difference from Fresh agreement is not evidence of improved task success. Role-targeted versus random differences are descriptive, with the scenario cell as the unit.

### Layer-group K/V counterfactuals (Hypothesis B)

B2 substitutes fully Fresh current-observation K/V rows at baseline-reused positions only in one 8-layer group; all other groups use the step-0 cache source. B4 recomputes every visual K/V row in one group from the intervention forward’s current hybrid hidden states, while other groups retain the baseline source rows. Both diagnostics project all K/V rows and claim no savings. Each condition is an independent branch on the same saved step-1 observation. These are not B1 historical-source cleaning or B3 layer-restricted historical-source substitution.

| Intervention | Layer group | Cells | Translation MAE vs Fresh | Rotation MAE vs Fresh | Exact Fresh token match | Translation MAE vs baseline |
|---|---|---:|---:|---:|---:|---:|
| B2_current_fresh_reference_injection | early_0_7 | 4 | 0.02602 | 0.00442 | 50.0% | 0.01052 |
| B2_current_fresh_reference_injection | final_24_31 | 4 | 0.02541 | 0.00428 | 50.0% | 0.01663 |
| B2_current_fresh_reference_injection | late_16_23 | 4 | 0.00000 | 0.00000 | 100.0% | 0.03654 |
| B2_current_fresh_reference_injection | middle_8_15 | 4 | 0.02200 | 0.00275 | 50.0% | 0.01454 |
| B4_hybrid_hidden_recompute | early_0_7 | 4 | 0.02602 | 0.00442 | 50.0% | 0.01052 |
| B4_hybrid_hidden_recompute | final_24_31 | 4 | 0.05690 | 0.01387 | 25.0% | 0.03808 |
| B4_hybrid_hidden_recompute | late_16_23 | 4 | 0.04603 | 0.01160 | 50.0% | 0.04344 |
| B4_hybrid_hidden_recompute | middle_8_15 | 4 | 0.02200 | 0.00275 | 50.0% | 0.01454 |

Detailed per-layer reused-row K/V distances versus step-0 source and fully Fresh current K/V are in `source_and_layer_intervention_metrics.csv`. These selected interventions can localize action sensitivity but do not prove closed-loop benefit or a deployable cache rule.

### Current evidence assessment and remaining work

- **A — Incomplete queries:** omissions are verified and score maps change when omitted noun phrases are added. The appended intervention table now tests action responses on selected one-step observations. It does not establish a closed-loop benefit; available oracle roles do not include exact cabinet/drawer instance masks, and some role categories have no valid occupancy.

- **B — Contextual K/V inconsistency:** layerwise K/V differences are observed; selected B2 current-Fresh-row injection and B4 hybrid-hidden recomputation measure action-prediction sensitivity in four bounded cells. B1 historical-source cleaning, B3 layer-restricted substitution, multi-generation source decomposition, and residual hidden-state capture are now reported in the completion addendum; the selected-cell sample remains small.

- **C — Attention feedback:** the previous-Fresh-attention intervention is sequential over 31 decisions after each initial prefill, and the exact fixed-mask protection-set overlap is now recorded. Scenario-clustered paired translation intervals include zero at both thresholds; effects are small and mixed. This is evidence against a consistent benefit in this bounded replay, not proof the mechanism never matters.

At the initial publication, the following items were still unavailable and are superseded by the completion addendum below. No permanent policy or cache changes were made.

## Reproducibility artifacts

- Configuration: `diagnostic_configuration.json`
- Source and data fingerprints: `run_fingerprints.json`
- Status and remaining stages: `RUN_STATUS.json`
- Sequential intervention source: `../experiments/e3_global_hybrid_r5/sequential_attention_feedback.py`
- Query/role intervention source: `../experiments/e3_global_hybrid_r5/run_role_query_action_interventions.py`
- Compact artifact checksums: `artifact_checksums.json`

## Completion Addendum — Same-Observation, Teacher-Forced, and Source-History Diagnostics

**Completion state:** COMPLETE_WITH_DOCUMENTED_LIMITATION. The original report above records the earlier partial state; this addendum supersedes its outstanding-item list for the bounded diagnostics now completed.

### Same-observation threshold replay

The frozen E3 model was replayed on the exact same saved RGB sequence at thresholds 0.409, 0.475 and 0.500. The source sequences came from both historical 0.475 and 0.500 trajectories, for all six predeclared task/state cells (12 source-sequence cells, 432 decision rows). Every threshold branch had an independent cache, streak counter and attention state. No predicted actions were applied. Results are equal-weighted over scenario cells; the first full-refresh decisions are excluded from selective-step reuse/action averages.

| FG probability threshold | Source sequences | Equal-cell mean reused tokens (selective steps) | Mean Fresh action-token agreement | Translation MAE vs Fresh | Rotation MAE vs Fresh |
|---:|---:|---:|---:|---:|---:|
| 0.409 | 0.475 + 0.500 | 31.58 / 256 | 0.780 | 0.01346 | 0.00310 |
| 0.475 | 0.475 + 0.500 | 157.55 / 256 | 0.432 | 0.03898 | 0.01214 |
| 0.500 | 0.475 + 0.500 | 170.88 / 256 | 0.326 | 0.05660 | 0.01388 |


The threshold comparison is a fixed-observation counterfactual. It isolates selection policy on those RGB sequences; it does not reproduce the different closed-loop trajectories that the thresholds would create.

### Per-query role grounding on saved observations

Frozen CLIP templates, the E3 projection, and native OpenVLA DINO patch features rescored all 216 saved observations across the 0.409, 0.475, and 0.500 source trajectories. Metrics use matching fractional role occupancy and exclude role/frame pairs with no labeled positive mass. These score maps do not reconstruct historic attention/streak masks; actual role occupancy in reuse is reported separately in `effective_role_exposure.csv`.

| Threshold | Original query union pooled recall | Expanded fixture-query union pooled recall | Mean FG coverage, original → expanded |
|---:|---:|---:|---:|
| 0.409 | 0.879 | 0.972 | 83.2% → 92.2% |
| 0.475 | 0.036 | 0.066 | 16.7% → 28.1% |
| 0.5 | 0.019 | 0.019 | 9.9% → 16.6% |


| Threshold | Bowl query / manipulated object | Plate query / destination | Robot arm query | Robot gripper query |
|---:|---:|---:|---:|---:|
| 0.409 | 0.707 | 0.140 | 0.998 | 0.710 |
| 0.475 | 0.079 | 0.000 | 0.011 | 0.000 |
| 0.5 | 0.000 | 0.000 | 0.001 | 0.000 |


Query expansion increased task-role union recall at 0.409 while also increasing predicted FG coverage; the gain is smaller at 0.475 and absent at 0.500. No distinct oracle fixture masks exist for cabinet, drawer, ramekin, or stove, so direct fixture recall and fixture-versus-background precision are unavailable.

### Teacher-forced common-prefix logits

At three selected decisions per scenario/source/threshold, every configuration was evaluated under the same seven action tokens generated by Fresh. The action subset is OpenVLA's final discretized action-token range (`vocab_size - num_bins` through `vocab_size - 1`); full-vocabulary statistics and that valid action subset are reported separately. KL is Fresh-to-selective, JS is symmetric. These are distribution discrepancies, not confidence calibration or action correctness.

| FG probability threshold | Teacher-forced points | Full-vocab JS | Action-subset JS | Action-subset logit MAE |
|---:|---:|---:|---:|---:|
| 0.409 | 36 | 0.005040 | 0.005688 | 0.41712 |
| 0.475 | 36 | 0.059685 | 0.062048 | 1.30461 |
| 0.500 | 36 | 0.075664 | 0.078325 | 1.50921 |


### Rolling-source context and temporal drift

The 0.475 rolling policy was traced for eight consecutive saved observations in each of the six selected scenarios. For every reused patch, the analysis compares (i) the actual stored source row to its fully Fresh counterpart at the source observation (source-context error), (ii) that source-time Fresh row to the current-observation Fresh row (temporal drift), and (iii) the stored row to current Fresh (total stale-row difference). The CSV includes the exact vector identity cross term `2·dot(source_context_error, temporal_drift)` for K and V alongside component norms. Norms are not additive; the cross term reports reinforcement or cancellation. The selected position is a fixed image coordinate, not a tracked object identity. See `rolling_source_history_metrics.csv`, `rolling_source_error_summary.csv`, and `figures/source_context_vs_temporal_drift.png`. Layerwise visual hidden-state divergence was captured on the same Fresh/selective prefill pair; group means are shown below.

| LLM layers | Recomputed-token hidden-state MAE vs Fresh |
|---|---:|
| 0–7 | 0.00683 |
| 8–15 | 0.03566 |
| 16–23 | 0.07899 |
| 24–31 | 0.21009 |


### Historical-source counterfactuals (B1/B2/B3)

At decision 5, with the baseline reuse mask and source ages held fixed, B1 replaced reused rows with fully Fresh K/V from each row's actual historical source observation. B2 replaced those rows with current-observation Fresh K/V. B3 repeated those oracle substitutions over predefined layer groups and equal-sized early/late 16-layer groups. These are independent cloned-cache forward counterfactuals; injected rows are not counted as savings and no actions are applied.

| Substitution | Layer scope | N | Exact action match | Translation error reduction | Rotation error reduction |
|---|---|---:|---:|---:|---:|
| B1_historical_fresh_source | all_32 | 6 | 0.833 | 0.00000 | 0.00000 |
| B1_historical_fresh_source | early_0_7 | 6 | 0.833 | 0.00000 | 0.00000 |
| B1_historical_fresh_source | early_16_equal_layer_count | 6 | 0.833 | 0.00000 | 0.00000 |
| B1_historical_fresh_source | final_24_31 | 6 | 0.833 | 0.00000 | 0.00000 |
| B1_historical_fresh_source | late_16_23 | 6 | 0.833 | 0.00000 | 0.00000 |
| B1_historical_fresh_source | late_16_equal_layer_count | 6 | 0.833 | 0.00000 | 0.00000 |
| B1_historical_fresh_source | middle_8_15 | 6 | 0.833 | 0.00000 | 0.00000 |
| B2_current_fresh_reference | all_32 | 6 | 1.000 | 0.01181 | 0.00421 |
| B2_current_fresh_reference | early_0_7 | 6 | 0.833 | 0.00000 | 0.00000 |
| B2_current_fresh_reference | early_16_equal_layer_count | 6 | 1.000 | 0.01181 | 0.00421 |
| B2_current_fresh_reference | final_24_31 | 6 | 0.833 | 0.00000 | 0.00000 |
| B2_current_fresh_reference | late_16_23 | 6 | 0.833 | 0.00000 | 0.00000 |
| B2_current_fresh_reference | late_16_equal_layer_count | 6 | 0.833 | 0.00000 | 0.00000 |
| B2_current_fresh_reference | middle_8_15 | 6 | 0.833 | 0.00000 | 0.00000 |


In these six matched cells, B1 historical-source replacement produced zero change in decoded translation/rotation discrepancy from Fresh; this is no measurable action effect in this bounded sample, not identical substituted K/V. B2 all-layer current-Fresh replacement reduced mean translation discrepancy by 0.01181 and rotation discrepancy by 0.00421; layer-restricted variants generally had no action-level effect. These are not task-success improvements. B4 recomputes rows from current hybrid hidden states and is not the same as oracle K/V injection; earlier B2/B4 results remain in `source_and_layer_intervention_metrics.csv`.

### Role dynamics and manipulation-phase limitation

The CPU audit covers 924 paired step-role rows over the same six scenarios in both source trajectory families. It records fixed-grid role-mask centroid displacement, adjacent mask IoU, source/current role occupancy at positions actually reused, and source age in `role_motion_dynamics_audit.csv`. This is the requested motion/source-dynamics alternative. The saved artifacts do not contain explicit per-step grasp/contact event annotations, so the analysis does not label approach, grasp, lift, transport or placement phases. It does not infer object tracking from patch coordinates.

### Visual evidence and interpretation

Generated 13 new diagnostic panels alongside the existing gallery. The 12 source-history panels use recorded RGB, oracle role occupancy, E3 semantic score/FG, the stored assembled-attention map, attention/streak protection, final refresh set and relevant-role patches left reused. Because the older source-history archive did not persist same-frame Fresh attention arrays, those panels explicitly label that map as unavailable. A separate paired inference on Task 4/state 1/step 1 captures and visualizes both same-frame Fresh and assembled Q/K attention. `visual_gallery/README.md` indexes them. Summary plots are under `figures/`: cross-threshold action/reuse traces, teacher-forced JS, source-context versus temporal drift, layerwise hidden-state divergence, historical-source intervention effects, and role-motion/reuse dynamics.

**A — Semantic omissions:** earlier audit remains the evidence: task 4 cabinet/drawer and task 5 ramekin are absent from the frozen query set. Added phrases changed score/mask cells but did not establish reliable role-label or action benefit.

**B — Contextual inconsistency:** the new decomposition separates source-time context discrepancy from subsequent temporal drift over multiple source generations. The B1/B2/B3 table is the causal test at one bounded observation; directional changes must be judged against per-scenario outcomes and the matched Fresh reference. No intervention implies closed-loop recovery.

**C — Attention feedback:** the previously reported sequential attention and protection-set analyses remain bounded and show ranking/mask changes without a consistent action-error benefit. The added threshold replay does not change that conclusion.

The full machine-readable status, exact counts, and documented measurement limits are in `RUN_STATUS.json` and `completion_summary.json`. Per-query score results are in `role_grounding_metrics.csv` and `role_grounding_summary.csv`. Per-query score results are in `role_grounding_metrics.csv` and `role_grounding_summary.csv`.

### Final role-query and source-error summaries

| Threshold | Original query-union recall | Expanded fixture-query union recall | FG coverage, original → expanded |
|---:|---:|---:|---:|
| 0.409 | 87.9% | 97.2% | 83.2% → 92.2% |
| 0.475 | 3.6% | 6.6% | 16.7% → 28.1% |
| 0.5 | 1.9% | 1.9% | 9.9% → 16.6% |

| Threshold | Bowl→manipulated | Plate→destination | Robot arm | Robot gripper |
|---:|---:|---:|---:|---:|
| 0.409 | 70.7% | 14.0% | 99.8% | 71.0% |
| 0.475 | 7.9% | 0.0% | 1.1% | 0.0% |
| 0.5 | 0.0% | 0.0% | 0.1% | 0.0% |

The role-query results use pooled fractional occupancy across the 216 re-inferred saved frames. Cabinet/drawer/ramekin/stove masks are absent from the oracle tensors, so query-specific fixture recall cannot be reported. Actual reuse exposure is not inferred from these thresholded score maps; use `effective_role_exposure.csv` for recorded/replayed cache masks.

| Llama layers | K `2·dot(context,drift)` | V `2·dot(context,drift)` |
|---|---:|---:|
| early_0_7 | -0.0111 | 0.0043 |
| middle_8_15 | 0.2611 | 0.0639 |
| late_16_23 | -0.1537 | -0.1963 |
| final_24_31 | -4.2479 | -3.6624 |

Interaction values are the mean exact `2·dot(context error, temporal drift)` over available role-step rows by layer group. Negative values reflect partial vector cancellation on average; positive values reflect reinforcement. The component norms remain non-additive.

### Final role-query and source-error summaries

| Threshold | Original query-union recall | Expanded fixture-query union recall | FG coverage, original → expanded |
|---:|---:|---:|---:|
| 0.409 | 87.9% | 97.2% | 83.2% → 92.2% |
| 0.475 | 3.6% | 6.6% | 16.7% → 28.1% |
| 0.5 | 1.9% | 1.9% | 9.9% → 16.6% |

| Threshold | Bowl→manipulated | Plate→destination | Robot arm | Robot gripper |
|---:|---:|---:|---:|---:|
| 0.409 | 70.7% | 14.0% | 99.8% | 71.0% |
| 0.475 | 7.9% | 0.0% | 1.1% | 0.0% |
| 0.5 | 0.0% | 0.0% | 0.1% | 0.0% |

The role-query results use pooled fractional occupancy across the 216 re-inferred saved frames. Cabinet/drawer/ramekin/stove masks are absent from the oracle tensors, so query-specific fixture recall cannot be reported. Actual reuse exposure is not inferred from these thresholded score maps; use `effective_role_exposure.csv` for recorded/replayed cache masks.

| Llama layers | K `2·dot(context,drift)` | V `2·dot(context,drift)` |
|---|---:|---:|
| early_0_7 | -0.0111 | 0.0043 |
| middle_8_15 | 0.2611 | 0.0639 |
| late_16_23 | -0.1537 | -0.1963 |
| final_24_31 | -4.2479 | -3.6624 |

Interaction values are the mean exact `2·dot(context error, temporal drift)` over available role-step rows by layer group. Negative values reflect partial vector cancellation on average; positive values reflect reinforcement. The component norms remain non-additive.
