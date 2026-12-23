# V2-MEM-03 configuration lineage

## Parent and scope

- Research parent: frozen V2-E3-Gripper, from the published V2-GEN-01/V2-MEM-02 campaign commit `ca137163972a2f09eaf6bd36233c6df89b2fd494`.
- Historical V3-NONADAPTIVE-01 remains a separate ablation and is not merged into this parent.
- No model weights, policy, simulator, inference code, KV selection code, or runtime architecture are modified by MEM-03.
- MEM-03 is offline analysis of previously recorded data only; no new closed-loop episodes, neural inference, or training.

## Inputs

- 200 instrumented V2 episodes across four LIBERO suites.
- 42,376 per-decision archives and 603 matched Fresh-reference archives.
- Existing episode ledgers under `v2_gen_01/closed_loop/`.
- Existing compact analysis input created from those archives under `v2_mem_03/derived/`.
- The frozen 16×16 patch ordering, E3 semantic foreground, gripper protection, task relevance, recorded adaptive schedule and per-layer processed rows are retained.
- Diagnostic consecutive feature-change threshold: `0.05570436269044876` (MEM-01); it is not a production refresh threshold.

## Shared partition

The deterministic task partition uses seed 123: 20 calibration tasks and 20 assessment tasks, with five of each per suite; each partition contains 100 V2 episodes. The generation code is `experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_03/make_partition.py`; the manifest is `partition_manifest.json`. E3 and gripper training-overlap labels are recorded per task. Source hashes refer to `scenario_results.csv` and are documented in the manifest/inventory; they are not hashes of a scenario-manifest file.

## Analysis-only choices

- A evaluates `S ∈ {1,2,3,5,10,20}` separately for semantic and eligible-background streaks. The calibration rule is frozen in `CALIBRATION_RULES.md`.
- B evaluates six native-grid groupings with the frozen diagnostic threshold and one-step causal invalidation.
- C uses the calibration-selected static streak, original per-layer V2 budgets and B admission fractions 0/25/50/75/100. Resume keys are suite-qualified `(suite, episode)` because 27 episode basenames recur across suites. The initially resumed basename-only output omitted those suite-specific episodes and doubled counters; it was preserved as a repair audit, not used for final metrics. The suite-qualified resume preserved 173 validated rows/episodes and added the 27 missing identities. The final CSV is checked against all 200 manifest identities and 42,376 derived decisions by `repair_early_validation.py`.
- D evaluates independent relevance, schedule and combined statistic recycling at intervals 1/2/3/5/10. Selector multiplication reproduces runtime FP32 arithmetic.

## Final audit corrections and exact validation

- `derived_exact_parity.json` validates all 200 episode archives against 42,376 source decisions, including all 17 retained fields' exact values, shapes and dtypes (12,932,561,936 elements; zero differences). The final report and progress checkpoint agree on all 200 derived-episode hashes and the current partition hash. The finalizer reuses this validated checkpoint instead of needlessly repeating the full comparison.
- The original retained-row drift pass performed repeated 1024-D feature gathers for the same `(source decision, token)` pair across multiple layers. The corrected `compute_early_drift_quantiles.py` computes each distinct pair once and weights it by the exact count of retained layer rows. Its weighted P50/P95 implementation was tested against NumPy's expanded-population linear percentiles. Per-episode progress is atomically checkpointed and resumable.
- The corrected quantile replay checked every policy omission vector for all 42,376 decisions (296,632 vectors, seven policies per decision), with zero mismatches. This is exact under the frozen recorded inputs; it does not construct counterfactual K/V tensors.
- The earlier report generator had an unmatched closing bracket. It was corrected after the completed A–D runs; this was a reporting-only repair and did not alter analysis inputs or results.
- The first generated C comparison table grouped repeated task numbers across LIBERO suites. Report aggregation was corrected to `(suite, task)` before publication and now reproduces the frozen selection JSON values; B50 remains selected. The selection implementation had already used suite-qualified task identities.

## Local artifact status

The compact provenance inventory is `ARTIFACT_PROVENANCE_INVENTORY.json`. The full exact retained-field audit is in `derived_exact_parity.json`; raw source NPZ files remain local and are not individually SHA-256 enumerated by that audit. Large event tables and raw archives remain local and should be retrieved from the local paths and checksums documented by the final artifact manifest, not committed to Git.

The authoritative C result is `mem03c_smoke2/mem03c_counterfactual_rows.csv` with corrected 200-episode validation. `analyze_early.py --resume` now uses suite-qualified identities. The first pre-fix C output in `mem03c_smoke/` is invalid for policy comparison because its row append was outside the policy loop. `mem03c_validation.resume_duplicate_stem.json` preserves the failed intermediate resume audit; its doubled counters and incomplete table are not used as results.
