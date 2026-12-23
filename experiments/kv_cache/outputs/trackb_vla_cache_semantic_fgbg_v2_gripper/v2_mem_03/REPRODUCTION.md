# Reproducing V2-MEM-03

All work is CPU-only analysis of frozen V2-GEN-01/V2-MEM-02 artifacts. No policy episodes, neural inference, training, or cache architecture changes are performed.

Run from the OpenVLA repository worktree:

```bash
GEN=experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_gen_01
OUT=experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_mem_03
SRC=experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_03
```

The frozen partition is `OUT/partition_manifest.json`, seed 123, with five calibration and five assessment tasks per suite. Regenerate only for an independent audit, then compare hashes/identities before using it; do not replace the frozen manifest in the published run.

## Source and derived integrity

The per-episode `OUT/derived/` arrays are local, compact analysis inputs built from the original recorded NPZs. After the full exact audit, run:

```bash
python3 "$SRC/validate_derived.py" --closed-loop "$GEN/closed_loop" \
  --partition "$OUT/partition_manifest.json" --derived "$OUT/derived" \
  --out "$OUT/derived_exact_parity.json" --resume
```

The audit materializes each derived episode tensor once, compares every source decision and all 17 retained fields by exact dtype, shape, and bytes (including NaN payloads), and writes an atomic per-episode progress checkpoint plus a SHA-256 for each derived episode file. `--resume` reuses only successful episode checkpoints whose source file signatures and derived hashes still match; any checkpointed episode with errors is rechecked.

## Workstreams

The frozen A/B/D products are already present. The full corrected C command is resumable:

```bash
python3 -u "$SRC/analyze_early.py" --derived "$OUT/derived" \
  --ledger-root "$GEN/closed_loop" --partition "$OUT/partition_manifest.json" \
  --out "$OUT/mem03c_smoke2" --streak 1
```

Resume with the exact same arguments plus `--resume`. The partial CSV and progress JSON must stay together. Resume identity is suite-qualified (`suite/episode`) because episode basenames repeat across LIBERO suites. Do not resume the preserved `mem03c_validation.resume_duplicate_stem.json` audit or the original invalid `mem03c_smoke/` output.

Once C has all 200 episodes, rebuild C accounting from the full ledger and retained first-segment validation:

```bash
python3 "$SRC/repair_early_validation.py" --out "$OUT/mem03c_smoke2" \
  --partition "$OUT/partition_manifest.json" --source-derived "$OUT/derived"
python3 "$SRC/summarize_early.py" \
  --input "$OUT/mem03c_smoke2/mem03c_counterfactual_rows.csv" \
  --validation "$OUT/mem03c_smoke2/mem03c_validation.json" \
  --outdir "$OUT/mem03c_smoke2"
python3 "$SRC/compute_early_drift_quantiles.py" --derived "$OUT/derived" \
  --ledger-root "$GEN/closed_loop" --partition "$OUT/partition_manifest.json" \
  --counterfactual-csv "$OUT/mem03c_smoke2/mem03c_counterfactual_rows.csv" \
  --out "$OUT/mem03c_smoke2/mem03c_episode_drift_quantiles.csv"
python3 "$SRC/select_keepb_admission.py" \
  --drift-quantiles "$OUT/mem03c_smoke2/mem03c_episode_drift_quantiles.csv" \
  --summary "$OUT/mem03c_smoke2/mem03c_summary_validation.json" \
  --validation "$OUT/mem03c_smoke2/mem03c_episode_drift_quantiles.validation.json" \
  --out "$OUT/mem03c_smoke2/mem03c_admission_selection.json"
python3 "$SRC/plot_early.py" --summary-dir "$OUT/mem03c_smoke2" \
  --out "$OUT/figures_mem03"
```

The retained-row drift postpass must replay the exact same streak-aware priority as C and verify all per-decision/per-policy layer row vectors before its P95 values can drive calibration selection. Episode identities are `(suite, episode)` and task-cluster selection identities are `(suite, task_id)` because LIBERO IDs repeat across suites.

## Final validation and publication artifacts

```bash
python3 -m unittest \
  experiments.kv_cache.experiments.vla_cache_semantic_fgbg.v2_mem_03.test_mem03_invariants \
  experiments.kv_cache.experiments.vla_cache_semantic_fgbg.v2_mem_03.test_static_invariants \
  experiments.kv_cache.experiments.vla_cache_semantic_fgbg.v2_mem_03.test_recycling \
  experiments.kv_cache.experiments.vla_cache_semantic_fgbg.v2_mem_03.test_early_summary -v
python3 "$SRC/finalize_reports.py" --root "$OUT"
python3 "$SRC/validate_final.py" --root "$OUT" --out "$OUT/ANALYSIS_VALIDATION.json"
python3 "$SRC/write_artifact_manifest.py" --root "$OUT" \
  --derived-parity "$OUT/derived_exact_parity.json"
```

Run `validate_final.py` again after any changes to validation-bearing reports. The Git publication contains compact summaries, scripts, reports, and figures; detailed event-level tables and NPZ files remain in local persistent experiment storage and are identified by `ARTIFACT_MANIFEST.json`.

Repeated results are comparable only with the same campaign parent, source artifacts, partition hashes, feature-change threshold, and script revisions in `CONFIGURATION_LINEAGE.md`.
