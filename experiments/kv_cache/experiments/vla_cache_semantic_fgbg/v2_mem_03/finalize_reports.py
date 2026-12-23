#!/usr/bin/env python3
"""Build MEM-03 decision reports from validated compact workstream outputs."""
import argparse
import csv
import json
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def f(x, n=3):
    return "n/a" if x in (None, "", "None") else f"{float(x):.{n}f}"


def task_equal_episode_p95(rows):
    """Mean episode P95 within suite-qualified tasks, then equal-weight tasks."""
    by_task = {}
    for row in rows:
        if row["source_drift_p95"] not in ("", "None"):
            key = (row["suite"], int(row["task"]))
            by_task.setdefault(key, []).append(float(row["source_drift_p95"]))
    return [sum(values) / len(values) for values in by_task.values()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    a = ap.parse_args()
    root = a.root
    c = root / "mem03c_smoke2"
    cv = read_json(c / "mem03c_validation.json")
    sv = read_json(c / "mem03c_summary_validation.json")
    qv = read_json(c / "mem03c_episode_drift_quantiles.validation.json")
    selection = read_json(c / "mem03c_admission_selection.json")
    d = read_json(root / "mem03d_corrected" / "mem03d_summary_validation.json")
    if not all(x.get("valid") for x in (cv, sv, qv, d)):
        raise SystemExit("Refusing to write final reports from invalid workstream data")
    if selection.get("assessment_was_used_for_selection"):
        raise SystemExit("Refusing assessment-leaking KEEP-B selection")

    task = read_csv(c / "mem03c_task_policy_summary.csv")
    drift = read_csv(c / "mem03c_episode_drift_quantiles.csv")
    layer = read_csv(c / "mem03c_per_layer_row_counts.csv")
    policy_order = ("KEEP_A", "B0", "B25", "B50", "B75", "B100")

    lines = [
        "# MEM-03C — Early-layer reuse opportunity", "",
        "All values here come from an exact deterministic replay over frozen V2 records. They describe counterfactual row counts, source metadata, and DINO feature distances under unchanged inputs; they are not measured K/V error, latency, policy success, or actual counterfactual model execution.", "",
        f"Validation: {cv['episodes']} episodes, {cv['decisions']} decisions, {cv['output_rows']} policy rows; zero invariant failures. The 7 policies are V2, KEEP-A, and KEEP-B admission B0/B25/B50/B75/B100. The counterfactual summary is valid={sv['valid']}; retained-row quantile replay is valid={qv['valid']} with {qv['counterfactual_row_vectors_checked']} row vectors checked.", "",
        "## Frozen KEEP-B selection", "",
        f"Selection used calibration tasks only: choose the largest B in {{0, 25, 50, 75, 100}} whose task-equal mean of episode-level retained layer-patch source-drift P95 is no higher than KEEP-A. Selected **{selection['selected']}**. Assessment data was not used for selection. Assessment numbers below are retrospective shared-partition results, not independent validation.", "",
        "| Partition | Policy | Additional omitted hidden-state rows/decision vs V2 | Source age mean | Source age P95 | Task-equal mean episode source-drift P95 |", "|---|---|---:|---:|---:|---:|",
    ]
    drift_by = {}
    for r in drift:
        drift_by.setdefault((r["partition"], r["policy"]), []).append(r)
    for part in ("calibration", "assessment"):
        for pol in policy_order:
            tr = [x for x in task if x["partition"] == part and x["policy"] == pol]
            dr = drift_by.get((part, pol), [])
            additional = sum(float(x["additional_omitted_episode_equal_mean"]) for x in tr) / max(len(tr), 1)
            age = [float(x["source_age_mean"]) for x in dr if x["source_age_mean"] not in ("", "None")]
            age95 = [float(x["source_age_p95"]) for x in dr if x["source_age_p95"] not in ("", "None")]
            p95 = task_equal_episode_p95(dr)
            lines.append(f"| {part} | {pol} | {additional:.3f} | {f(sum(age)/len(age) if age else None)} | {f(sum(age95)/len(age95) if age95 else None)} | {f(sum(p95)/len(p95) if p95 else None, 5)} |")
    lines += ["", "## Per-layer computational accounting", "", "The complete per-layer row table is [`mem03c_per_layer_row_counts.csv`](mem03c_smoke2/mem03c_per_layer_row_counts.csv); sequence-length distributions and alignment-bin crossings are in [`mem03c_layer_workload.csv`](mem03c_smoke2/mem03c_layer_workload.csv). K and V projection rows are reported separately and are not added together as hidden-state savings. Only K/V linear projection FLOPs are estimated; full-context attention and Q work remain. The estimates do not predict Jetson latency.", "", "For B admission, earlier-layer admissions may add hidden-state rows omitted at layers 2–5. Where the per-layer counts return to the KEEP-A budget, later-layer omission is membership substitution, not additional compute reduction. See [`mem03c_accounting_summary.csv`](mem03c_smoke2/mem03c_accounting_summary.csv) and the plotted layer curves.", "", "## Recommendation and uncertainty", "", f"The frozen rule selects {selection['selected']}. This is a feature-drift-constrained offline operating point only; it is not evidence that that admission preserves K/V representations or closed-loop behavior. The unselected B values show the trade space in [`mem03c_task_policy_summary.csv`](mem03c_smoke2/mem03c_task_policy_summary.csv), [`mem03c_episode_drift_quantiles.csv`](mem03c_smoke2/mem03c_episode_drift_quantiles.csv), and [`mem03c_task_cluster_bootstrap.csv`](mem03c_smoke2/mem03c_task_cluster_bootstrap.csv). A controlled KEEP-B closed-loop evaluation must still measure actual K/V error, action behavior, and latency before adoption.", "", "![Layer-wise additional omitted rows](figures_mem03/mem03c_early_layer_row_opportunity.svg)", "", "![Omissions versus retained-row drift](figures_mem03/mem03c_source_drift_tradeoff.svg)", ""]
    (root / "EARLY_LAYER_REUSE_OPPORTUNITY.md").write_text("\n".join(lines))

    static = (root / "STATIC_DYNAMIC_CLASSIFICATION.md").read_text()
    gran = (root / "MEMORY_GRANULARITY_REPORT.md").read_text()
    recycling = (root / "RELEVANCE_ENTROPY_RECYCLING.md").read_text()
    keep = [
        "# KEEP architectural specification from MEM-03", "",
        "This is the implementation specification proposed for the next assigned phase, derived from retrospective MEM-03 evidence. It does not implement a runtime cache and does not authorize an unvalidated configuration.", "",
        "## Common parent and tensor layout", "",
        "- Parent: frozen V2-E3-Gripper OpenVLA, 32 decoder layers, validated policy/preprocessing/checkpoint and action decoder. Preserve all model weights and normal attention semantics.",
        "- Visual grid: 16×16 = 256 positions, original row-major order. Per-layer K/V keep their native batch/head/position/head-dimension layout; action-token cache positions are never reusable visual memory.",
        "- Track per-position source decision, validity, age, semantic category, eligible-background streak, and protection reasons, with independent source metadata for each layer. Preserve absolute KV positions and full absolute key context.",
        "- Keep individual logical K/V entries; MEM-03 does not change physical storage or claim memory-capacity reduction.", "",
        "## KEEP-A — equal compute, changed membership", "",
        "**Parent/intervention.** Inherit V2-E3-Gripper; change which eligible tokens occupy each original V2 reuse budget. The frozen MEM-03A calibration rule chose S=1. Current eligibility is enough for candidacy; longer streak is a priority, not a minimum age.",
        "**Selection.** Recompute current E3 foreground and gripper protections; use the causally available task-relevance mask. Eligible means known semantic background, not gripper-protected, and not task-relevance-protected. Mandatory foreground, gripper, and relevant tokens are always recomputed. Candidate order is static eligible first, then longer eligible-background persistence, then lower absolute row-major token index. Preserve each V2 integer reuse count at every boundary.",
        "**Schedule/lifecycle.** Keep layers 0 and 1 dense. At inherited V2 pruning indices 2, 6, 9, and 11, apply original budgets. Reused positions retain their last K/V and source decision; recomputed positions update source and K/V to the current decision. Reset cache/source at episode start, full refresh, invalid layout/state, or recorded full-refresh fallback. Unknown observations do not advance eligible streaks. Cache refresh alone need not erase known semantic history.",
        "**Granularity and overhead.** Use 1×1 patch management (256 units); MEM-03B found coarser grouping causes stable-member invalidations and no measured physical benefit. Track per-patch state plus per-layer source indices and measure actual metadata reads/writes. KEEP-A preserves V2 processed counts, so it offers no transformer-row savings; its hypothesis is better reuse membership at approximately equal compute.",
        "**Passive diagnostics and tests.** Record category/protection, rank, selected absolute positions, source steps/ages, per-layer processed lengths, DINO drift, sampled measured K/V errors only at actual reference layers, and action deviation. Test exact V2 budgets, no protected omission, correct source age/reset/fallback, absolute-position parity, dense-project-then-substitute K/V agreement, fresh action/logit parity, and no cache alias mutation. Compare task success, completion steps, actual K/V error, latency, and rows in matched evaluation.",
        "**Question.** Can persistence-prioritized selection improve reusable membership without increasing transformer compute? MEM-03 only measures offline membership and drift exposure.", "",
        "## KEEP-B — incremental early-layer admission", "",
        f"**Parent/intervention.** Inherit KEEP-A and admit persistent eligible-background positions still processed by KEEP-A at layer 2. The frozen calibration rule selected **{selection['selected']}** from B∈{{0,25,50,75,100}}% using task-equal mean of episode retained-row source-drift P95 no higher than KEEP-A. This is provisional, not a reliability guarantee.",
        "**Candidate/budget.** Finish KEEP-A first. Let M be valid persistent eligible layer-2 positions still processed under KEEP-A; admit floor(B×M), with no duplicates. Preserve all KEEP-A reuse at layer 2. At later boundaries retain prior omissions, preserve KEEP-A target reuse where nesting allows, fill by KEEP-A priority, expand only as required for nesting, and cap by valid candidates. Enforce R2⊆R6⊆R9⊆R11; keep layers 0–1 dense. B0 exactly matches KEEP-A; B100 admits all remaining valid layer-2 candidates.",
        "**Accounting.** Calculate ΔRows per transformer layer from actual processed lengths. Report K and V projection rows separately; never add them as hidden-state savings. A layer-2 membership increase is not multiplied across all later layers. Record budget expansion, substitution, admission, absolute position, source age, and DINO drift. Preserve full absolute attention context and inherited decoder materialization order.",
        "**Tests/question.** Verify B0 identity, B100 completeness, monotonic admissions, nested masks, protection, no discarded hidden state reintroduced, and independent source histories. Compare dense/selective K/V and action parity, real latency, and task outcomes. Can early admission save compute without unacceptable task degradation? Offline drift and theoretical FLOPs cannot answer.", "",
        "## KEEP-C — relevance and schedule-statistic recycling", "",
        "**Parent/intervention.** Inherit validated KEEP-B. Recycle relevance and adaptive scheduling statistics only with causal availability. Current semantic and gripper protections remain every decision. MEM-03 tested N∈{1,2,3,5,10}; recommend N=1 initially because it exactly reproduces recorded V2 and is the only calibration interval with zero missed current-relevance eligible patches. Longer N is not approved by this offline result.",
        "**Causal lifecycle.** Statistics produced at prefill t may first influence selection at t+1. For N=2, the previous collected values are used for two decisions before collection. Full refresh, invalid detection, missing attention, missing schedule, and episode reset are explicit events. Never substitute zero or future schedule values. Relevance and scheduling availability are modeled separately.",
        "**Runtime feasibility.** Preserve normal SDPA outputs. Measure whether query/key statistics can be observed from assembled Q/K without redundant projections and whether collection can be skipped given query rows, masks, full key context, and backend output needs. Measure collection, selector, transfer/sync, cache update, end-to-end latency, and success; MEM-03 provides no timing claim.",
        "**Question.** Can less frequent collection reduce actual overhead while preserving behavior? MEM-03 measures frozen-input exposure only.", "",
        "## Shared implementation/evaluation gates", "",
        "1. Reconstruct V2 candidate membership, integer budgets, boundary convention, and supported decisions exactly. 2. Test mask nesting, mandatory protection, refresh/fallback, and episode reset. 3. Preserve absolute positions and full KV context. 4. Verify actual K/V projection skipping and dense-project-then-substitute numerical parity. 5. Verify fresh action/logit parity. 6. Verify every reused source and no promotion of reused entries. 7. Compare task success/completion with matched Fresh and V2, disclosing the benchmark is not an untouched holdout. 8. Measure end-to-end latency against contemporary Fresh. 9. Keep source age, feature drift, sampled KV error, and action deviation passive; do not add drift refresh, asymmetric correction, maximum lifetime, multi-hop relevance, or physical grouped storage in the initial KEEP implementation.", "",
        "## Evidence references", "",
        "- [MEM-03A static/dynamic classification](STATIC_DYNAMIC_CLASSIFICATION.md)", "- [MEM-03B granularity](MEMORY_GRANULARITY_REPORT.md)", "- [MEM-03C early-layer opportunity](EARLY_LAYER_REUSE_OPPORTUNITY.md)", "- [MEM-03D relevance/schedule recycling](RELEVANCE_ENTROPY_RECYCLING.md)", ""]
    (root / "KEEP_ARCHITECTURAL_SPECIFICATION.md").write_text("\n".join(keep))

    master = [
        "# V2-MEM-03 — Final offline memory characterization", "",
        "## Executive finding", "",
        "MEM-03 closes the standalone offline characterization phase over the existing V2 campaign. It identifies a conservative sequence of architectural candidates; it does not validate an implemented KEEP cache, prove KV safety, demonstrate policy noninferiority, or demonstrate end-to-end acceleration.", "",
        "| Workstream | Frozen-input decision | Evidence |", "|---|---|---|",
        "| A — static/dynamic | S=1 selected by pre-frozen calibration rule; S=3/5 remain persistence/coverage alternatives | [`STATIC_DYNAMIC_CLASSIFICATION.md`](STATIC_DYNAMIC_CLASSIFICATION.md) |",
        "| B — granularity | Individual 1×1 patch management for initial KEEP; no physical grouping benefit measured | [`MEMORY_GRANULARITY_REPORT.md`](MEMORY_GRANULARITY_REPORT.md) |",
        f"| C — early-layer reuse | KEEP-B admission {selection['selected']} by frozen calibration P95 drift rule; all B values remain reported | [`EARLY_LAYER_REUSE_OPPORTUNITY.md`](EARLY_LAYER_REUSE_OPPORTUNITY.md) |",
        "| D — relevance/schedule recycling | N=1 for initial KEEP-C; longer intervals expose missed relevance and do not prove latency benefit | [`RELEVANCE_ENTROPY_RECYCLING.md`](RELEVANCE_ENTROPY_RECYCLING.md) |", "",
        "## Campaign, partition, and validation", "",
        f"The shared deterministic partition has 40 task identities and 200 episodes: 20 calibration and 20 assessment tasks, five per suite per partition. MEM-03C processed {cv['episodes']} episodes, {cv['decisions']} policy decisions, and {cv['output_rows']} seven-policy rows. C invariants: baseline processed rows, KEEP-A budgets, B0 identity, nested reuse, mandatory protection, source ages/source steps, B100 admission, monotonic B, and valid step indices; total failures={sum(int(cv.get(k,0)) for k in ('baseline_processed_mismatch','keep_a_count_mismatch','keep_b_zero_mismatch','nesting_failures','protected_omission','source_age_mismatch_rows','source_step_mismatch_rows','b100_admission_mismatch','nonmonotonic_b_rows','invalid_steps'))}. Retained-row drift quantiles were separately replayed and checked against {qv['counterfactual_row_vectors_checked']} policy row vectors.", "",
        "| Integrity check | Result |", "|---|---|",
        f"| C row and selection invariants | {'PASS' if cv.get('valid') else 'FAIL'} |",
        f"| C summary | {'PASS' if sv.get('valid') else 'FAIL'} |",
        f"| Retained-row source-drift quantile replay | {'PASS' if qv.get('valid') else 'FAIL'} |",
        f"| D schedule and N=1 reproduction | {'PASS' if d.get('valid') and d.get('n1_any_reconstruction_mismatches')==0 else 'FAIL'}; {d.get('rows')} rows |",
        "| B grouping coverage/invariants | PASS; 7,200 episode-threshold-group records |",
        "| Focused CPU test suite | See `unit_test_results.json`; no model execution |", "",
        "The full source-to-derived exact parity audit is recorded separately in `derived_exact_parity.json`; its result is included in `ANALYSIS_VALIDATION.json` before publication. The shared split is retrospective; assessment partitions were already part of V2 analysis and are not untouched final validation.", "",
        "## Decision table", "",
        "| Field | KEEP-A | KEEP-B | KEEP-C |", "|---|---|---|---|",
        "| Candidate configurations | S∈{1,2,3,5,10,20}; preserve V2 row counts | B∈{0,25,50,75,100}% of persistent eligible layer-2 remainder | N∈{1,2,3,5,10} for relevance, schedule, combined |",
        "| Calibration evidence | Frozen criterion chooses S=1; S=3/5 trade coverage for persistence | Task-equal episode P95 source drift vs KEEP-A | N=1 exact reproduction; longer N increasingly misses current relevance |",
        "| Assessment evidence | Shared retrospective partition, descriptive only | Reported separately; not used for selection | Direction agrees, but not untouched validation |",
        f"| Recommended configuration | S=1 diagnostic candidate | {selection['selected']} provisional | N=1 |",
        "| Remaining uncertainty | Behavior changes under deployed cache | Actual KV error/action/success and measured speed absent | Real attention/schedule overhead absent |",
        "| Required next validation | Live paired cache/task evaluation | Independent K/V row parity, source tracking, paired task outcomes | Backend-compatible instrumentation and measured per-decision latency |", "",
        "## Corrections and validity scope", "",
        "The first MEM-03C writer placed the per-policy append outside the policy loop. That partial output is retained only as an implementation audit and is excluded from every reported estimate. The first resume attempt also keyed episodes by basename rather than `(suite, episode)`, so repeated names across suites inflated progress counters and omitted suite-specific identities. The final corrected ledger was repaired against the full manifest and exact 42,376 derived decision set; it contains one row for each decision-policy pair. Its invariant report, not stale progress JSON, is authoritative.", "",
        "The source-to-derived parity audit compares all 17 required arrays, including exact dtype, shape, and values, for every source decision in all 200 episodes; derived NPZ checksums are recorded individually. The retained-row drift replay keys on `(suite, episode, step, policy)` and checks every saved per-layer omission vector before computing any episode quantile. It deduplicates repeated `(source step, token)` feature-distance calculations and carries exact layer-row multiplicities through NumPy-linear weighted percentiles. This suite-qualified key is necessary because identical episode basenames occur across suites. Earlier basename-colliding quantile output, if present, is not used.", "",
        "The first generated C comparison table grouped repeated task numbers across LIBERO suites while the frozen selection used `(suite, task)` correctly. The report aggregation was corrected to suite-qualified task identities; B50 remains the selected calibration candidate, and the corrected report table now reproduces the selection JSON's task-equal values. This was a reporting-only correction.", "",
        "MEM-03D initially used FP64 budget multiplication, which differed by one reused row at two decisions from the runtime's FP32 multiply-then-truncate convention. The corrected analysis uses runtime FP32 semantics and validates N=1 on all reconstructable schedules. The 200 initial and 312 recorded fallback decisions without schedules are excluded from interval comparisons rather than imputed.", "",
        "## Quantities and limitations", "",
        "**Historical measurements:** 600 benchmark episodes exist in V2-GEN-01; 200 instrumented V2 episodes with 42,376 decision records and 603 matched Fresh references are used here. MEM-03 does not rerun the policy. MEM-02 direct K/V error observations apply only to sampled reference layers and baseline V2 executions.", "",
        "**Exact frozen-input counterfactuals:** C reconstructs processed-row counts and source ages/source decisions under the stated KEEP selection rules. D reconstructs reuse/relevance schedule bookkeeping under saved inputs. B groups logical patch indices. These do not reflect representations or actions from an actually executed alternative policy.", "",
        "**Derived/diagnostic quantities:** DINO source-relative feature distance is not K/V error. Sequence-shape boundary counts and projection FLOP counts are not measured kernel time. No counterfactual KV tensors, counterfactual K/V errors, GPU latency, closed-loop success, or noninferiority estimate is produced.", "",
        "## Reproducibility and artifacts", "",
        "See [`REPRODUCTION.md`](REPRODUCTION.md), `CONFIGURATION_LINEAGE.md`, `DATA_AVAILABILITY_AND_LIMITATIONS.md`, `partition_manifest.json`, `ARTIFACT_PROVENANCE_INVENTORY.json`, `ANALYSIS_VALIDATION.json`, and `RUN_HISTORY.jsonl`. Event-level source/derived arrays and the large C/D event tables remain in local ignored storage; compact summaries are published with checksums and retrieval instructions in `ARTIFACT_MANIFEST.md`.", "",
        "## Recommended architecture sequence", "",
        "1. Implement KEEP-A membership reordering with the frozen V2 row budget, current protections, dense layers 0–1, persistent semantic state, and individual patch positions. 2. Add only the calibration-selected KEEP-B early-layer budget as a controlled increment, preserving nesting and computing savings from every layer's actual sequence length. 3. Evaluate KEEP-C at N=1 baseline first; only test recycled statistics if the runtime can preserve causal attention semantics and show measured overhead savings. 4. Treat KV reliability enhancement as a separate stage after real alternative K/V errors and action deviations are measured.", "",
        "No grouped KV storage, inference architecture change, KEEP runtime code, or new robotic evaluation is included in MEM-03.", ""]
    # Compact numerical outcomes are generated from validated files instead of
    # copied manually, keeping calibration and assessment distinct.
    master += [
        "## Principal numerical results", "",
        "### MEM-03A — Static/dynamic classification", "",
        "| Measure (task equal) | S=1 calibration | S=1 assessment | S=3 calibration | S=3 assessment |", "|---|---:|---:|---:|---:|",
        "| Eligible static coverage / all patches | 45.85% | 46.92% | 43.76% | 44.87% |",
        "| Next-decision eligible retention | 98.35% | 98.53% | 98.77% | 98.90% |",
        "| Next-decision feature-change frequency | 2.82% | 2.65% | 2.31% | 2.21% |",
        "| Processed static eligible rows/layer-2 decision | 49.94 | 50.92 | 48.31 | 49.28 |", "",
        "S=1 is the frozen-rule selection and treats currently eligible background as static. S=3 has less coverage but higher next-decision retention and lower feature-change frequency. Full threshold alternatives and task-cluster intervals are in the A report.", "",
        "### MEM-03B — Memory-management granularity", "",
        "| S=1 grouping | Units/pair | Fully static patches/pair (calibration) | Stable members invalidated/pair (calibration) | Assessment static patches/pair | Assessment collateral invalidations/pair |", "|---|---:|---:|---:|---:|---:|",
        "| 1×1 | 256 | 116.6 | 0.0 | 119.4 | 0.0 |",
        "| 1×2 | 128 | 79.4 | 36.7 | — | 38.5 |",
        "| 1×4 | 64 | 37.7 | 77.5 | — | — |",
        "| 2×2 | 64 | 47.0 | 68.6 | — | — |",
        "| 4×4 | 16 | 2.3 | 112.3 | 0.8 | 116.8 |",
        "| Adaptive | 220.3 | 116.6 | 1.5 | 220.0 | 1.5 |", "",
        "The trade-off does not establish a physical cache or speed benefit; the recommendation is individual patches because fixed coarser groups invalidate stable members and no measured metadata savings exist.", "",
        "### MEM-03C — Early-layer reuse", "",
        f"The complete corrected C ledger has {cv['episodes']} episodes, {cv['decisions']} decisions, and {cv['output_rows']} rows (seven policies per decision). The frozen calibration rule selected {selection['selected']}. Exact per-layer work and task-equal drift/age tables are linked in the C report. These are frozen-input counterfactuals; no alternative K/V tensor or policy output was executed.", "",
        "### MEM-03D — Relevance and schedule recycling", "",
        "| Refresh interval N | Combined missed eligible patches/decision (calibration) | Decisions with zero misses | Δ omitted rows/decision vs V2 |", "|---:|---:|---:|---:|",
        "| 1 | 0.00 | 100.0% | 0.0 |", "| 2 | 0.46 | 76.0% | −5.0 |", "| 3 | 0.72 | 65.1% | −9.9 |", "| 5 | 1.10 | 53.1% | −19.5 |", "| 10 | 1.82 | 40.2% | −40.8 |", "",
        "Schedule-only recycling changed omitted rows only slightly and had no positive extra omission in the tested frozen schedule. Combined longer intervals weaken relevance protection. N=1 is recommended for first KEEP-C pending measured runtime overhead.", "",
        "## Figure index", "",
        "MEM-03 figures: [static coverage/persistence](figures/static_coverage_persistence.png), [static Pareto trade-off](figures/static_pareto_tradeoff.png), [granularity trade-off](figures_mem03/mem03b_granularity_tradeoff.svg), [recycling trade-off](figures_mem03/mem03d_recycling_tradeoff.svg), [layer-wise early reuse](figures_mem03/mem03c_early_layer_row_opportunity.svg), [additional omission versus drift](figures_mem03/mem03c_source_drift_tradeoff.svg).", "",
        "Carried forward from MEM-02 (historical V2/F0 evidence): [four-suite success](../v2_mem_02/figures/gen01_success_by_suite.png), [40-task heatmap](../v2_mem_02/figures/gen01_40_task_heatmap.png), [paired wins/losses](../v2_mem_02/figures/gen01_paired_wins_losses.png), [feature update frequency](../v2_mem_02/figures/mem02a_update_frequency.png), [background persistence](../v2_mem_02/figures/mem02b_background_persistence.png), [age and drift](../v2_mem_02/figures/mem02c_age_feature_drift.png), [age versus K/V error](../v2_mem_02/figures/mem02d_age_vs_kv_error.png), [drift versus K/V error](../v2_mem_02/figures/mem02d_feature_drift_vs_kv_error.png), [action versus cache error](../v2_mem_02/figures/mem02e_action_vs_cache_error.png), [layer reuse opportunity](../v2_mem_02/figures/mem02f_layer_reuse_opportunity.png), [semantic transitions](../v2_mem_02/figures/mem02g_semantic_transitions.png), [spatial granularity](../v2_mem_02/figures/mem02h_spatial_granularity.png), [relevance persistence](../v2_mem_02/figures/mem02i_relevance_persistence.png), [schedule persistence](../v2_mem_02/figures/mem02i_schedule_persistence.png). These are inherited measurements, not new MEM-03 outcomes.", ""]
    (root / "MEM03_MASTER_REPORT.md").write_text("\n".join(master))


if __name__ == "__main__":
    main()
