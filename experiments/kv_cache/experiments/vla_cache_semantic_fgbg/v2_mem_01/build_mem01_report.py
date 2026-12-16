#!/usr/bin/env python3
"""Build compact V2-MEM-01 tables/report from completed ledgers and analyzer output."""
import argparse, csv, json
from pathlib import Path

CATS = ["GRIPPER", "FOREGROUND", "RELEVANT_BACKGROUND", "BACKGROUND"]

def read_csv(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))
def write_csv(path, rows):
    if not rows: path.write_text(""); return
    with path.open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n");w.writeheader();w.writerows(rows)
def pct(x): return "n/a" if x is None else f"{100*x:.1f}%"
def f3(x): return "n/a" if x is None else f"{x:.3f}"
def ci(v): return "n/a" if v is None else f"{100*v[0]:.1f}–{100*v[1]:.1f}%"
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--episodes',required=True);a=p.parse_args()
    out=Path(a.out); summary=json.loads((out/'summary.json').read_text())
    episodes=[]
    for q in sorted(Path(a.episodes).glob('*.json')):
        d=json.loads(q.read_text())
        episodes.append({'scenario':q.stem.replace('_','/'),'task_id':d['task_id'],'initial_state_id':d['initial_state_id'],'success':bool(d['success']),'policy_decisions':int(d['policy_decisions']),'episode_wall_seconds':float(d['episode_wall_seconds']),'episode_status':d.get('episode_status','unknown')})
    write_csv(out/'scenario_results.csv',episodes)
    arows=[]
    for split, cats in summary['mem01a'].items():
        for cat,v in cats.items():
            arows.append({'split':split,'category':cat,'equal_episode_update_rate':v['equal_episode_update_rate'],'ci95_low':v['ci95'][0],'ci95_high':v['ci95'][1],'episodes':v['episodes']})
    write_csv(out/'mem01a_compact.csv',arows)
    brows=[]
    for split,bins in summary['mem01b'].items():
        for label,v in bins.items():
            brows.append({'split':split,'background_streak_bin':label,'episodes':v['episodes'],'patch_transition_pairs':v['patch_transition_pairs'],'future_feature_change_probability':v['future_change_probability_equal_episode'],'future_change_ci95_low':v['future_change_probability_ci95'][0],'future_change_ci95_high':v['future_change_probability_ci95'][1],'continued_background_probability':v['continued_background_probability_equal_episode'],'continued_background_ci95_low':v['continued_background_probability_ci95'][0],'continued_background_ci95_high':v['continued_background_probability_ci95'][1],'mean_future_cosine_distance':v['future_mean_cosine_distance_equal_episode']})
    write_csv(out/'mem01b_compact.csv',brows)
    crows=read_csv(out/'mem01c_age_drift.csv'); csum=[]
    for cat in CATS:
        rows=[r for r in crows if r['category']==cat and r['state'] in ('1','2')]
        vals={}
        for name,count in [('mean_age_before','n_age_before_known'),('mean_source_relative_drift','n_source_relative_drift_known'),('mean_adjacent_drift','n_adjacent_drift_known')]:
            den=sum(int(r[count]) for r in rows);num=sum(float(r[name])*int(r[count]) for r in rows if r[name] not in ('','nan'))
            vals[name]=num/den if den else None;vals[name+'_n']=den
        csum.append({'split':'heldout_states_1_2','category':cat,'mean_predecision_kv_age':vals['mean_age_before'],'age_patch_layer_samples':vals['mean_age_before_n'],'mean_feature_distance_from_kv_source':vals['mean_source_relative_drift'],'source_drift_samples':vals['mean_source_relative_drift_n'],'mean_consecutive_feature_distance':vals['mean_adjacent_drift'],'adjacent_drift_samples':vals['mean_adjacent_drift_n']})
    write_csv(out/'mem01c_category_summary.csv',csum)
    drows=read_csv(out/'mem01d_changed_recomputed.csv'); dsum=[]
    cells=['changed_recomputed','changed_reused','stable_recomputed','stable_reused']
    for cat in CATS:
        rows=[r for r in drows if r['category']==cat and r['state'] in ('1','2')]
        counts={k:sum(int(r['count']) for r in rows if r['cell']==k) for k in cells}; total=sum(counts.values()); changed=counts['changed_recomputed']+counts['changed_reused']
        dsum.append({'split':'heldout_states_1_2','category':cat,**counts,'all_patch_layer_decisions':total,'adjacent_changed_fraction':changed/total if total else None,'changed_entries_recomputed_fraction':counts['changed_recomputed']/changed if changed else None,'policy_recomputed_fraction':(counts['changed_recomputed']+counts['stable_recomputed'])/total if total else None})
    write_csv(out/'mem01d_category_summary.csv',dsum)
    esum=[]
    for g,v in summary['mem01e']['by_split']['heldout'].items():
        esum.append({'split':'heldout_states_1_2','group_size_native_patches':f'{g}x{g}','patch_groups':v['valid_group_decisions'],'episode_count':v['episode_count'],'changed_group_fraction':v['changed_group_fraction_equal_episode'],'ci95_low':v['changed_group_fraction_ci95'][0],'ci95_high':v['changed_group_fraction_ci95'][1],'mean_stable_members_invalidated_per_group_decision':v['mean_hypothetical_stable_members_per_group_decision'],'actual_stable_patch_refreshes':v['actual_stable_members_recomputed']})
    write_csv(out/'mem01e_compact.csv',esum)
    nsum=[]
    for split,v in summary['mem01e']['neighbor_cooccurrence_by_split'].items():
        nsum.append({'split':split,'episodes':v['episodes'],'valid_neighbor_pairs':v['valid_neighbor_pairs'],'observed_adjacent_cochange_probability':v['observed_cochange_probability_equal_episode'],'observed_ci95_low':v['observed_ci95'][0],'observed_ci95_high':v['observed_ci95'][1],'independence_expected_probability':v['independence_expected_probability_equal_episode'],'expected_ci95_low':v['expected_ci95'][0],'expected_ci95_high':v['expected_ci95'][1],'excess_over_independence':v['excess_over_independence_equal_episode'],'excess_ci95_low':v['excess_ci95'][0],'excess_ci95_high':v['excess_ci95'][1]})
    write_csv(out/'mem01e_neighbor_compact.csv',nsum)
    scen='\n'.join(f"| {r['scenario']} | {'success' if r['success'] else 'horizon'} | {r['policy_decisions']} | {r['episode_wall_seconds']:.1f} |" for r in episodes)
    atext='\n'.join(f"| {r['category']} | {pct(r['equal_episode_update_rate'])} | {ci((r['ci95_low'],r['ci95_high']))} | {r['episodes']} |" for r in arows if r['split']=='heldout')
    btext='\n'.join(f"| {r['background_streak_bin']} | {pct(r['continued_background_probability'])} | {pct(r['future_feature_change_probability'])} | {r['patch_transition_pairs']} |" for r in brows if r['split']=='heldout')
    ctext='\n'.join(f"| {r['category']} | {f3(r['mean_predecision_kv_age'])} | {f3(r['mean_feature_distance_from_kv_source'])} | {f3(r['mean_consecutive_feature_distance'])} |" for r in csum)
    dtext='\n'.join(f"| {r['category']} | {r['changed_recomputed']:,} | {r['changed_reused']:,} | {pct(r['changed_entries_recomputed_fraction'])} | {pct(r['policy_recomputed_fraction'])} |" for r in dsum)
    etext='\n'.join(f"| {r['group_size_native_patches']} | {pct(r['changed_group_fraction'])} | {ci((r['ci95_low'],r['ci95_high']))} | {f3(r['mean_stable_members_invalidated_per_group_decision'])} |" for r in esum)
    ntext='\n'.join(f"| {r['split']} | {pct(r['observed_adjacent_cochange_probability'])} | {pct(r['independence_expected_probability'])} | {pct(r['excess_over_independence'])} | {r['valid_neighbor_pairs']:,} |" for r in nsum)
    report=f'''# V2-MEM-01 — Temporal visual-memory update analysis

## Outcome

The passive instrumented replay completed all nine predeclared LIBERO Spatial regression scenarios: **{sum(r['success'] for r in episodes)}/9 succeeded**, with **{summary['decisions']:,} policy decisions** and valid records for all {summary['episodes']} episodes. The two-decision instrumented-versus-uninstrumented parity gate passed before this replay (see [validation](INSTRUMENTATION_VALIDATION.md)). No model, selector, cache lifecycle, or policy architecture was changed.

The primary feature-change cutoff was **{summary['primary_change_cutoff_p95_state0']:.6f} cosine distance**, calibrated as the 95th percentile on task initial-state 0 only. States 1–2 are the held-out portion of this small regression matrix. Episode, not individual patch/decision, is the resampling unit for intervals.

## Episode outcomes

| Task/state | Outcome | Decisions | Episode wall time (s) |
|---|---:|---:|---:|
{scen}

These nine scenarios are a regression set, not an independent task-generalization sample.

## MEM-01A — Feature update frequency by semantic class

A patch is counted as feature-changed when its consecutive-observation cosine distance exceeds the state-0 cutoff. The category is taken from the previous observation. Rates below are equal-episode-weighted held-out values; the interval is episode-cluster bootstrap.

| Previous semantic class | Changed-observation rate | 95% episode bootstrap interval | Held-out episodes |
|---|---:|---:|---:|
{atext}

![](figures/mem01a_heldout.svg)

## MEM-01B — Background streak persistence

Among patches classified as background at the previous decision, this reports the fraction still labeled background at the next decision and the probability that their DINO feature changes above the calibrated cutoff. Unknown bootstrap/fallback labels are excluded from the persistence denominator. The observed retention rises with streak length; this is temporal persistence, not evidence that the label is correct or that its cached K/V is safe.

| Prior consecutive-background streak | Still background next step | Feature-change probability | Patch-transition pairs |
|---|---:|---:|---:|
{btext}

![](figures/mem01b_background_retention.svg)

## MEM-01C — Cache age and feature drift

Mean age is the pre-decision age derived from the preceding record's post-decision source age. A newly recomputed position has age 0. Feature distance from source compares current passive DINO features with the DINO feature captured when the token's source was last updated; it is a **drift proxy**, not a direct measurement of stale per-layer K/V error. Means are weighted by available patch-layer samples for held-out states.

| Previous semantic class | Mean K/V source age (decisions) | Feature distance from source | Consecutive feature distance |
|---|---:|---:|---:|
{ctext}

![](figures/mem01c_age_by_layer.svg)

Held-out spatial views: [mean consecutive feature drift](figures/mem01_spatial_mean_consecutive_feature_drift_heldout.svg), [semantic-category persistence](figures/mem01_spatial_semantic_category_persistence_heldout.svg), [per-token refresh frequency](figures/mem01_spatial_kv_refresh_frequency_heldout.svg), and [mean cache age](figures/mem01_spatial_mean_kv_age_heldout.svg). The refresh map averages over all held-out decisions, including initial refreshes/fallbacks; it is not conditioned on class.

## MEM-01D — Changed features versus actual recomputation

Counts are patch-layer-decision observations, stratified by the semantic class at the preceding observation. “Changed reused” means the passive DINO feature crossed the development-calibrated cutoff while the corresponding visual position was not processed at that layer. This is a diagnostic mismatch, **not measured K/V output error**.

| Previous class | Changed + recomputed | Changed + reused | Changed entries recomputed | All layer entries recomputed |
|---|---:|---:|---:|---:|
{dtext}

![](figures/mem01d_changed_recomputed.svg)

## MEM-01E — Spatial grouping counterfactual

For each tile size, a hypothetical group refresh is triggered when any member with valid consecutive feature data exceeds the calibrated cutoff. The table reports the equal-episode fraction of valid tile-decisions triggered and the mean count of stable members that would be refreshed as amplification. It is a tiled invalidation counterfactual; the experiment did not implement or run a grouped cache policy. Groups with no finite drift are excluded from trigger denominators.

| Group size | Changed-group fraction | 95% episode bootstrap interval | Stable members refreshed per group decision |
|---|---:|---:|---:|
{etext}

![](figures/mem01e_grouping.svg)

Neighboring-patch feature changes are compared with a per-decision independence baseline. Pairs with an unavailable feature distance are excluded.

| Split | Observed adjacent co-change | Independence expectation | Excess | Valid adjacent pairs |
|---|---:|---:|---:|---:|
{ntext}

![](figures/mem01e_neighbor_cooccurrence.svg)

## Interpretation and limitations

The background category has substantially lower adjacent feature-change rates than gripper/foreground classes, and long background streaks are highly label-persistent in this scenario set. However, background tokens also accumulate much older source ages than semantic foreground tokens. A minority of background patch-layer observations crossed the feature-drift cutoff while not being processed; this identifies cases worth direct K/V-output comparison, but does not establish harmful cache error. The gripper and foreground classes are refreshed frequently by the existing policy, so their low reported ages reflect the policy's behavior rather than inherent feature stability.

The experiment observes only nine LIBERO Spatial task/state combinations and one frozen policy/configuration. Objects and camera content legitimately move; a DINO feature change can be meaningful motion or nuisance variation. Conversely, stable DINO features do not prove stable downstream K/V. MEM-01E is a counterfactual, not measured runtime behavior. These results do not establish cache correctness, task success generalization, or KV-reuse safety. Ground-truth correspondence of semantic categories is inherited from V2-E3-Gripper's frozen selector, not separately revalidated here.

## Reproducibility

- Frozen parent: V2-E3-Gripper, E3 Expanded epoch-26 and gripper checkpoint; checksums/configuration are in [configuration lineage](CONFIGURATION_LINEAGE.md) and [runtime provenance](RUNTIME_MANIFEST.json).
- Instrumentation parity evidence: [two-decision comparison](INSTRUMENTATION_VALIDATION.json).
- Analyzer validation: [validation.json](validation.json); all {summary['decisions']:,} decision NPZs joined to episode ledgers with zero warnings.
- Machine summaries: [summary.json](summary.json), [scenario results](scenario_results.csv), and compact A–E CSVs.
- Full patch/layer tables and raw NPZ records remain in local persistent storage and are intentionally not committed. `LOCAL_ARTIFACT_MANIFEST.json` records the raw-array aggregate checksum and SHA-256 of a detailed per-file manifest kept in the ignored `local_only/` subdirectory.
- Analysis entry points: [passive runner](../../../../../experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_01/passive_runner.py), [observer](../../../../../experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_01/passive_observer.py), [analyzer](../../../../../experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_01/analyze_mem01.py), [report builder](../../../../../experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_01/build_mem01_report.py), and [CPU validation test](../../../../../experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_01/test_analyze_mem01.py).
'''
    (out/'MEMORY_UPDATE_FREQUENCY_REPORT.md').write_text(report)
    readme='''# V2-MEM-01 artifacts\n\n- [Temporal-memory report](MEMORY_UPDATE_FREQUENCY_REPORT.md)\n- [Instrumentation parity evidence](INSTRUMENTATION_VALIDATION.md)\n- [Scenario outcomes](scenario_results.csv)\n- [A–E summary](summary.json)\n- [Analyzer validation](validation.json)\n\nFigures are embedded in the report. Full patch/layer-level CSVs and NPZ records are local-only; see the local artifact manifest for storage paths and SHA-256 values.\n'''
    (out/'README.md').write_text(readme)
    print(json.dumps({'episodes':len(episodes),'successes':sum(r['success'] for r in episodes),'decisions':summary['decisions'],'report':str(out/'MEMORY_UPDATE_FREQUENCY_REPORT.md')},indent=2))
if __name__=='__main__':main()
