#!/usr/bin/env python3
"""Build concise, auditable GEN-01 and MEM-02 reports from completed ledgers."""
from __future__ import annotations
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import hashlib

ARMS=("F0-Original","V0-Cache","V2-E3-Gripper")
SUITES=("libero_spatial","libero_object","libero_goal","libero_10")

def read_json(p): return json.loads(Path(p).read_text())
def read_csv(p):
    p=Path(p)
    if not p.exists() or p.stat().st_size==0:return []
    with p.open(newline="") as f:return list(csv.DictReader(f))
def count_csv_rows(p):
    p=Path(p)
    if not p.exists() or not p.stat().st_size:return 0
    with p.open(newline="") as f:return max(0,sum(1 for _ in f)-1)
def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def pct(x): return "—" if x is None else f"{100*float(x):.1f}%"
def val(x): return "—" if x in (None,"") else str(x)

def plot_success(rows,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    suites=SUITES+("overall",); x=list(range(len(suites))); width=.24
    fig,ax=plt.subplots(figsize=(11,5.8))
    colors=("#526b8a","#ca8b32","#39856f")
    for j,arm in enumerate(ARMS):
        rates=[]
        for suite in suites:
            r=next((z for z in rows if z["suite"]==suite),{})
            rates.append(float(r.get(f"{arm}_rate") or 0))
        ax.bar([i+(j-1)*width for i in x],rates,width,label=arm,color=colors[j])
    ax.set(xticks=x,xticklabels=[s.replace("libero_","") for s in suites],ylim=(0,1),ylabel="Success rate",title="Matched closed-loop success by suite")
    ax.grid(axis="y",alpha=.2);ax.legend(frameon=False,ncols=3);fig.tight_layout();fig.savefig(out,dpi=180);plt.close(fig)

def plot_rows(path,out,xkey,ykey,group="suite",title=None,ylabel=None,filters=None):
    rows=read_csv(path)
    if not rows:return False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    filters=filters or {}; rows=[r for r in rows if all(r.get(k)==v for k,v in filters.items())]
    groups=sorted({r.get(group,"all") for r in rows}); fig,ax=plt.subplots(figsize=(10,5.4))
    for g in groups:
        rr=[r for r in rows if r.get(group,"all")==g and r.get(ykey) not in (None,"")]
        try:
            agg=defaultdict(list)
            for r in rr: agg[r[xkey]].append(float(r[ykey]))
            xs=list(agg); ys=[sum(agg[x])/len(agg[x]) for x in xs]
            try: order=sorted(range(len(xs)),key=lambda j:float(xs[j]))
            except (ValueError,TypeError): order=sorted(range(len(xs)),key=lambda j:str(xs[j]))
            xs=[xs[j] for j in order];ys=[ys[j] for j in order]
        except (ValueError,KeyError):continue
        ax.plot(xs,ys,marker="o",markersize=3,label=g)
    ax.set(title=title or ykey,xlabel=xkey,ylabel=ylabel or ykey);ax.grid(alpha=.25);ax.legend(frameon=False,ncols=2);fig.tight_layout();fig.savefig(out,dpi=180);plt.close(fig)
    return True

def build(gen:Path,mem:Path,manifest:Path):
    episode_root=gen/"closed_loop"; analysis=gen/"generalization_analysis"
    ga=read_json(analysis/"summary.json")
    suites=read_csv(analysis/"suite_summary.csv"); pairs=read_csv(analysis/"paired_success_analysis.csv")
    if ga["complete_episodes"]!=600 or ga["unique_scenarios"]!=200:raise ValueError("GEN-01 must contain all 600 episodes and 200 matched scenarios")
    memout=mem
    ta=read_json(memout/"temporal"/"summary.json")
    sp=read_json(memout/"spatial"/"summary.json")
    ref=read_json(memout/"references"/"mem02d_evidence_summary.json")
    if ta["episodes"]!=200:raise ValueError(f"MEM-02 expected 200 V2 episodes, found {ta['episodes']}")
    if ref["reference_samples"]==0:raise ValueError("MEM-02 produced no direct fresh-reference samples")
    figures=memout/"figures";figures.mkdir(parents=True,exist_ok=True)
    plot_success(suites,figures/"gen01_success_by_suite.png")
    plot_rows(memout/"temporal"/"mem02a_update_frequency.csv",figures/"mem02a_update_frequency.png","category","task_equal_mean_rate","suite","Semantic-category update frequency by suite","Mean feature update rate")
    plot_rows(memout/"temporal"/"mem02b_task_cluster_summary.csv",figures/"mem02b_background_persistence.png","streak_bin","estimate","suite","Background retention by prior BG streak","Task-equal retention",filters={"outcome":"background_retention"})
    plot_rows(memout/"temporal"/"mem02c_age_feature_drift.csv",figures/"mem02c_source_drift_by_layer.png","layer","mean_source_relative_feature_drift","category","Source-relative DINO feature drift by layer","Mean cosine distance")
    plot_rows(memout/"references"/"mem02f_layer_reuse_opportunity.csv",figures/"mem02f_reuse_opportunity.png","layer_group","actually_reused_eligible_bg_rows","suite","Observed background reuse by layer group","Reused patch-layer rows")
    plot_rows(memout/"spatial"/"mem02h_group_summary.csv",figures/"mem02h_group_counterfactual.png","group_size","mean_stable_members_invalidated_counterfactual","suite","Grouping counterfactual: stable tokens refreshed","Mean stable members invalidated per group event")
    plot_rows(memout/"spatial"/"mem02i_refresh_interval_summary.csv",figures/"mem02i_refresh_interval_drift.png","interval","mean_mean_source_relative_cosine_drift","suite","Counterfactual refresh interval vs feature drift","Mean cosine distance")

    overall=next(r for r in suites if r["suite"]=="overall")
    lines=["# V2-GEN-01 — Cross-suite cache generalization", "",
      "## Scope and completion", "",
      f"Completed **{ga['complete_episodes']}/600 episodes** across **{ga['unique_scenarios']}/200 matched task/state scenarios**. The suite-level sample is 50 scenarios per suite, each run under F0, V0, and V2. The three arms used suite-specific official OpenVLA checkpoints and matching action unnormalization statistics.", "",
      "| Suite | F0 Original | V0 Cache | V2 E3-Gripper |", "|---|---:|---:|---:|"]
    for suite in SUITES+('overall',):
        r=next(z for z in suites if z['suite']==suite)
        lines.append(f"| {suite.replace('libero_','')} | {r['F0-Original_successes']}/{r['F0-Original_n']} ({pct(r['F0-Original_rate'])}) | {r['V0-Cache_successes']}/{r['V0-Cache_n']} ({pct(r['V0-Cache_rate'])}) | {r['V2-E3-Gripper_successes']}/{r['V2-E3-Gripper_n']} ({pct(r['V2-E3-Gripper_rate'])}) |")
    lines += ["", "![Matched task success by suite](../v2_mem_02/figures/gen01_success_by_suite.png)", "", "## Paired outcomes", "", "| Treatment vs control | Matched cases | Mean paired success difference | Wins / losses | 95% task-cluster interval | Noninferiority (−5 pp) |", "|---|---:|---:|---:|---:|---|"]
    for r in ga['paired_comparisons']:
        lines.append(f"| {r['treatment']} vs {r['control']} | {r['matched_scenarios']} | {pct(r['mean_paired_difference'])} | {r['wins']} / {r['losses']} | [{pct(r['bootstrap_two_sided_low_95'])}, {pct(r['bootstrap_two_sided_high_95'])}] | {r['noninferiority_pass']} |")
    overlap=read_json(gen/"data_overlap_audit.json")
    lines += ["", "Uncertainty resamples task clusters within suite (20,000 bootstrap draws); this avoids treating five initial states from one task as independent task identities. This is a regression/generalization-to-states campaign, not fully task-disjoint evaluation: the frozen E3 training/task audit found task-identity overlap, which is detailed in `data_overlap_audit.json`. Spatial tasks 4, 5, and 7 initial states 0–2 were excluded to prevent overlap with the earlier V2-MEM-01 regression set.", "", "## Reproducibility and limits", "", f"Frozen scenario manifest: `{manifest}`. Official pinned suite checkpoint manifest and DINO tensor comparison are stored alongside this report. V2 preserves the parent E3-Gripper selector/cache policy. This report does not claim that projection-row omission implies latency improvement; policy success is compared on matched but independently executed trajectories. Control and treatment are not identical physical trajectories.", ""]
    gen_report=gen/"GENERALIZATION_REPORT.md";gen_report.write_text("\n".join(lines))
    (gen/"README.md").write_text("# V2-GEN-01 cross-suite evaluation\n\n- [Generalization report](GENERALIZATION_REPORT.md)\n- [Paired scenario outcomes](generalization_analysis/paired_success_analysis.csv)\n- [Suite and task summaries](generalization_analysis/suite_summary.csv)\n- [Frozen scenario manifest](scenario_manifest.json)\n- [Checkpoint manifest](checkpoint_manifest.json)\n- [DINO checkpoint compatibility](dino_checkpoint_compatibility.json)\n- [Data overlap audit](data_overlap_audit.json)\n\nBulk episode ledgers, per-decision feature arrays, and sampled K/V tensors remain in local ignored storage and are not included in the Git publication.\n")

    update=read_csv(memout/"temporal"/"mem02a_update_frequency.csv")
    refsamples=read_csv(memout/"references"/"mem02d_samples.csv")
    actions=read_csv(memout/"references"/"mem02e_action_deviations.csv")
    age=read_csv(memout/"temporal"/"mem02c_age_feature_drift.csv")
    h=read_csv(memout/"spatial"/"mem02h_group_summary.csv")
    i=read_csv(memout/"spatial"/"mem02i_refresh_interval_summary.csv")
    memlines=["# V2-MEM-02 — Temporal cache-memory behavior", "",
      f"Passive records cover **{ta['episodes']} V2 episodes** and **{ta['decisions']} decisions**. They include native DINO features, semantic categories, current relevance ranking, per-layer processed-token masks, source ages, RGB inputs, actions and sampled independent fresh references. The selector and cache policy were not modified by instrumentation.", "",
      "## A–C and G: patch and layer temporal behavior", "",
      "The frozen feature-drift cutoff is 0.05570436269044876 cosine distance. Metrics are observational and describe token-level updates, semantic transitions, background persistence, and age-associated feature drift. They do not establish segmentation correctness or safe KV reuse.", "",
      "![Update frequency](figures/mem02a_update_frequency.png)", "", "![Background persistence](figures/mem02b_background_persistence.png)", "", "![Layer source drift](figures/mem02c_source_drift_by_layer.png)", ""]
    cats=sorted({r['category'] for r in update}); memlines += ["| Category | Task-equal mean feature update rate | Pooled rate |", "|---|---:|---:|"]
    for cat in cats:
        rr=[r for r in update if r['category']==cat]
        n=sum(int(r['eligible_patch_pairs']) for r in rr); changed=sum(int(r['absolute_updates']) for r in rr)
        means=[float(r['task_equal_mean_rate']) for r in rr if r.get('task_equal_mean_rate') not in (None,'')]
        memlines.append(f"| {cat} | {100*sum(means)/len(means):.2f}% | {100*changed/n:.2f}% |" if n and means else f"| {cat} | — | — |")
    memlines += ["", "## D–F: sampled direct fresh-reference diagnostics", "", f"The runner captured **{len(refsamples)} matched decision samples** (at most four per episode; fixed decisions plus the first aged/high-drift event when present). It directly compares incoming reused K/V before overwrite, outgoing retained K/V after the decision, and a fresh full-refresh reference under the same observation and instruction. It separately records action-vector and action-token deviations and whether the active cache remained unchanged during the reference call.", "", f"Action-deviation rows: {len(actions)}. Fixed and event-triggered sample counts: {ref.get('fixed_samples')} and {ref.get('aged_drift_event_samples')}. Per-layer K/V error rows: {count_csv_rows(memout/'references'/'mem02d_kv_error_by_layer_category_age.csv')}. Layer-group reuse-opportunity rows: {count_csv_rows(memout/'references'/'mem02f_layer_reuse_opportunity.csv')}.", "", "![Observed reuse by layer group](figures/mem02f_reuse_opportunity.png)", "", "Action-logit margins are unavailable because the validated generation call does not request scores; generation was left unchanged. Direct-reference differences are observational and do not prove that a cached representation caused a policy error or success. The frozen 0.05 relative-L2 bin is descriptive only, not a safety threshold.", "", "## H–I: spatial grouping and refresh interval counterfactuals", "", f"Compact summaries aggregate {sum(int(r['events']) for r in h)} group-event rows and {sum(int(r['events']) for r in i)} decision-interval rows; full event-level tables remain local. These are offline counterfactuals, not executed cache policies.", "", "![Group counterfactual](figures/mem02h_group_counterfactual.png)", "", "![Refresh-interval drift](figures/mem02i_refresh_interval_drift.png)", "", "## Scope limitations", "", "The temporal analyses do not distinguish legitimate object motion from representation noise without stable object tracks or paired segmentation truth. Bootstrap intervals cluster by task, not by patch or decision. Action-logit confidence margins were not captured. No claims of KV correctness, task success causation, or inference acceleration follow from these diagnostics.", ""]
    (memout/"MEMORY_ANALYSIS_REPORT.md").write_text("\n".join(memlines))
    (memout/"README.md").write_text("# V2-MEM-02 temporal cache-memory analysis\n\n- [Full report](MEMORY_ANALYSIS_REPORT.md)\n- [A–C and G: temporal feature/category data](temporal/)\n- [D–F: direct reference analysis](references/)\n- [H–I: grouping and interval counterfactuals](spatial/)\n- [Figures](figures/)\n- [Compact combined summary](combined_summary.json)\n\nAll counterfactual analyses are observational and do not establish KV safety or acceleration. Raw per-decision arrays and fresh K/V reference tensors remain local.\n")
    summary={"gen01_complete_episodes":ga['complete_episodes'],"gen01_unique_scenarios":ga['unique_scenarios'],"gen01_overall":overall,"mem02_v2_episodes":ta['episodes'],"mem02_decisions":ta['decisions'],"mem02_direct_reference_samples":ref['reference_samples'],"mem02_actions_compared":len(actions),"mem02_spatial_group_rows":sum(int(r['events']) for r in h),"mem02_interval_rows":sum(int(r['events']) for r in i),"limitation":"No action-token score margins; observational comparisons are not a KV-safety claim."}
    (memout/"combined_summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    validation={"valid":True,"episodes_expected":600,"episodes_observed":ga['complete_episodes'],"matched_scenarios_expected":200,"matched_scenarios_observed":ga['unique_scenarios'],"mem02_v2_episodes_expected":200,"mem02_v2_episodes_observed":ta['episodes'],"direct_reference_samples":ref['reference_samples'],"reports":[str(gen_report),str(memout/'MEMORY_ANALYSIS_REPORT.md')],"sha256":{"scenario_manifest":sha256(manifest),"generalization_report":sha256(gen_report),"mem02_report":sha256(memout/'MEMORY_ANALYSIS_REPORT.md')}}
    (memout/"REPORT_VALIDATION.json").write_text(json.dumps(validation,indent=2)+"\n")
    return validation

def main():
    p=argparse.ArgumentParser();p.add_argument('--gen-output',type=Path,required=True);p.add_argument('--mem-output',type=Path,required=True);p.add_argument('--scenario-manifest',type=Path,required=True);a=p.parse_args()
    print(json.dumps(build(a.gen_output,a.mem_output,a.scenario_manifest),indent=2))
if __name__=='__main__':main()
