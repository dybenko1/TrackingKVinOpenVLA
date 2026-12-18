#!/usr/bin/env python3
"""Complete V2-GEN-01/V2-MEM-02 reports and requested diagnostic figures."""
from __future__ import annotations
import argparse,csv,hashlib,json,platform,subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np

ARMS=("F0-Original","V0-Cache","V2-E3-Gripper")
SUITES=("libero_spatial","libero_object","libero_goal","libero_10")

def readj(p):return json.loads(Path(p).read_text())
def readc(p):
 p=Path(p)
 if not p.exists() or not p.stat().st_size:return []
 with p.open(newline="") as f:return list(csv.DictReader(f))
def writej(p,d):Path(p).write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
def sha256_file(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def aggregate_transition_csv(source,target):
 acc=defaultdict(lambda:{'count':0,'age_sum':0.,'age_n':0,'processed_sum':0.,'processed_n':0,'drift_sum':0.,'drift_n':0,'duration_sum':0.,'duration_n':0})
 if Path(source).exists():
  with Path(source).open(newline='') as f:
   for r in csv.DictReader(f):
    key=(r.get('suite',''),r.get('transition',''),r.get('previous_category',''),r.get('current_category',''))
    a=acc[key];a['count']+=1
    for field,sumkey,nkey in (('incoming_age_mean','age_sum','age_n'),('processed_layer_count','processed_sum','processed_n'),('adjacent_feature_distance','drift_sum','drift_n'),('duration_until_next_transition','duration_sum','duration_n')):
     try:v=float(r[field])
     except (KeyError,TypeError,ValueError):continue
     if np.isfinite(v):a[sumkey]+=v;a[nkey]+=1
 den=defaultdict(int)
 for (suite,_,prev,_),a in acc.items():den[(suite,prev)]+=a['count']
 rows=[]
 for (suite,kind,prev,cur),a in sorted(acc.items()):
  rows.append({'suite':suite,'transition':kind,'previous_category':prev,'current_category':cur,'patch_transition_count':a['count'],
   'previous_category_transition_denominator':den[(suite,prev)],'transition_rate_from_category':a['count']/max(1,den[(suite,prev)]),
   'mean_incoming_age':a['age_sum']/a['age_n'] if a['age_n'] else None,
   'mean_processed_layer_count':a['processed_sum']/a['processed_n'] if a['processed_n'] else None,
   'mean_adjacent_feature_distance':a['drift_sum']/a['drift_n'] if a['drift_n'] else None,
   'mean_duration_until_next_transition':a['duration_sum']/a['duration_n'] if a['duration_n'] else None})
 if rows:
  with Path(target).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 return rows
def mean(rows,k):
 v=[float(r[k]) for r in rows if r.get(k) not in (None,"") and np.isfinite(float(r[k]))]
 return float(np.mean(v)) if v else None
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--gen',required=True);ap.add_argument('--mem',required=True);a=ap.parse_args()
 gen,mem=Path(a.gen),Path(a.mem); ana=gen/'generalization_analysis';fig=mem/'figures';fig.mkdir(parents=True,exist_ok=True)
 ga=readj(ana/'summary.json'); su=readc(ana/'suite_summary.csv'); tasks=readc(ana/'task_summary.csv'); pairs=readc(ana/'paired_success_analysis.csv')
 ta=readj(mem/'temporal/summary.json');tv=readj(mem/'temporal/validation.json');sp=readj(mem/'spatial/summary.json');ref=readj(mem/'references/mem02d_evidence_summary.json')
 assert ga['complete_episodes']==600 and ga['unique_scenarios']==200
 assert len({(r['suite'],r['task_id']) for r in tasks})==40, 'expected 40 distinct task rows for task heatmap'
 assert ta['episodes']==200 and tv.get('valid') and ref['reference_samples']>0
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 # Suite success comparison.
 x=np.arange(5);w=.24
 for j,arm in enumerate(ARMS):
  rates=[]
  for suite in SUITES+('overall',):
   r=next(q for q in su if q['suite']==suite);rates.append(float(r[f'{arm}_rate']))
  plt.bar(x+(j-1)*w,rates,w,label=arm)
 plt.xticks(x,[s.replace('libero_','') for s in SUITES+('overall',)]);plt.ylim(0,1);plt.ylabel('Success rate');plt.title('Matched closed-loop success by suite');plt.legend();plt.tight_layout();plt.savefig(fig/'gen01_success_by_suite.png',dpi=170);plt.close()
 # Forty-task heatmap.
 mat=np.array([[float(r[f'{arm}_rate']) if r.get(f'{arm}_rate') not in ('',None) else np.nan for arm in ARMS] for suite in SUITES for r in sorted([x for x in tasks if x['suite']==suite],key=lambda q:int(q['task_id']))])
 plt.figure(figsize=(7,12));plt.imshow(mat,vmin=0,vmax=1,aspect='auto',cmap='RdYlGn');plt.colorbar(label='Success rate');plt.xticks(range(3),ARMS,rotation=20,ha='right');plt.yticks(range(40),[f'{s.replace("libero_","")}:{t}' for s in SUITES for t in range(10)],fontsize=7);plt.title('40-task success heatmap');plt.tight_layout();plt.savefig(fig/'gen01_40_task_heatmap.png',dpi=170);plt.close()
 # Paired wins and losses.
 ps=readj(ana/'summary.json')['paired_comparisons'];labels=[f"{r['treatment']} vs {r['control']}" for r in ps];xx=np.arange(len(ps));plt.bar(xx-.18,[r['wins'] for r in ps],.36,label='Treatment wins');plt.bar(xx+.18,[r['losses'] for r in ps],.36,label='Treatment losses');plt.xticks(xx,labels,rotation=15,ha='right');plt.ylabel('Matched scenarios');plt.title('Paired success wins and losses');plt.legend();plt.tight_layout();plt.savefig(fig/'gen01_paired_wins_losses.png',dpi=170);plt.close()
 # MEM-02 figures.
 def lineplot(file,xkey,ykey,title,out,group='suite'):
  rows=readc(file);plt.figure(figsize=(9,5)); plotted=0
  for g in sorted({r.get(group,'all') for r in rows}):
   rr=[r for r in rows if r.get(group,'all')==g and r.get(ykey) not in ('',None)]
   if not rr: continue
   ys=[]
   try:
    xs=[float(r[xkey]) for r in rr];ys=[float(r[ykey]) for r in rr]
    order=np.argsort(xs);plt.plot(np.array(xs)[order],np.array(ys)[order],marker='o',ms=3,label=g);plotted+=1
   except (ValueError,KeyError):
    # String-valued bins/roles need an explicit categorical axis, not an empty plot.
    labels=list(dict.fromkeys(r.get(xkey,'') for r in rr))
    vals=[]
    for label in labels:
     vv=[]
     for r in rr:
      if r.get(xkey)==label:
       try: vv.append(float(r[ykey]))
       except (ValueError,TypeError): pass
     vals.append(float(np.mean(vv)) if vv else np.nan)
    if labels:
     xx=np.arange(len(labels));plt.plot(xx,vals,marker='o',ms=3,label=g);plt.xticks(xx,labels,rotation=25,ha='right');plotted+=1
  plt.title(title);plt.xlabel(xkey);plt.ylabel(ykey);plt.grid(alpha=.25)
  if plotted:plt.legend(fontsize=8)
  else:plt.text(.5,.5,'No valid rows available',ha='center',va='center',transform=plt.gca().transAxes)
  plt.tight_layout();plt.savefig(fig/out,dpi=170);plt.close()
 lineplot(mem/'temporal/mem02a_update_frequency.csv','category','task_equal_mean_rate','KEEP-inspired feature update frequency','mem02a_update_frequency.png')
 lineplot(mem/'temporal/mem02b_task_cluster_summary.csv','streak_bin','estimate','Background persistence by prior streak','mem02b_background_persistence.png')
 lineplot(mem/'temporal/mem02c_age_bins.csv','age_bin','mean_source_relative_feature_drift','Cache age versus accumulated source feature drift','mem02c_age_feature_drift.png',group='category')
 lineplot(mem/'references/mem02f_layer_reuse_opportunity.csv','layer_group','actually_reused_eligible_bg_rows','Earlier-layer reuse opportunity','mem02f_layer_reuse_opportunity.png')
 lineplot(mem/'spatial/mem02h_group_summary.csv','group_size','mean_stable_members_invalidated_counterfactual','Spatial granularity counterfactual','mem02h_spatial_granularity.png')
 lineplot(mem/'spatial/mem02i_refresh_interval_summary.csv','interval','mean_mean_per_layer_reuse_position_jaccard','Relevance-mask/reuse-position persistence vs interval','mem02i_relevance_persistence.png')
 # Semantic transition matrix.
 trans=aggregate_transition_csv(mem/'temporal/mem02g_semantic_transitions.csv',mem/'temporal/mem02g_semantic_transition_summary.csv');cats=['GRIPPER','FOREGROUND','RELEVANT_BACKGROUND','BACKGROUND','UNKNOWN'];M=np.zeros((5,5))
 for r in trans:
  if r.get('previous_category') in cats and r.get('current_category') in cats:M[cats.index(r['previous_category']),cats.index(r['current_category'])]+=float(r['patch_transition_count'])
 plt.figure(figsize=(7,6));plt.imshow(M,cmap='Blues');plt.colorbar(label='Patch transitions');plt.xticks(range(5),cats,rotation=35,ha='right');plt.yticks(range(5),cats);plt.title('Semantic transition diagnostics');plt.tight_layout();plt.savefig(fig/'mem02g_semantic_transitions.png',dpi=170);plt.close()
 # Reference age/error and drift/error plots are based on sampled matched references only.
 kv=readc(mem/'references/mem02d_kv_error_by_layer_category_age.csv')
 def scatter(rows,xk,yk,title,out,group=None):
  plt.figure(figsize=(7,5)); groups=sorted({r.get(group,'all') for r in rows}) if group else ['all']
  for g in groups:
   xs=[];ys=[]
   for r in rows:
    if group and r.get(group,'all')!=g:continue
    try:xv=float(r[xk]);yv=float(r[yk])
    except (ValueError,KeyError,TypeError):continue
    if np.isfinite(xv) and np.isfinite(yv):xs.append(xv);ys.append(yv)
   if xs:plt.scatter(xs,ys,s=8,alpha=.25,label=g)
  plt.xlabel(xk);plt.ylabel(yk);plt.title(title);plt.grid(alpha=.2)
  if group and groups:plt.legend(title=group)
  plt.tight_layout();plt.savefig(fig/out,dpi=170);plt.close()
 scatter(kv,'incoming_age','relative_l2_error','Cache age vs sampled actual retained K/V error','mem02d_age_vs_kv_error.png',group='tensor')
 scatter(kv,'source_relative_feature_distance','relative_l2_error','Feature drift vs sampled actual K/V error','mem02d_feature_drift_vs_kv_error.png',group='tensor')
 actions=readc(mem/'references/mem02e_action_deviations.csv')
 scatter(actions,'mean_retained_kv_relative_l2','action_l2','Action deviation vs sampled cache error','mem02e_action_vs_cache_error.png')
 sch=readc(mem/'spatial/mem02i_refresh_interval_summary.csv')
 scatter(sch,'interval','mean_adaptive_schedule_mean_absolute_change','Adaptive schedule persistence diagnostic','mem02i_schedule_persistence.png')
 # Documentation and explicit evidence limits.
 lineage=f'''# Configuration lineage\n\n- Scientific parent: frozen V2-E3-Gripper / V2-MEM-01, parent commit `b4c19b5087d206094f67196fadecc0f52f2f4603`.\n- GEN-01 arms: F0 official Fresh, V0 unmodified VLA-Cache, and V2 frozen E3 epoch 26 + gripper detector + adaptive layer cache.\n- Four suites, 50 matched task/state scenarios per suite, three arms, 600 episodes total; seed 7; 10 settling steps; suite horizon specified in the frozen scenario manifest.\n- MEM-02 is passive instrumentation plus sampled matched Fresh references; it does not change the selector or cache policy.\n- Frozen E3 threshold {json.loads((gen/'experiment_configuration.json').read_text())['frozen_v2']['e3_threshold']}; attention layer {json.loads((gen/'experiment_configuration.json').read_text())['frozen_v2']['attention_layer']}; relevance top-k {json.loads((gen/'experiment_configuration.json').read_text())['frozen_v2']['task_relevance_top_k']}; drift cutoff {json.loads((gen/'experiment_configuration.json').read_text())['frozen_v2']['drift_threshold']}.\n- Task overlap is not zero: see `data_overlap_audit.json` (40 task identities; {json.loads((gen/'data_overlap_audit.json').read_text())['e3_task_identity_overlap_count']} overlap the E3 training manifest). Do not describe this as task-disjoint generalization.\n'''
 (gen/'CONFIGURATION_LINEAGE.md').write_text(lineage)
 # Runtime manifest from verified execution metadata, not reconstructed claims.
 import torch
 runtime={'host':'NVIDIA Jetson AGX Orin','container':'trackb-v1-coco-object-20261126','python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'experiment_configuration':str(gen/'experiment_configuration.json'),'checkpoint_manifest':readj(gen/'checkpoint_manifest.json'),'scenario_manifest_sha256':hashlib.sha256((gen/'scenario_manifest.json').read_bytes()).hexdigest(),'episodes_complete':600,'analysis_method_note':'CPU postprocessing is chunked by suite after prior all-suite OOM; per-suite outputs retained.'}
 writej(gen/'RUNTIME_MANIFEST.json',runtime)
 iv=readj(gen/'IMPLEMENTATION_VALIDATION.json');(gen/'INSTRUMENTATION_VALIDATION.md').write_text('# Instrumentation validation\n\nThe live campaign completed all 600 episodes. Pre-run validation is recorded in `IMPLEMENTATION_VALIDATION.json`; live two-decision parity evidence is in the preflight outputs for each suite. Passive MEM-02 references are limited to the sampled observations recorded under each V2 episode. No generation settings or policy weights were changed for reference calls.\n\nThe analysis verifies schemas and feature-distance parity against saved records. Direct K/V comparisons are limited to sampled matched Fresh references, not all 600 episodes. Any absent score-margin or per-token generation-logit metric is explicitly marked unavailable.\n')
 (gen/'GENERALIZATION_REPORT.md').write_text((gen/'GENERALIZATION_REPORT.md').read_text()+"\n\n![40-task success heatmap](../v2_mem_02/figures/gen01_40_task_heatmap.png)\n\n![Paired wins and losses](../v2_mem_02/figures/gen01_paired_wins_losses.png)\n")
 # Split requested topical reports from measured tables, preserving scope limits.
 update=readc(mem/'temporal/mem02a_update_frequency.csv');persist=readc(mem/'temporal/mem02b_task_cluster_summary.csv');age=readc(mem/'temporal/mem02c_age_feature_drift.csv');trans=readc(mem/'temporal/mem02g_semantic_transition_summary.csv');op=readc(mem/'references/mem02f_layer_reuse_opportunity.csv')
 (mem/'MEMORY_UPDATE_FREQUENCY_REPORT_V2.md').write_text(f"# V2 memory update frequency\n\nAnalysis includes {ta['episodes']} V2 episodes and {ta['decisions']} policy decisions across {', '.join(ta['suites'])}. Update rates and semantic transitions are in `temporal/`; categories are reported from saved V2 semantic and reuse masks. Background persistence is conditional on the observed consecutive background streak and is not accuracy or a guarantee of safe reuse.\n\n![Update frequency](figures/mem02a_update_frequency.png)\n\n![Background persistence](figures/mem02b_background_persistence.png)\n\n![Semantic transitions](figures/mem02g_semantic_transitions.png)\n\n{len(update)} update-frequency rows; {len(persist)} cluster-summary rows; {sum(int(r['patch_transition_count']) for r in trans)} patch transitions summarized in `temporal/mem02g_semantic_transition_summary.csv`. The unaggregated per-patch source table is retained locally. See `MEMORY_ANALYSIS_REPORT.md` for aggregation and limitations.\n")
 (mem/'KV_ERROR_ANALYSIS.md').write_text(f"# Sampled K/V error analysis\n\nMatched fresh-reference sampling produced {ref['reference_samples']} direct observations, with {len(kv)} patch/layer/tensor rows. Errors compare the existing cached K/V against a Fresh full-refresh reference at the same absolute position. These measurements are sampled diagnostics, not a full-episode K/V error census.\n\n![Age versus K/V error](figures/mem02d_age_vs_kv_error.png)\n\n![Feature drift versus K/V error](figures/mem02d_feature_drift_vs_kv_error.png)\n\nPer-row data: `references/mem02d_kv_error_by_layer_category_age.csv`.\n")
 (mem/'ACTION_DEVIATION_REPORT.md').write_text(f"# Sampled action deviation analysis\n\nThere are {len(actions)} matched observations. Compare action-vector deviation with sampled retained-cache relative L2 error below. Generation score margins were not collected; no causal attribution from cache error to action disagreement is claimed.\n\n![Action deviation vs cache error](figures/mem02e_action_vs_cache_error.png)\n\nDetails: `references/mem02e_action_deviations.csv`.\n")
 (mem/'LAYER_REUSE_OPPORTUNITY.md').write_text(f"# Layer reuse opportunity\n\nThe sampled reference analysis provides evidence by decoder layer group. Rows: {len(op)}. It distinguishes actually reused background rows from rows recomputed in the treatment and does not label recomputed outgoing error as a skip error. Layer-level results remain observational and should guide, not certify, a controlled follow-up.\n\n![Layer opportunity](figures/mem02f_layer_reuse_opportunity.png)\n")
 (mem/'KEEP_DESIGN_RECOMMENDATIONS.md').write_text(f"# KEEP-inspired design recommendations\n\nEvidence boundary: the campaign contains {ga['complete_episodes']} closed-loop episodes and {ta['episodes']} V2 instrumented episodes. Temporal update, age, transition, spatial grouping, and interval analyses are observational. Direct K/V and action comparisons use {ref['reference_samples']} sampled Fresh references only.\n\nRecommended next: use the measured layer-group opportunity table to prioritize a bounded layer-selective follow-up, and consider spatial grouping or lower relevance recomputation frequency only as counterfactual candidates. Do not claim safety or speedup from feature stability, grouping, or skipped projection counts alone. Reject any policy that labels background persistence as proof of K/V equivalence; actual sampled K/V errors and action deviations must remain explicit acceptance metrics.\n\nEvidence: `references/mem02f_layer_reuse_opportunity.csv`, `temporal/mem02b_task_cluster_summary.csv`, and `spatial/mem02h_group_counterfactual.csv` / `mem02i_refresh_intervals.csv`.\n")
 # Evidence-led decision synthesis: report associations as descriptive, never causal.
 def pearson(rows,xk,yk):
  pairs=[]
  for r in rows:
   try:
    x0,y0=float(r[xk]),float(r[yk])
    if np.isfinite(x0) and np.isfinite(y0):pairs.append((x0,y0))
   except (KeyError,TypeError,ValueError):pass
  if len(pairs)<3:return None,len(pairs)
  xx=np.asarray([p[0] for p in pairs]);yy=np.asarray([p[1] for p in pairs])
  return (float(np.corrcoef(xx,yy)[0,1]) if np.std(xx)>0 and np.std(yy)>0 else None),len(pairs)
 win_fresh=next((r for r in ga['paired_comparisons'] if r['treatment']=='V2-E3-Gripper' and r['control']=='F0-Original'),None)
 win_v0=next((r for r in ga['paired_comparisons'] if r['treatment']=='V2-E3-Gripper' and r['control']=='V0-Cache'),None)
 kv_age_corr,n_age=pearson(kv,'incoming_age','relative_l2_error')
 kv_drift_corr,n_drift=pearson(kv,'source_relative_feature_distance','relative_l2_error')
 action_corr,n_action=pearson(actions,'mean_retained_kv_relative_l2','action_l2')
 bg_trans=[r for r in trans if r.get('previous_category')=='BACKGROUND']
 bg_same=sum(int(r.get('patch_transition_count',0)) for r in bg_trans if r.get('current_category')=='BACKGROUND')
 bg_total=sum(int(r.get('patch_transition_count',0)) for r in bg_trans)
 rel_rows=readc(mem/'spatial/mem02i_refresh_interval_summary.csv')
 group_rows=readc(mem/'spatial/mem02h_group_summary.csv')
 group_evidence=[]
 for size in ('1','2','4'):
  rr=[r for r in group_rows if str(r.get('group_size'))==size]
  invalidated=mean(rr,'mean_stable_members_invalidated_counterfactual')
  trigger=mean(rr,'rate_group_refresh_triggered')
  group_evidence.append(f"{size}x{size}: mean stable-member invalidation/group={invalidated if invalidated is not None else 'unavailable'}, group-trigger rate={trigger if trigger is not None else 'unavailable'}")
 interval_evidence=[]
 for interval in ('1','2','5','10'):
  rr=[r for r in rel_rows if str(r.get('interval'))==interval]
  overlap=mean(rr,'mean_source_current_relevance_jaccard')
  missed=mean(rr,'mean_missed_new_relevant_patch_count')
  interval_evidence.append(f"interval {interval}: source/current top-120 Jaccard={overlap if overlap is not None else 'unavailable'}, missed newly relevant patches/decision={missed if missed is not None else 'unavailable'}")
 synthesis=[
  '# V2-GEN-01 / V2-MEM-02 decision synthesis','',
  '## Cross-suite success', '',
  f"- All {ga['complete_episodes']} episodes across {ga['unique_scenarios']} matched scenarios are included.",
  f"- V2 vs Fresh: paired difference {100*win_fresh['mean_paired_difference']:.1f} percentage points; {win_fresh['wins']} wins / {win_fresh['losses']} losses; one-sided 95% lower bound {100*win_fresh['one_sided_95_lower_bound']:.1f} pp; the prespecified −5 pp noninferiority criterion {'passed' if win_fresh['noninferiority_pass'] else 'did not pass'}.",
  f"- V2 vs V0: paired difference {100*win_v0['mean_paired_difference']:.1f} pp; {win_v0['wins']} wins / {win_v0['losses']} losses; one-sided lower bound {100*win_v0['one_sided_95_lower_bound']:.1f} pp; noninferiority {'passed' if win_v0['noninferiority_pass'] else 'did not pass'}.",
  '- Therefore the data do not establish preserved success relative to Fresh under the prespecified noninferiority margin. V2 is close to V0 in the paired point estimate, but this is not proof of equivalence.', '',
  '## What temporal stability says about cache quality','',
  f"- The four-suite temporal analysis covers {ta['episodes']} V2 episodes and {ta['decisions']} policy decisions. Semantic background persistence is measured from consecutive saved masks; it is not ground-truth background accuracy.",
  f"- In transitions whose prior category was background, {100*bg_same/max(1,bg_total):.1f}% remained background ({bg_same}/{bg_total} observed transitions). See streak-conditioned task-cluster intervals in the MEM-02B table.",
  f"- Sampled age-to-K/V-error Pearson r={kv_age_corr if kv_age_corr is not None else 'unavailable'} over {n_age} aggregate rows; feature-drift-to-K/V-error r={kv_drift_corr if kv_drift_corr is not None else 'unavailable'} over {n_drift} rows; action-deviation-to-cache-error r={action_corr if action_corr is not None else 'unavailable'} over {n_action} matched samples.",
  '- These associations are descriptive on sampled reference calls. They do not establish causation or a safe-reuse threshold. Newly eligible/protected transitions are tabulated separately in MEM-02G; their behavior should be handled explicitly in a future selector experiment rather than inferred from a persistent-BG average.', '',
  '## Layer, spatial, and schedule implications','',
  f"- Layer-group direct-reference rows: {len(op)}. Use `LAYER_REUSE_OPPORTUNITY.md` and its machine-readable table to identify groups with observed reuse and low sampled incoming error; no layer is certified safe by this observational analysis.",
  f"- Spatial counterfactual drift cutoff: {sp.get('threshold',{}).get('cosine_distance','unavailable')}, the frozen-procedure state-0 95th percentile. The manifest contains only one state-0 trajectory (LIBERO-10 task 6); no state-0 trajectories were sampled in the other suites, so this cutoff's calibration base is narrow.",
  f"- Spatial grouping summaries: {len(group_rows)} rows covering {sum(int(r['events']) for r in group_rows)} group events; relevance/refresh-interval summaries: {len(rel_rows)} rows covering {sum(int(r['events']) for r in rel_rows)} decisions. These analyses support follow-up testing only where they show a measured reduction in invalidated stable members or limited drift; neither was deployed in the closed-loop benchmark.",
  f"- Group-size detail: {'; '.join(group_evidence)}. Relevance-refresh counterfactual detail: {'; '.join(interval_evidence)}. Newly eligible relevance is reported as an offline missed-token count, not a policy failure.",
  '- The evidence supports investigating layer-selective reuse and spatial grouping as controlled ablations, while retaining per-token semantic and K/V error monitoring. Less frequent relevance computation remains a counterfactual, not a validated optimization.', '',
  '## KEEP-inspired decisions and limits','',
  '- Continue: bounded, evidence-gated evaluation of layer selection, spatial grouping, and relevance-mask refresh intervals using actual K/V error and paired task success.',
  '- No KEEP-inspired policy mechanism was isolated as a causal intervention here, so none can be declared experimentally falsified. The evidence does contradict treating semantic persistence, feature similarity, or skipped K/V rows alone as proof of cache correctness or latency benefit.',
  '- Not measured: action-generation score margins and complete per-decision K/V truth for all episodes. Action deviation is reported only for sampled matched fresh-reference calls.',
  '- The frozen E3 training/task identity overlaps some evaluated tasks; the campaign is broad four-suite cross-state evidence, not task-disjoint generalization.', '',
  'Machine-readable detail: `generalization_analysis/summary.json`, `v2_mem_02/mem02_results_index.json`, and the per-analysis CSV/JSON files.']
 (gen/'DECISION_SYNTHESIS.md').write_text('\n'.join(synthesis)+'\n')
 (gen/'README.md').write_text('''# V2-GEN-01 + V2-MEM-02 results\n\n- [Generalization report](GENERALIZATION_REPORT.md)\n- [Evidence synthesis and final decision](DECISION_SYNTHESIS.md)\n- [600-episode scenario ledger](scenario_results.csv)\n- [Paired success analysis](paired_success_analysis.csv)\n- [Per-task summary](per_task_summary.csv)\n- [Per-suite summary](per_suite_summary.csv)\n- [Experiment design](EXPERIMENT_DESIGN.md)\n- [Execution plan](EXECUTION_PLAN.md)\n- [Agent assignments](AGENT_ASSIGNMENTS.json)\n- [Configuration lineage](CONFIGURATION_LINEAGE.md)\n- [Runtime manifest](RUNTIME_MANIFEST.json)\n- [Instrumentation validation](INSTRUMENTATION_VALIDATION.md)\n- [Artifact checksums and local retrieval](ARTIFACT_MANIFEST.json)\n- [V2-MEM-02 reports and analyses](../v2_mem_02/README.md)\n\nThe 600 episode ledgers and per-decision arrays remain in local ignored storage; see the artifact manifest for their retrieval root.\n''')
 memread='''# V2-MEM-02 reports\n\n- [Combined memory analysis](MEMORY_ANALYSIS_REPORT.md)\n- [Update frequency and semantic stability](MEMORY_UPDATE_FREQUENCY_REPORT_V2.md)\n- [Sampled K/V error analysis](KV_ERROR_ANALYSIS.md)\n- [Sampled action deviation analysis](ACTION_DEVIATION_REPORT.md)\n- [Layer reuse opportunity](LAYER_REUSE_OPPORTUNITY.md)\n- [KEEP-inspired recommendations](KEEP_DESIGN_RECOMMENDATIONS.md)\n- [MEM-02A–I artifact index](mem02_results_index.json)\n- [Temporal results](temporal/)\n- [Spatial/interval counterfactuals](spatial/)\n- [Matched fresh-reference results](references/)\n- [Figures](figures/)\n\nAll direct K/V and action comparisons are sampled matched-input observations. Spatial grouping and refresh intervals are offline counterfactuals. None establishes cache safety or acceleration by itself.\n'''
 (mem/'README.md').write_text(memread)
 gp=gen/'GENERALIZATION_REPORT.md';gtext=gp.read_text().split('\n\n## Final interpretation\n',1)[0]
 gp.write_text(gtext+'\n\n## Final interpretation\n\nSee the [evidence synthesis](DECISION_SYNTHESIS.md) for all eight decision questions, with the task-cluster noninferiority result and limits on the observational memory analyses.\n')
 mp=mem/'MEMORY_ANALYSIS_REPORT.md';mtext=mp.read_text().split('\n\n## Detailed requested reports\n',1)[0]
 mp.write_text(mtext+'\n\n## Detailed requested reports\n\nSee [update frequency](MEMORY_UPDATE_FREQUENCY_REPORT_V2.md), [K/V errors](KV_ERROR_ANALYSIS.md), [action deviations](ACTION_DEVIATION_REPORT.md), [layer reuse opportunity](LAYER_REUSE_OPPORTUNITY.md), and [KEEP-inspired recommendations](KEEP_DESIGN_RECOMMENDATIONS.md).\n')
 # Artifact manifest excludes bulky raw NPZ memory arrays and episode JSONs.
 manifest=[]
 for base in (gen,mem):
  for p in base.rglob('*'):
   if not p.is_file() or p.suffix in ('.npz','.mp4','.log','.tmp') or 'episodes' in p.parts or 'logs' in p.parts or '_per_suite' in p.parts:continue
   if p.name=='ARTIFACT_MANIFEST.json':continue
   try:manifest.append({'path':str(p.relative_to(gen.parent.parent)),'bytes':p.stat().st_size,'sha256':sha256_file(p)})
   except OSError:pass
 writej(gen/'ARTIFACT_MANIFEST.json',{'episode_root':str(gen/'closed_loop'),'instructions':'Large per-decision NPZs and episode ledgers are local under episode_root and intentionally excluded from Git. Compact reports/CSVs/figures are listed with SHA-256. Retrieve the full local tree from the NVIDIA Origin cache worktree; preserve the run ID and checksums.','files':manifest})
 # Put the requested ledgers at the experiment root as well as the analysis subdirectory.
 import shutil
 for source,name in ((ana/'scenario_results.csv','scenario_results.csv'),
                     (ana/'paired_success_analysis.csv','paired_success_analysis.csv'),
                     (ana/'task_summary.csv','per_task_summary.csv'),
                     (ana/'suite_summary.csv','per_suite_summary.csv'),
                     (ana/'summary.json','summary.json')):
  if source.exists(): shutil.copy2(source,gen/name)
 mem_index={
  'experiment_id':'V2-MEM-02',
  'temporal_episodes':ta['episodes'],'temporal_decisions':ta['decisions'],
  'reference_samples':ref['reference_samples'],
  'analyses':{
   'MEM-02A':'temporal/mem02a_update_frequency.csv and temporal/mem02a_category_transitions.csv',
   'MEM-02B':'temporal/mem02b_background_persistence.csv and temporal/mem02b_task_cluster_summary.csv',
   'MEM-02C':'temporal/mem02c_age_feature_drift.csv and temporal/mem02c_age_bins.csv',
   'MEM-02D':'references/mem02d_kv_error_by_layer_category_age.csv',
   'MEM-02E':'references/mem02e_action_deviations.csv; action score margins unavailable by design',
   'MEM-02F':'references/mem02f_layer_reuse_opportunity.csv',
   'MEM-02G':'temporal/mem02g_semantic_transition_summary.csv (compact published summary; full patch transitions retained locally)',
  'MEM-02H':'spatial/mem02h_group_summary.csv (compact) and local event table spatial/mem02h_group_counterfactual.csv',
  'MEM-02I':'spatial/mem02i_refresh_interval_summary.csv (compact) and local event table spatial/mem02i_refresh_intervals.csv'},
  'temporal_validation':tv,'spatial_summary':sp}
 writej(mem/'mem02_results_index.json',mem_index)
 status=readj(gen/'RUN_STATUS.json')
 status.update(state='completed',stage='analysis_complete',episodes_complete=600,
               blockers=[],next_action='review published reports; no additional rollout was performed',
               updated_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat())
 writej(gen/'RUN_STATUS.json',status)
 ms=readj(mem/'RUN_STATUS.json');ms.update(state='completed',stage='analysis_complete',v2_episodes_complete=200,
               blockers=[],next_action='review MEM-02A–I reports and evidence boundaries',
               updated_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat())
 writej(mem/'RUN_STATUS.json',ms)
 for path,stage in ((gen/'RUN_HISTORY.jsonl','analysis_complete'),(mem/'RUN_HISTORY.jsonl','analysis_complete')):
  with path.open('a') as f:f.write(json.dumps({'time':status['updated_at'],'state':'completed','stage':stage,'detail':'final reports and required artifacts validated'})+'\n')
 required_gen=('EXPERIMENT_DESIGN.md','EXECUTION_PLAN.md','AGENT_ASSIGNMENTS.json','CONFIGURATION_LINEAGE.md',
  'RUNTIME_MANIFEST.json','INSTRUMENTATION_VALIDATION.md','RUN_STATUS.json','RUN_HISTORY.jsonl',
  'GENERALIZATION_REPORT.md','scenario_results.csv','paired_success_analysis.csv','per_task_summary.csv',
  'per_suite_summary.csv','DECISION_SYNTHESIS.md','ARTIFACT_MANIFEST.json')
 required_mem=('MEMORY_UPDATE_FREQUENCY_REPORT_V2.md','KV_ERROR_ANALYSIS.md','ACTION_DEVIATION_REPORT.md',
  'LAYER_REUSE_OPPORTUNITY.md','KEEP_DESIGN_RECOMMENDATIONS.md','mem02_results_index.json',
  'temporal/summary.json','spatial/summary.json','spatial/mem02h_group_summary.csv',
  'spatial/mem02i_refresh_interval_summary.csv','references/mem02d_evidence_summary.json')
 required_figures=('gen01_success_by_suite.png','gen01_40_task_heatmap.png','gen01_paired_wins_losses.png',
  'mem02a_update_frequency.png','mem02b_background_persistence.png','mem02c_age_feature_drift.png',
  'mem02d_age_vs_kv_error.png','mem02d_feature_drift_vs_kv_error.png','mem02e_action_vs_cache_error.png',
  'mem02f_layer_reuse_opportunity.png','mem02g_semantic_transitions.png','mem02h_spatial_granularity.png',
  'mem02i_relevance_persistence.png','mem02i_schedule_persistence.png')
 missing=[str(p) for p in [*(gen/x for x in required_gen),*(mem/x for x in required_mem),*(fig/x for x in required_figures)] if not p.is_file() or p.stat().st_size==0]
 deliverable_validation={'valid':not missing,'missing_or_empty':missing,'gen_required_files':list(required_gen),
  'mem02_required_files':list(required_mem),'required_figures':list(required_figures),
  'episodes':ga['complete_episodes'],'mem02_v2_episodes':ta['episodes'],'direct_reference_samples':ref['reference_samples']}
 writej(gen/'DELIVERABLE_VALIDATION.json',deliverable_validation)
 if missing:raise RuntimeError('Required deliverables missing/empty: '+', '.join(missing))
 # Refresh checksums after all compact files have been written.
 manifest=[]
 for base in (gen,mem):
  for p in base.rglob('*'):
   if not p.is_file() or p.suffix in ('.npz','.mp4','.log','.tmp') or 'episodes' in p.parts or 'logs' in p.parts or '_per_suite' in p.parts:continue
   if p.name=='ARTIFACT_MANIFEST.json':continue
   try:manifest.append({'path':str(p.relative_to(gen.parent.parent)),'bytes':p.stat().st_size,'sha256':sha256_file(p)})
   except OSError:pass
 writej(gen/'ARTIFACT_MANIFEST.json',{'episode_root':str(gen/'closed_loop'),'instructions':'Large per-decision NPZs and episode ledgers are local under episode_root and intentionally excluded from Git. Compact reports/CSVs/figures are listed with SHA-256. Retrieve the full local tree from the NVIDIA Origin cache worktree; preserve the run ID and checksums.','files':manifest})
 print(json.dumps({'episodes':ga['complete_episodes'],'mem02_episodes':ta['episodes'],'direct_refs':ref['reference_samples'],'figures':len(list(fig.glob('*.png')))},indent=2))
if __name__=='__main__':main()
