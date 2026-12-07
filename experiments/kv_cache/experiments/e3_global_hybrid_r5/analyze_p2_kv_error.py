#!/usr/bin/env python3
"""Summarize source-aligned P2 replay and calibrate an offline temporal gate.

The analysis unit is a previously reused (source_step, token, target_step)
pair. "High error" is predeclared as the upper decile of the observed max(K,V)
total relative-L2 distribution. The gate candidate maximizes retained reuse
among candidate thresholds with >=95% recall of those high-error pairs. If no
candidate meets that constraint, maximize the harmonic mean of high-error
rejection and retained reuse. This is explicitly exploratory when the only
available trajectories are the nine historical regression scenarios.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve(); ROOT=HERE.parents[4]
OUT=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse'
INPUT=OUT/'kv_replay_episodes'
FEATURES=('block23','e3_block24','siglip','fused','projected')
THRESHOLDS=(.90,.95,.97,.98,.99,.995)

def write_csv(path, rows):
    rows=list(rows)
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def ranks(x):
    x=np.asarray(x);order=np.argsort(x,kind='mergesort');out=np.empty(len(x),float)
    i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]:j+=1
        out[order[i:j]]=(i+j-1)/2+1;i=j
    return out

def corr(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    good=np.isfinite(x)&np.isfinite(y)
    if good.sum()<2:return None
    a=ranks(x[good]);b=ranks(y[good])
    if a.std()==0 or b.std()==0:return None
    return float(np.corrcoef(a,b)[0,1])

def auc(labels,score):
    labels=np.asarray(labels,bool);score=np.asarray(score,float)
    p=int(labels.sum());n=len(labels)-p
    if p==0 or n==0:return None
    return float((ranks(score)[labels].sum()-p*(p+1)/2)/(p*n))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input-dir',type=Path,default=INPUT);ap.add_argument('--output-dir',type=Path,default=OUT);a=ap.parse_args()
    files=sorted(a.input_dir.glob('task*_state*.json'))
    episodes=[];rows=[]
    for p in files:
        d=json.load(open(p))
        if d.get('status')!='complete':continue
        episodes.append(d['trajectory_summary']);rows.extend(d['token_error_rows'])
    if len(episodes)!=9:raise RuntimeError(f'Expected nine completed trajectories; found {len(episodes)}')
    if not rows:raise RuntimeError('No source-aligned reused-token rows')
    kv=np.asarray([max(r['K_total_rel_l2_mean'],r['V_total_rel_l2_mean']) for r in rows],float)
    temporal=np.asarray([max(r['K_temporal_rel_l2_mean'],r['V_temporal_rel_l2_mean']) for r in rows],float)
    q90=float(np.quantile(kv,.90));high=kv>=q90
    metric_rows=[];choices=[]
    for feat in FEATURES:
        sim=np.asarray([r[f'cosine_{feat}'] for r in rows],float);drift=1-sim
        metric_rows.append({'feature_space':feat,'n_reused_source_target_pairs':len(rows),
            'source_cosine_mean':float(sim.mean()),'source_cosine_p05':float(np.quantile(sim,.05)),
            'spearman_drift_total_kv_error':corr(drift,kv),'spearman_drift_temporal_kv_error':corr(drift,temporal),
            'auc_drift_top_decile_total_kv_error':auc(high,drift),'top_decile_total_error_boundary':q90,
            'high_error_definition':'max(K_total_rel_l2_mean,V_total_rel_l2_mean) >= pooled 90th percentile'} )
        for tau in THRESHOLDS:
            unsafe=sim<tau;reject=float(unsafe[high].mean());retain=float((~unsafe).mean())
            choices.append({'feature_space':feat,'similarity_threshold':tau,'high_error_rejection_recall':reject,
                'candidate_reuse_retention':retain,'low_error_false_refresh_fraction':float(unsafe[~high].mean()),
                'mean_total_kv_error_retained':float(kv[~unsafe].mean()) if (~unsafe).any() else None,
                'mean_total_kv_error_rejected':float(kv[unsafe].mean()) if unsafe.any() else None,
                'retained_pair_count':int((~unsafe).sum()),'rejected_pair_count':int(unsafe.sum()),
                'high_error_retained_count':int((high&~unsafe).sum()),'high_error_rejected_count':int((high&unsafe).sum())})
    feasible=[r for r in choices if r['high_error_rejection_recall']>=.95]
    if feasible:
        selected=max(feasible,key=lambda r:(r['candidate_reuse_retention'],-FEATURES.index(r['feature_space']),-r['similarity_threshold']))
        rule='Maximum retained candidate reuse subject to >=95% rejection recall for top-decile total K/V error; ties prefer earlier feature-space order then lower refresh threshold.'
    else:
        def hm(r):
            x=r['high_error_rejection_recall'];y=r['candidate_reuse_retention']
            return 2*x*y/(x+y) if x+y else 0
        selected=max(choices,key=lambda r:(hm(r),r['candidate_reuse_retention'],-FEATURES.index(r['feature_space'])))
        selected={**selected,'fallback_harmonic_mean':hm(selected)}
        rule='No candidate reached >=95% high-error rejection recall; maximize harmonic mean of high-error rejection recall and retained candidate reuse, then reuse, then feature-space order.'
    per_ep=[]
    for ep in episodes:
        rr=[r for r in rows if r['task_id']==ep['task_id'] and r['state_id']==ep['state_id']]
        per_ep.append({'task_id':ep['task_id'],'state_id':ep['state_id'],'target_frames':ep['target_frames'],
          'reused_token_pairs':len(rr),'source_map_exact_fraction':ep['source_map_exact_fraction'],
          'action_token_exact_fraction':ep['action_token_exact_fraction'],'runtime_seconds':ep['runtime_seconds']})
    summary={'status':'complete','trajectory_count':len(episodes),'target_observations':sum(x['target_frames'] for x in episodes),
        'reused_source_target_pairs':len(rows),'source_map_exact_frames':sum(x['source_map_exact_frames'] for x in episodes),
        'source_map_total_frames':sum(x['source_map_frames'] for x in episodes),'action_token_exact_frames':sum(x['action_token_exact_frames'] for x in episodes),
        'action_token_total_frames':sum(x['action_token_frames'] for x in episodes),'total_kv_error_p90_boundary':q90,
        'high_error_label_definition':'max(K/V total per-layer mean relative-L2 error) >= pooled 90th percentile across reused source-target pairs',
        'feature_spaces':metric_rows,'temporal_gate_candidate_grid':list(THRESHOLDS),'selection_rule':rule,'selected_offline_candidate':selected,
        'development_independence':'Only the nine historical regression trajectories were available for source-aligned replay/calibration. This is exploratory calibration, not independent development or held-out evidence; any closed-loop matrix on the same nine scenarios is a regression comparison.',
        'limitations':['K/V replay uses exact saved RGB and saved fresh masks, not original runtime K/V snapshots.','Feature drift correlations predict offline K/V error only; they do not establish action safety or closed-loop benefit.','Action-token replay fidelity is reported separately and is not available as a counterfactual for each candidate gate.','P0 selective-vs-dense numerical residual remains a comparison limitation.']}
    a.output_dir.mkdir(parents=True,exist_ok=True)
    write_csv(a.output_dir/'kv_error_prediction_metrics.csv',metric_rows)
    write_csv(a.output_dir/'temporal_gate_threshold_metrics.csv',choices)
    write_csv(a.output_dir/'kv_replay_trajectory_summary.csv',per_ep)
    (a.output_dir/'temporal_gate_calibration.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':'complete','pairs':len(rows),'targets':summary['target_observations'],'selected':selected,'rule':rule},indent=2))

if __name__=='__main__':main()
