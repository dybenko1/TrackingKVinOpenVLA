#!/usr/bin/env python3
"""Summarize paired fixed-observation attention-feedback results by scenario."""
import csv,json
from pathlib import Path
import numpy as np

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
SRC=OUT/'sequential_attention_feedback_metrics.csv'

def main():
    with SRC.open() as f: rows=list(csv.DictReader(f))
    if not rows: raise SystemExit('no replay rows')
    grouped={}
    for r in rows:
        key=(int(r['task_id']),int(r['state_id']),r['threshold'],r['condition'])
        grouped.setdefault(key,[]).append(r)
    metrics=[]
    for key,rs in sorted(grouped.items()):
        vals={}
        for m in ('reuse_count','fresh_count','translation_mae','rotation_mae','gripper_abs_error','differing_action_token_count'):
            x=[float(r[m]) for r in rs if r.get(m) not in ('',None)]
            vals[m+'_mean']=float(np.mean(x)) if x else None
        paired=[r for r in rs if int(r['step'])>0]
        vals['steps']=len(rs);vals['selective_steps']=len(paired)
        vals['exact_fresh_token_agreement_rate']=float(np.mean([r['token_agreement']=='True' for r in paired])) if paired else None
        vals['first_divergence_step']=next((int(r['step']) for r in paired if r['token_agreement']!='True'),None)
        vals['attention_rank_spearman_mean']=float(np.mean([float(r['attention_source_vs_fresh_spearman']) for r in paired])) if paired else None
        vals['role_reuse_exposure_mean']={}
        for role in ('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount'):
            a=[]
            for r in paired:
                try: v=json.loads(r['role_reuse_exposure']).get(role)
                except Exception: v=None
                if v is not None:a.append(float(v))
            vals['role_reuse_exposure_mean'][role]=float(np.mean(a)) if a else None
        metrics.append({'task_id':key[0],'state_id':key[1],'threshold':key[2],'condition':key[3],**vals})
    paired_by={}
    for r in rows:
        if int(r['step'])==0:continue
        paired_by.setdefault((int(r['task_id']),int(r['state_id']),r['threshold'],int(r['step'])),{})[r['condition']]=r
    deltas=[]
    for key,c in sorted(paired_by.items()):
        a=c.get('rolling_assembled_attention');b=c.get('rolling_previous_fresh_attention')
        if not a or not b:continue
        deltas.append({'task_id':key[0],'state_id':key[1],'threshold':key[2],'step':key[3],
            'translation_error_reduction_previous_fresh_minus_assembled':float(a['translation_mae'])-float(b['translation_mae']),
            'rotation_error_reduction_previous_fresh_minus_assembled':float(a['rotation_mae'])-float(b['rotation_mae']),
            'exact_token_agreement_change':int(b['token_agreement']=='True')-int(a['token_agreement']=='True'),
            'reuse_count_difference_fresh_minus_assembled':int(b['reuse_count'])-int(a['reuse_count']),
            'attention_spearman_previous_fresh':float(b['attention_source_vs_fresh_spearman']),
            'role_exposure_previous_fresh':b['role_reuse_exposure']})
    # Exploratory paired bootstrap over the six scenario cells, not frames or patches.
    boots={}
    for tau in sorted({x['threshold'] for x in deltas}):
        scenario={}
        for x in deltas:
            if x['threshold']==tau: scenario.setdefault((x['task_id'],x['state_id']),[]).append(x)
        keys=list(scenario); rng=np.random.default_rng(123)
        for metric in ('translation_error_reduction_previous_fresh_minus_assembled','rotation_error_reduction_previous_fresh_minus_assembled'):
            per=[float(np.mean([y[metric] for y in scenario[k]])) for k in keys]
            if not per:continue
            draws=np.array([np.mean(rng.choice(per,size=len(per),replace=True)) for _ in range(10000)])
            boots[f'{tau}:{metric}']={'scenario_equal_weighted_mean':float(np.mean(per)),
                'cluster_bootstrap_95pct_percentile_interval':[float(np.quantile(draws,.025)),float(np.quantile(draws,.975))],
                'scenario_count':len(per),'interpretation':'exploratory; resamples scenario cells, fixed observations, not population inference'}
    (OUT/'sequential_attention_feedback_summary.json').write_text(json.dumps({
        'status':'complete','source_csv':str(SRC),'row_count':len(rows),'scenario_condition_count':len(metrics),
        'condition_summary':metrics,'paired_step_count':len(deltas),'paired_effects':deltas,
        'scenario_cluster_bootstrap':boots,
        'scope':'saved fixed observations; no simulator actions; Fresh-reference action agreement is not task success'},indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':'complete','rows':len(rows),'summaries':len(metrics),'paired_steps':len(deltas),'output':str(OUT/'sequential_attention_feedback_summary.json')},indent=2))
if __name__=='__main__':main()
