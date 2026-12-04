#!/usr/bin/env python3
"""Add paired improvement fractions and relative effect sizes to B1/B2/B3."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
def read(n):
    with (OUT/n).open() as f:return list(csv.DictReader(f))
def write(n,rows):
    if not rows:return
    p=OUT/n
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    rows=read('historical_source_interventions.csv')
    base={(r['task_id'],r['state_id']):r['action_token_match_fresh']=='True' for r in read('rolling_source_history_metrics.csv') if r['step']=='5'}
    grouped=defaultdict(list)
    for r in rows:grouped[(r['intervention'],r['layer_group'])].append(r)
    out=[]
    for (mode,group),rs in sorted(grouped.items()):
        vals={}
        for name in ('translation','rotation'):
            delta=np.array([float(r[f'{name}_error_reduction']) for r in rs]);basev=np.array([float(r[f'baseline_{name}_MAE']) for r in rs])
            rel=np.divide(delta,basev,out=np.full_like(delta,np.nan),where=basev!=0)
            vals.update({f'{name}_improved_n':int((delta>1e-9).sum()),f'{name}_unchanged_n':int((np.abs(delta)<=1e-9).sum()),f'{name}_worsened_n':int((delta< -1e-9).sum()),f'{name}_relative_reduction_mean_nonzero_baseline':float(np.nanmean(rel)) if np.isfinite(rel).any() else None})
        restored=[];introduced=[]
        for r in rs:
            was=base.get((r['task_id'],r['state_id']))
            now=r['exact_action_token_match_to_fresh']=='True'
            if was is False and now:restored.append(r)
            if was is True and not now:introduced.append(r)
        out.append({'intervention':mode,'layer_group':group,'n_counterfactuals':len(rs),
          'exact_action_match_rate':float(np.mean([r['exact_action_token_match_to_fresh']=='True' for r in rs])),
          'restored_fresh_token_agreement_n':len(restored),'introduced_token_disagreement_n':len(introduced),
          'mean_translation_error_reduction':float(np.mean([float(r['translation_error_reduction']) for r in rs])),
          'mean_rotation_error_reduction':float(np.mean([float(r['rotation_error_reduction']) for r in rs])),**vals})
    write('historical_intervention_summary.csv',out)
    print(f'rows={len(rows)} summary_groups={len(out)}')
if __name__=='__main__':main()
