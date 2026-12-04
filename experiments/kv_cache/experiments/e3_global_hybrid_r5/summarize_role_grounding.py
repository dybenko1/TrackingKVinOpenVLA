#!/usr/bin/env python3
"""Summarize saved per-query grounding metrics at the scenario/frame level."""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'

def readcsv(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))

def main():
    rows=readcsv('role_grounding_metrics.csv')
    groups=defaultdict(list)
    for r in rows:
        for variant,prefix in [('own_query','own_query_'),('original_union','original_union_'),('expanded_union','expanded_union_')]:
            key=f'{prefix}recall'
            if r.get(key,'')!='':groups[(r['evaluation_threshold'],r['role'],variant)].append(r)
    out=[]
    for (tau,role,variant),rs in sorted(groups.items()):
        mass=sum(float(r[f'{variant}_oracle_mass_patch_equiv']) for r in rs)
        keys=['true_positive_mass','false_positive_background_mass','false_negative_mass']
        total={k:sum(float(r.get(f'{variant}_{k}') or 0) for r in rs) for k in keys}
        tp,fp,fn=(total[k] for k in keys)
        rec=[float(r[f'{variant}_recall']) for r in rs if r.get(f'{variant}_recall')!='']
        prec=[float(r[f'{variant}_precision']) for r in rs if r.get(f'{variant}_precision')!='']
        iou=[float(r[f'{variant}_fractional_iou']) for r in rs if r.get(f'{variant}_fractional_iou')!='']
        out.append({'evaluation_threshold':tau,'role':role,'prediction':variant,'positive_frames':len(rs),
          'mean_frame_recall':float(np.mean(rec)) if rec else None,'pooled_fractional_recall':tp/mass if mass else None,
          'mean_frame_precision':float(np.mean(prec)) if prec else None,'pooled_fractional_precision':tp/(tp+fp) if tp+fp else None,
          'mean_frame_iou':float(np.mean(iou)) if iou else None,'pooled_fractional_iou':tp/(mass+fp) if mass+fp else None,
          'mean_frame_predicted_coverage':float(np.mean([float(r[f'{variant}_predicted_patch_coverage']) for r in rs])) if rs else None,
          'oracle_patch_equivalent_mass':mass})
    target=OUT/'role_grounding_summary.csv'
    with target.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
    print(json.dumps({'status':'complete_bounded','frames':len({(r['task_id'],r['state_id'],r['observation_source_threshold'],r['step']) for r in rows}),
      'rows':len(rows),'summary_rows':len(out),'summary_path':str(target)},indent=2))

if __name__=='__main__':main()
