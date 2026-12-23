#!/usr/bin/env python3
"""Summarize pre-frozen static threshold rule at pooled, episode and task levels."""
import csv,json,argparse,collections,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs=list(csv.DictReader(a.input.open())); assert len(rs)==2400,len(rs)
for r in rs:
 for k,v in list(r.items()):
  if k not in ('partition','suite','episode','kind'):r[k]=int(v)
metrics={'static_coverage':('static_patches','all_patches'),'static_share_eligible':('static_eligible','eligible_patches'),'semantic_retention':('next_semantic_bg','next_known'),'eligible_retention':('next_eligible_bg','next_eligible_known'),'feature_change':('next_feature_changed','next_feature_known'),'layer2_extra':('potential_layer2_rows','decisions'),'layer6_extra':('potential_layer6_rows','decisions')}
for r in rs:r['all_patches']=r['decisions']*256
out=[]
for partition in ['calibration','assessment','full']:
 for suite in ['all','libero_10','libero_goal','libero_object','libero_spatial']:
  for kind in ['semantic','eligible']:
   for s in [1,2,3,5,10,20]:
    rr=[r for r in rs if (partition=='full' or r['partition']==partition) and (suite=='all' or r['suite']==suite) and r['kind']==kind and r['threshold']==s];o={'partition':partition,'suite':suite,'kind':kind,'threshold':s,'episodes':len(rr)}
    for name,(num,den) in metrics.items():
     N=sum(r[num] for r in rr);D=sum(r[den] for r in rr);o[name+'_pooled']=N/D if D else ''
     ep=[r[num]/r[den] for r in rr if r[den]];o[name+'_episode_equal']=sum(ep)/len(ep) if ep else ''
     groups=collections.defaultdict(list)
     for r in rr:groups[(r['suite'],r['task'])].append(r)
     vals=[sum(q[num] for q in gg)/sum(q[den] for q in gg) for gg in groups.values() if sum(q[den] for q in gg)]
     o[name+'_task_equal']=sum(vals)/len(vals) if vals else ''
    out.append(o)
a.out.mkdir(parents=True,exist_ok=True)
with (a.out/'static_threshold_summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
cal=[r for r in out if r['partition']=='calibration' and r['suite']=='all' and r['kind']=='eligible'];feasible=[r for r in cal if r['eligible_retention_task_equal']!='' and 1-r['eligible_retention_task_equal']<=.02 and r['feature_change_task_equal']!='' and r['feature_change_task_equal']<=.05]
if feasible:
 maxcov=max(r['static_coverage_task_equal'] for r in feasible);selected=min(r['threshold'] for r in feasible if r['static_coverage_task_equal']>=maxcov-.01)
else:selected=None
(a.out/'static_calibration_selection.json').write_text(json.dumps({'rule':'eligibility loss <= 0.02 and feature change <= 0.05, then smallest threshold within 0.01 absolute coverage of best feasible','selected_threshold':selected,'feasible_thresholds':[r['threshold'] for r in feasible],'warning':'engineering criteria are not established safety bounds'},indent=2)+'\n')
print('selected',selected,'feasible',[r['threshold'] for r in feasible])
