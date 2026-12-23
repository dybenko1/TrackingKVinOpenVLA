#!/usr/bin/env python3
"""MEM-03A Pareto and task-cluster uncertainty from episode aggregates."""
import argparse,csv,json,random,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--episodes',type=Path,required=True);p.add_argument('--summary',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows=list(csv.DictReader(a.episodes.open())); summary=list(csv.DictReader(a.summary.open())); assert len(rows)==2400
rng=random.Random(123);metrics={'coverage':('static_patches','all_patches'),'eligibility_loss':('eligible_loss','next_eligible_known'),'feature_change':('next_feature_changed','next_feature_known'),'layer2_extra':('potential_layer2_rows','decisions')}; out=[]
for r in rows:
 for k in r:
  if k not in ('partition','suite','episode','kind'):r[k]=int(r[k])
 r['all_patches']=r['decisions']*256;r['eligible_loss']=r['next_eligible_known']-r['next_eligible_bg']
for partition in ['calibration','assessment','full']:
 for kind in ['semantic','eligible']:
  for threshold in [1,2,3,5,10,20]:
   rr=[r for r in rows if (partition=='full' or r['partition']==partition) and r['kind']==kind and r['threshold']==threshold]
   groups={};
   for r in rr: groups.setdefault((r['suite'],r['task']),[]).append(r)
   suites=sorted({k[0] for k in groups}); assert len(groups)==(40 if partition=='full' else 20)
   tasks_by_suite={s:[k for k in groups if k[0]==s] for s in suites}
   for metric,(num,den) in metrics.items():
    val={k:sum(r[num] for r in v)/sum(r[den] for r in v) for k,v in groups.items() if sum(r[den] for r in v)}
    if len(val)!=len(groups):continue
    obs=statistics.mean(val.values()); draws=[]
    for _ in range(2000):
     sample=[rng.choice(tasks_by_suite[s]) for s in suites for _ in tasks_by_suite[s]];draws.append(statistics.mean(val[k] for k in sample))
    draws.sort();out.append(dict(partition=partition,kind=kind,threshold=threshold,metric=metric,task_equal=obs,lower_95=draws[49],upper_95=draws[1949],bootstrap='2000 suite-stratified task-cluster resamples; seed 123'))
a.output.mkdir(parents=True,exist_ok=True)
with (a.output/'static_cluster_uncertainty.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
for partition in ['calibration','assessment','full']:
 cand=[r for r in summary if r['partition']==partition and r['suite']=='all' and r['kind']=='eligible']
 for r in cand:
  keys=['static_coverage_task_equal','eligible_retention_task_equal','feature_change_task_equal','layer2_extra_task_equal'];v=[float(r[k]) for k in keys];v[2]*=-1
  r['pareto_dominated']=any(all(x>=y for x,y in zip([float(o[keys[0]]),float(o[keys[1]]),-float(o[keys[2]]),float(o[keys[3]])],v)) and any(x>y for x,y in zip([float(o[keys[0]]),float(o[keys[1]]),-float(o[keys[2]]),float(o[keys[3]])],v)) for o in cand if o is not r)
allcand=[r for r in summary if r['suite']=='all' and r['kind']=='eligible']
with (a.output/'static_pareto.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=allcand[0].keys());w.writeheader();w.writerows(allcand)
print('uncertainty rows',len(out),'pareto rows',len(allcand))
