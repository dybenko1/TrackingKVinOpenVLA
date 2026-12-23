#!/usr/bin/env python3
"""Apply the frozen calibration-only KEEP-B admission rule to exact episode P95s."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import hashlib
import numpy as np

def task_key(suite, task):
 return (suite,int(task))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--drift-quantiles',type=Path,required=True);ap.add_argument('--summary',type=Path,required=True);ap.add_argument('--validation',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 dv=json.loads(a.validation.read_text());sv=json.loads(a.summary.read_text())
 if not dv.get('valid'):raise SystemExit('exact episode drift quantile audit failed')
 if not sv.get('valid'):raise SystemExit('counterfactual summary invariant validation failed')
 vals=defaultdict(list)
 with a.drift_quantiles.open() as f:
  for r in csv.DictReader(f):
    if r['partition']=='calibration' and r['source_drift_p95'] not in ('','None'):
     task=task_key(r['suite'],r['task']);vals[(task,r['policy'])].append(float(r['source_drift_p95']))
 task_p95={}
 for (task,policy),v in vals.items():task_p95[(task,policy)]=float(np.mean(v))
 tasks=sorted({task for task,_ in task_p95});policies=('KEEP_A','B0','B25','B50','B75','B100')
 if len(tasks)!=20 or any((task,p) not in task_p95 for task in tasks for p in policies):raise SystemExit('calibration task/P95 coverage incomplete')
 point={p:float(np.mean([task_p95[(task,p)] for task in tasks])) for p in policies}
 eligible=[p for p in policies[1:] if point[p]<=point['KEEP_A']+1e-12]
 selected=max(eligible,key=lambda p:int(p[1:])) if eligible else 'B0'
 rng=np.random.default_rng(123);ci={}
 for p in policies[1:]:
  differences={t:task_p95[(t,p)]-task_p95[(t,'KEEP_A')] for t in tasks}; by_suite=defaultdict(list)
  for (suite,task),v in differences.items():by_suite[suite].append(v)
  draws=[]
  for _ in range(2000):
   sample=[]
   for s,v in by_suite.items():
    ar=np.asarray(v,float);sample.extend(ar[rng.integers(0,len(ar),size=len(ar))].tolist())
   draws.append(float(np.mean(sample)))
  ci[p]={'mean_delta_vs_keep_a':float(np.mean(list(differences.values()))),'suite_stratified_task_bootstrap_95ci':[float(np.percentile(draws,2.5)),float(np.percentile(draws,97.5))],'replicates':2000,'seed':123}
 # Task-cluster bootstrap for candidate-minus-KEEP_A P95 deltas, suite stratified.
 summary=json.loads(a.summary.read_text())
 out={'selection_rule':'Select largest B in {0,25,50,75,100} whose calibration task-equal mean of per-episode retained-row P95 feature drift is <= KEEP-A; require all exact invariants. If no B>0 qualifies, choose B0.','partition':'calibration only','calibration_tasks':len(tasks),'task_equal_mean_of_episode_p95':point,'candidate_minus_keep_a_task_cluster_bootstrap':ci,'qualifying_nonzero_admissions':eligible,'selected':selected,'assessment_was_used_for_selection':False,'assessment_results':None,'counterfactual_validation_sha256':hashlib.sha256(a.validation.read_bytes()).hexdigest(),'drift_quantile_validation':dv,'summary_validation':sv,'interpretation':'Feature drift is diagnostic only, not actual K/V error, a safety guarantee, measured acceleration, or success.'}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'selected':selected,'calibration_task_equal_mean_of_episode_p95':point,'qualifying':eligible},indent=2))
if __name__=='__main__':main()
