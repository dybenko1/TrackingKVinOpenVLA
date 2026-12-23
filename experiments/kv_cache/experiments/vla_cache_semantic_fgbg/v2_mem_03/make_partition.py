#!/usr/bin/env python3
"""Freeze task-disjoint partition; balance known training overlap within suites."""
import argparse,csv,json,random,itertools,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--gen',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=123);a=p.parse_args()
audit=json.loads((a.gen/'data_overlap_audit.json').read_text()); rows=list(csv.DictReader((a.gen/'scenario_results.csv').open())); rows=[r for r in rows if r['arm']=='V2-E3-Gripper']; assert len(rows)==200
look={(r['suite'],int(r['task_id'])):r for r in audit['e3_task_overlap']}; rng=random.Random(a.seed); result=[]
for suite in sorted({r['suite'] for r in rows}):
 tasks=sorted({int(r['task_id']) for r in rows if r['suite']==suite});assert len(tasks)==10
 def flags(t):
  x=look.get((suite,t),{});return (bool(x.get('e3_training_task_identity_match')),bool(x.get('gripper_training_task_identity_match')))
 totals=[sum(flags(t)[i] for t in tasks) for i in (0,1)]
 combos=list(itertools.combinations(tasks,5)); rng.shuffle(combos)
 chosen=min(combos,key=lambda c:sum(abs(2*sum(flags(t)[i] for t in c)-totals[i]) for i in (0,1)))
 for t in tasks:
  eps=sorted(int(r['initial_state_id']) for r in rows if r['suite']==suite and int(r['task_id'])==t);assert len(eps)==5
  e,g=flags(t);result.append({'suite':suite,'task_id':t,'partition':'calibration' if t in chosen else 'assessment','e3_overlap':e,'gripper_overlap':g,'episode_ids':[f'{suite}/{t}_{s}' for s in eps]})
out={'seed':a.seed,'method':'Per suite choose five tasks minimizing total absolute E3 and gripper overlap imbalance; seeded shuffle resolves ties.','source_scenario_sha256':hashlib.sha256((a.gen/'scenario_results.csv').read_bytes()).hexdigest(),'source_overlap_sha256':hashlib.sha256((a.gen/'data_overlap_audit.json').read_bytes()).hexdigest(),'tasks':result}
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2)+'\n');print('tasks',len(result),'episodes',sum(len(x['episode_ids']) for x in result))
