#!/usr/bin/env python3
"""Causal relevance-recycling exposure from compact MEM-03 episode arrays.

Saved relevance is the attention ranking consumed at the current decision.
For interval N>1 reuse the last consumed ranking until N decisions have elapsed;
reset on a recorded full-refresh fallback. Raw semantic/gripper protections are
applied anew on each decision. Does not claim a simulated decoder schedule.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np

def simulate_rows(ids, schedule):
 result=np.ones((32,256),dtype=bool); count=0
 for layer in range(32):
  if layer in (2,6,9,11):
   candidate=min(len(ids),max(1,int(np.float32(schedule[layer])*np.float32(len(ids)))))
   count=max(count,candidate)
  result[layer,ids[:count]]=False
 return result

def should_refresh_statistics(has_cached, age, interval):
    """At decision t, use cached prior statistics; a new collection is usable next decision.

    `top` on a saved row is the relevance ranking consumed on that decision. Thus
    for N=2 the first selective row seeds the cache (from the preceding decision's
    attention), the next row reuses it, and the third selective row can consume the
    ranking produced by attention captured during the second row.
    """
    return (not has_cached) or int(age) >= int(interval)

def main():
 p=argparse.ArgumentParser();p.add_argument('--derived',type=Path,required=True);p.add_argument('--ledger-root',type=Path,required=True);p.add_argument('--partition',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 partition={(x['suite'],x['task_id']):x['partition'] for x in json.loads(a.partition.read_text())['tasks']}; rows=[]; audit={'episodes':0,'decisions':0,'initial_without_schedule':0,'fallback_without_schedule':0,'other_missing_schedule':0,'n1_candidate_mismatch':0,'n1_selector_mismatch':0,'protected_omission':0,'n1_processed_mismatch':0,'unsupported_relevance':0}
 for path in sorted(a.derived.glob('*/*.npz')):
  if path.stem.endswith('.tmp'): continue
  suite=path.parent.name;task=int(path.stem.split('_')[0]); ledger=a.ledger_root/suite/'V2-E3-Gripper'/'episodes'/(path.stem+'.json')
  if not ledger.exists():raise FileNotFoundError(ledger)
  ds={int(d['policy_decision']):d for d in json.loads(ledger.read_text())['decisions']}; archive=np.load(path); keys=('steps','foreground','gripper','background_candidates','selector_reusable','processed_by_layer','task_relevance_valid','task_relevance_top120','full_refresh_fallback'); z={k:archive[k] for k in keys}; archive.close(); n=len(z['steps']);audit['episodes']+=1
  last={v:None for v in (1,2,3,5,10)}; last_schedule={v:None for v in last}; ages={v:0 for v in last}
  for j,step in enumerate(z['steps']):
   d=ds[int(step)]; audit['decisions']+=1;fg=z['foreground'][j];grip=z['gripper'][j];candidate=z['background_candidates'][j];actual=z['selector_reusable'][j];processed=z['processed_by_layer'][j];valid=bool(z['task_relevance_valid'][j]);top=z['task_relevance_top120'][j];fallback=bool(z['full_refresh_fallback'][j]);full=bool(d['full_refresh_decision']);schedule=d.get('schedule')
   if schedule is None:
    if j==0:audit['initial_without_schedule']+=1
    elif full or fallback:audit['fallback_without_schedule']+=1
    else:audit['other_missing_schedule']+=1
   if np.any(~processed[:,fg|grip]):audit['protected_omission']+=1
   if j and not full and not fallback and valid:
    predicted=candidate & ~top
    audit['n1_candidate_mismatch']+=int(not np.array_equal(predicted,actual))
    ids=np.flatnonzero(actual)+1
    audit['n1_selector_mismatch']+=int(not np.array_equal(ids,np.asarray(d['reusable_positions'])))
   if j and not full and not fallback and schedule is not None and len(schedule)==32:
    expected=simulate_rows(np.flatnonzero(actual), schedule)
    audit['n1_processed_mismatch']+=int(not np.array_equal(expected,processed))
   for interval in last:
    if full or fallback or not valid:
     last[interval]=None;last_schedule[interval]=None;ages[interval]=0
     continue
    if schedule is None or len(schedule)!=32:
     continue
    if should_refresh_statistics(last[interval] is not None, ages[interval], interval):
     last[interval]=top.copy();last_schedule[interval]=list(schedule);ages[interval]=0
    previous=last[interval]; missed=top & ~previous
    eligible=missed & candidate
    # Actual omitted rows under original V2 are a historical measurement,
    # not a counterfactual omission after changing candidates.
    for mechanism in ('relevance','schedule','combined'):
     recycled_top=previous if mechanism in ('relevance','combined') else top
     recycled_schedule=last_schedule[interval] if mechanism in ('schedule','combined') else schedule
     ids=np.flatnonzero(candidate & ~recycled_top)
     counter=simulate_rows(ids,recycled_schedule) if len(ids) else np.ones((32,256),bool)
     exposure=top & ~recycled_top & candidate
     rows.append(dict(suite=suite,task=task,episode=path.stem,partition=partition[(suite,task)],step=int(step),interval=interval,mechanism=mechanism,statistics_age=ages[interval],raw_missed=int((top & ~recycled_top).sum()),missed_not_fg=int(((top & ~recycled_top) & ~fg).sum()),missed_not_gripper=int(((top & ~recycled_top) & ~grip).sum()),missed_eligible=int(exposure.sum()),counterfactual_omitted_rows_on_missed=int((~counter[:,exposure]).sum()),counterfactual_total_omitted=int((~counter).sum()),baseline_total_omitted=int((~processed).sum()),membership_changed=int(np.count_nonzero(counter != processed)),counterfactual_layer_omissions=';'.join(map(str,(~counter).sum(axis=1))),baseline_layer_omissions=';'.join(map(str,(~processed).sum(axis=1)))))
    ages[interval]+=1
   if not valid and not full and not fallback:audit['unsupported_relevance']+=1
 a.output.mkdir(parents=True,exist_ok=True)
 with (a.output/'mem03d_relevance_exposure.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['suite']);w.writeheader();w.writerows(rows)
 audit['scope']='N=1 candidate and pruning reconstruction checked against recorded processed rows; interval counterfactuals use saved schedules and frozen recorded observations, not counterfactual neural outputs. N>1 assumes saved consumed rankings can serve as frozen counterfactual collection outcomes.'
 audit['valid_candidate_checks']=not any(audit[k] for k in ['n1_candidate_mismatch','n1_selector_mismatch','n1_processed_mismatch','protected_omission','other_missing_schedule'])
 (a.output/'mem03d_partial_validation.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
