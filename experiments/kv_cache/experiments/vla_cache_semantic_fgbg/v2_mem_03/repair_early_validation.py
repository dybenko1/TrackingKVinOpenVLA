#!/usr/bin/env python3
"""Rebuild MEM-03C global validation from the suite-qualified final CSV."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

POLICIES=("V2","KEEP_A","B0","B25","B50","B75","B100")
COUNTERS=("baseline_processed_mismatch","keep_a_count_mismatch","keep_b_zero_mismatch","nesting_failures","protected_omission","source_age_mismatch_rows","source_step_mismatch_rows","b100_admission_mismatch","nonmonotonic_b_rows","invalid_steps")

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--partition',type=Path,required=True);ap.add_argument('--source-derived',type=Path,required=True);a=ap.parse_args()
    out=a.out; baseline=json.loads((out/'mem03_validation.progress.json').read_text())
    current_path=out/'mem03c_validation.json'
    if not current_path.exists(): current_path=out/'mem03c_validation.progress.json'
    current=json.loads(current_path.read_text())
    manifest=json.loads(a.partition.read_text());expected_ids={tuple(x.split('/',1)) for t in manifest['tasks'] for x in t['episode_ids']}
    derived_decisions={}
    for p in a.source_derived.glob('*/*.npz'):
        with np.load(p,allow_pickle=False) as z: derived_decisions[(p.parent.name,p.stem)]=len(z['steps'])
    rows=0; episode_ids=set(); decision_policy={}; problems=[]; total_decisions=0
    with (out/'mem03c_counterfactual_rows.csv').open() as f:
        for r in csv.DictReader(f):
            rows+=1; ep=(r['suite'],r['episode']); episode_ids.add(ep); key=(r['suite'],r['episode'],int(r['step']));pol=r['policy']
            if pol not in POLICIES:problems.append(f'unknown policy {pol} at {key}');continue
            vec=np.asarray([int(x) for x in r['layer_omissions'].split(';')],dtype=np.int32)
            if vec.shape!=(32,) or int(vec.sum())!=int(r['omitted']):problems.append(f'layer omission mismatch at {key}/{pol}')
            decision_policy.setdefault(key,{})[pol]=vec
    if episode_ids!=expected_ids:
        problems.append(f'episode identity coverage {len(episode_ids)}/{len(expected_ids)}; missing={len(expected_ids-episode_ids)} extra={len(episode_ids-expected_ids)}')
    for key,pol in decision_policy.items():
        if set(pol)!=set(POLICIES):problems.append(f'policy rows incomplete at {key}');continue
        if not np.array_equal(pol['V2'],pol['KEEP_A']):problems.append(f'KEEP-A differs from V2 processed rows at {key}')
        if not np.array_equal(pol['KEEP_A'],pol['B0']):problems.append(f'B0 differs from KEEP-A at {key}')
        counts=[pol[p] for p in ('B0','B25','B50','B75','B100')]
        if any(np.any(x>y) for x,y in zip(counts,counts[1:])):problems.append(f'B admission nonmonotonic at {key}')
    total_decisions=len(decision_policy)
    source_decisions=sum(derived_decisions.values())
    if set(derived_decisions)!=expected_ids:problems.append(f'derived NPZ episode identity coverage {len(derived_decisions)}/{len(expected_ids)}')
    if total_decisions!=source_decisions:problems.append(f'CSV decisions {total_decisions} != derived decisions {source_decisions}')
    expected_rows=total_decisions*len(POLICIES)
    if rows!=expected_rows:problems.append(f'CSV rows {rows} != decisions*policies {expected_rows}')
    for k in COUNTERS:
        if int(baseline.get(k,0))+int(current.get(k,0))!=0:problems.append(f'nonzero C invariant {k}')
    counters={k:int(baseline.get(k,0))+int(current.get(k,0)) for k in COUNTERS}
    corrected={**counters,'episodes':len(episode_ids),'decisions':total_decisions,'source_age_checked_rows':int(baseline.get('source_age_checked_rows',0))+int(current.get('source_age_checked_rows',0)),'source_step_checked_rows':int(baseline.get('source_step_checked_rows',0))+int(current.get('source_step_checked_rows',0)),'tau':0.05570436269044876,'static_streak':1,'output_rows':rows,'expected_output_rows_for_processed_decisions':expected_rows,'output_rows_per_policy_check':rows==expected_rows,'valid':not problems,'resume_repair_applied':True,'resume_repair_note':'The earlier basename-only resume double-counted episodes. Validation now uses full (suite, episode, decision, policy) keys, counts exact source NPZ decisions, and combines the previously validated 173-episode audit with the missing suite-qualified episode audit.','errors':problems}
    (out/'mem03c_validation.json').write_text(json.dumps(corrected,indent=2)+'\n')
    (out/'mem03c_validation_repair_audit.json').write_text(json.dumps({'baseline_progress':baseline,'resume_segment_progress':current,'corrected_validation':corrected},indent=2)+'\n')
    print(json.dumps({'episodes':corrected['episodes'],'decisions':corrected['decisions'],'rows':rows,'expected_rows':expected_rows,'source_npz_decisions':source_decisions,'valid':corrected['valid'],'errors':problems},indent=2))
    if problems:raise SystemExit(1)
if __name__=='__main__':main()
