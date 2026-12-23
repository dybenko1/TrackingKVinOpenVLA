#!/usr/bin/env python3
"""Summarize MEM-03B grouped-cache invalidation opportunities by partition."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path

ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
rows=list(csv.DictReader(a.input.open()))
assert rows, 'grouping episode table is empty'
ints=('task_id','threshold','pairs','units','fully_static_patches','trigger_groups','groups','stable_invalidated','triggered_members','changed_members','protection_members','eligibility_members','run_count','run_total','churn')
for r in rows:
    for k in ints:r[k]=int(r[k])
expected_groups={'1x1':256,'1x2':128,'1x4':64,'2x2':64,'4x4':16}
fail=[]
if len(rows)!=200*6*6:fail.append(f'expected 7200 episode/config rows; saw {len(rows)}')
if {r['threshold'] for r in rows}!={1,2,3,5,10,20}:fail.append('threshold set mismatch')
if {r['grouping'] for r in rows}!={'1x1','1x2','1x4','2x2','4x4','adaptive'}:fail.append('grouping set mismatch')
for r in rows:
    if r['pairs']<0 or r['run_total']!=256*r['pairs']:fail.append(f"invalid pair coverage {r['episode']} {r['threshold']} {r['grouping']}")
    if r['grouping'] in expected_groups and r['units']!=expected_groups[r['grouping']]*r['pairs']:fail.append(f"fixed unit count mismatch {r['episode']} {r['grouping']}")
    if r['grouping']=='1x1' and r['stable_invalidated']!=0:fail.append(f"1x1 collateral invalidation {r['episode']}")
    if r['stable_invalidated']>r['triggered_members']:fail.append(f"stable invalidation exceeds triggered members {r['episode']}")
groups=defaultdict(list)
for r in rows:
    groups[(r['partition'],r['suite'],r['threshold'],r['grouping'])].append(r)
out=[]
for key,rr in sorted(groups.items()):
    p,s,t,g=key; pairs=sum(x['pairs'] for x in rr)
    obj={'partition':p,'suite':s,'threshold':t,'grouping':g,'episodes':len(rr),'pairs':pairs}
    for metric in ('units','fully_static_patches','trigger_groups','groups','stable_invalidated','triggered_members','changed_members','protection_members','eligibility_members','run_count','run_total','churn'):
        obj[metric+'_per_pair']=sum(x[metric] for x in rr)/pairs if pairs else ''
        obj[metric+'_episode_equal']=sum(x[metric]/x['pairs'] for x in rr if x['pairs'])/sum(bool(x['pairs']) for x in rr) if any(x['pairs'] for x in rr) else ''
    out.append(obj)
a.out.parent.mkdir(parents=True,exist_ok=True)
with a.out.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
validation={'rows':len(rows),'expected_rows':7200,'partition_task_episode_pairs':len({(r['partition'],r['suite'],r['task_id'],r['episode']) for r in rows}), 'tau':0.05570436269044876,'fixed_units_per_pair':expected_groups,'adaptive_unit_range':[min(r['units']/r['pairs'] for r in rows if r['grouping']=='adaptive' and r['pairs']),max(r['units']/r['pairs'] for r in rows if r['grouping']=='adaptive' and r['pairs'])], 'one_by_one_collateral_invalidation_zero':not any(r['grouping']=='1x1' and r['stable_invalidated'] for r in rows),'errors':fail,'valid':not fail,'interpretation':'Frozen-input logical invalidation opportunities, not measured physical allocation or GPU acceleration.'}
(a.out.parent/'grouping_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
print(json.dumps(validation,indent=2))
