#!/usr/bin/env python3
"""CPU tests for development threshold sweep equivalence."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import evaluate_final as ev
import train

rng=np.random.default_rng(51)
scores=rng.uniform(0,1,(5,256)).astype(np.float32)
y=rng.uniform(0,1,(5,256)).astype(np.float32)
valid=(rng.uniform(0,1,(5,256))>.1).astype(np.float32)
roles=rng.uniform(0,1,(5,7,256)).astype(np.float32)
thresholds=[.2,.5,.73]
rows=ev.sweep_metrics(scores,y,valid,roles,thresholds)
train_rows=train.sweep_fractional_metrics(scores,y,valid,roles,thresholds)
for th,row in zip(thresholds,rows):
 cached=train_rows[thresholds.index(th)]
 for key,value in row.items():
  if np.isfinite(value): assert abs(cached[key]-value)<1e-6,(th,key,cached[key],value)
 ref=train.fractional_metrics(scores,y,valid,th)
 for key in ('fg_recall','fg_precision','fg_iou','bg_precision','bg_coverage','bg_recall','bg_iou'):
  assert abs(row[key]-ref[key])<1e-10,(th,key,row[key],ref[key])
 for ri,role in enumerate(train.ROLE_NAMES):
  values=[]
  for bi in range(len(scores)):
   den=(roles[bi,ri]*valid[bi]).sum()
   if den>1e-9: values.append(float((roles[bi,ri]*valid[bi]*(scores[bi]>=th)).sum()/den))
  value=float(np.mean(values)) if values else np.nan
  if np.isfinite(value): assert abs(row[role+'_recall']-value)<1e-6,(th,role,row[role+'_recall'],value)
print('Development threshold sweep parity passed')

# A role absent from all development labels is unresolved, not a synthetic
# negative and not a reason to discard the complete training run.
ev0={'raw':scores[:2],'clean':scores[:2],'task':y[:2],'valid':valid[:2],
     'roles':roles[:2].copy(),'query_raw':np.zeros((2,12,256),np.float32),
     'query_clean':np.zeros((2,12,256),np.float32),
     'query_valid':np.zeros((2,12),bool),'query_role_ids':np.full((2,12),-1,np.int8),
     'instances':np.zeros((2,32,256),np.float32),'instance_valid':np.zeros((2,32),bool),
     'instance_roles':np.full((2,32),-1,np.int8),'instance_query_ids':np.full((2,32),-1,np.int8)}
ev0['roles'][:,1,:]=0.0
selected=train.select_operating(ev0)['raw']
assert 'destination_object_recall' in selected['unmeasurable_role_floors']
assert 'destination_object_recall' not in selected['measurable_role_floors']
print('Unmeasurable role floors are explicitly unresolved, not fatal')
