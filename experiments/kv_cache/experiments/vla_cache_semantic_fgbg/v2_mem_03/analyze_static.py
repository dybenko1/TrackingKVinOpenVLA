#!/usr/bin/env python3
"""Causal static streak summary, one row per episode and threshold."""
import argparse,csv,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--derived',type=Path,required=True);p.add_argument('--partition',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args(); thresholds=[1,2,3,5,10,20];tau=.05570436269044876;rows=[]
for task in json.loads(a.partition.read_text())['tasks']:
 for eid in task['episode_ids']:
  suite,ep=eid.split('/');f=a.derived/suite/(ep+'.npz')
  if not f.exists():raise FileNotFoundError(f)
  with np.load(f) as z:
   fg=z['foreground']; grip=z['gripper'];relevance=z['task_relevant_background']; eligible=z['background_candidates'] & ~fg & ~grip & ~relevance;sem=~fg;delta=z['consecutive_cosine_distance'];proc=z['processed_by_layer'];steps=z['steps'];unknown=z['categories']==255  # selector validity; full refresh may mark BG unknown
   n=len(steps);streak={'semantic':np.zeros(256,int),'eligible':np.zeros(256,int)};agg={(kind,s):np.zeros(17,dtype=np.int64) for kind in streak for s in thresholds}
   for i in range(n):
    valid=~unknown[i];sm=sem[i];em=eligible[i]&valid
    for kind,mask in [('semantic',sm),('eligible',em)]:
     streak[kind]=np.where(mask,streak[kind]+1,0)
     for s in thresholds:
      m=streak[kind]>=s;v=agg[kind,s];v[0]+=1;v[1]+=m.sum();v[2]+=em.sum();v[3]+=(m&em).sum();v[4]+=(m[None,:]&proc[i]).sum();v[5]+=(m&em&proc[i,2]).sum();v[6]+=(m&em&proc[i,6]).sum()
      if i+1<n and steps[i+1]==steps[i]+1:
       known=np.ones(256,dtype=bool) if kind=='semantic' else ~unknown[i+1];nextsem=~fg[i+1];nextelig=eligible[i+1];q=m&known;v[7]+=q.sum();v[8]+=(q&nextsem).sum();eligible_known=m&~unknown[i+1];v[9]+=(eligible_known&nextelig).sum();v[10]+=(q&np.isfinite(delta[i+1])&(delta[i+1]>tau)).sum();v[11]+=(q&np.isfinite(delta[i+1])).sum();v[12]+=eligible_known.sum();v[13]+=(q&fg[i+1]).sum();v[14]+=(q&grip[i+1]).sum();v[15]+=(eligible_known&relevance[i+1]).sum();v[16]+=(m&unknown[i+1]).sum()
   for (kind,s),v in agg.items():
    rows.append(dict(partition=task['partition'],suite=suite,task=task['task_id'],episode=eid,kind=kind,threshold=s,decisions=v[0],static_patches=v[1],eligible_patches=v[2],static_eligible=v[3],static_processed_patch_layers=v[4],potential_layer2_rows=v[5],potential_layer6_rows=v[6],next_known=v[7],next_semantic_bg=v[8],next_eligible_bg=v[9],next_feature_changed=v[10],next_feature_known=v[11], next_eligible_known=v[12], next_foreground=v[13], next_gripper=v[14], next_relevance=v[15], next_selector_unknown=v[16]))
a.out.parent.mkdir(parents=True,exist_ok=True)
with a.out.open('w',newline='') as f:
 if rows:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('episode-condition rows',len(rows))
