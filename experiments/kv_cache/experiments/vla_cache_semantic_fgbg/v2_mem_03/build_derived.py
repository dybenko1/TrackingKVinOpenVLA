#!/usr/bin/env python3
"""Single-pass derivation of per-episode arrays; original precision retained."""
import argparse,json,os,tempfile
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--closed-loop',type=Path,required=True);p.add_argument('--partition',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=json.loads(a.partition.read_text()); keys=['features','foreground','gripper','categories','background_candidates','task_relevant_background','task_relevance_top120','task_relevance_valid','selector_reusable','processed_by_layer','age_before','age_after','kv_source_step','consecutive_cosine_distance','source_relative_cosine_distance','layer_hidden_rows','full_refresh_fallback']
for t in d['tasks']:
 for eid in t['episode_ids']:
  suite,ep=eid.split('/');src=a.closed_loop/suite/'V2-E3-Gripper'/'memory'/ep; dst=a.out/suite/(ep+'.npz');dst.parent.mkdir(parents=True,exist_ok=True)
  if dst.exists():continue
  files=sorted(src.glob('*.npz'),key=lambda x:int(x.stem));assert files,src
  arrays={k:[] for k in keys};steps=[]
  for f in files:
   with np.load(f,allow_pickle=False) as z:
    for k in keys:arrays[k].append(z[k])
   steps.append(int(f.stem))
  assert steps==list(range(len(steps))),(eid,steps[:5])
  # Use an explicitly opened temporary file. Passing a path to np.savez can
  # append an implicit .npz suffix, which made os.replace target a filename
  # that was never created on the interrupted extraction.
  fd,tmp_name=tempfile.mkstemp(prefix=dst.stem+'.',suffix='.npz.tmp',dir=dst.parent)
  try:
   with os.fdopen(fd,'wb') as tmp:
    np.savez(tmp,steps=np.array(steps),**{k:np.stack(v) for k,v in arrays.items()})
    tmp.flush();os.fsync(tmp.fileno())
   os.replace(tmp_name,dst)
  except BaseException:
   try:os.unlink(tmp_name)
   except FileNotFoundError:pass
   raise
  print(eid,len(steps),flush=True)
