#!/usr/bin/env python3
"""MEM-03B: causal frozen-input grouping counterfactual; episode summaries."""
import argparse,csv,json
from pathlib import Path
import numpy as np
TAU=0.05570436269044876
THRESHOLDS=(1,2,3,5,10,20)

def groups(kind,static):
    ids=np.arange(256).reshape(16,16); out=[]
    if kind=='adaptive':
        for r in range(0,16,4):
            for c in range(0,16,4):
                block=ids[r:r+4,c:c+4].ravel()
                if static[block].all(): out.append(block);continue
                for rr in (r,r+2):
                    for cc in (c,c+2):
                        block=ids[rr:rr+2,cc:cc+2].ravel()
                        if static[block].all():out.append(block)
                        else:out.extend(np.array([x]) for x in block)
    else:
        h,w=map(int,kind.split('x'))
        out=[ids[r:r+h,c:c+w].ravel() for r in range(0,16,h) for c in range(0,16,w)]
    assert len(np.unique(np.concatenate(out)))==256 and sum(map(len,out))==256
    return out

def run_episode(z,threshold,kind):
    fg=z['foreground'];gr=z['gripper'];cat=z['categories'];reusable=z['selector_reusable'];delta=z['consecutive_cosine_distance'];steps=z['steps']
    streak=np.zeros(256,dtype=np.int32);prev_groups=None
    stats={k:0 for k in ('pairs','units','fully_static_patches','trigger_groups','groups','stable_invalidated','triggered_members','changed_members','protection_members','eligibility_members','run_count','run_total','churn')}
    fixed=groups(kind,np.zeros(256,bool)) if kind!='adaptive' else None
    for t in range(len(steps)-1):
        if t and steps[t]!=steps[t-1]+1:streak[:]=0
        eligible=(cat[t]==3)&reusable[t]&~fg[t]&~gr[t]
        streak=np.where(eligible,streak+1,0)
        if steps[t+1]!=steps[t]+1:continue
        static=eligible&(streak>=threshold); gs=groups(kind,static) if fixed is None else fixed; signatures={tuple(g) for g in gs} if fixed is None else None
        next_unknown=cat[t+1]==255
        if next_unknown.any() or not np.isfinite(delta[t+1]).all():prev_groups=None;continue
        changed=np.isfinite(delta[t+1])&(delta[t+1]>TAU)
        protected=fg[t+1]|gr[t+1]|(cat[t+1]==2)
        lost=eligible&~((cat[t+1]==3)&reusable[t+1]&~fg[t+1]&~gr[t+1])
        bad=changed|protected|lost
        stats['pairs']+=1;stats['units']+=len(gs);stats['groups']+=len(gs)
        if signatures is not None and prev_groups is not None:stats['churn']+=len(signatures.symmetric_difference(prev_groups))
        prev_groups=signatures
        ids=np.concatenate(gs); sizes=np.array([len(g) for g in gs]); starts=np.r_[0,np.cumsum(sizes)[:-1]]
        bad_counts=np.add.reduceat(bad[ids].astype(np.int16),starts); trigger=bad_counts>0
        static_counts=np.add.reduceat(static[ids].astype(np.int16),starts)
        stats['fully_static_patches']+=int(sizes[static_counts==sizes].sum())
        stats['trigger_groups']+=int(trigger.sum());stats['triggered_members']+=int(sizes[trigger].sum());stats['stable_invalidated']+=int((sizes[trigger]-bad_counts[trigger]).sum())
        stats['changed_members']+=int(changed.sum());stats['protection_members']+=int(protected.sum());stats['eligibility_members']+=int(lost.sum())
        # Row-major groups have one run per occupied image row.
        stats['run_count']+=sum(1+np.count_nonzero(np.diff(g)!=1) for g in gs);stats['run_total']+=256
    return stats

def main():
    p=argparse.ArgumentParser();p.add_argument('--partition',type=Path,required=True);p.add_argument('--derived',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();manifest=json.loads(a.partition.read_text()); rows=[];missing=[]
    for task in manifest['tasks']:
        for eid in task['episode_ids']:
            suite,ep=eid.split('/');path=a.derived/suite/(ep+'.npz')
            if not path.exists():missing.append(eid);continue
            with np.load(path,allow_pickle=False) as z:
                data={k:z[k] for k in ('foreground','gripper','categories','selector_reusable','consecutive_cosine_distance','steps')}
                for th in THRESHOLDS:
                    for kind in ('1x1','1x2','1x4','2x2','4x4','adaptive'):
                        v=run_episode(data,th,kind);rows.append(dict(suite=suite,task_id=task['task_id'],episode=eid,partition=task['partition'],threshold=th,grouping=kind,**v))
            print(eid,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if rows:
        with a.output.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    a.output.with_suffix('.validation.json').write_text(json.dumps({'episodes':len(rows)//36,'missing':missing,'tau':TAU,'unknown_next_excluded':True,'source_grouping_only':True,'note':'causes may overlap; rows summarize frozen-input group triggers, not deployed recomputation or latency'},indent=2)+'\n')
if __name__=='__main__':main()
