#!/usr/bin/env python3
"""Bounded single-decision query/role recomputation interventions.

All variants fork the same Fresh step-0 cache and use the same saved step-1
observation. No intervention is applied to LIBERO and no mask persists.
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
SRC=ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5'
sys.path.insert(0,str(ROOT));sys.path.insert(0,'/opt/openvla');sys.path.insert(0,str(SRC))
import run as base
import e3_bg_streak5 as streak
from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip
from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache

CASES=((4,0,'0.475'),(4,1,'0.500'),(5,2,'0.475'),(7,0,'0.500'))
ROLE_NAMES=('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount')
SEEDS=(1729,2718,31415,57721,65537)

def encode(phrases,runtime,projection):
    toks=runtime['tokenizer']([t.format(p) for p in phrases for t in base.TEMPLATES]).to('cuda:0')
    with torch.inference_mode():
        x=runtime['clip'].encode_text(toks).float().reshape(len(phrases),len(base.TEMPLATES),512).mean(1)
        return F.normalize(projection(x).float(),dim=-1)

def action_err(a,b):
    d=np.abs(np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64))
    return {'translation_mae':float(d[:3].mean()),'rotation_mae':float(d[3:6].mean()),
        'gripper_abs_error':float(d[6]) if d.size>6 else None,'per_dimension_abs_error':d.tolist()}

def main():
    model,processor,dino,runtime=base.load_components()
    dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True)
    target=OUT/'oracle_role_refresh_interventions.csv';status=OUT/'role_query_action_interventions_status.json'
    rows=[]
    if target.exists():
        with target.open() as f: rows=list(csv.DictReader(f))
    completed={(int(r['task_id']),int(r['state_id']),r['threshold']) for r in rows}
    def save(stage,**kw):
        p=status.with_suffix('.json.tmp');p.write_text(json.dumps({'stage':stage,'status':'running','completed_cells':len({(r['task_id'],r['state_id'],r['threshold']) for r in rows}),'updated_unix':time.time(),**kw},indent=2)+'\n');p.replace(status)
    for tid,sid,tau in CASES:
        if (tid,sid,tau) in completed: continue
        save('capture_baseline',active={'task':tid,'state':sid,'threshold':tau})
        folder=OUT/'reconstructed'/f'tau_{tau.replace(".","p")}'/f'task{tid}_state{sid}'
        with np.load(folder/'0000.npz',allow_pickle=False) as z: im0=np.asarray(z['policy_rgb'])
        with np.load(folder/'0001.npz',allow_pickle=False) as z: im1=np.asarray(z['policy_rgb']); roles=np.asarray(z['role_occupancy'],np.float32)
        ep_root=(OUT.parent/'bg_streak5') if tau=='0.409' else OUT.parent/'bg_streak5/threshold_sweep'/f'threshold_{tau.replace(".","p")}'
        ep=json.loads((ep_root/f'episodes/task{tid}_state{sid}.json').read_text()); rec=ep['records'][1]
        task,_,env=base.make_env_and_task(tid);env.close(); desc=task.language; prompt=f'In: What action should the robot take to {desc.lower()}?\nOut:'
        q=base.cached_task_queries(desc,runtime); base_phrases=[x['phrase'] for x in q['specs']]
        # Independent Fresh prefill creates the immutable intervention source.
        side0=RefreshAttentionSidecar(model); box0={}
        def h0(_m,_i,o):
            if isinstance(o,(tuple,list)):o=o[0]
            box0['features']=dino.norm(o)[:,5:,:].detach()
        hh=dino.blocks[23].register_forward_hook(h0)
        try: p0,_,_=_policy_call(model,processor,im0,prompt,torch.device('cuda:0'),None,side0,monitor=False)
        finally: hh.remove()
        # Fresh current reference and native features on the exact same saved frame.
        side1=RefreshAttentionSidecar(model); box1={}
        def h1(_m,_i,o):
            if isinstance(o,(tuple,list)):o=o[0]
            box1['features']=dino.norm(o)[:,5:,:].detach()
        hh=dino.blocks[23].register_forward_hook(h1)
        try: fresh,_,_=_policy_call(model,processor,im1,prompt,torch.device('cuda:0'),None,side1,monitor=False)
        finally: hh.remove()
        if tuple(box0['features'].shape)!=(1,256,1024) or tuple(box1['features'].shape)!=(1,256,1024):raise RuntimeError('native DINO tap mismatch')
        source=clone_prefill_cache(p0['cache']);layout=dict(p0['layout']);att=np.asarray(side0.scores,np.float32)
        baseline_scores=streak.current_e3_probabilities(box1['features'],q['projected']['e3_global_r5'])
        fg=baseline_scores.max(0)>=float(tau);bgstreak=np.zeros(256,np.int16)
        due=np.zeros(256,bool);due[np.asarray(rec.get('bg_streak_due_indices',[]),dtype=np.int64)]=True
        baseline_protected,_=base.protect_top_background(att,fg,base.ATTENTION_FRACTION)
        baseline_mask=fg|baseline_protected|due
        saved=np.zeros(256,bool);saved[np.asarray(rec['fresh_indices'],dtype=np.int64)]=True
        if not np.array_equal(baseline_mask,saved):raise RuntimeError(f'baseline mask mismatch {tid}/{sid}/{tau}: {baseline_mask.sum()} vs {saved.sum()}')
        candidates=~baseline_mask
        variants=[('baseline',baseline_mask,{'type':'baseline'})]
        # Diagnostic query additions and the instruction-derived bowl phrase.
        extra=[]
        if tid==4: extra=[('query_add_wooden_cabinet',base_phrases+['wooden cabinet']),('query_add_drawer',base_phrases+['drawer']),('query_add_cabinet_drawer',base_phrases+['wooden cabinet','drawer'])]
        if tid==5: extra=[('query_add_ramekin',base_phrases+['ramekin'])]
        extra.append(('query_replace_bowl_black_bowl',[('black bowl' if x=='bowl' else x) for x in base_phrases]))
        for name,phrases in extra:
            vec=encode(phrases,runtime,runtime['projections']['e3_global_r5'])
            s=base.raw_maps(box1['features'][0],vec,None).detach().cpu().numpy(); f=s.max(0)>=float(tau)
            pro,_=base.protect_top_background(att,f,base.ATTENTION_FRACTION); variants.append((name,f|pro|due,{'type':'query','phrases':phrases,'new_fg':int((f&~fg).sum())}))
        # Oracle role refreshes apply only to originally reused cells. Controls
        # receive exactly the same additional patch budget from that same set.
        for ri,name in enumerate(ROLE_NAMES):
            selected=candidates & (roles[ri]>0)
            if selected.any(): variants.append(('oracle_refresh_'+name,baseline_mask|selected,{'type':'role','role':name,'added':int(selected.sum())}))
        union=np.clip(roles[:6].sum(0),0,1)>0; selected=candidates&union
        if selected.any():variants.append(('oracle_refresh_all_task_roles',baseline_mask|selected,{'type':'role_union','added':int(selected.sum())}))
        # For each targeted role budget, random and high-attention controls.
        for name,mask,info in list(variants):
            if info.get('type') not in ('role','role_union'):continue
            n=int((mask&candidates).sum())
            eligible=np.flatnonzero(candidates)
            for seed in SEEDS:
                rng=np.random.default_rng(seed+tid*100+sid*10+int(float(tau)*1000)+n)
                rand=baseline_mask.copy();rand[rng.permutation(eligible)[:n]]=True
                variants.append((f'control_random_{name}_seed{seed}',rand,{'type':'random_control','matched_to':name,'seed':seed,'added':n}))
            ranked=eligible[np.argsort(-att[eligible],kind='stable')[:n]]
            high=baseline_mask.copy();high[ranked]=True
            variants.append((f'control_high_attention_{name}',high,{'type':'high_attention_control','matched_to':name,'added':n}))
        # Execute each branch from a fresh clone of exactly the same cache.
        for name,mask,meta in variants:
            manager=AdaptiveRollingKVSkip(model,clone_prefill_cache(source),layout);manager.set_mask(mask)
            pred,_,_=_policy_call(model,processor,im1,prompt,torch.device('cuda:0'),None,manager,monitor=False);manager.validate(pred['cache'])
            err=action_err(pred['policy_action'],fresh['policy_action'])
            role_exp={role:(float(roles[i,~mask].sum()/roles[i].sum()) if roles[i].sum()>0 else None) for i,role in enumerate(ROLE_NAMES)}
            rows.append({'task_id':tid,'state_id':sid,'threshold':tau,'condition':name,'intervention':json.dumps(meta,sort_keys=True),
                'refresh_count':int(mask.sum()),'reuse_count':int((~mask).sum()),'added_refresh_vs_baseline':int((mask&~baseline_mask).sum()),
                'action_token_ids':json.dumps(pred['action_token_ids']),'fresh_action_token_ids':json.dumps(fresh['action_token_ids']),
                'exact_fresh_token_match':pred['action_token_ids']==fresh['action_token_ids'],**err,
                'baseline_translation_error':None,'relative_translation_error_reduction':None,'role_reuse_exposure':json.dumps(role_exp,sort_keys=True),
                'counterfactual_scope':'single fixed saved observation; independent clone of same Fresh pre-decision cache; no env action'} )
        cell=[r for r in rows if (r['task_id'],r['state_id'],r['threshold'])==(tid,sid,tau)]
        base_err=next((r for r in cell if r['condition']=='baseline'),None)
        for r in cell:
            r['baseline_translation_error']=base_err['translation_mae']
            r['relative_translation_error_reduction']=(base_err['translation_mae']-r['translation_mae'])/base_err['translation_mae'] if base_err['translation_mae'] else None
        with target.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        save('complete_cell',active={'task':tid,'state':sid,'threshold':tau},rows=len(rows))
    status.write_text(json.dumps({'stage':'complete','status':'complete','cells':len({(r['task_id'],r['state_id'],r['threshold']) for r in rows}),'rows':len(rows),'seed_controls':list(SEEDS),'updated_unix':time.time()},indent=2)+'\n')
    print(json.dumps({'status':'complete','cells':len({(r['task_id'],r['state_id'],r['threshold']) for r in rows}),'rows':len(rows),'output':str(target)},indent=2))

if __name__=='__main__':main()
