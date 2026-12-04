#!/usr/bin/env python3
"""Offline fixed-observation sequential attention-feedback diagnostic.

Compares normal rolling assembled-attention feedback with rolling reuse whose
next-step selector receives Fresh attention from the same previous observation.
No simulator actions are applied. Each condition owns its cache and BG streak.
"""
from __future__ import annotations

import argparse, csv, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT = ROOT / 'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
SRC = ROOT / 'experiments/kv_cache/experiments/e3_global_hybrid_r5'
sys.path.insert(0, str(ROOT)); sys.path.insert(0, '/opt/openvla'); sys.path.insert(0, str(SRC))

import run as base
import e3_bg_streak5 as streak
from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache
from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip

CASES = ((4,0),(4,1),(4,2),(7,2),(7,0),(5,2))
TAUS = ('0.475','0.500')

def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + '\n')
    os.replace(tmp, path)

def load_rgb(folder, step):
    with np.load(folder / f'{step:04d}.npz', allow_pickle=False) as z:
        return np.array(z['policy_rgb']), np.array(z['role_occupancy'], dtype=np.float32)

def action_metrics(action, reference):
    d = np.abs(np.asarray(action, dtype=np.float64)-np.asarray(reference, dtype=np.float64))
    return {'translation_mae': float(d[:3].mean()), 'rotation_mae': float(d[3:6].mean()),
            'gripper_abs_error': float(d[6]) if d.size > 6 else None,
            'per_dim_abs_error': d.tolist()}

def run_sequence(task_id, state_id, tau, max_steps, model, processor, dino, runtime):
    task, _, env = base.make_env_and_task(task_id)
    env.close()
    prompt = f'In: What action should the robot take to {task.language.lower()}?\nOut:'
    cache_entry = base.cached_task_queries(task.language, runtime)
    projected = cache_entry['projected']['e3_global_r5']
    dino.blocks[23].load_state_dict(runtime['e3_payload']['block'], strict=True)
    folder = OUT / 'reconstructed' / f'tau_{tau.replace(".","p")}' / f'task{task_id}_state{state_id}'
    n = min(max_steps, len(list(folder.glob('*.npz'))))
    if n < 2: raise RuntimeError(f'Insufficient saved observations: {folder}, n={n}')
    rows=[]
    states={}
    for condition in ('rolling_assembled_attention','rolling_previous_fresh_attention'):
        image0, roles0 = load_rgb(folder,0)
        side = RefreshAttentionSidecar(model)
        tap_box={}
        def hook(_module,_inputs,output):
            if isinstance(output,(tuple,list)): output=output[0]
            tap_box['features']=dino.norm(output)[:,5:,:].detach()
        h=dino.blocks[23].register_forward_hook(hook)
        try: pred,_,_=_policy_call(model,processor,image0,prompt,torch.device('cuda:0'),None,side,monitor=False)
        finally: h.remove()
        if side.scores is None or tuple(tap_box.get('features',torch.empty(0)).shape)!=(1,256,1024):
            raise RuntimeError('initial Fresh attention or native DINO tap missing')
        states[condition]={'cache':clone_prefill_cache(pred['cache']), 'layout':dict(pred['layout']),
            'last_attn':np.asarray(side.scores,dtype=np.float32).copy(), 'streak':np.zeros(256,np.int16),
            'last_recomputed':np.zeros(256,np.int32), 'initial_tokens':pred['action_token_ids'],
            'initial_action':np.asarray(pred['policy_action']).tolist()}
        rows.append({'task_id':task_id,'state_id':state_id,'threshold':tau,'step':0,
            'condition':condition,'action_token_ids':pred['action_token_ids'],'fresh_action_token_ids':pred['action_token_ids'],
            'token_agreement':True,'reuse_count':0,'fresh_count':256,'attention_source_step':None,
            'translation_mae':0.0,'rotation_mae':0.0,'gripper_abs_error':0.0,
            'role_reuse_exposure':{name:0.0 if mass>0 else None for name,mass in zip(
                ('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount'),roles0.sum(1))}})
    for step in range(1,n):
        image, role_occ = load_rgb(folder,step)
        # Fresh same-observation pass supplies the common action reference and,
        # for one condition only, the next-step attention source.
        fresh_side=RefreshAttentionSidecar(model); fresh_box={}
        def fresh_hook(_m,_i,out):
            if isinstance(out,(tuple,list)): out=out[0]
            fresh_box['features']=dino.norm(out)[:,5:,:].detach()
        hh=dino.blocks[23].register_forward_hook(fresh_hook)
        try: fresh_pred,_,_=_policy_call(model,processor,image,prompt,torch.device('cuda:0'),None,fresh_side,monitor=False)
        finally: hh.remove()
        if fresh_side.scores is None or tuple(fresh_box.get('features',torch.empty(0)).shape)!=(1,256,1024):
            raise RuntimeError(f'Fresh reference missing at step {step}')
        fresh_action=np.asarray(fresh_pred['policy_action']).tolist()
        for condition in ('rolling_assembled_attention','rolling_previous_fresh_attention'):
            st=states[condition]
            scores=streak.current_e3_probabilities(fresh_box['features'],projected)
            fg=np.max(scores,axis=0)>=float(tau); bg=~fg
            protected,_=base.protect_top_background(st['last_attn'],fg,base.ATTENTION_FRACTION)
            streak_now=np.where(bg,st['streak']+1,0).astype(np.int16); due=streak_now>=streak.BG_STREAK_LIMIT
            mask=fg|protected|due
            # Same-frame Fresh attention is a counterfactual selector reference.
            # Keep the current FG and streak terms identical so the comparison
            # isolates the attention-ranked protection set and resulting union.
            fresh_protected,_=base.protect_top_background(
                np.asarray(fresh_side.scores,dtype=np.float32),fg,base.ATTENTION_FRACTION)
            fresh_attention_mask=fg|fresh_protected|due
            att_intersection=int((protected&fresh_protected).sum())
            att_union=int((protected|fresh_protected).sum())
            refresh_intersection=int((mask&fresh_attention_mask).sum())
            refresh_union=int((mask|fresh_attention_mask).sum())
            manager=AdaptiveRollingKVSkip(model,st['cache'],st['layout']); manager.set_mask(mask)
            tap_box={}
            def tap_hook(_m,_i,out):
                if isinstance(out,(tuple,list)): out=out[0]
                tap_box['features']=dino.norm(out)[:,5:,:].detach()
            ht=dino.blocks[23].register_forward_hook(tap_hook)
            try: pred,_,_=_policy_call(model,processor,image,prompt,torch.device('cuda:0'),None,manager,monitor=False)
            finally: ht.remove()
            manager.validate(pred['cache'])
            if tuple(tap_box.get('features',torch.empty(0)).shape)!=(1,256,1024):
                raise RuntimeError('Native DINO capture shape mismatch on selective pass')
            action=np.asarray(pred['policy_action']).tolist()
            am=action_metrics(action,fresh_action)
            role_names=('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount')
            role_reuse={name:(float(role_occ[i,~mask].sum()/role_occ[i].sum()) if role_occ[i].sum()>0 else None)
                        for i,name in enumerate(role_names)}
            rows.append({'task_id':task_id,'state_id':state_id,'threshold':tau,'step':step,
                'condition':condition,'action_token_ids':pred['action_token_ids'],
                'fresh_action_token_ids':fresh_pred['action_token_ids'],
                'token_agreement':pred['action_token_ids']==fresh_pred['action_token_ids'],
                'first_differing_action_token':next((i for i,(a,b) in enumerate(zip(pred['action_token_ids'],fresh_pred['action_token_ids'])) if a!=b),None),
                'differing_action_token_count':sum(a!=b for a,b in zip(pred['action_token_ids'],fresh_pred['action_token_ids'])),
                'reuse_count':int((~mask).sum()),'fresh_count':int(mask.sum()),
                'semantic_fg_count':int(fg.sum()),'attention_protected_count':int(protected.sum()),
                'fresh_attention_protected_count':int(fresh_protected.sum()),
                'attention_protected_intersection_count':att_intersection,
                'attention_protected_union_count':att_union,
                'attention_protected_jaccard':float(att_intersection/att_union) if att_union else 1.0,
                'attention_protected_replaced_count':int((protected^fresh_protected).sum()),
                'refresh_mask_fresh_attention_jaccard':float(refresh_intersection/refresh_union) if refresh_union else 1.0,
                'refresh_mask_changed_count':int((mask^fresh_attention_mask).sum()),
                'fresh_attention_added_refresh_count':int((fresh_attention_mask&~mask).sum()),
                'fresh_attention_removed_refresh_count':int((mask&~fresh_attention_mask).sum()),
                'streak_due_count':int(due.sum()),'attention_source_step':step-1,
                'assembled_attention_used':condition=='rolling_assembled_attention',
                'attention_source_vs_fresh_spearman':float(__import__('scipy').stats.spearmanr(st['last_attn'], fresh_side.scores).statistic),
                'translation_mae':am['translation_mae'],'rotation_mae':am['rotation_mae'],
                'gripper_abs_error':am['gripper_abs_error'],'per_dim_abs_error':am['per_dim_abs_error'],
                'role_reuse_exposure':role_reuse})
            st['cache']=pred['cache']; st['streak']=streak_now.copy();st['streak'][mask]=0
            if condition=='rolling_assembled_attention': st['last_attn']=np.asarray(manager.scores,dtype=np.float32).copy()
            else: st['last_attn']=np.asarray(fresh_side.scores,dtype=np.float32).copy()
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--max-steps',type=int,default=24);ap.add_argument('--resume',action='store_true')
    args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    status=OUT/'sequential_attention_feedback_status.json'; target=OUT/'sequential_attention_feedback_metrics.csv'
    allrows=[]; completed=[]; total=len(CASES)*len(TAUS)
    def save_status(stage,**extra): atomic_json(status,{'stage':stage,'status':'running','completed':len(completed),'total':total,'completed_cells':completed,'updated_unix':time.time(),**extra})
    if args.resume and target.exists():
        with target.open() as f: allrows=list(csv.DictReader(f))
        by_cell={}
        for r in allrows:
            key=(int(r['task_id']),int(r['state_id']),r['threshold'])
            by_cell.setdefault(key,[]).append(int(r['step']))
        completed=sorted(key for key,steps in by_cell.items() if max(steps)+1 >= args.max_steps)
    save_status('loading_frozen_models')
    torch.cuda.reset_peak_memory_stats(); model,processor,dino,runtime=base.load_components()
    dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True)
    for tau in TAUS:
        for task_id,state_id in CASES:
            key=(task_id,state_id,tau)
            if key in completed: continue
            save_status('sequential_fixed_observation_replay',active={'task_id':task_id,'state_id':state_id,'threshold':tau})
            cell=run_sequence(task_id,state_id,tau,args.max_steps,model,processor,dino,runtime)
            allrows=[r for r in allrows if (int(r['task_id']),int(r['state_id']),r['threshold'])!=key]
            allrows.extend(cell); completed.append(key)
            with target.open('w',newline='') as f:
                fields=list(dict.fromkeys(k for row in allrows for k in row))
                w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(allrows)
            save_status('sequential_fixed_observation_replay')
    atomic_json(status,{'stage':'complete','status':'complete','completed':len(completed),'total':total,
        'completed_cells':completed,'max_steps':args.max_steps,'peak_cuda_allocated_bytes':int(torch.cuda.max_memory_allocated()),
        'updated_unix':time.time()})
    print(json.dumps(json.loads(status.read_text()),indent=2))

if __name__=='__main__': main()
