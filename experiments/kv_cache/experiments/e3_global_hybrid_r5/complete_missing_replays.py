#!/usr/bin/env python3
"""Complete bounded same-observation threshold and teacher-forced replay diagnostics.

No simulator actions are applied. Each threshold owns its own rolling cache,
BG streak and attention state while all thresholds see the same saved RGBs.
Outputs are checkpointed after every scenario/source-sequence cell.
"""
from __future__ import annotations
import argparse, csv, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
SRC=ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5'
sys.path[:0]=[str(ROOT),'/opt/openvla',str(SRC)]
import run as base
import e3_bg_streak5 as streak
from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip
from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache

CASES=((4,0),(4,1),(4,2),(7,2),(7,0),(5,2))
SOURCE_TAUS=('0.475','0.500')
EVAL_TAUS=('0.409','0.475','0.500')
TEACHER_STEPS={1,4,8}
DEVICE=torch.device('cuda:0')

def atomic_csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str)+'\n');os.replace(tmp,path)

def read_rows(path):
    if not path.exists():return []
    with path.open() as f:return list(csv.DictReader(f))

def action_metrics(a,b):
    d=np.abs(np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64))
    return {'translation_mae':float(d[:3].mean()),'rotation_mae':float(d[3:6].mean()),'gripper_abs_error':float(d[6]) if len(d)>6 else None,'per_dim_abs_error':d.tolist()}

def collect_forced_logits(model, pred, reference_ids):
    """Logits per action dimension, teacher-forced on one common Fresh prefix."""
    initial=pred['logits']
    if initial.ndim==3: initial=initial[:,-1,:]
    if initial.ndim!=2: raise RuntimeError(f'Unexpected prefill-logit shape: {tuple(initial.shape)}')
    logits=[initial.detach().float()]
    cache=clone_prefill_cache(pred['cache'])
    with torch.inference_mode():
        for tok in reference_ids[:-1]:
            out=model(input_ids=torch.tensor([[int(tok)]],device=DEVICE),past_key_values=cache,use_cache=True,return_dict=True)
            cache=out.past_key_values
            logits.append(out.logits[:,-1,:].detach().float())
    return torch.cat(logits,dim=0)

def distribution_metrics(candidate, reference, model, ref_ids):
    c=candidate.float();r=reference.float()
    pc=torch.softmax(c,dim=-1);pr=torch.softmax(r,dim=-1)
    eps=1e-12
    kl=(pr*((pr+eps).log()-(pc+eps).log())).sum(-1)
    m=.5*(pr+pc)
    js=.5*(pr*((pr+eps).log()-(m+eps).log())).sum(-1)+.5*(pc*((pc+eps).log()-(m+eps).log())).sum(-1)
    vids=int(model.vocab_size);nb=int(model.bin_centers.shape[0]);lo=max(0,vids-nb);hi=vids
    cr=c[:,lo:hi];rr=r[:,lo:hi];pca=cr.softmax(-1);pra=rr.softmax(-1)
    ml=.5*(pca+pra)
    kla=(pra*((pra+eps).log()-(pca+eps).log())).sum(-1)
    jsa=.5*(pra*((pra+eps).log()-(ml+eps).log())).sum(-1)+.5*(pca*((pca+eps).log()-(ml+eps).log())).sum(-1)
    idx=torch.as_tensor(ref_ids,dtype=torch.long,device=r.device)
    selected=pr.gather(1,idx[:,None]).squeeze(1)
    top=pr.topk(2,-1).values
    at=pr[:,lo:hi].topk(2,-1).values
    return {'full_vocab_kl_ref_to_candidate_mean':float(kl.mean()),'full_vocab_js_mean':float(js.mean()),
            'full_vocab_logit_mae':float((c-r).abs().mean()),'full_vocab_logit_max_abs':float((c-r).abs().max()),
            'fresh_selected_token_probability_mean':float(selected.mean()),
            'fresh_top2_probability_margin_mean':float((top[:,0]-top[:,1]).mean()),
            'action_subset_kl_ref_to_candidate_mean':float(kla.mean()),'action_subset_js_mean':float(jsa.mean()),
            'action_subset_logit_mae':float((cr-rr).abs().mean()),
            'fresh_top2_action_subset_probability_margin_mean':float((at[:,0]-at[:,1]).mean()),
            'action_token_subset_start':lo,'action_token_subset_end_exclusive':hi}

def dino_hook(dino,box):
    def h(_m,_i,out):
        if isinstance(out,(tuple,list)):out=out[0]
        box['features']=dino.norm(out)[:,5:,:].detach()
    return dino.blocks[23].register_forward_hook(h)

def load_rgb(folder,step):
    with np.load(folder/f'{step:04d}.npz',allow_pickle=False) as z:
        return np.asarray(z['policy_rgb']),np.asarray(z['role_occupancy'],dtype=np.float32)

def run_cell(tid,sid,source_tau,max_steps,model,processor,dino,runtime,teacher_rows):
    task,_,env=base.make_env_and_task(tid);env.close()
    prompt=f'In: What action should the robot take to {task.language.lower()}?\nOut:'
    projected=base.cached_task_queries(task.language,runtime)['projected']['e3_global_r5']
    dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True)
    folder=OUT/'reconstructed'/f'tau_{source_tau.replace(".","p")}'/f'task{tid}_state{sid}'
    n=min(max_steps,len(list(folder.glob('*.npz'))))
    if n<2:raise RuntimeError(f'Insufficient source frames {folder}: {n}')
    states={t:{'cache':None,'attn':None,'streak':np.zeros(256,np.int16)} for t in EVAL_TAUS}
    rows=[]
    for step in range(n):
        image,roles=load_rgb(folder,step)
        fresh_side=RefreshAttentionSidecar(model);fb={};hh=dino_hook(dino,fb)
        try:fresh,_,_=_policy_call(model,processor,image,prompt,DEVICE,None,fresh_side,monitor=False)
        finally:hh.remove()
        if fresh_side.scores is None or tuple(fb.get('features',torch.empty(0)).shape)!=(1,256,1024):raise RuntimeError('Fresh prefill did not capture aligned features/attention')
        scores=streak.current_e3_probabilities(fb['features'],projected)
        fresh_action=fresh['policy_action'].tolist();fresh_ids=fresh['action_token_ids']
        for tau in EVAL_TAUS:
            st=states[tau]
            if step==0:
                st.update(cache=clone_prefill_cache(fresh['cache']),attn=np.asarray(fresh_side.scores,dtype=np.float32).copy(),streak=np.zeros(256,np.int16))
                mask=np.ones(256,bool);fg=scores.max(0)>=float(tau);prot=np.zeros(256,bool);due=np.zeros(256,bool)
                pred=fresh
            else:
                fg=scores.max(0)>=float(tau);prot,_=base.protect_top_background(st['attn'],fg,base.ATTENTION_FRACTION)
                sn=np.where(~fg,st['streak']+1,0).astype(np.int16);due=sn>=streak.BG_STREAK_LIMIT
                mask=fg|prot|due
                mgr=AdaptiveRollingKVSkip(model,st['cache'],fresh['layout']);mgr.set_mask(mask)
                box={};h=dino_hook(dino,box)
                try:pred,_,_=_policy_call(model,processor,image,prompt,DEVICE,None,mgr,monitor=False)
                finally:h.remove()
                mgr.validate(pred['cache'])
                if tuple(box.get('features',torch.empty(0)).shape)!=(1,256,1024) or mgr.scores is None:raise RuntimeError('Selective pass lost native patch/attention capture')
                st['cache']=pred['cache'];st['attn']=np.asarray(mgr.scores,dtype=np.float32).copy();st['streak']=sn.copy();st['streak'][mask]=0
            action=pred['policy_action'].tolist();am=action_metrics(action,fresh_action)
            row={'task_id':tid,'state_id':sid,'observation_source_threshold':source_tau,'evaluation_threshold':tau,'step':step,
                 'source_observation_hash':__import__('hashlib').sha256(image.tobytes()).hexdigest(),
                 'is_full_refresh':step==0,'semantic_fg_tokens':int(fg.sum()),'attention_protected_tokens':int(prot.sum()),'bg_streak_due_tokens':int(due.sum()),
                 'refresh_tokens':int(mask.sum()),'reused_tokens':int((~mask).sum()),'action_tokens_match_fresh':pred['action_token_ids']==fresh_ids,
                 'first_action_token_difference':next((i for i,(a,b) in enumerate(zip(pred['action_token_ids'],fresh_ids)) if a!=b),None),
                 'differing_action_token_count':sum(a!=b for a,b in zip(pred['action_token_ids'],fresh_ids)),
                 'translation_mae':am['translation_mae'],'rotation_mae':am['rotation_mae'],'gripper_abs_error':am['gripper_abs_error'],
                 'manipulated_reuse_exposure':float(roles[0,~mask].sum()/roles[0].sum()) if roles[0].sum()>0 else None,
                 'destination_reuse_exposure':float(roles[1,~mask].sum()/roles[1].sum()) if roles[1].sum()>0 else None}
            rows.append(row)
            if step in TEACHER_STEPS and step>0:
                f_logits=collect_forced_logits(model,fresh,fresh_ids)
                c_logits=collect_forced_logits(model,pred,fresh_ids)
                dm=distribution_metrics(c_logits,f_logits,model,fresh_ids)
                teacher_rows.append({'task_id':tid,'state_id':sid,'observation_source_threshold':source_tau,'evaluation_threshold':tau,'step':step,
                    'source_observation_hash':row['source_observation_hash'],'condition':'selective_vs_fresh_same_observation_and_teacher_prefix',
                    'fresh_action_token_ids':json.dumps(fresh_ids),'selective_action_token_ids':json.dumps(pred['action_token_ids']),**dm})
        # The fresh result is one computational reference shared across threshold arms;
        # caches and selection state remain independent per threshold.
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--max-steps',type=int,default=12);ap.add_argument('--resume',action='store_true');ap.add_argument('--max-cells',type=int,default=0,help='bounded validation only; 0 means all cells');args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    cross=OUT/'cross_threshold_common_observation_replay.csv';teacher=OUT/'teacher_forced_action_logits.csv';status=OUT/'completion_replay_status.json'
    allrows=read_rows(cross) if args.resume else [];trows=read_rows(teacher) if args.resume else []
    done=set()
    for r in allrows:
        key=(int(r['task_id']),int(r['state_id']),r['observation_source_threshold'])
        if max(int(x['step']) for x in allrows if (int(x['task_id']),int(x['state_id']),x['observation_source_threshold'])==key)+1>=args.max_steps:done.add(key)
    model,processor,dino,runtime=base.load_components()
    total=len(CASES)*len(SOURCE_TAUS);completed=[];limit=min(total,args.max_cells) if args.max_cells else total
    for source_tau in SOURCE_TAUS:
        for tid,sid in CASES:
            key=(tid,sid,source_tau)
            if key in done:completed.append(key);continue
            if len(completed)>=limit:break
            atomic_json(status,{'status':'running','stage':'cross_threshold_and_teacher_forced_replay','completed_cells':len(completed),'total_cells':total,'active':key,'max_steps':args.max_steps,'updated_unix':time.time()})
            trows[:]=[r for r in trows if (int(r['task_id']),int(r['state_id']),r['observation_source_threshold'])!=key]
            rows=run_cell(tid,sid,source_tau,args.max_steps,model,processor,dino,runtime,trows)
            allrows=[r for r in allrows if (int(r['task_id']),int(r['state_id']),r['observation_source_threshold'])!=key];allrows+=rows
            completed.append(key);atomic_csv(cross,allrows);atomic_csv(teacher,trows)
            atomic_json(status,{'status':'running','stage':'cross_threshold_and_teacher_forced_replay','completed_cells':len(completed),'total_cells':total,'active':None,'max_steps':args.max_steps,'updated_unix':time.time()})
        if len(completed)>=limit:break
    atomic_csv(cross,allrows);atomic_csv(teacher,trows)
    final_state='complete' if len(completed)==total else 'partial_validation'
    atomic_json(status,{'status':final_state,'stage':'cross_threshold_and_teacher_forced_replay','completed_cells':len(completed),'total_cells':total,'max_steps':args.max_steps,'cross_rows':len(allrows),'teacher_forced_rows':len(trows),'peak_cuda_allocated_bytes':int(torch.cuda.max_memory_allocated()),'updated_unix':time.time()})
    print(json.dumps(json.loads(status.read_text()),indent=2))
if __name__=='__main__':main()
