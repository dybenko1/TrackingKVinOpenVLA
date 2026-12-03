#!/usr/bin/env python3
"""Resumable LIBERO-only joint block-24/Talk2DINO-MLP training.

Input cache is a collection of row-aligned NumPy arrays under CACHE:
block23_fp16.npy [N,261,1024], teacher_fp16.npy [N,256,1024],
text_fp16.npy [N,Q,512], query_targets_fp16.npy [N,Q,256],
task_targets_fp16.npy [N,256], valid_fp16.npy [N,256],
query_valid.npy [N,Q], split.npy (train=0, dev=1, final=2).
"""
from __future__ import annotations
import argparse, copy, csv, hashlib, importlib.util, json, os, random, sys, time
from pathlib import Path
import numpy as np

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
REPO=Path('/opt/openvla')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded'
CACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded')
SRC=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded'
sys.path.insert(0,str(SRC))
from losses import category_grounding_loss, feature_preservation_loss, task_union_loss, total_objective
CFG=json.loads((SRC/'config.json').read_text())
E2=Path('/opt/openvla/cache/datasets/talk2dino_openvla_adaptation_v1/checkpoints/e2/best_projection.pt')
E2_SHA=CFG['e2_projection_sha256']

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 with t.open('w') as f:json.dump(x,f,indent=2,sort_keys=True,default=str);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def atomic_save(torch,p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');torch.save(x,t)
 with t.open('rb') as f:os.fsync(f.fileno())
 os.replace(t,p)
def write_training_history(history):
 path=OUT/'training_history.csv'
 temporary=path.with_suffix('.csv.tmp')
 fields=list(dict.fromkeys(key for row in history for key in row))
 with temporary.open('w',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=fields)
  writer.writeheader()
  writer.writerows(history)
  stream.flush()
  os.fsync(stream.fileno())
 os.replace(temporary,path)
def load_native():
 sys.path.insert(0,str(ROOT));sys.path.insert(0,str(REPO))
 import experiments.kv_cache;experiments.kv_cache.__path__.append(str(ROOT/'experiments/kv_cache'))
 import experiments.kv_cache.experiments;experiments.kv_cache.experiments.__path__.append(str(ROOT/'experiments/kv_cache/experiments'))
 from experiments.kv_cache.experiments.trackb_talk2dino_native import run_libero_e2 as native
 return native
def init_models(device):
 import torch
 native=load_native()
 # The full 7B policy checkpoint is needed only as the source of the frozen
 # DINO weights here. Keep the policy on CPU and move only block 24 + final
 # norm to the training device; do not consume accelerator memory with Llama.
 model,processor,vision,dino,geometry,meta=native.openvla_model(torch.device('cpu'))
 if meta.get('resolved_revision')!='962318cec55ac10993ff0f5f43eda9a270b4c873':raise RuntimeError('OpenVLA checkpoint revision does not match the feature cache')
 if len(dino.blocks)!=24 or dino.embed_dim!=1024 or getattr(dino,'num_register_tokens',4)!=4:raise RuntimeError('OpenVLA DINO architecture mismatch')
 block=copy.deepcopy(dino.blocks[23]).float().to(device).train()
 for p in block.parameters():p.requires_grad_(True)
 norm=copy.deepcopy(dino.norm).float().to(device).eval()
 for p in norm.parameters():p.requires_grad_(False)
 for p in dino.parameters():p.requires_grad_(False)
 projection,_=native.load_projection(device)
 if not E2.is_file() or sha(E2)!=E2_SHA:raise RuntimeError('E2 epoch-9 MLP missing or SHA mismatch')
 state=torch.load(E2,map_location='cpu',weights_only=False)
 projection.load_state_dict(state['projection'],strict=True);projection.float().to(device).train()
 for p in projection.parameters():p.requires_grad_(True)
 nblock=sum(p.numel() for p in block.parameters() if p.requires_grad)
 nproj=sum(p.numel() for p in projection.parameters() if p.requires_grad)
 if (nblock,nproj)!=(12598272,1574912):raise RuntimeError(f'Unexpected trainable params {nblock}/{nproj}')
 meta.update({'openvla_revision':meta.get('revision'),'e2_epoch':int(state.get('epoch',9)),'e2_sha256':E2_SHA,'block_params':nblock,'projection_params':nproj,'trainable_params':nblock+nproj})
 del model,vision
 return native,dino,block,norm,projection,meta
def load_arrays():
 names=('block23_fp16','teacher_fp16','text_fp16','query_targets_fp16','task_targets_fp16','valid_fp16','query_valid','query_role_ids','roles_fp16','instance_targets_fp16','instance_valid','instance_roles','instance_query_ids','split')
 arrays={n:np.load(CACHE/f'{n}.npy',mmap_mode='r',allow_pickle=False) for n in names}
 n=len(arrays['split']);shapes={'block23_fp16':(n,261,1024),'teacher_fp16':(n,256,1024)}
 for k,s in shapes.items():
  if arrays[k].shape!=s:raise RuntimeError(f'{k}: expected {s}, got {arrays[k].shape}')
 if arrays['text_fp16'].ndim!=3 or arrays['text_fp16'].shape[0]!=n or arrays['text_fp16'].shape[-1]!=512:raise RuntimeError('Invalid CLIP text cache')
 q=arrays['text_fp16'].shape[1]
 expected={'query_targets_fp16':(n,q,256),'task_targets_fp16':(n,256),'valid_fp16':(n,256),'query_valid':(n,q),'query_role_ids':(n,q),'roles_fp16':(n,7,256),'instance_targets_fp16':(n,32,256),'instance_valid':(n,32),'instance_roles':(n,32),'instance_query_ids':(n,32)}
 for k,s in expected.items():
  if arrays[k].shape!=s:raise RuntimeError(f'{k}: expected {s}, got {arrays[k].shape}')
 if not {0,1,2}.issubset(set(np.unique(np.asarray(arrays['split'])).tolist())) or set(np.unique(np.asarray(arrays['split'])))-{0,1,2,3}:raise RuntimeError('split labels must contain train/dev/task-disjoint final and may include demo-holdout (0/1/2/3)')
 return arrays
def batch_t(arr,ix,device,dtype=None):
 import torch
 x=np.asarray(arr[ix]).copy();t=torch.from_numpy(x).to(device)
 return t.to(dtype) if dtype else t
def compute_attention(block,x):
 import torch
 attn=block.attn;cap=[];h=attn.qkv.register_forward_hook(lambda _m,_i,o:cap.append(o))
 try:y=block(x)
 finally:h.remove()
 if len(cap)!=1:raise RuntimeError('qkv hook count != 1')
 b,n,w=cap[0].shape;heads=int(attn.num_heads);hd=w//(3*heads)
 q,k=cap[0].reshape(b,n,3,heads,hd).permute(2,0,3,1,4)[:2]
 if getattr(attn,'q_norm',None) is not None:q=attn.q_norm(q)
 if getattr(attn,'k_norm',None) is not None:k=attn.k_norm(k)
 a=(q.float()*float(attn.scale))@k.float().transpose(-2,-1)
 return y,a[:,:,0,5:].contiguous()
def scores(native,proj,patch,attn,text,query_valid=None):
 import torch
 import torch.nn.functional as F
 t=F.normalize(proj(text.float()).float(),dim=-1);v=F.normalize(patch.float(),dim=-1)
 cosine=torch.einsum('bqd,bpd->bqp',t,v);raw=cosine.sigmoid()
 # Batched algebraic equivalent of native talk2dino_maps(), with the
 # original per-image min/max over all categories and patch positions.
 regions=(attn.float().unsqueeze(2)*patch.float().transpose(1,2).unsqueeze(1)).mean(-1)
 regions=F.normalize(regions,dim=-1)
 head_weights=torch.einsum('bqd,bhd->bqh',t,regions).softmax(-1)
 attn_class=torch.einsum('bqh,bhp->bqp',head_weights,attn.float()).softmax(-1)
 if query_valid is not None:
  validq=query_valid.bool()[:,:,None];amin=attn_class.masked_fill(~validq,float('inf')).amin((1,2),keepdim=True);amax=attn_class.masked_fill(~validq,float('-inf')).amax((1,2),keepdim=True)
  rmin=raw.masked_fill(~validq,float('inf')).amin((1,2),keepdim=True);rmax=raw.masked_fill(~validq,float('-inf')).amax((1,2),keepdim=True)
 else:
  amin=attn_class.amin((1,2),keepdim=True);amax=attn_class.amax((1,2),keepdim=True);rmin=raw.amin((1,2),keepdim=True);rmax=raw.amax((1,2),keepdim=True)
 denom=torch.maximum(amax,amax-amin).clamp_min(1e-12)
 scaled=(attn_class-amin)/denom*(rmax-rmin)+rmin
 clean=(raw+.2*scaled)/1.2
 return cosine,raw,clean
def binary_token_metrics(scores_np,targets,valid,threshold):
 p=np.asarray(scores_np).reshape(-1);y=np.asarray(targets).reshape(-1);v=np.asarray(valid).reshape(-1)
 mask=v>0.5;pred=p>=threshold;truth=y>=0.5
 tp=int(np.sum(mask&pred&truth));fp=int(np.sum(mask&pred&~truth));fn=int(np.sum(mask&~pred&truth));tn=int(np.sum(mask&~pred&~truth))
 fg_recall=tp/max(1,tp+fn);bg_precision=tn/max(1,tn+fn);bg_cov=(tn+fn)/max(1,int(mask.sum()));bg_recall=tn/max(1,tn+fp)
 return {'threshold':float(threshold),'fg_recall':fg_recall,'fg_precision':tp/max(1,tp+fp),'fg_iou':tp/max(1,tp+fp+fn),'bg_precision':bg_precision,'bg_coverage':bg_cov,'bg_recall':bg_recall,'bg_iou':tn/max(1,tn+fp+fn),'tp':tp,'fp':fp,'fn':fn,'tn':tn}
def fractional_metrics(scores_np,targets,valid,threshold):
 p=np.asarray(scores_np,dtype=np.float64);y=np.asarray(targets,dtype=np.float64).clip(0,1);v=np.asarray(valid,dtype=np.float64).clip(0,1);pred=p>=threshold
 fg=y*v;bg=(1-y)*v
 tp=float((fg*pred).sum());fp=float((bg*pred).sum());fn=float((fg*~pred).sum());tn=float((bg*~pred).sum())
 return {'threshold':float(threshold),'fg_recall':tp/max(1e-12,tp+fn),'fg_precision':tp/max(1e-12,tp+fp),'fg_iou':tp/max(1e-12,tp+fp+fn),'bg_precision':tn/max(1e-12,tn+fn),'bg_coverage':float((v*~pred).sum()/max(1e-12,v.sum())),'bg_recall':tn/max(1e-12,tn+fp),'bg_iou':tn/max(1e-12,tn+fp+fn),'tp_fractional':tp,'fp_fractional':fp,'fn_fractional':fn,'tn_fractional':tn}
ROLE_NAMES=('manipulated_object','destination_object','task_fixture','context_object','robot_arm','robot_gripper','robot_mount')
def role_recalls(pred_scores,roles,valid,threshold):
 pred=np.asarray(pred_scores)>=threshold;v=np.asarray(valid)>0.5;out={}
 for i,name in enumerate(ROLE_NAMES):
  y=np.asarray(roles[:,i],np.float32);den=(y*v).sum();out[name+'_recall']=float((y*v*pred).sum()/den) if den>1e-6 else float('nan')
 return out
def sweep_fractional_metrics(scores,target,valid,roles,thresholds):
 # One stable sort and cumulative fractional masses replace a full-array pass
 # per threshold; this is important for 100-epoch on-device development eval.
 p=np.asarray(scores,dtype=np.float64).reshape(-1);y=np.asarray(target,dtype=np.float64).clip(0,1).reshape(-1);v=np.asarray(valid,dtype=np.float64).clip(0,1).reshape(-1)
 order=np.argsort(-p,kind='stable');sp=p[order];fg=y*v;bg=(1-y)*v
 c_fg=np.r_[0.,np.cumsum(fg[order])];c_bg=np.r_[0.,np.cumsum(bg[order])];c_v=np.r_[0.,np.cumsum(v[order])]
 total_fg=float(fg.sum());total_bg=float(bg.sum());total_v=float(v.sum())
 rr=np.asarray(roles,dtype=np.float64);vv=np.asarray(valid,dtype=np.float64);rc=[[] for _ in range(rr.shape[1])]
 # Mean recall over visible image/role pairs (not pooled patch mass). This
 # matches the declared role floors and prevents large fixtures dominating.
 role_pair_values=[[] for _ in range(rr.shape[1])]
 for bi in range(rr.shape[0]):
  row_order=np.argsort(-np.asarray(scores[bi],dtype=np.float64),kind='stable')
  row_scores=np.asarray(scores[bi],dtype=np.float64)[row_order]
  for ri in range(rr.shape[1]):
   weights=rr[bi,ri,row_order]*vv[bi,row_order];den=float(weights.sum())
   if den<=1e-9:continue
   cumulative=np.r_[0.,np.cumsum(weights)]
   counts=np.searchsorted(-row_scores,-np.asarray(thresholds,dtype=np.float64),side='right')
   role_pair_values[ri].append(cumulative[counts]/den)
 out=[]
 for th in thresholds:
  n=int(np.searchsorted(-sp,-float(th),side='right'));tp=float(c_fg[n]);fp=float(c_bg[n]);pv=float(c_v[n]);fn=total_fg-tp;tn=total_bg-fp
  m={'threshold':float(th),'fg_recall':tp/max(1e-12,tp+fn),'fg_precision':tp/max(1e-12,tp+fp),'fg_iou':tp/max(1e-12,tp+fp+fn),'bg_precision':tn/max(1e-12,tn+fn),'bg_coverage':(total_v-pv)/max(1e-12,total_v),'bg_recall':tn/max(1e-12,tn+fp),'bg_iou':tn/max(1e-12,tn+fp+fn)}
  for i,name in enumerate(ROLE_NAMES):m[name+'_recall']=float(np.mean(np.stack(role_pair_values[i])[:,len(out)])) if role_pair_values[i] else float('nan')
  vals=[m.get(k+'_recall',float('nan')) for k in ('manipulated_object','destination_object','task_fixture')];m['secondary_role_recall']=float(np.nanmean(vals)) if np.isfinite(vals).any() else 0.0
  out.append(m)
 return out
def select_operating(ev):
 thresholds=np.linspace(.35,.75,401);out={}
 floors={'manipulated_object_recall':.98,'destination_object_recall':.95,'task_fixture_recall':.90}
 role_col={'manipulated_object_recall':0,'destination_object_recall':1,'task_fixture_recall':2}
 role_mass={key:float((np.asarray(ev['roles'][:,col,:],np.float64)*np.asarray(ev['valid'],np.float64)).sum()) for key,col in role_col.items()}
 measurable={key:mass>1e-8 for key,mass in role_mass.items()}
 active_floors={key:value for key,value in floors.items() if measurable[key]}
 unresolved=[key for key,value in measurable.items() if not value]
 for name in ('raw','clean'):
  metrics=sweep_fractional_metrics(ev[name],ev['task'],ev['valid'],ev['roles'],thresholds)
  feasible=[m for m in metrics if m['fg_recall']>=.98 and m['bg_precision']>=.995 and all(np.isfinite(m[k]) and m[k]>=v for k,v in active_floors.items())]
  # Diagnostic fallback is still selected on development only. Prioritize
  # aggregate feasibility, then the number and magnitude of role-floor misses.
  if feasible:chosen=max(feasible,key=lambda m:(m['bg_coverage'],m['secondary_role_recall'],-m['threshold']))
  else:
   def diagnostic_key(m):
    misses=sum(not np.isfinite(m[k]) or m[k]<v for k,v in active_floors.items())
    deficit=sum(max(0,v-(m[k] if np.isfinite(m[k]) else 0)) for k,v in active_floors.items())
    agg=int(m['fg_recall']>=.98)+int(m['bg_precision']>=.995)
    return (agg,-misses,-deficit,m['bg_coverage'],-m['threshold'])
   chosen=max(metrics,key=diagnostic_key)
  diag=role_diagnostics(ev,name,float(chosen['threshold']))
  chosen['complete_relevant_instance_misses']=int(sum(diag['roles'][r]['complete_instance_misses'] for r in ('manipulated_object','destination_object','task_fixture','context_object')))
  chosen['visible_relevant_instances']=int(sum(diag['roles'][r]['valid_instances'] for r in ('manipulated_object','destination_object','task_fixture','context_object')))
  chosen['unmeasurable_role_floors']=unresolved
  chosen['measurable_role_floors']=sorted(active_floors)
  chosen['development_role_positive_patch_mass']=role_mass
  out[name]=chosen
 return out
def candidate_key(op,checkpoint_epoch):
 floors={'manipulated_object_recall':.98,'destination_object_recall':.95,'task_fixture_recall':.90}
 unresolved=set(op.get('unmeasurable_role_floors',[]));active={k:v for k,v in floors.items() if k not in unresolved}
 role_values=[op.get(k,float('nan')) for k in active]
 missing=sum(not np.isfinite(x) for x in role_values)
 deficit=sum(max(0.,target-(value if np.isfinite(value) else 0.)) for target,value in zip(active.values(),role_values))
 aggregate=int(op['fg_recall']>=.98)+int(op['bg_precision']>=.995)
 if aggregate==2 and missing==0 and deficit<=1e-12:
  return (3,float(op['bg_coverage']),-int(op.get('complete_relevant_instance_misses',0)),-int(checkpoint_epoch))
 if aggregate==2:return (2,float(op['bg_coverage']),-missing,-deficit,-int(checkpoint_epoch))
 aggregate_deficit=max(0.,.98-op['fg_recall'])+max(0.,.995-op['bg_precision'])
 return (1,aggregate,-aggregate_deficit,-missing,-deficit,float(op['bg_coverage']),-int(checkpoint_epoch))
def role_diagnostics(ev,score_name,threshold):
    scores=np.asarray(ev[score_name],np.float32);pred=scores>=float(threshold);valid=np.asarray(ev['valid'],np.float32)
    roles=np.asarray(ev['roles'],np.float32);qmaps=np.asarray(ev['query_raw' if score_name=='raw' else 'query_clean'],np.float32)
    qvalid=np.asarray(ev['query_valid'],bool);qroles=np.asarray(ev['query_role_ids'],np.int64)
    inst=np.asarray(ev['instances'],np.float32);iv=np.asarray(ev['instance_valid'],bool);ir=np.asarray(ev['instance_roles'],np.int64);iq=np.asarray(ev['instance_query_ids'],np.int64)
    out={'roles':{},'mixed_instance_patch_count':int(np.sum((inst>0).sum(axis=1)>1)),'valid_instance_count':int(iv.sum())}
    winner=np.argmax(qmaps,axis=1)
    for ri,name in enumerate(ROLE_NAMES):
        gt=roles[:,ri,:]*valid;den=float(gt.sum());union=float((gt*pred).sum()/den) if den>1e-9 else float('nan')
        own_num=0.;own_den=0.;complete=0;count=0;win_mass=0.
        for b in range(len(scores)):
            rmask=(qroles[b]==ri)&qvalid[b]
            if rmask.any():win_mass+=float((gt[b]*(np.isin(winner[b],np.flatnonzero(rmask)))).sum())
            for j in np.flatnonzero(iv[b]&(ir[b]==ri)):
                q=int(iq[b,j]);target=inst[b,j]*valid[b];mass=float(target.sum())
                if mass<=1e-9:continue
                count+=1
                if 0<=q<qmaps.shape[1] and qvalid[b,q]:
                    selected=qmaps[b,q]>=float(threshold);own_num+=float((target*selected).sum());own_den+=mass
                    if not np.any((inst[b,j]>0)&selected&(valid[b]>0)):complete+=1
                else:complete+=1
        out['roles'][name]={'union_protection_recall':union,'own_query_recall':own_num/max(own_den,1e-12) if own_den else float('nan'),'complete_instance_misses':complete,'valid_instances':count,'query_win_fraction_of_role_patch_mass':win_mass/max(den,1e-12) if den else float('nan')}
    return out

def initialization_diagnostics(native,dino,block,norm,proj,arrays,dev,device,optimizer):
    """Verify E2-equivalent initialization and reversible gradient flow."""
    import torch
    qrows=np.asarray(arrays['query_valid'][dev],bool).any(axis=1);usable=np.asarray(dev)[qrows]
    if not len(usable):raise RuntimeError('No development row has a valid independent text query')
    ix=np.asarray(usable[:min(2,len(usable))],np.int64);seq=batch_t(arrays['block23_fp16'],ix,device,torch.float32);txt=batch_t(arrays['text_fp16'],ix,device,torch.float32);qv=batch_t(arrays['query_valid'],ix,device,torch.bool);teacher=batch_t(arrays['teacher_fp16'],ix,device,torch.float32)
    rng={'torch':torch.get_rng_state(),'numpy':np.random.get_state(),'python':random.getstate(),'cuda':torch.cuda.get_rng_state_all()}
    bs={k:v.detach().clone() for k,v in block.state_dict().items()};ps={k:v.detach().clone() for k,v in proj.state_dict().items()};os0=copy.deepcopy(optimizer.state_dict())
    block.eval();proj.eval()
    with torch.no_grad():
        student=norm(block(seq))[:,5:,:].float()
        fp32_delta=(student-teacher).abs()
        att=compute_attention(block,seq)[1]
        _,raw,clean=scores(native,proj,student,att,txt,qv)
        validq=int(qv[0].sum().item());official=native.score_maps(student[0],att[0],txt[0,:validq],proj)
        parity_raw=float((raw[0,:validq]-official['raw_soft']).abs().max());parity_clean=float((clean[0,:validq]-official['cleaned']).abs().max())
    # Match the native cache generator's BF16 execution and batch size.
    # An FP32 training forward is a separate comparison, not cache parity.
    records=json.loads((CACHE/'records.json').read_text())
    new_rows=[i for i,record in enumerate(records) if record['split']!='train_old']
    starts=sorted({new_rows.index(int(i))//4*4 for i in ix})
    native_dtype=next(dino.parameters()).dtype
    native_block=copy.deepcopy(dino.blocks[-1]).to(device).eval()
    native_norm=copy.deepcopy(dino.norm).to(device).eval()
    drift=0.0
    parity_rows=[]
    with torch.inference_mode():
        for start in starts:
            rows=new_rows[start:start+4]
            cached_seq=batch_t(arrays['block23_fp16'],rows,device,native_dtype)
            cached_teacher=batch_t(arrays['teacher_fp16'],rows,device,torch.float32)
            reproduced=native_norm(native_block(cached_seq))[:,5:,:].float()
            drift=max(drift,float((reproduced-cached_teacher).abs().max()))
            parity_rows.extend(rows)
    del native_block,native_norm
    # A disposable small-batch gradient/update trial; all state is restored.
    qtar=batch_t(arrays['query_targets_fp16'],ix,device,torch.float32);task=batch_t(arrays['task_targets_fp16'],ix,device,torch.float32);valid=batch_t(arrays['valid_fp16'],ix,device,torch.float32);qrole=batch_t(arrays['query_role_ids'],ix,device,torch.long);qvalid=batch_t(arrays['query_valid'],ix,device,torch.bool)
    pblock=list(block.parameters());pproj=list(proj.parameters());params=pblock+pproj;grad_norms={};optimizer.zero_grad(set_to_none=True)
    y,att=compute_attention(block,seq);patch=norm(y)[:,5:,:].float();t=torch.nn.functional.normalize(proj(txt).float(),dim=-1);v=torch.nn.functional.normalize(patch,dim=-1);logits=10.0*torch.einsum('bqd,bpd->bqp',t,v)
    cat,_=category_grounding_loss(logits,qtar,valid,qvalid,qrole);taskloss,_=task_union_loss(logits,task,valid,qvalid);pres=feature_preservation_loss(patch,teacher)
    for name,loss in [('weighted_category',.35*cat),('weighted_task',.45*taskloss),('weighted_preservation',.20*pres),('total',total_objective(cat,taskloss,pres))]:
        grads=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        zero=torch.zeros((),device=device,dtype=torch.float32)
        block_sq=sum((g.float().pow(2).sum() for g in grads[:len(pblock)] if g is not None),zero)
        proj_sq=sum((g.float().pow(2).sum() for g in grads[len(pblock):] if g is not None),zero)
        bn=torch.sqrt(block_sq).item();pn=torch.sqrt(proj_sq).item()
        grad_norms[name]={'block24':bn,'projection_mlp':pn}
    total_objective(cat,taskloss,pres).backward();torch.nn.utils.clip_grad_norm_(params,1.);optimizer.step()
    update_norm=float(sum((p.detach()-bs[name].to(device)).float().pow(2).sum() for name,p in block.named_parameters()).sqrt())
    projection_update=float(sum((p.detach()-ps[name].to(device)).float().pow(2).sum() for name,p in proj.named_parameters()).sqrt())
    block.load_state_dict(bs);proj.load_state_dict(ps);optimizer.load_state_dict(os0);optimizer.zero_grad(set_to_none=True)
    torch.set_rng_state(rng['torch']);np.random.set_state(rng['numpy']);random.setstate(rng['python']);torch.cuda.set_rng_state_all(rng['cuda'])
    result={'teacher_max_abs_drift_at_initialization':drift,'e2_raw_parity_max_abs':parity_raw,'e2_clean_parity_max_abs':parity_clean,'gradient_norms_by_weighted_loss_and_parameter_group':grad_norms,'preservation_projection_gradient_expected_zero':grad_norms['weighted_preservation']['projection_mlp']<1e-12,'disposable_block_update_norm':update_norm,'disposable_mlp_update_norm':projection_update,'state_restored_after_disposable_update':True,'tolerance':{'teacher_drift':0.02,'score_parity':1e-6}}
    result.update({'teacher_parity_dtype':str(native_dtype),'teacher_parity_rows':parity_rows,'fp32_training_forward_max_abs_delta':float(fp32_delta.max()),'fp32_training_forward_mean_abs_delta':float(fp32_delta.mean())})
    if not all(np.isfinite(result[key]) for key in ('teacher_max_abs_drift_at_initialization','e2_raw_parity_max_abs','e2_clean_parity_max_abs','fp32_training_forward_max_abs_delta')) or drift>0.02 or parity_raw>1e-6 or parity_clean>1e-6:raise RuntimeError(f'Initialization compatibility gate failed: {result}')
    if not result['preservation_projection_gradient_expected_zero']:raise RuntimeError(f'Feature-preservation gradient leaks into projection MLP: {result}')
    return result
def evaluate(native,block,norm,proj,a,indices,device,batch=4):
 import torch
 # Collect score maps and labels into bounded host arrays for exact thresholds.
 out={'raw':[],'clean':[],'query_raw':[],'query_clean':[],'task':[],'valid':[],'roles':[],'query_targets':[],'query_valid':[],'query_role_ids':[],'instances':[],'instance_valid':[],'instance_roles':[],'instance_query_ids':[]}
 for s in range(0,len(indices),batch):
  ix=indices[s:s+batch];seq=batch_t(a['block23_fp16'],ix,device,torch.float32);teacher_text=batch_t(a['text_fp16'],ix,device,torch.float32)
  with torch.no_grad():
   y,att=compute_attention(block,seq);patch=norm(y)[:,5:,:].float()
   qv_t=batch_t(a['query_valid'],ix,device,torch.bool);_,raw,clean=scores(native,proj,patch,att,teacher_text,qv_t)
  qv=np.asarray(a['query_valid'][ix]).astype(bool);r=raw.cpu().numpy();c=clean.cpu().numpy();q=np.asarray(a['query_targets_fp16'][ix],np.float32)
  r[~qv]=0;c[~qv]=0
  out['query_raw'].append(r);out['query_clean'].append(c);out['raw'].append(r.max(axis=1));out['clean'].append(c.max(axis=1));out['task'].append(np.asarray(a['task_targets_fp16'][ix],np.float32));out['valid'].append(np.asarray(a['valid_fp16'][ix],np.float32));out['roles'].append(np.asarray(a['roles_fp16'][ix],np.float32));out['query_targets'].append(q);out['query_valid'].append(qv);out['query_role_ids'].append(np.asarray(a['query_role_ids'][ix]));out['instances'].append(np.asarray(a['instance_targets_fp16'][ix],np.float32));out['instance_valid'].append(np.asarray(a['instance_valid'][ix],bool));out['instance_roles'].append(np.asarray(a['instance_roles'][ix]));out['instance_query_ids'].append(np.asarray(a['instance_query_ids'][ix]))
 return {k:np.concatenate(v) for k,v in out.items() if v}
def main():
 import torch
 p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--epochs',type=int,default=CFG['max_epochs']);p.add_argument('--physical-batch',type=int,default=CFG['physical_batch_size']);args=p.parse_args()
 OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; refusing to start full training')
 torch.manual_seed(123);np.random.seed(123);random.seed(123);torch.cuda.manual_seed_all(123)
 device=torch.device('cuda:0');native,dino,block,norm,proj,meta=init_models(device);arrays=load_arrays()
 train=np.flatnonzero(np.asarray(arrays['split'])==0);dev=np.flatnonzero(np.asarray(arrays['split'])==1);final=np.flatnonzero(np.asarray(arrays['split'])==2)
 if len(train)<15000 or len(dev)<100 or len(final)<100:raise RuntimeError(f'Insufficient full dataset splits: train={len(train)},dev={len(dev)},final={len(final)}')
 if len(train)!=16000:raise RuntimeError(f'Expected exactly 16,000 train rows, got {len(train)}')
 dev_roles=np.asarray(arrays['roles_fp16'][dev],np.float32);dev_valid=np.asarray(arrays['valid_fp16'][dev],np.float32)
 role_names=('manipulated_object','destination_object','task_fixture')
 role_floor_status={name:{'measurable':float((dev_roles[:,i]*dev_valid).sum())>1e-8,
                           'positive_patch_mass':float((dev_roles[:,i]*dev_valid).sum())}
                    for i,name in enumerate(role_names)}
 atomic_json(OUT/'development_role_floor_status.json',{'roles':role_floor_status,
   'unmeasurable_roles':[k for k,v in role_floor_status.items() if not v['measurable']],
   'selection_handling':'unmeasurable role floors are reported unresolved and excluded from threshold feasibility; no absent label is treated as negative'})
 optimizer=torch.optim.AdamW([{'params':block.parameters(),'lr':1e-6,'weight_decay':.01},{'params':proj.parameters(),'lr':1e-5,'weight_decay':0.0}])
 steps_epoch=(len(train)+63)//64;total_steps=steps_epoch*args.epochs;warm=steps_epoch;start_epoch=0;resume_offset=0;resume_accum=None;best={'score':(-1,),'epoch':0};best_trained={'score':(-1,),'epoch':None};stale=0;history=[]
 latest=CACHE/'checkpoints/latest.pt'
 if args.resume and latest.is_file():
  ck=torch.load(latest,map_location='cpu',weights_only=False);block.load_state_dict(ck['block']);proj.load_state_dict(ck['projection']);optimizer.load_state_dict(ck['optimizer']);start_epoch=int(ck.get('epoch_index',ck['epoch']));resume_offset=int(ck.get('next_offset',0));resume_accum=ck.get('epoch_accumulators');best=ck['best'];best_trained=ck.get('best_trained',best_trained);stale=int(ck['stale']);history=ck['history'];torch.set_rng_state(ck['torch_rng']);np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng']);torch.cuda.set_rng_state_all(ck['cuda_rng']);
  if ck.get('feature_manifest_sha')!=sha(CACHE/'dataset_manifest.json'):raise RuntimeError('Resume feature manifest hash mismatch')
 elif latest.exists():raise RuntimeError('Checkpoint exists; pass --resume; refusing overwrite/restart')
 if start_epoch==0 and not (args.resume and (OUT/'initialization_diagnostics.json').is_file()):
  initdiag=initialization_diagnostics(native,dino,block,norm,proj,arrays,dev,device,optimizer)
  initdiag['development_valid_role_patch_equivalents']={name:float((dev_roles[:,i]*dev_valid).sum()) for i,name in enumerate(('manipulated_object','destination_object','task_fixture'))}
  atomic_json(OUT/'initialization_diagnostics.json',initdiag)
 else:initdiag=json.loads((OUT/'initialization_diagnostics.json').read_text()) if (OUT/'initialization_diagnostics.json').is_file() else {'skipped_on_resume':True}
 atomic_json(OUT/'model_initialization.json',meta)
 atomic_json(OUT/'RUN_STATUS.json',{'state':'running','stage':'training','epoch':start_epoch+int(resume_offset>0),'optimizer_step':start_epoch*steps_epoch+resume_offset//64,'epochs_target':args.epochs,'train_rows':len(train),'development_rows':len(dev),'task_disjoint_rows':len(final),'device':str(device),'checkpoint':str(latest)})
 if start_epoch==0 and resume_offset==0 and not history:
  # Evaluate the E2 MLP + original OpenVLA block-24 initialization before
  # any optimizer update; it is an explicit checkpoint candidate.
  ev0=evaluate(native,block,norm,proj,arrays,dev,device);ops0=select_operating(ev0);op0=ops0['raw'];map0='raw'
  score0=candidate_key(op0,0)
  best={'score':score0,'epoch':0,'threshold':op0['threshold'],'map':map0,'development':op0};stale=0
  history.append({'epoch':0,'seconds':0.0,'train_images':0,'dev_score':map0,'dev_threshold':op0['threshold'],'dev_fg_recall':op0['fg_recall'],'dev_bg_precision':op0['bg_precision'],'dev_bg_coverage':op0['bg_coverage'],'dev_bg_iou':op0['bg_iou'],**{k:v for k,v in op0.items() if k.endswith('_recall')}})
  initial={'epoch':0,'block':block.state_dict(),'projection':proj.state_dict(),'optimizer':optimizer.state_dict(),'best':best,'stale':stale,'history':history,'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'cuda_rng':torch.cuda.get_rng_state_all(),'feature_manifest_sha':sha(CACHE/'dataset_manifest.json'),'config':CFG}
  atomic_save(torch,CACHE/'checkpoints/epoch_000.pt',initial);atomic_save(torch,latest,initial);atomic_save(torch,CACHE/'checkpoints/best_development.pt',initial)
  atomic_json(OUT/'epoch_zero_metrics.json',{'selected_map':map0,'development_operating_point':op0,'clean_development_operating_point':ops0['clean'],'development_images':len(dev),'checkpoint_sha256':sha(CACHE/'checkpoints/epoch_000.pt'),'initialization_diagnostics':initdiag,'query_win_diagnostics':role_diagnostics(ev0,'raw',op0['threshold'])})
  print(f"[EPOCH 0] {map0}@{op0['threshold']:.3f} recall={op0['fg_recall']:.4f} bgP={op0['bg_precision']:.4f} bgCov={op0['bg_coverage']:.4f}",flush=True)
 if history:write_training_history(history)
 if resume_offset:print(f"[RESUME] epoch={start_epoch+1} optimizer_step={start_epoch*steps_epoch+resume_offset//64} images={resume_offset}/{len(train)}",flush=True)
 for epoch in range(start_epoch,args.epochs):
  block.train();proj.train();rng=np.random.default_rng(123+epoch);order=rng.permutation(train);optimizer.zero_grad(set_to_none=True);nb=0;t0=time.time()
  epoch_offset=resume_offset if epoch==start_epoch else 0;optimizer_step=epoch_offset//64
  acc=resume_accum if epoch_offset and resume_accum else {'sums':{'total':0.,'category':0.,'task':0.,'preserve':0.},'processed':0,'grad_block_sum':0.,'grad_proj_sum':0.,'grad_count':0}
  sums=acc['sums'];processed_count=int(acc['processed']);grad_block_sum=float(acc['grad_block_sum']);grad_proj_sum=float(acc['grad_proj_sum']);grad_count=int(acc['grad_count'])
  if epoch_offset%64:raise RuntimeError(f'Resume offset {epoch_offset} is not an optimizer boundary')
  for j in range(epoch_offset,len(order),args.physical_batch):
   ix=order[j:j+args.physical_batch];seq=batch_t(arrays['block23_fp16'],ix,device,torch.float32);txt=batch_t(arrays['text_fp16'],ix,device,torch.float32);qt=batch_t(arrays['query_targets_fp16'],ix,device,torch.float32);tt=batch_t(arrays['task_targets_fp16'],ix,device,torch.float32);valid=batch_t(arrays['valid_fp16'],ix,device,torch.float32);qvalid=batch_t(arrays['query_valid'],ix,device,torch.bool);teacher=batch_t(arrays['teacher_fp16'],ix,device,torch.float32)
   student=norm(block(seq))[:,5:,:].float();t=__import__('torch.nn.functional',fromlist=['normalize']).normalize(proj(txt).float(),dim=-1);v=__import__('torch.nn.functional',fromlist=['normalize']).normalize(student,dim=-1);logits=10.0*torch.einsum('bqd,bpd->bqp',t,v)
   qrole=batch_t(arrays['query_role_ids'],ix,device,torch.long)
   cat,_=category_grounding_loss(logits,qt,valid,qvalid,qrole);task,_=task_union_loss(logits,tt,valid,qvalid);pres=feature_preservation_loss(student,teacher);loss=total_objective(cat,task,pres)
   if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite loss epoch={epoch+1} batch={j}')
   (loss*(len(ix)/64.0)).backward();nb+=len(ix);processed_count+=len(ix);sums['total']+=float(loss.detach())*len(ix);sums['category']+=float(cat.detach())*len(ix);sums['task']+=float(task.detach())*len(ix);sums['preserve']+=float(pres.detach())*len(ix)
   if nb>=64 or j+args.physical_batch>=len(order):
    block_g=torch.sqrt(sum((p.grad.detach().float().pow(2).sum() for p in block.parameters() if p.grad is not None),torch.zeros((),device=device)))
    proj_g=torch.sqrt(sum((p.grad.detach().float().pow(2).sum() for p in proj.parameters() if p.grad is not None),torch.zeros((),device=device)))
    grad_block_sum+=float(block_g);grad_proj_sum+=float(proj_g);grad_count+=1
    grad=torch.nn.utils.clip_grad_norm_(list(block.parameters())+list(proj.parameters()),1.0)
    step=epoch*steps_epoch+optimizer_step;optimizer_step+=1
    factor=min(1.,(step+1)/warm)*(.5*(1+np.cos(np.pi*max(0,step-warm)/max(1,total_steps-warm))))
    for g,base in zip(optimizer.param_groups,(1e-6,1e-5)):g['lr']=base*factor
    optimizer.step();optimizer.zero_grad(set_to_none=True);nb=0
    global_step=epoch*steps_epoch+optimizer_step
    if global_step in (50,125):
     block.eval();proj.eval();event_eval=evaluate(native,block,norm,proj,arrays,dev,device);event_ops=select_operating(event_eval);event_op=event_ops['raw'];event_score=candidate_key(event_op,global_step);event_improved=tuple(event_score)>tuple(best['score'])
     if event_improved:best={'score':event_score,'epoch':epoch+1,'optimizer_step':global_step,'threshold':event_op['threshold'],'map':'raw','development':event_op}
     trained_improved=global_step>0 and tuple(event_score)>tuple(best_trained['score'])
     if trained_improved:best_trained={'score':event_score,'epoch':epoch+1,'optimizer_step':global_step,'threshold':event_op['threshold'],'map':'raw','development':event_op}
     event={'event':f'optimizer_step_{global_step}','epoch':epoch+1,'optimizer_step':global_step,'partial_epoch':True,'selection_map':'raw','development':event_op,'clean_development':event_ops['clean'],'query_win_diagnostics':role_diagnostics(event_eval,'raw',event_op['threshold']),'improved_best':event_improved,'patience_counter_unchanged':True}
     with (OUT/'development_events.jsonl').open('a') as f:f.write(json.dumps(event,allow_nan=True,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
     accum={'sums':sums,'processed':processed_count,'grad_block_sum':grad_block_sum,'grad_proj_sum':grad_proj_sum,'grad_count':grad_count}
     payload={'epoch':epoch+1,'epoch_index':epoch,'next_offset':j+len(ix),'optimizer_step':global_step,'epoch_accumulators':accum,'block':block.state_dict(),'projection':proj.state_dict(),'optimizer':optimizer.state_dict(),'best':best,'best_trained':best_trained,'stale':stale,'history':history,'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'cuda_rng':torch.cuda.get_rng_state_all(),'feature_manifest_sha':sha(CACHE/'dataset_manifest.json'),'config':CFG}
     atomic_save(torch,latest,payload)
     if event_improved:atomic_save(torch,CACHE/'checkpoints/best_development.pt',payload)
     if trained_improved:atomic_save(torch,CACHE/'checkpoints/best_trained_diagnostic.pt',payload)
     atomic_json(OUT/'RUN_STATUS.json',{'state':'running','stage':'training','epoch':epoch+1,'optimizer_step':global_step,'epochs_target':args.epochs,'best_epoch':best['epoch'],'latest_checkpoint':str(latest),'development_event':event,'updated_unix':time.time()})
     print(f"[DEV STEP {global_step}] recall={event_op['fg_recall']:.4f} bgP={event_op['bg_precision']:.4f} bgCov={event_op['bg_coverage']:.4f}",flush=True)
     block.train();proj.train()
  if processed_count!=len(order):raise RuntimeError(f'Epoch sample coverage {processed_count}/{len(order)} after resume')
  train_row={k:v/processed_count for k,v in sums.items()};train_row.update({'epoch':epoch+1,'train_images':len(order),'optimizer_updates':steps_epoch,'seconds':time.time()-t0,'grad_norm_block24_mean':grad_block_sum/max(1,grad_count),'grad_norm_projection_mean':grad_proj_sum/max(1,grad_count),'lr_block24':optimizer.param_groups[0]['lr'],'lr_projection':optimizer.param_groups[1]['lr'],'cuda_peak_allocated_bytes':int(torch.cuda.max_memory_allocated(device)),'cuda_peak_reserved_bytes':int(torch.cuda.max_memory_reserved(device))})
  ev=evaluate(native,block,norm,proj,arrays,dev,device);ops=select_operating(ev);op=ops['raw'];cleanop=ops['clean'];score_name='raw'
  row={**train_row,'dev_score':score_name,'dev_threshold':op['threshold'],'dev_fg_recall':op['fg_recall'],'dev_bg_precision':op['bg_precision'],'dev_bg_coverage':op['bg_coverage'],'dev_bg_iou':op['bg_iou'],'dev_secondary_role_recall':op['secondary_role_recall'],'dev_clean_threshold':cleanop['threshold'],'dev_clean_fg_recall':cleanop['fg_recall'],'dev_clean_bg_precision':cleanop['bg_precision'],'dev_clean_bg_coverage':cleanop['bg_coverage'],**{k:v for k,v in op.items() if k.endswith('_recall')}};history.append(row)
  with (OUT/'development_query_wins.jsonl').open('a') as f:f.write(json.dumps({'epoch':epoch+1,'raw_threshold':op['threshold'],'raw':role_diagnostics(ev,'raw',op['threshold']),'clean_threshold':cleanop['threshold'],'clean':role_diagnostics(ev,'clean',cleanop['threshold'])},sort_keys=True,allow_nan=True)+'\n');f.flush();os.fsync(f.fileno())
  score=candidate_key(op,(epoch+1)*steps_epoch)
  improved=tuple(score)>tuple(best['score']);trained_improved=(epoch+1)>0 and tuple(score)>tuple(best_trained['score'])
  if improved:best={'score':score,'epoch':epoch+1,'threshold':op['threshold'],'map':score_name,'development':op};stale=0
  else:stale+=1
  if trained_improved:best_trained={'score':score,'epoch':epoch+1,'optimizer_step':(epoch+1)*steps_epoch,'threshold':op['threshold'],'map':'raw','development':op}
  payload={'epoch':epoch+1,'epoch_index':epoch+1,'next_offset':0,'epoch_accumulators':None,'block':block.state_dict(),'projection':proj.state_dict(),'optimizer':optimizer.state_dict(),'best':best,'best_trained':best_trained,'stale':stale,'history':history,'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'cuda_rng':torch.cuda.get_rng_state_all(),'feature_manifest_sha':sha(CACHE/'dataset_manifest.json'),'config':CFG}
  atomic_save(torch,latest,payload)
  if improved:atomic_save(torch,CACHE/'checkpoints/best_development.pt',payload)
  if trained_improved:atomic_save(torch,CACHE/'checkpoints/best_trained_diagnostic.pt',payload)
  if (epoch+1)%10==0:atomic_save(torch,CACHE/f'checkpoints/epoch_{epoch+1:03d}.pt',payload)
  write_training_history(history)
  atomic_json(OUT/'RUN_STATUS.json',{'state':'running','stage':'training','epoch':epoch+1,'epochs_target':args.epochs,'best_epoch':best['epoch'],'stale_evaluations':stale,'latest_checkpoint':str(latest),'updated_unix':time.time(),'train':train_row,'development':row})
  print(f"[EPOCH {epoch+1}] total={train_row['total']:.5f} cat={train_row['category']:.5f} task={train_row['task']:.5f} preserve={train_row['preserve']:.5f} dev={score_name}@{op['threshold']:.3f} recall={op['fg_recall']:.4f} bgP={op['bg_precision']:.4f} bgCov={op['bg_coverage']:.4f} role={op['secondary_role_recall']:.3f} sec={train_row['seconds']:.1f}",flush=True)
  resume_offset=0;resume_accum=None
  # Warmup epoch is evaluated but does not consume patience. Partial-step
  # evaluations are handled separately and never increment this counter.
  if epoch+1>CFG['warmup_epochs'] and stale>=CFG['early_stopping_patience']:break
 # Final (last completed) checkpoint distinct from selected best.
 atomic_save(torch,CACHE/'checkpoints/final.pt',{'epoch':epoch+1,'block':block.state_dict(),'projection':proj.state_dict(),'best':best,'config':CFG})
 best_path=CACHE/'checkpoints/best_development.pt';final_path=CACHE/'checkpoints/final.pt';epoch0_path=CACHE/'checkpoints/epoch_000.pt'
 train_summary={'schema_version':1,'state':'complete','epochs_completed':epoch+1,'max_epochs':args.epochs,
  'early_stopped':bool(epoch+1<args.epochs),'best_development':best,'best_trained_diagnostic':best_trained,
  'best_checkpoint_path':str(best_path),'best_checkpoint_sha256':sha(best_path),
  'final_checkpoint_path':str(final_path),'final_checkpoint_sha256':sha(final_path),
  'epoch_zero_checkpoint_path':str(epoch0_path),'epoch_zero_checkpoint_sha256':sha(epoch0_path),
  'latest_checkpoint_path':str(latest),'latest_checkpoint_sha256':sha(latest),
  'feature_manifest_sha256':sha(CACHE/'dataset_manifest.json'),'config':CFG,'model_initialization':meta,
  'initialization_diagnostics_path':str(OUT/'initialization_diagnostics.json'),
  'history_rows':len(history),'epochs_target':args.epochs}
 atomic_json(OUT/'training_summary.json',train_summary)
 atomic_json(OUT/'RUN_STATUS.json',{'state':'complete','stage':'training_complete','epochs_completed':epoch+1,'best_epoch':best['epoch'],'best':best,'latest_checkpoint':str(latest),'final_checkpoint':str(final_path),'training_summary_sha256':sha(OUT/'training_summary.json')})
if __name__=='__main__':main()
