#!/usr/bin/env python3
"""P0 fixed-observation dense-vs-selective numerical audit.

Samples 108 saved policy observations (six from each E3 and E3-RP episode in
the nine-cell LIBERO matrix). For each sample, Fresh produces a source cache;
dense-substitution (D) and selective-projection (S) then receive independent
copies of that exact cache, identical RGB/prompt/mask, and identical prefill
tokens. No environment actions are stepped. The source cache is deliberately
same-observation for this numerical isolation; this does not model stale-cache
temporal error, which is analyzed separately from prior saved source histories.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve(); ROOT=HERE.parents[4]
BASE=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/e3_rp_gripper_ablation'
OUT=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P0_numerical_parity'
ARMS=('A_original_e3_gripper_tr0','B_robotics_prompts_gripper_tr0')
TASKS=(4,5,7); STATES=(0,1,2); TARGET_COUNTS=(16,32,64,128,192,256)
RP_CKPT=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_robotics_prompts/checkpoints/best_development.pt')

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def write_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str)+'\n');os.replace(tmp,path)
def write_csv(path,rows):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);rows=list(rows)
 fields=list(dict.fromkeys(k for r in rows for k in r));tmp=path.with_suffix(path.suffix+'.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def stats(a,b):
 d=(a.float()-b.float()).reshape(-1);ref=a.float().reshape(-1)
 return {'max_abs':float(d.abs().max().item()) if d.numel() else 0.,'mean_abs':float(d.abs().mean().item()) if d.numel() else 0.,
  'relative_l2':float(torch.linalg.vector_norm(d)/(torch.linalg.vector_norm(ref)+1e-12)),
  'unequal_fraction':float((d!=0).float().mean().item()) if d.numel() else 0.}
def build_manifest():
 rows=[]
 for arm in ARMS:
  for task in TASKS:
   for state in STATES:
    ep=BASE/arm/'episodes'/f'task{task}_state{state}.json'
    if not ep.is_file():raise FileNotFoundError(ep)
    data=json.load(open(ep))
    if data.get('status')!='complete':raise RuntimeError(f'incomplete saved episode: {ep}')
    recs=data['records'];indices=np.unique(np.linspace(2,max(2,len(recs)-3),6).round().astype(int))
    if len(indices)<6:raise RuntimeError(f'episode too short for six samples: {ep}')
    for j in indices:
     rec=recs[int(j)];path=Path(rec['diagnostic_artifact'])
     if not path.is_file():raise FileNotFoundError(path)
     with np.load(path,allow_pickle=False) as z:
      rgb=np.asarray(z['policy_input_rgb'],dtype=np.uint8);mask=np.asarray(z['fresh_mask'],dtype=bool)
     if rgb.shape!=(224,224,3) or mask.shape!=(256,):raise RuntimeError(f'invalid sample image/mask {path}: {rgb.shape} {mask.shape}')
     rows.append({'sample_id':f'{arm}/task{task}/state{state}/step{rec["step"]}','arm':arm,'task_id':task,'state_id':state,
      'step':int(rec['step']),'episode_success':bool(data['success']),'recorded_fresh_visual_count':int(mask.sum()),
      'reuse_fraction':float(rec['actual_reuse_coverage']),'rgb_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),
      'artifact_path':str(path),'artifact_sha256':sha(path),'fresh_mask':mask.astype(np.uint8).tolist()})
 if len(rows)!=108 or len({r['sample_id'] for r in rows})!=108:raise RuntimeError(f'Expected 108 distinct observations, found {len(rows)}')
 return rows

class LocalProjectionAudit:
 """Observe exact K/V-projection inputs during a normal prefill and test gathers."""
 def __init__(self,model,sample,mask,target_count):
  self.model=model;self.sample=sample;self.mask=np.asarray(mask,bool);self.target_count=int(target_count)
  self.handles=[];self.positions={};self.rows=[];self.layer_map=model.language_model.model.layers
 def __enter__(self):
  from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
  for li,layer in enumerate(self.layer_map):
   att=layer.self_attn
   def pre(mod,args,kwargs,li=li):
    # transformers 4.49 passes position_embeddings by keyword. Keep a
    # positional fallback for the 4.40 runtime used by earlier validations.
    pos=kwargs.get('position_embeddings')
    if pos is None and len(args)>1:pos=args[1]
    if isinstance(pos,(tuple,list)) and len(pos)==2:self.positions[li]=pos
   self.handles.append(att.register_forward_pre_hook(pre,with_kwargs=True))
   for kind in ('k','v'):
    proj=getattr(att,f'{kind}_proj')
    def hook(mod,args,out,li=li,kind=kind,att=att):
     x=args[0];full=out
     if x.ndim!=3 or x.shape[0]!=1:return
     seq=x.shape[1];visual_start,visual_end=1,257
     # GenerationMixin invokes the same projections on one-token decode
     # forwards. The audit is intentionally limited to the multimodal prefill.
     if seq<visual_end:return
     lang=torch.arange(visual_end,seq,device=x.device,dtype=torch.long)
     actual=torch.as_tensor(np.flatnonzero(self.mask)+visual_start,device=x.device,dtype=torch.long)
     samples=[('actual',actual)]
     # Requested row-count sweep uses deterministic subsets/supersets of this
     # actual mask; actual-mask measurements remain separately identified.
     actual_np=np.flatnonzero(self.mask)
     if len(actual_np)>=self.target_count:target_np=actual_np[:self.target_count]
     else:
      add=np.setdiff1d(np.arange(256),actual_np,assume_unique=True)[:self.target_count-len(actual_np)]
      target_np=np.concatenate((actual_np,add))
     target=torch.as_tensor(target_np+visual_start,device=x.device,dtype=torch.long)
     samples.append((f'visual_count_{self.target_count}',target))
     for mode,vis in samples:
      idx=torch.cat((torch.zeros(1,device=x.device,dtype=torch.long),vis,lang))
      sparse_in=x.index_select(1,idx)
      sparse=F.linear(sparse_in,mod.weight,mod.bias)
      dense=full.index_select(1,idx)
      row={'sample_id':self.sample['sample_id'],'model_arm':self.sample['arm'],'task_id':self.sample['task_id'],'state_id':self.sample['state_id'],
       'step':self.sample['step'],'layer':li,'projection':kind,'mask_profile':mode,'requested_visual_rows':int(len(vis)),
       'actual_recorded_visual_rows':int(self.mask.sum()),'all_nonvisual_rows_included':True,'bf16_or_native_dtype':str(full.dtype),
       **{f'native_{k}':v for k,v in stats(dense,sparse).items()}}
      # FP32 computation over the same represented parameters distinguishes
      # row-shape rounding from gather order, selection order or bias defects.
      xf=x.float();wf=mod.weight.float();bf=mod.bias.float() if mod.bias is not None else None
      dense32=F.linear(xf,wf,bf).index_select(1,idx)
      sparse32=F.linear(xf.index_select(1,idx),wf,bf)
      row.update({f'fp32_{k}':v for k,v in stats(dense32,sparse32).items()})
      if kind=='k' and li in self.positions:
       cos,sin=self.positions[li]
       hd=att.head_dim;heads=att.k_proj.out_features//hd
       kd=full.view(1,seq,heads,hd).transpose(1,2)
       ks=sparse.view(1,idx.numel(),heads,hd).transpose(1,2)
       kn=getattr(att,'k_norm',None)
       if kn is not None:kd=kn(kd);ks=kn(ks)
       csel=cos.index_select(1,idx);ssel=sin.index_select(1,idx)
       _,kdrope=apply_rotary_pos_emb(kd,kd,cos,sin)
       _,ksrope=apply_rotary_pos_emb(ks,ks,csel,ssel)
       row.update({f'after_rope_{k}':v for k,v in stats(kdrope.index_select(2,idx),ksrope).items()})
      self.rows.append(row)
    self.handles.append(proj.register_forward_hook(hook))
  return self
 def __exit__(self,*_):
  for h in self.handles:h.remove()

def js_from_logits(a,b):
 a=a.float().reshape(-1);b=b.float().reshape(-1)
 lp=F.log_softmax(a,dim=-1);lq=F.log_softmax(b,dim=-1);p=lp.exp();q=lq.exp();m=.5*(p+q);lm=m.clamp_min(1e-30).log()
 return float(.5*((p*(lp-lm)).sum()+(q*(lq-lm)).sum()).item())

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');ap.add_argument('--manifest-only',action='store_true');ap.add_argument('--limit',type=int);args=ap.parse_args()
 OUT.mkdir(parents=True,exist_ok=True);manifest=build_manifest();write_json(OUT/'observation_manifest.json',{'sample_count':len(manifest),'sampling':'6 evenly spaced observations per scenario for arms A/E3 and B/E3-RP; 108 total','rows':manifest})
 config={'seed':7,'fresh_cache_anchor':'same observation for numeric isolation','masks':'actual saved per-decision refresh masks; deterministic 16/32/64/128/192/256 row profile also recorded','models':{'A':'original E3 epoch26','B':'E3-RP epoch26'},'observations':108,'layers':32,'recorded_worktree_source_commit':os.environ.get('TRACKB_SOURCE_COMMIT','1c5b69bc53e49ae23d268c6486544421989057cb')}
 write_json(OUT/'configuration.json',config)
 if args.manifest_only:print(json.dumps({'status':'manifest_complete','samples':len(manifest)}));return
 import sys
 sys.path.insert(0,str(ROOT))
 from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
 from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
 from experiments.kv_cache.experiments.stage3b_oracle_full_kv_matrix import MaskedKVOverwrite
 from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip
 from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache,cache_layers
 from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import seed_everything
 from PIL import Image
 import copy
 model,processor,dino,runtime=core.base.load_components();device=torch.device('cuda:0');runtime['unnorm_key']=core.base.resolve_unnorm_key(model,'libero_spatial')
 original=runtime['e3_payload'];rp_payload=torch.load(RP_CKPT,map_location='cpu',weights_only=False)
 rp_block=rp_payload['block'];layers=model.language_model.model.layers
 # Resolve fixed LIBERO task prompt strings once, outside sampled frame loop.
 tasks={}
 for tid in TASKS:
  task,_,env=core.make_env_and_task(tid);tasks[tid]=task.language;env.close()
 sample_manifest=manifest[:args.limit] if args.limit else manifest
 done=set();local_rows=[];end_rows=[];layer_rows=[]
 p_local=OUT/'local_projection_error.csv';p_end=OUT/'action_distribution_comparison.csv';p_layer=OUT/'layerwise_error_propagation.csv'
 if args.resume:
  for p,collector,key in ((p_local,local_rows,'sample_id'),(p_end,end_rows,'sample_id'),(p_layer,layer_rows,'sample_id')):
   if p.exists():
    with p.open(newline='') as f:collector.extend(csv.DictReader(f))
  done={r['sample_id'] for r in end_rows}
 for si,sample in enumerate(sample_manifest):
  if sample['sample_id'] in done:continue
  with np.load(sample['artifact_path'],allow_pickle=False) as z:
   image=np.asarray(z['policy_input_rgb'],dtype=np.uint8);mask=np.asarray(z['fresh_mask'],bool)
  if hashlib.sha256(image.tobytes()).hexdigest()!=sample['rgb_sha256']:raise RuntimeError('saved RGB changed since manifest')
  if mask.shape!=(256,):raise RuntimeError('saved selection mask has incorrect shape')
  model_name='original E3' if sample['arm']==ARMS[0] else 'E3-RP'
  dino.blocks[23].load_state_dict(original['block'] if model_name=='original E3' else rp_block,strict=True)
  prompt=f"In: What action should the robot take to {tasks[sample['task_id']].lower()}?\nOut:"
  seed_everything(7);target=TARGET_COUNTS[si%len(TARGET_COUNTS)]
  with LocalProjectionAudit(model,sample,mask,target) as tap:
   fresh,_,_=_policy_call(model,processor,image,prompt,device,runtime['unnorm_key'],None,monitor=False)
  if fresh['layout']['visual'] not in ([1,256],(1,256)):raise RuntimeError(f"visual token layout error: {fresh['layout']}")
  local_rows.extend(tap.rows)
  source=clone_prefill_cache(fresh['cache']);snapshot=[(k.detach().clone(),v.detach().clone()) for k,v in cache_layers(source)]
  dense_ctx=MaskedKVOverwrite(clone_prefill_cache(source),dict(fresh['layout']),mask)
  seed_everything(7);dense,_,_=_policy_call(model,processor,image,prompt,device,runtime['unnorm_key'],dense_ctx,monitor=False);dense_ctx.validate(dense['cache'])
  selective_ctx=AdaptiveRollingKVSkip(model,clone_prefill_cache(source),dict(fresh['layout']),capture_attention=False);selective_ctx.set_mask(mask)
  seed_everything(7);selective,_,_=_policy_call(model,processor,image,prompt,device,runtime['unnorm_key'],selective_ctx,monitor=False);selective_ctx.validate(selective['cache'])
  dd=(dense['logits'].float()-fresh['logits'].float()).abs();sd=(selective['logits'].float()-dense['logits'].float()).abs()
  dl=dense['logits'].reshape(-1,dense['logits'].shape[-1])[-1];sl=selective['logits'].reshape(-1,selective['logits'].shape[-1])[-1]
  dv=dense['policy_action'].reshape(-1);sv=selective['policy_action'].reshape(-1)
  toks_d=dense['action_token_ids'];toks_s=selective['action_token_ids']
  reused=torch.as_tensor(np.flatnonzero(~mask)+1,dtype=torch.long,device=device);freshidx=torch.as_tensor(np.flatnonzero(mask)+1,dtype=torch.long,device=device)
  cache_rows=[];reuse_exact=True
  for li,((dk,dv_k),(sk,sv_k)) in enumerate(zip(cache_layers(dense['cache']),cache_layers(selective['cache']))):
   rke=torch.equal(dk.index_select(2,reused),sk.index_select(2,reused));rve=torch.equal(dv_k.index_select(2,reused),sv_k.index_select(2,reused));reuse_exact &= rke and rve
   for kind,a,b in [('k',dk,sk),('v',dv_k,sv_k)]:
    metric=stats(a.index_select(2,freshidx),b.index_select(2,freshidx))
    row={'sample_id':sample['sample_id'],'model':model_name,'layer':li,'tensor':kind,'fresh_count':int(mask.sum()),'reused_count':int((~mask).sum()),
     'reused_rows_bitwise_equal':bool(rke if kind=='k' else rve),**metric}
    cache_rows.append(row)
  if not reuse_exact:raise RuntimeError(f"reused cached K/V diverged for {sample['sample_id']}")
  topd=torch.topk(dl,2).values;tops=torch.topk(sl,2).values
  end_rows.append({'sample_id':sample['sample_id'],'arm':sample['arm'],'model':model_name,'task_id':sample['task_id'],'state_id':sample['state_id'],'step':sample['step'],
   'success_trajectory':sample['episode_success'],'fresh_visual_rows':int(mask.sum()),'reused_visual_rows':int((~mask).sum()),
   'full_prefill_logits_D_vs_F_exact':bool(torch.equal(dense['logits'],fresh['logits'])),'D_vs_F_logits_max_abs':float(dd.max()),
   'D_vs_S_logits_mae':float(sd.mean()),'D_vs_S_logits_max_abs':float(sd.max()),'D_vs_S_first_action_distribution_JS':js_from_logits(dl,sl),
   'D_first_token_top1_margin':float(topd[0]-topd[1]),'S_first_token_top1_margin':float(tops[0]-tops[1]),
   'first_action_argmax_equal':bool(dl.argmax()==sl.argmax()),'action_token_ids_equal':bool(toks_d==toks_s),
   'action_token_ids_D':json.dumps(toks_d),'action_token_ids_S':json.dumps(toks_s),
   'policy_action_max_abs':float(np.abs(dv-sv).max()),'policy_action_mean_abs':float(np.abs(dv-sv).mean()),
   'reused_KV_rows_bitwise_equal':reuse_exact,'peak_gpu_bytes':int(torch.cuda.max_memory_allocated(device))})
  layer_rows.extend(cache_rows)
  # Keep the same independent source snapshot alive through both D and S.
  for (k,v),(sk,sv0) in zip(cache_layers(source),snapshot):
   if not torch.equal(k,sk) or not torch.equal(v,sv0):raise RuntimeError('Source cache mutated during D/S comparison')
  write_csv(p_local,local_rows);write_csv(p_end,end_rows);write_csv(p_layer,layer_rows)
  write_json(OUT/'RUN_STATUS.json',{'status':'running','phase':'P0_numerical_parity','completed_observations':len(done)+1,'target_observations':108,
   'active_sample':sample['sample_id'],'updated_unix':time.time(),'resume_command':f'python {HERE} --resume'})
  done.add(sample['sample_id']);del fresh,dense,selective,source,dense_ctx,selective_ctx;torch.cuda.empty_cache()
  print(f"P0 observation {len(done)}/108: {sample['sample_id']} model={model_name} fresh={mask.sum()} reuse={(~mask).sum()} D/S_js={end_rows[-1]['D_vs_S_first_action_distribution_JS']:.6g}",flush=True)
 write_json(OUT/'RUN_STATUS.json',{'status':'complete_pending_analysis','phase':'P0_numerical_parity','completed_observations':len(done),'target_observations':108,'updated_unix':time.time()})
 print(json.dumps({'status':'complete_pending_analysis','observations':len(done),'local_projection_rows':len(local_rows),'end_to_end_rows':len(end_rows)}),flush=True)
if __name__=='__main__':main()
