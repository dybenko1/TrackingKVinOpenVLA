#!/usr/bin/env python3
"""Bounded rolling-source decomposition and historical-Fresh interventions."""
import argparse,csv,json,os,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2');OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis';SRC=ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5'
sys.path[:0]=[str(ROOT),'/opt/openvla',str(SRC)]
import run as base
import e3_bg_streak5 as streak
from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip
from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache,cache_layers
from transformers.cache_utils import DynamicCache

CASES=((4,0),(4,1),(4,2),(7,2),(7,0),(5,2));TAU='0.475';DEVICE=torch.device('cuda:0')
GROUPS={'early_0_7':tuple(range(0,8)),'middle_8_15':tuple(range(8,16)),'late_16_23':tuple(range(16,24)),'final_24_31':tuple(range(24,32))}
ROLES=('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount')

def write_csv(path,rows):
 if not rows:return
 tmp=path.with_suffix(path.suffix+'.tmp');fields=list(dict.fromkeys(k for r in rows for k in r))
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def read_csv(path):
 if not path.exists():return []
 with path.open() as f:return list(csv.DictReader(f))
def action_error(a,b):
 d=np.abs(np.asarray(a,float)-np.asarray(b,float));return {'translation_mae':float(d[:3].mean()),'rotation_mae':float(d[3:6].mean()),'gripper_abs_error':float(d[6])}
def visual_kv(cache,start=1):return [(k[:,:,start:start+256,:],v[:,:,start:start+256,:]) for k,v in cache_layers(cache)]
def capture_hidden(model):
 box={};hs=[]
 for li,layer in enumerate(model.language_model.model.layers):
  def hook(_m,_i,o,idx=li):
   h=o[0] if isinstance(o,(tuple,list)) else o
   if h.shape[-2]>1:box[idx]=h.detach()
  hs.append(layer.register_forward_hook(hook))
 return box,hs
def remove(hs):
 for h in hs:h.remove()
class FreshFeatureHook:
 def __init__(self,dino):self.box={};self.h=dino.blocks[23].register_forward_hook(self._hook);self.dino=dino
 def _hook(self,_m,_i,o):
  if isinstance(o,(tuple,list)):o=o[0]
  self.box['features']=self.dino.norm(o)[:,5:,:].detach()
 def close(self):self.h.remove()
class HistoricalFreshSubstitution:
 """Inject per-token source-time Fresh K/V or current-time Fresh K/V."""
 def __init__(self,layout,mask,historical,current,mode,group=None):
  self.layout=layout;self.mask=mask;self.historical=historical;self.current=current;self.mode=mode;self.group=set(range(32) if group is None else group);self.original=None;self.rows=0
 def __enter__(self):
  self.original=DynamicCache.update;original=self.original;vs=int(self.layout['visual'][0]);idx=np.flatnonzero(~self.mask)
  def update(cache,key,value,layer_idx,cache_kwargs=None):
   if layer_idx in self.group and key.shape[-2]==int(self.layout['prefill_length']) and len(idx):
    pos=torch.as_tensor(idx+vs,dtype=torch.long,device=key.device);src=torch.as_tensor(idx,dtype=torch.long,device=self.historical[layer_idx][0].device)
    refs=self.historical if self.mode=='B1_historical_fresh_source' else self.current
    rk,rv=refs[layer_idx];key.index_copy_(2,pos,rk.index_select(2,src));value.index_copy_(2,pos,rv.index_select(2,src.to(rv.device)));self.rows+=len(idx)*2
   return original(cache,key,value,layer_idx,cache_kwargs)
  DynamicCache.update=update;return self
 def __exit__(self,*_):DynamicCache.update=self.original
class Nested:
 def __init__(self,*cs):self.cs=cs
 def __enter__(self):
  for c in self.cs:c.__enter__()
  return self
 def __exit__(self,*a):
  for c in reversed(self.cs):c.__exit__(*a)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=8);ap.add_argument('--max-cells',type=int,default=0);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
 p=OUT/'rolling_source_history_metrics.csv';hp=OUT/'layerwise_hidden_state_metrics.csv';ip=OUT/'historical_source_interventions.csv';sp=OUT/'rolling_source_history_status.json'
 rows=read_csv(p) if args.resume else [];hrows=read_csv(hp) if args.resume else [];irows=read_csv(ip) if args.resume else []
 done={(int(r['task_id']),int(r['state_id'])) for r in rows if int(r['step'])==args.steps-1}
 model,processor,dino,runtime=base.load_components();dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True)
 limit=min(len(CASES),args.max_cells) if args.max_cells else len(CASES);completed=0
 for ci,(tid,sid) in enumerate(CASES):
  if (tid,sid) in done:completed+=1;continue
  if completed>=limit:break
  rows[:]=[r for r in rows if (int(r['task_id']),int(r['state_id']))!=(tid,sid)]
  hrows[:]=[r for r in hrows if (int(r['task_id']),int(r['state_id']))!=(tid,sid)]
  irows[:]=[r for r in irows if (int(r['task_id']),int(r['state_id']))!=(tid,sid)]
  task,_,env=base.make_env_and_task(tid);env.close();prompt=f'In: What action should the robot take to {task.language.lower()}?\nOut:';text=base.cached_task_queries(task.language,runtime)['projected']['e3_global_r5']
  folder=OUT/'reconstructed'/f'tau_{TAU.replace(".","p")}'/f'task{tid}_state{sid}';n=min(args.steps,len(list(folder.glob('*.npz'))))
  if n<args.steps:raise RuntimeError(f'Need {args.steps} saved observations: {folder}')
  cache=layout=attn=None;streak_count=np.zeros(256,np.int16);last=np.zeros(256,np.int32);srcfresh=None;source_roles=None
  cell_rows=[];cell_hidden=[];cell_inter=[]
  for step in range(n):
   with np.load(folder/f'{step:04d}.npz',allow_pickle=False) as z:image=np.asarray(z['policy_rgb']);roles=np.asarray(z['role_occupancy'],np.float32)
   fresh_side=RefreshAttentionSidecar(model);feature=FreshFeatureHook(dino);fh,fhooks=capture_hidden(model)
   try:fresh,_,_=_policy_call(model,processor,image,prompt,DEVICE,None,fresh_side,monitor=False)
   finally:feature.close();remove(fhooks)
   if fresh_side.scores is None or tuple(feature.box.get('features',torch.empty(0)).shape)!=(1,256,1024):raise RuntimeError('Fresh DINO/attention capture invalid')
   freshkv=visual_kv(fresh['cache']); scores=streak.current_e3_probabilities(feature.box['features'],text);fg=scores.max(0)>=float(TAU)
   if step==0:
    cache=clone_prefill_cache(fresh['cache']);layout=dict(fresh['layout']);attn=np.asarray(fresh_side.scores,np.float32).copy();srcfresh=[(k.clone(),v.clone()) for k,v in freshkv];source_roles=roles.copy();mask=np.ones(256,bool);protected=np.zeros(256,bool);due=np.zeros(256,bool);pred=fresh;actualkv=freshkv;sh=fh
   else:
    protected,_=base.protect_top_background(attn,fg,base.ATTENTION_FRACTION);now=np.where(~fg,streak_count+1,0).astype(np.int16);due=now>=streak.BG_STREAK_LIMIT;mask=fg|protected|due
    oldkv=visual_kv(cache);mgr=AdaptiveRollingKVSkip(model,cache,layout);mgr.set_mask(mask);sh,shooks=capture_hidden(model)
    try:pred,_,_=_policy_call(model,processor,image,prompt,DEVICE,None,mgr,monitor=False)
    finally:remove(shooks)
    mgr.validate(pred['cache']);actualkv=visual_kv(pred['cache'])
    reused=np.flatnonzero(~mask);ages=step-last
    for gname,ls in {'early_0_7':range(0,8),'middle_8_15':range(8,16),'late_16_23':range(16,24),'final_24_31':range(24,32)}.items():
     vec=[[] for _ in range(8)]
     for li in ls:
      ok,ov=oldkv[li];sk,sv=srcfresh[li];ck,cv=freshkv[li]
      ctxk=ok.float()-sk.float();ctxv=ov.float()-sv.float();driftk=sk.float()-ck.float();driftv=sv.float()-cv.float()
      # Per-token exact squared-norm identity term for total vector error:
      # ||context + drift||^2 = ||context||^2 + ||drift||^2 + 2 dot(context, drift).
      decomposed=(ctxk.abs().mean((0,1,3)),ctxv.abs().mean((0,1,3)),driftk.abs().mean((0,1,3)),driftv.abs().mean((0,1,3)),(ok.float()-ck.float()).abs().mean((0,1,3)),(ov.float()-cv.float()).abs().mean((0,1,3)),2*(ctxk*driftk).sum((0,1,3)),2*(ctxv*driftv).sum((0,1,3)))
      for j,d in enumerate(decomposed):vec[j].append(d.detach().cpu().numpy())
     vals=[np.stack(v).mean(0) for v in vec]
     fresh_projection_k=[];fresh_projection_v=[]
     for li in ls:
      ak,av=actualkv[li];fk,fv=freshkv[li]
      fresh_projection_k.append((ak.float()-fk.float()).abs().mean((0,1,3)).detach().cpu().numpy())
      fresh_projection_v.append((av.float()-fv.float()).abs().mean((0,1,3)).detach().cpu().numpy())
     ck=np.stack(fresh_projection_k).mean(0);cv=np.stack(fresh_projection_v).mean(0)
     for ri,role in enumerate(ROLES):
      mass=float(roles[ri,reused].sum());srcmass=float(source_roles[ri,reused].sum())
      def avg(a):return float(np.sum(a[reused]*roles[ri,reused])/mass) if mass>0 else None
      freshmass=float(roles[ri,mask].sum())
      def avg_fresh(a):return float(np.sum(a[mask]*roles[ri,mask])/freshmass) if freshmass>0 else None
      cell_rows.append({'task_id':tid,'state_id':sid,'threshold':TAU,'step':step,'layer_group':gname,'role':role,'reused_tokens':len(reused),'current_role_mass_in_reused':mass,'source_role_mass_same_positions':srcmass,'mean_source_age':float(ages[reused].mean()) if len(reused) else None,
       'source_context_K_MAE':avg(vals[0]),'source_context_V_MAE':avg(vals[1]),'temporal_drift_K_MAE':avg(vals[2]),'temporal_drift_V_MAE':avg(vals[3]),'stored_source_vs_current_Fresh_K_MAE':avg(vals[4]),'stored_source_vs_current_Fresh_V_MAE':avg(vals[5]),'context_temporal_interaction_K_2dot':avg(vals[6]),'context_temporal_interaction_V_2dot':avg(vals[7]),
       'recomputed_current_projection_context_K_MAE':avg_fresh(ck),'recomputed_current_projection_context_V_MAE':avg_fresh(cv),'norms_are_nonadditive_descriptors':True})
    # Layerwise hidden divergence is measured from the same Fresh/selective passes.
    vs=int(layout['visual'][0])
    for li in range(32):
     a=fh[li][:,vs:vs+256].float();b=sh[li][:,vs:vs+256].float();d=(a-b).abs().mean(-1)[0].cpu().numpy()
     cell_hidden.append({'task_id':tid,'state_id':sid,'threshold':TAU,'step':step,'layer':li,'visual_hidden_MAE_all':float(d.mean()),'visual_hidden_MAE_recomputed':float(d[mask].mean()) if mask.any() else None,'visual_hidden_MAE_reused':float(d[~mask].mean()) if (~mask).any() else None,'action_tokens_match_fresh':pred['action_token_ids']==fresh['action_token_ids']})
    if step==5:
     baseerr=action_error(pred['policy_action'],fresh['policy_action'])
     for mode,refs in (('B1_historical_fresh_source',srcfresh),('B2_current_fresh_reference',freshkv)):
      layersets={'all_32':tuple(range(32)),**GROUPS,'early_16_equal_layer_count':tuple(range(0,16)),'late_16_equal_layer_count':tuple(range(16,32))}
      for gname,ls in layersets.items():
       mgr=AdaptiveRollingKVSkip(model,cache,layout);mgr.set_mask(mask);ovr=HistoricalFreshSubstitution(layout,mask,refs,freshkv,mode,ls)
       with Nested(mgr,ovr):inter,_,_=_policy_call(model,processor,image,prompt,DEVICE,None,monitor=False)
       err=action_error(inter['policy_action'],fresh['policy_action'])
       cell_inter.append({'task_id':tid,'state_id':sid,'threshold':TAU,'step':step,'intervention':mode,'layer_group':gname,'intervened_layers':len(ls),'intervened_reused_visual_tokens':int((~mask).sum()),'intervened_K_plus_V_rows_per_layer':2*int((~mask).sum()),'reuse_mask_unchanged':True,'exact_action_token_match_to_fresh':inter['action_token_ids']==fresh['action_token_ids'],
        'baseline_translation_MAE':baseerr['translation_mae'],'intervention_translation_MAE':err['translation_mae'],'translation_error_reduction':baseerr['translation_mae']-err['translation_mae'],'baseline_rotation_MAE':baseerr['rotation_mae'],'intervention_rotation_MAE':err['rotation_mae'],'rotation_error_reduction':baseerr['rotation_mae']-err['rotation_mae'],'baseline_gripper_abs_error':baseerr['gripper_abs_error'],'intervention_gripper_abs_error':err['gripper_abs_error'],'scope':'frozen-model oracle K/V counterfactual on identical observation; no actions applied'})
    # Save current Fresh K/V as the historical clean source for tokens selected by the actual policy.
    ix=torch.as_tensor(np.flatnonzero(mask),device=DEVICE)
    for li,((fk,fv),(ak,av)) in enumerate(zip(freshkv,actualkv)):
     srcfresh[li][0].index_copy_(2,ix,fk.index_select(2,ix));srcfresh[li][1].index_copy_(2,ix,fv.index_select(2,ix))
    source_roles[:,mask]=roles[:,mask];last[mask]=step
    if step>0:streak_count=now.copy();streak_count[mask]=0;cache=pred['cache'];attn=np.asarray(mgr.scores,np.float32).copy()
   cell_rows.append({'task_id':tid,'state_id':sid,'threshold':TAU,'step':step,'semantic_FG_tokens':int(fg.sum()),'attention_protected_tokens':int(protected.sum()),'streak_due_tokens':int(due.sum()),'refresh_tokens':int(mask.sum()),'reused_tokens':int((~mask).sum()),'action_token_match_fresh':pred['action_token_ids']==fresh['action_token_ids']})
   if step in (1,5):
    vg=OUT/'visual_gallery';vg.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(vg/f'task{tid}_state{sid}_step{step}_source_history.npz',rgb=image,role_occupancy=roles.astype(np.float32),
     semantic_scores=scores.astype(np.float32),semantic_fg=fg.astype(np.uint8),attention_protected=protected.astype(np.uint8),streak_due=due.astype(np.uint8),
     refresh_mask=mask.astype(np.uint8),reuse_mask=(~mask).astype(np.uint8),attention_fresh_scores=np.asarray(fresh_side.scores,dtype=np.float32),
     attention_assembled_scores=np.asarray(fresh_side.scores if step==0 else mgr.scores,dtype=np.float32),source_age=(step-last).astype(np.int16))
   write_csv(p,rows+cell_rows);write_csv(hp,hrows+cell_hidden);write_csv(ip,irows+cell_inter)
   sp.write_text(json.dumps({'status':'running','completed_cells':ci,'total_cells':len(CASES),'active':[tid,sid],'step':step,'updated_unix':time.time()},indent=2)+'\n')
  rows+=cell_rows;hrows+=cell_hidden;irows+=cell_inter
  write_csv(p,rows);write_csv(hp,hrows);write_csv(ip,irows)
  completed+=1
 final='complete' if completed==len(CASES) else 'partial_validation'
 sp.write_text(json.dumps({'status':final,'completed_cells':completed,'total_cells':len(CASES),'steps_per_cell':args.steps,'rolling_source_rows':len(rows),'hidden_state_rows':len(hrows),'intervention_rows':len(irows),'updated_unix':time.time()},indent=2)+'\n')
 print(sp.read_text())
if __name__=='__main__':main()
