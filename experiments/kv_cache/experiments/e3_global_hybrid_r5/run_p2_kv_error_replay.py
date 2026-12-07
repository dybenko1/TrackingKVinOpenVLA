#!/usr/bin/env python3
"""Offline source-aligned rolling-cache replay and K/V staleness measurement.

Replays the saved original-E3 RGB sequence with the exact masks and compares
stored cache rows with independent Fresh prefills at source/current frames.
No simulator actions are applied and no new rollout is executed.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve();ROOT=HERE.parents[4]
# Make the documented direct-script resume command resolve this worktree's
# namespace packages even when another OpenVLA checkout is on PYTHONPATH.
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
P1=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P1_temporal_model_comparison'
OUT=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse'
P1_CACHE=Path('/opt/openvla/cache/datasets/semantic_temporal_kv_optimization/p1_fp32/scores_fp32.npy')
FEAT=Path('/opt/openvla/cache/datasets/semantic_temporal_kv_optimization/p2_native_features')
FEAT_SPACES=('block23','e3_block24','siglip','fused','projected')

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
 with tmp.open('w') as f:json.dump(obj,f,indent=2,sort_keys=True,default=str);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def write_csv(path,rows):
 rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
 if not rows:return
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def cosine(x,y):
 x=np.asarray(x,np.float32);y=np.asarray(y,np.float32)
 x=x/(np.linalg.norm(x,axis=-1,keepdims=True)+1e-12);y=y/(np.linalg.norm(y,axis=-1,keepdims=True)+1e-12)
 return np.sum(x*y,axis=-1)
def extract_rows(cache,vs,tokens):
 from experiments.kv_cache.experiments.static_reuse_experiment import cache_layers
 result={}
 for kind,slot in [('K',0),('V',1)]:
  result[kind]=[]
  for pair in cache_layers(cache):
   x=pair[slot]
   ix=torch.as_tensor(np.asarray(tokens,dtype=np.int64)+int(vs),device=x.device,dtype=torch.long)
   result[kind].append(x[0].index_select(1,ix).detach().float().cpu().numpy())
 return result
def summarize_delta(a,b):
 d=np.asarray(a,np.float32)-np.asarray(b,np.float32)
 return {'mean_abs':float(np.mean(np.abs(d))),'max_abs':float(np.max(np.abs(d))),
  'rel_l2':float(np.linalg.norm(d)/(np.linalg.norm(np.asarray(b,np.float32))+1e-8))}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--resume',action='store_true');a=ap.parse_args()
 OUT.mkdir(parents=True,exist_ok=True)
 from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
 from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip
 from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
 from experiments.kv_cache.experiments.static_reuse_experiment import cache_layers,clone_prefill_cache
 manifest=json.load(open(P1/'observation_manifest.json'))['rows']
 groups={}
 for i,r in enumerate(manifest):
  if str(r['source_arm']).startswith('A_original_e3'):
   groups.setdefault((int(r['task_id']),int(r['state_id'])),[]).append((i,r))
 if len(groups)!=9:raise RuntimeError(f'Expected nine original-E3 trajectories, found {len(groups)}')
 feature_arrays={k:np.load(FEAT/f'{k}_fp16.npy',mmap_mode='r',allow_pickle=False) for k in FEAT_SPACES}
 feature_meta=json.load(open(FEAT/'manifest.json'))
 if feature_meta.get('status')!='complete' or feature_meta.get('signature',{}).get('manifest_sha256')!=json.load(open(P1/'configuration.json'))['dataset_manifest_sha256']:
  raise RuntimeError('Source feature cache does not match the P1 RGB manifest')
 scope={'selection':'6 deterministic evenly-spaced current observations per each of nine original-E3 trajectories; replay all preceding saved frames','num_target_per_trajectory':6,'source_rows':'only reuse-candidate visual tokens with recorded source_step < target_step','target_frames_total':54,'threshold_grid':[.90,.95,.97,.98,.99,.995],
  'no_actions_applied_to_simulator':True,'uses_saved_fresh_masks':True,'uses_saved_policy_rgb':True,'model':'original E3 epoch-26, original checkpoint and OpenVLA native pipeline'}
 if a.smoke:
  scope['target_frames_total']=1
  selected_groups=[next(iter(sorted(groups)))]
 else:selected_groups=sorted(groups)
 atomic_json(OUT/('kv_replay_smoke_configuration.json' if a.smoke else 'kv_replay_configuration.json'),scope)
 # Cache per-trajectory compact token/layer errors. Each finished trajectory is
 # atomic; interruption restarts only the currently active trajectory.
 outdir=OUT/('kv_replay_smoke' if a.smoke else 'kv_replay_episodes');outdir.mkdir(parents=True,exist_ok=True)
 import experiments.kv_cache.experiments.e3_global_hybrid_r5.e3_bg_streak5 as coremod
 coremod.TASK_RELEVANCE_ENABLED=False
 model,processor,dino,runtime=core.base.load_components();runtime['unnorm_key']=core.base.resolve_unnorm_key(model,'libero_spatial')
 ep26=int(runtime['e3_payload'].get('epoch',-1))
 if ep26!=26:raise RuntimeError(f'Expected frozen E3 epoch 26, got {ep26}')
 device=torch.device('cuda:0');rows_out=[];replay_summary=[]
 for task_id,state_id in selected_groups:
  path=outdir/f'task{task_id}_state{state_id}.json'
  if a.resume and path.exists():
   saved=json.load(open(path))
   if saved.get('source_manifest_sha256')==json.load(open(P1/'configuration.json'))['dataset_manifest_sha256'] and saved.get('status')=='complete':
    rows_out.extend(saved['token_error_rows']);replay_summary.append(saved['trajectory_summary']);continue
  items=sorted(groups[(task_id,state_id)],key=lambda x:int(x[1]['step']))
  stepmap={int(r['step']):i for i,r in items};n=len(items)
  if any(s!=j for j,s in enumerate(stepmap)):raise RuntimeError('Source replay requires contiguous step indices')
  if a.smoke:
   targets=np.asarray([min(2,n-1)],np.int64);items=items[:3];n=len(items);stepmap={int(r['step']):i for i,r in items}
  else:targets=np.unique(np.linspace(1,max(1,n-1),6).round().astype(np.int64))
  target_info={};needed_source={}
  for t in targets:
   idx,r=items[int(t)]
   with np.load(r['diagnostic_path'],allow_pickle=False) as z:
    src=np.asarray(z['source_steps'],np.int32);reuse=np.asarray(z['reuse_mask'],bool);sem=np.asarray(z['semantic_fg'],bool);grip=np.asarray(z['gripper_mask'],bool)
   if src.shape!=(256,) or reuse.shape!=(256,):raise RuntimeError(f'Bad target arrays at {r["sample_id"]}')
   toks=np.flatnonzero(reuse&(src<int(t)))
   target_info[int(t)]={'manifest_index':idx,'row':r,'source_steps':src,'tokens':toks,'semantic_fg':sem,'gripper':grip}
   for p in toks:needed_source.setdefault(int(src[p]),set()).add(int(p))
  needed_fresh_steps=set(needed_source)|set(target_info)
  task,_,env=core.make_env_and_task(task_id);env.close();description=task.language
  prompt=f'In: What action should the robot take to {description.lower()}?\nOut:'
  dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True)
  rolling=None;layout=None;tracked_source=np.full(256,-1,np.int32);hybrid_source_rows={};fresh_source_rows={};token_rows=[]
  action_exact=0;action_count=0;source_map_exact=0;source_map_count=0;prefill_time=[]
  start=time.time()
  for step in range(n):
   mi,r=items[step]
   with np.load(r['diagnostic_path'],allow_pickle=False) as z:
    rgb=np.asarray(z['policy_input_rgb'],np.uint8);mask=np.asarray(z['fresh_mask'],bool);logged_src=np.asarray(z['source_steps'],np.int32)
    logged_actions=np.asarray(z['action_token_ids'],np.int64)
   if hashlib.sha256(rgb.tobytes()).hexdigest()!=r['rgb_sha256']:raise RuntimeError(f'RGB integrity mismatch: {r["sample_id"]}')
   if rolling is None:
    pred,lat,_=_policy_call(model,processor,rgb,prompt,device,runtime['unnorm_key'],None,monitor=False)
    rolling=clone_prefill_cache(pred['cache']);layout=dict(pred['layout']);tracked_source[:]=step
   else:
    manager=AdaptiveRollingKVSkip(model,rolling,layout,capture_attention=False);manager.set_mask(mask)
    pred,lat,_=_policy_call(model,processor,rgb,prompt,device,runtime['unnorm_key'],manager,monitor=False)
    manager.validate(pred['cache']);rolling=pred['cache'];tracked_source[mask]=step
   prefill_time.append(float(lat))
   if not np.array_equal(tracked_source,logged_src):raise RuntimeError(f'Source-step replay mismatch at {r["sample_id"]}; source histories are not equivalent')
   source_map_exact+=1;source_map_count+=1
   aa=np.asarray(pred['action_token_ids'],np.int64).reshape(-1)
   action_exact+=int(np.array_equal(aa,logged_actions.reshape(-1)));action_count+=1
   if step not in needed_fresh_steps:continue
   if step in target_info:
    fresh_tokens=np.unique(np.concatenate((np.asarray(sorted(needed_source.get(step,set())),np.int64),target_info[step]['tokens'])))
   else:fresh_tokens=np.asarray(sorted(needed_source.get(step,set())),np.int64)
   if len(fresh_tokens)==0:continue
   # Save hybrid source rows at actual recomputation step for needed (step,token).
   source_tokens=np.asarray(sorted(needed_source.get(step,set())),np.int64)
   if len(source_tokens):
    hy=extract_rows(pred['cache'],layout['visual'][0],source_tokens)
    for j,p in enumerate(source_tokens):hybrid_source_rows[(step,int(p))]={k:[layer[:,j,:].copy() for layer in vv] for k,vv in hy.items()}
   fresh,_,_=_policy_call(model,processor,rgb,prompt,device,runtime['unnorm_key'],None,monitor=False)
   fr=extract_rows(fresh['cache'],layout['visual'][0],fresh_tokens)
   for j,p in enumerate(fresh_tokens):fresh_source_rows[(step,int(p))]={k:[layer[:,j,:].copy() for layer in vv] for k,vv in fr.items()}
   if step in target_info:
    target=target_info[step];curr_tokens=target['tokens']
    # Verify retained source values inside the live selective output.
    curr_hybrid=extract_rows(pred['cache'],layout['visual'][0],curr_tokens)
    sample_token_rows=[]
    for j,p in enumerate(curr_tokens):
     s=int(target['source_steps'][p]);key=(s,int(p))
     if key not in hybrid_source_rows or key not in fresh_source_rows or (step,int(p)) not in fresh_source_rows:
      raise RuntimeError(f'Missing source/current K/V reference for step={step}, token={p}, source={s}')
     feat_sim={}
     for name,arr in feature_arrays.items():feat_sim[name]=float(cosine(arr[target['manifest_index'],p],arr[items[s][0],p]))
     vals={'task_id':task_id,'state_id':state_id,'target_step':step,'source_step':s,'source_age':step-s,'token':int(p),
       'semantic_fg':bool(target['semantic_fg'][p]),'gripper':bool(target['gripper'][p]),'is_reused':True,**{f'cosine_{k}':v for k,v in feat_sim.items()}}
     for kind in ('K','V'):
      hsrc=hybrid_source_rows[key][kind];fsrc=fresh_source_rows[key][kind];fcur=fresh_source_rows[(step,int(p))][kind]
      hnow=[curr_hybrid[kind][li][:,j,:] for li in range(len(hsrc))]
      if any(not np.array_equal(hnow[li],hsrc[li]) for li in range(len(hsrc))):raise RuntimeError(f'Reused {kind} source row mutated at step={step}, token={p}, layer-series {li}')
      ctx=[];tmp=[];tot=[]
      for li in range(len(hsrc)):
       ctx.append(summarize_delta(hsrc[li],fsrc[li]));tmp.append(summarize_delta(fsrc[li],fcur[li]));tot.append(summarize_delta(hsrc[li],fcur[li]))
       if np.max(np.abs((hsrc[li]-fcur[li])-(hsrc[li]-fsrc[li])-(fsrc[li]-fcur[li])))>1e-5:raise RuntimeError('K/V error decomposition identity failed')
      for term,vals0 in [('context',ctx),('temporal',tmp),('total',tot)]:
       vals[f'{kind}_{term}_mean_abs']=float(np.mean([x['mean_abs'] for x in vals0]));vals[f'{kind}_{term}_p95_layer_mean_abs']=float(np.quantile([x['mean_abs'] for x in vals0],.95))
       vals[f'{kind}_{term}_max_abs']=float(np.max([x['max_abs'] for x in vals0]));vals[f'{kind}_{term}_rel_l2_mean']=float(np.mean([x['rel_l2'] for x in vals0]))
      vals[f'{kind}_context_mean_abs_by_layer']=json.dumps([x['mean_abs'] for x in ctx]);vals[f'{kind}_temporal_mean_abs_by_layer']=json.dumps([x['mean_abs'] for x in tmp]);vals[f'{kind}_total_mean_abs_by_layer']=json.dumps([x['mean_abs'] for x in tot])
     sample_token_rows.append(vals)
    token_rows.extend(sample_token_rows)
  # Require sample target source links are exactly recreated from the rollout logs.
  if source_map_count!=n:raise RuntimeError('Incomplete historical source-map replay')
  ts={'task_id':task_id,'state_id':state_id,'frames_replayed':n,'target_frames':len(targets),'reuse_token_pairs':len(token_rows),
   'action_token_exact_frames':action_exact,'action_token_frames':action_count,'action_token_exact_fraction':action_exact/max(1,action_count),
   'source_map_exact_frames':source_map_exact,'source_map_frames':source_map_count,'source_map_exact_fraction':source_map_exact/max(1,source_map_count),
   'selective_prefill_mean_ms':float(np.mean(prefill_time)),'selective_prefill_p95_ms':float(np.quantile(prefill_time,.95)),'runtime_seconds':time.time()-start}
  atomic_json(path,{'status':'complete','source_manifest_sha256':json.load(open(P1/'configuration.json'))['dataset_manifest_sha256'],'trajectory_summary':ts,'token_error_rows':token_rows})
  rows_out.extend(token_rows);replay_summary.append(ts)
  atomic_json(OUT/'RUN_STATUS.json',{'status':'running','stage':'source_aligned_kv_error_replay','completed_trajectories':len(replay_summary),'target_trajectories':len(selected_groups),'last_completed':ts,'resume_command':f'python {HERE} --resume'})
  print(f'P2 replay task{task_id}/state{state_id}: {n} steps, targets={len(targets)}, source-map exact={source_map_exact}/{source_map_count}, actions exact={action_exact}/{action_count}',flush=True)
 if not a.smoke:
  write_csv(OUT/'source_aligned_kv_token_errors.csv',rows_out)
  write_csv(OUT/'kv_replay_trajectory_summary.csv',replay_summary)
  atomic_json(OUT/'kv_replay_validation.json',{'status':'complete','trajectories':len(replay_summary),'target_observations':sum(x['target_frames'] for x in replay_summary),'token_source_pairs':len(rows_out),
   'source_map_exact_total':sum(x['source_map_exact_frames'] for x in replay_summary),'source_map_frames_total':sum(x['source_map_frames'] for x in replay_summary),
   'action_token_exact_total':sum(x['action_token_exact_frames'] for x in replay_summary),'action_token_frames_total':sum(x['action_token_frames'] for x in replay_summary),
   'feature_cache_path':str(FEAT),'feature_cache_manifest_sha256':sha(FEAT/'manifest.json'),'large_feature_cache_sha256':json.load(open(FEAT/'manifest.json'))['sha256'],
   'limitations':'Replay is from exact saved RGB and exact logged fresh masks, not the original runtime K/V tensors. Exact source-step equality verifies the temporal source map; action outputs are recorded as a separate replay-fidelity diagnostic.'})
  atomic_json(OUT/'RUN_STATUS.json',{'status':'kv_replay_complete','stage':'source_aligned_kv_error_replay','trajectories':len(replay_summary),'target_observations':sum(x['target_frames'] for x in replay_summary),'token_pairs':len(rows_out),'resume_command':f'python {HERE} --resume'})
if __name__=='__main__':main()
