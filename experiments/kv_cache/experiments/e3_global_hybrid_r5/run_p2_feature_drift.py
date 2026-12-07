#!/usr/bin/env python3
"""Resumeable native-feature extraction and source-aligned P2 drift analysis.

Uses only saved policy RGB observations. A single normal fused OpenVLA vision
forward supplies DINO and SigLIP features; no policy rollout or training runs.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve(); ROOT=HERE.parents[4]
# Keep direct invocations and crash-resume independent of the caller's cwd.
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
OUT=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse'
P1=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P1_temporal_model_comparison'
CACHE=Path('/opt/openvla/cache/datasets/semantic_temporal_kv_optimization/p2_native_features')
FEATURES={'block23':1024,'e3_block24':1024,'siglip':1152,'fused':2176,'projected':4096}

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
 rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if not rows:return
 tmp=path.with_suffix('.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def cosine(a,b):
 a=np.asarray(a,dtype=np.float32);b=np.asarray(b,dtype=np.float32)
 a=a/(np.linalg.norm(a,axis=-1,keepdims=True)+1e-12);b=b/(np.linalg.norm(b,axis=-1,keepdims=True)+1e-12)
 return np.sum(a*b,axis=-1)
def main():
 global OUT,CACHE
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--analyze-only',action='store_true');ap.add_argument('--resume',action='store_true');a=ap.parse_args()
 OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
 manifest=json.load(open(P1/'observation_manifest.json'))['rows']
 if a.smoke: manifest=manifest[:2]
 n=len(manifest);mh=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 sig={'manifest_sha256':mh,'openvla_revision':'962318cec55ac10993ff0f5f43eda9a270b4c873','feature_dtype':'float16','feature_names':FEATURES,
      'spatial_shape':[256],'single_normal_fused_forward':True,'e3_checkpoint_sha256':'7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4'}
 if a.smoke:CACHE=CACHE/'smoke';OUT=OUT/'smoke';CACHE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
 meta_path=CACHE/'manifest.json';done_path=CACHE/'done.npy';arrays={}
 if not a.analyze_only:
  if meta_path.exists() and json.load(open(meta_path)).get('signature')!=sig:raise RuntimeError('P2 feature cache signature mismatch; refusing reuse')
  atomic_json(meta_path,{'status':'running','signature':sig,'shapes':{k:[n,256,d] for k,d in FEATURES.items()}})
  for name,d in FEATURES.items():
   p=CACHE/f'{name}_fp16.npy'
   if not p.exists():
    x=np.lib.format.open_memmap(p,mode='w+',dtype=np.float16,shape=(n,256,d));x[:]=0;x.flush();del x
   arrays[name]=np.load(p,mmap_mode='r+',allow_pickle=False)
  if not done_path.exists():
   q=np.lib.format.open_memmap(done_path,mode='w+',dtype=np.uint8,shape=(n,));q[:]=0;q.flush();del q
  done=np.load(done_path,mmap_mode='r+',allow_pickle=False)
  from PIL import Image
  from experiments.kv_cache.experiments.trackb_talk2dino_native import run_libero_e2 as native
  from experiments.kv_cache.experiments.trackb_talk2dino_native.model import TimmTalk2DINOHook
  model,processor,vision,dino,geometry,meta=native.openvla_model(__import__('torch').device('cpu'))
  if meta.get('resolved_revision')!=sig['openvla_revision']:raise RuntimeError(f'OpenVLA revision mismatch: {meta.get("resolved_revision")}')
  import torch
  device=torch.device('cuda:0');vision.to(device).eval();model.projector.to(device).eval()
  for p in vision.parameters():p.requires_grad_(False)
  for p in model.projector.parameters():p.requires_grad_(False)
  ck=torch.load('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt',map_location='cpu',weights_only=False)
  if int(ck.get('epoch',-1))!=26:raise RuntimeError('P2 requires frozen original E3 epoch 26')
  block=__import__('copy').deepcopy(dino.blocks[23]).float().to(device).eval();block.load_state_dict(ck['block'],strict=True)
  norm=__import__('copy').deepcopy(dino.norm).float().to(device).eval()
  for p in list(block.parameters())+list(norm.parameters()):p.requires_grad_(False)
  try:
   from experiments.kv_cache.experiments.trackb_talk2dino_native.model import TimmTalk2DINOHook
   order=np.flatnonzero(np.asarray(done)==0);t0=time.time()
   for j,idx in enumerate(order):
    rec=manifest[int(idx)]
    with np.load(rec['diagnostic_path'],allow_pickle=False) as z:rgb=np.asarray(z['policy_input_rgb'],np.uint8)
    if hashlib.sha256(rgb.tobytes()).hexdigest()!=rec['rgb_sha256']:raise RuntimeError(f'RGB hash mismatch: {rec["sample_id"]}')
    pixels=processor.image_processor(images=[Image.fromarray(rgb)],return_tensors='pt')['pixel_values'].to(device=device,dtype=next(dino.parameters()).dtype)
    if tuple(pixels.shape)!=(1,6,224,224):raise RuntimeError(f'Expected policy pixels [1,6,224,224], got {tuple(pixels.shape)}')
    sig_box={}
    def capture_siglip(_m,_i,o):sig_box['x']=o[0] if isinstance(o,(tuple,list)) else o
    h=vision.fused_featurizer.register_forward_hook(capture_siglip)
    try:
     with torch.inference_mode(),TimmTalk2DINOHook(dino) as tap:
      fused=vision(pixels)
      cap=tap.build_from_captured(pixels[:,:3])
    finally:h.remove()
    if tap.module_calls!=1 or tap.block_calls!=[1]*24:raise RuntimeError('Native DINO was not executed exactly once through all 24 blocks')
    b23=cap['block23_tokens'].float(); e3=norm(block(b23))[:,5:,:]
    siglip=sig_box['x']
    proj=model.projector(fused)
    got={'block23':cap['block23_norm'],'e3_block24':e3,'siglip':siglip,'fused':fused,'projected':proj}
    for name,x in got.items():
     if tuple(x.shape)!=(1,256,FEATURES[name]) or not torch.isfinite(x).all():raise RuntimeError(f'{name} malformed: {tuple(x.shape)}')
     arrays[name][int(idx)]=x[0].detach().to(torch.float16).cpu().numpy()
    for x in arrays.values():x.flush()
    done[int(idx)]=1;done.flush()
    if (j+1)%50==0 or j+1==len(order):
     atomic_json(OUT/'RUN_STATUS.json',{'status':'running','stage':'native_feature_extraction','completed':int(np.asarray(done).sum()),'target':n,'manifest_sha256':mh,'elapsed_seconds':time.time()-t0,'resume_command':f'python {HERE} --resume'})
     print(f'P2 features {int(np.asarray(done).sum())}/{n}',flush=True)
  finally:
   if model is not None:del model
  if int(np.asarray(done).sum())!=n:raise RuntimeError('P2 feature extraction incomplete')
  atomic_json(meta_path,{'status':'complete','signature':sig,'shapes':{k:list(v.shape) for k,v in arrays.items()},'sha256':{k:sha(CACHE/f'{k}_fp16.npy') for k in FEATURES}})
 else:
  meta=json.load(open(meta_path))
  if meta.get('signature')!=sig or meta.get('status')!='complete':raise RuntimeError('No matching complete P2 feature cache')
  arrays={k:np.load(CACHE/f'{k}_fp16.npy',mmap_mode='r',allow_pickle=False) for k in FEATURES}
 score=np.load('/opt/openvla/cache/datasets/semantic_temporal_kv_optimization/p1_fp32/scores_fp32.npy',mmap_mode='r',allow_pickle=False)
 # Source step identity is per trajectory and token, not the previous RGB frame.
 bytraj={}
 for i,r in enumerate(manifest):bytraj.setdefault((r['source_arm'],int(r['task_id']),int(r['state_id'])),{})[int(r['step'])]=i
 drift_rows=[];sweep_rows=[];thresholds=(.90,.95,.97,.98,.99,.995)
 for key,stepmap in bytraj.items():
  for step,i in sorted(stepmap.items()):
   rec=manifest[i]
   with np.load(rec['diagnostic_path'],allow_pickle=False) as z:
    src=np.asarray(z['source_steps'],np.int32);sem=np.asarray(z['semantic_fg'],bool);grip=np.asarray(z['gripper_mask'],bool);streak_before=np.asarray(z['bg_streak_before'],np.int16)
   if src.shape!=(256,) or np.any(src<0) or np.any(src>step):raise RuntimeError(f'Invalid source steps at {rec["sample_id"]}')
   source_idx=np.asarray([stepmap[int(x)] for x in src],np.int64)
   age=step-src
   for name,arr in arrays.items():
    cur=np.asarray(arr[i],np.float32);old=np.asarray(arr[source_idx,np.arange(256)],np.float32)
    sim=cosine(cur,old);rel_l2=np.linalg.norm(cur-old,axis=1)/(np.linalg.norm(old,axis=1)+1e-8)
    drift_rows.append({'source_arm':key[0],'task_id':key[1],'state_id':key[2],'step':step,'feature_space':name,
      'source_age_mean':float(age.mean()),'source_age_p95':float(np.quantile(age,.95)),'source_age_max':int(age.max()),
      'cosine_mean':float(sim.mean()),'cosine_median':float(np.median(sim)),'cosine_p05':float(np.quantile(sim,.05)),
      'relative_l2_mean':float(rel_l2.mean()),'relative_l2_p95':float(np.quantile(rel_l2,.95))})
    if key[0].startswith('A_'):
     # One trajectory replay per candidate threshold, with exact saved semantic
     # and gripper masks; source features advance only when a token is selected.
     fresh0=sem|grip
     for tau in thresholds:
      # simulate at this step using *recorded* source identity; full recurrent
      # policy replay and K/V-error validity are established by the later gate.
      eligible=~fresh0;unsafe=eligible&(sim<float(tau))
      sweep_rows.append({'source_arm':key[0],'task_id':key[1],'state_id':key[2],'step':step,'feature_space':name,
        'similarity_threshold':tau,'eligible_bg_tokens':int(eligible.sum()),'temporally_unsafe_tokens':int(unsafe.sum()),
        'unsafe_fraction_of_bg':float(unsafe.sum()/max(1,eligible.sum())),'semantic_fg_tokens':int(sem.sum()),
        'gripper_tokens':int((grip&~sem).sum()),'source_age_mean':float(age.mean())})
 if not drift_rows:raise RuntimeError('No P2 feature drift rows')
 # The gate is not selected from drift alone; K/V error correlations are a
 # mandatory next substage and stay explicitly unavailable at this point.
 write_csv(OUT/'source_aligned_feature_drift.csv',drift_rows);write_csv(OUT/'one_step_gate_diagnostic.csv',sweep_rows)
 atomic_json(OUT/'feature_space_comparison.json',{'status':'feature_drift_measured_kv_error_unmeasured','candidate_spaces':list(FEATURES),'source':'all source_steps from saved original-E3 A arm; same 256 positions','threshold_grid':list(thresholds),
  'limitation':'Gate threshold selection is not valid until source-aligned K/V error is collected. One-step diagnostic does not update source histories and is not reported as actual policy reuse.',
  'feature_cache':str(CACHE),'feature_cache_manifest_sha256':sha(CACHE/'manifest.json') if (CACHE/'manifest.json').exists() else None})
 atomic_json(OUT/'RUN_STATUS.json',{'status':'feature_drift_complete_kv_error_pending','stage':'P2_source_aligned_feature_drift','frames':n,'trajectories':len(bytraj),'drift_rows':len(drift_rows),'resume_command':f'python {HERE} --analyze-only'})
 print(f'P2 drift complete: {len(drift_rows)} rows; K/V error correlation still pending',flush=True)
if __name__=='__main__':main()
