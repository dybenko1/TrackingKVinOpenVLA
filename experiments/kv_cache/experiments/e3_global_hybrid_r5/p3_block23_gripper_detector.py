#!/usr/bin/env python3
"""Extract exact-policy OpenVLA block-23 features and train the P3 keypoint head.

No simulator labels enter the learned visual features. The label and split
caches are reused from the validated detector dataset; only input features are
regenerated because its older 261-token feature cache used 128px source images
without the policy's final rotation/crop geometry.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,random,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE=Path(__file__).resolve();ROOT=HERE.parents[4]
CACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded')
DATA=CACHE/'gripper_keypoint_v1'
FEATURES=Path('/opt/openvla/cache/datasets/semantic_temporal_kv_optimization/p3_block23_detector')
OUT=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector'
BASE_FEATURE=CACHE/'block23_fp16.npy'
BASE_RECORDS=CACHE/'records.json'
E3_FEATURE=DATA/'e3_block24_fp16.npy'
RECORDS=DATA/'records.json'
OPENVLA_REV='962318cec55ac10993ff0f5f43eda9a270b4c873'
BASE_FEATURE_SHA='241780ae917abdf565f8cf4a0e51a88e1c9f1467a96bac28c11e4fd994d2fa8c'
E3_FEATURE_SHA='c15fce2ba2bd56eae28e7d49add09923cc7ad950b26a8fbb1e01f6866dd0ddd5'
SEED=7;EPOCHS=30;BATCH=32;LR=3e-4;PATIENCE=6
CKPT=Path('/opt/openvla/cache/datasets/semantic_temporal_kv_optimization/p3_block23_detector/checkpoints')

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<22),b''):h.update(b)
 return h.hexdigest()
def atomic_json(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
 with tmp.open('w') as f:json.dump(obj,f,indent=2,sort_keys=True,default=str);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def atomic_np_save(path,arr):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.npy.tmp')
 with tmp.open('wb') as f:np.save(f,arr,allow_pickle=False);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def atomic_torch_save(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
 with tmp.open('wb') as f:torch.save(obj,f);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def read_meta():
 recs=json.load(open(RECORDS));base=json.load(open(BASE_RECORDS));
 source_sig=json.load(open(CACHE/'cache_signature.json'))
 if (source_sig.get('feature_definition')!='openvla-revision-962318cec55ac10993ff0f5f43eda9a270b4c873-block23-raw-261x1024-fp16' or
     source_sig.get('row_count')!=len(base)):
  raise RuntimeError('Existing block23 feature cache provenance/revision is not the expected OpenVLA cache')
 def key(r):return (r['task_id'],r['demo'],int(r['frame_index']))
 idx={}
 for i,r in enumerate(base):
  k=key(r)
  if k in idx:raise RuntimeError(f'Duplicate source feature row identity: {k}')
  idx[k]=i
 joined=[]
 for i,r in enumerate(recs):
  k=key(r)
  if k not in idx:raise RuntimeError(f'No native block23 cache row for detector sample {r["uid"]}')
  j=idx[k];s=base[j]
  for field in ('simulator_state_index','hdf5_sha256'):
   if str(s.get(field))!=str(r.get(field)):raise RuntimeError(f'{field} mismatch for {r["uid"]}: {s.get(field)} != {r.get(field)}')
  joined.append(j)
 if len(joined)!=len(recs) or len(set(joined))!=len(joined):raise RuntimeError('Detector feature join is not one-to-one')
 sig=json.load(open(DATA/'dataset_signature.json'))
 done=np.load(DATA/'label_done_u8.npy',mmap_mode='r',allow_pickle=False)
 valid=np.load(DATA/'label_valid_u8.npy',mmap_mode='r',allow_pickle=False)
 rgb=np.load(DATA/'policy_rgb_u8.npy',mmap_mode='r',allow_pickle=False)
 coords=np.load(DATA/'policy_xy_f32.npy',mmap_mode='r',allow_pickle=False)
 if not np.all(done==1) or rgb.shape!=(len(recs),224,224,3) or coords.shape!=(len(recs),2) or valid.shape!=(len(recs),):
  raise RuntimeError('Saved P3 RGB/label arrays are incomplete or have incorrect shapes')
 train=np.arange(*sig_indices(sig,'train'));dev=np.arange(*sig_indices(sig,'development'));held=np.arange(*sig_indices(sig,'heldout'))
 if len(train)!=5000 or len(dev)!=1152 or len(held)!=768:raise RuntimeError('Detector split counts differ from frozen original split')
 trd={(recs[i]['task_id'],recs[i]['demo']) for i in train}
 dvd={(recs[i]['task_id'],recs[i]['demo']) for i in dev};hod={(recs[i]['task_id'],recs[i]['demo']) for i in held}
 if trd&dvd or trd&hod or dvd&hod:raise RuntimeError('Train/development/heldout demonstrations overlap')
 payload={'records':recs,'source_records':base,'row_map':np.asarray(joined,np.int64),'signature':sig,
  'rgb':rgb,'coords':coords,'valid':np.asarray(valid,dtype=bool),'split_indices':{'train':train,'development':dev,'heldout':held}}
 return payload
def sig_indices(sig,name):
 # Existing detector manifest defines the immutable row partitions.
 m=json.load(open(OUT.parent/'../trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/detector_dataset_manifest.json'))
 return m['split_indices'][name]
def preflight():
 OUT.mkdir(parents=True,exist_ok=True)
 d=read_meta();cache_validation=json.load(open(ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/feature_cache_validation.json'))
 det_manifest=json.load(open(ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/detector_manifest.json'))
 if cache_validation.get('status')!='passed' or cache_validation.get('features_sha256')!=E3_FEATURE_SHA:
  raise RuntimeError('Original E3 detector feature cache has no matching completed validation')
 if det_manifest.get('parameters')!=264705 or sha(Path(det_manifest['checkpoint_path']))!=det_manifest['sha256']:
  raise RuntimeError('Frozen original detector checkpoint identity/parameter count mismatch')
 valid=d['valid'];ranges=d['split_indices'];counts={k:int(np.sum(valid[ix])) for k,ix in ranges.items()}
 if counts!={'train':4891,'development':1126,'heldout':752}:
  raise RuntimeError(f'Frozen valid keypoint counts changed: {counts}')
 result={'status':'passed','detector_rows':len(d['records']),'one_to_one_source_feature_identity_join':True,
  'source_feature_rows':len(d['source_records']),'unique_joined_source_rows':int(len(set(d['row_map']))),
  'row_map_sha256':hashlib.sha256(d['row_map'].tobytes()).hexdigest(),'identity_fields':['task_id','demo','frame_index','simulator_state_index','hdf5_sha256'],
  'openvla_revision':OPENVLA_REV,'legacy_block23_cache_definition':json.load(open(CACHE/'cache_signature.json'))['feature_definition'],
  'legacy_block23_cache_reused_for_values':False,'policy_rgb_shape':[224,224,3],
  'policy_rgb_preprocessing':'saved policy-input RGB, 180-degree LIBERO orientation, resize and 0.9-area center crop; passed through the exact OpenVLA image processor',
  'legacy_cache_geometry_issue':'existing block23 cache was extracted from 128x128 source images; it does not carry the final policy rotation/crop and is not spatially compatible with the detector target grid',
  'split_rows':{k:int(len(v)) for k,v in ranges.items()},'valid_keypoints':counts,'demo_disjoint':True,
  'original_detector_checkpoint_sha256':det_manifest['sha256'],'original_e3_block24_feature_cache_sha256':E3_FEATURE_SHA,
  'training_head_parameters':264705,'trainable_components':['gripper keypoint head only'],'checkpoint_and_policy_weights_frozen':True}
 atomic_json(OUT/'dataset_identity_validation.json',result)
 atomic_json(OUT/'training_configuration.json',{'seed':SEED,'max_epochs':EPOCHS,'minimum_epochs':12,'patience':PATIENCE,
  'physical_batch_size':BATCH,'optimizer':'AdamW','learning_rate':LR,'weight_decay':.01,'gradient_clip_norm':1.0,
  'head':'existing GripperKeypointHead: LayerNorm(1024)->Linear(1024,256)->GELU->Linear(256,1)',
  'feature':'native OpenVLA DINO block23 output, raw 256x1024 patch vectors; no final norm, blocks frozen',
  'target':'the exact previous MuJoCo gripper0_grip_site 2D coordinates and soft spatial target',
  'split':'same saved 5000/1152/768 detector rows, demo-disjoint; 4891/1126/752 valid labels',
  'early_stopping':'same original selection by development mean center error, patience 6 after epoch 12',
  'comparability_gate':'heldout block23 within-one-patch accuracy >= original minus 3pp; detection rate >= original minus 5pp; median error <= original +2px; P95 <= original +5px; detector confidence calibrated on development only'})
 atomic_json(OUT/'RUN_STATUS.json',{'status':'preflight_passed','stage':'block23_detector_preflight','rows':len(d['records']),'updated_unix':time.time()})
 print(json.dumps(result,indent=2))

def extract(smoke=False):
 OUT.mkdir(parents=True,exist_ok=True);FEATURES.mkdir(parents=True,exist_ok=True)
 d=read_meta();p3=FEATURES/'policy_block23_fp16.npy';donep=FEATURES/'done_u8.npy';map_path=FEATURES/'source_row_map.npy'
 if map_path.exists():
  if not np.array_equal(np.load(map_path,allow_pickle=False),d['row_map']):
   raise RuntimeError('Existing P3 source-row map differs; refusing overwrite')
 else:atomic_np_save(map_path,d['row_map'])
 if smoke:
  sys.path.insert(0,str(ROOT))
  from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
  model,processor,dino,runtime=core.base.load_components()
  if runtime['meta'].get('resolved_revision')!=OPENVLA_REV:raise RuntimeError('OpenVLA revision mismatch during P3 extraction smoke')
  box={};h=dino.blocks[22].register_forward_hook(lambda _m,_i,o:box.update(x=(o[0] if isinstance(o,(tuple,list)) else o)[:,5:,:].detach()))
  try:
   ids=[0,2500,6919];xrgb=np.asarray(d['rgb'][ids]);pil=[Image.fromarray(v,mode='RGB') for v in xrgb]
   px=processor.image_processor(images=pil,return_tensors='pt')['pixel_values'][:,:3].to(device='cuda:0',dtype=next(dino.parameters()).dtype)
   with torch.inference_mode():dino(px)
  finally:h.remove()
  x=box.get('x')
  if x is None or tuple(x.shape)!=(3,256,1024) or not torch.isfinite(x).all():raise RuntimeError('P3 feature extraction smoke failed native block23 patch shape/finite gate')
  atomic_json(OUT/'feature_extraction_smoke.json',{'status':'passed','sample_rows':ids,'feature_shape':list(x.shape),'finite':True,
   'captured_after_block_index':22,'patches_excluded_special_tokens':'[:,5:261]','saved_policy_rgb_224':True,'full_cache_mutated':False})
  print(json.dumps({'status':'passed','smoke_shape':list(x.shape)}));return
 expected={'status':'in_progress','source_revision':OPENVLA_REV,'source_feature_definition':'raw output of DINO transformer block 23 (index 22), before block24/final norm; spatial sequence positions 5:261',
  'input':'saved exact 224x224 OpenVLA policy RGB; same processor.image_processor and first three pixel channels as normal OpenVLA; actual model forward geometry',
  'detector_dataset_signature':d['signature'],'detector_records_sha256':sha(RECORDS),'base_records_sha256':sha(BASE_RECORDS),
  'base_legacy_feature_cache_sha256':BASE_FEATURE_SHA,'legacy_cache_used_for_values':False,
  'reason_legacy_cache_incompatible':'legacy cache inputs are 128x128 source images without final policy RGB 180-degree rotation and center crop; sample RGB pixel MAE after exact policy transform was 0.615/255, so cached spatial features were regenerated',
  'expected_shape':[len(d['records']),256,1024],'dtype':'float16'}
 manifest_path=FEATURES/'feature_manifest.json';done=None;mm=None
 if p3.exists() and donep.exists() and manifest_path.exists():
  old=json.load(open(manifest_path))
  if any(old.get(k)!=v for k,v in expected.items() if k!='status'):raise RuntimeError('Existing P3 feature cache fingerprint differs; refusing overwrite')
  mm=np.load(p3,mmap_mode='r+',allow_pickle=False);done=np.load(donep,mmap_mode='r+',allow_pickle=False)
 else:
  if p3.exists() or donep.exists():raise RuntimeError('Partial feature artifacts exist without manifest; inspect instead of overwriting')
  mm=np.lib.format.open_memmap(p3,mode='w+',dtype=np.float16,shape=(len(d['records']),256,1024));mm[:]=0;mm.flush()
  done=np.lib.format.open_memmap(donep,mode='w+',dtype=np.uint8,shape=(len(d['records']),));done[:]=0;done.flush()
  atomic_json(manifest_path,expected)
 if mm.shape!=(len(d['records']),256,1024) or done.shape!=(len(d['records']),):raise RuntimeError('P3 feature cache shape mismatch')
 if int(done.sum())==len(done):
  atomic_json(manifest_path,{**expected,'status':'complete','feature_sha256':sha(p3),'complete_rows':len(done)})
  atomic_json(OUT/'feature_cache_validation.json',{'status':'passed','cache_reused':True,'complete_rows':len(done),'feature_sha256':sha(p3)})
  return
 sys.path.insert(0,str(ROOT))
 from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
 model,processor,dino,runtime=core.base.load_components()
 if runtime['meta'].get('resolved_revision')!=OPENVLA_REV:raise RuntimeError('OpenVLA revision mismatch for P3 feature extraction')
 dino.eval()
 if len(dino.blocks)!=24 or dino.embed_dim!=1024:raise RuntimeError('Expected frozen DINOv2 ViT-L/14-reg4')
 for p in dino.parameters():p.requires_grad_(False)
 device=torch.device('cuda:0');dtype=next(dino.parameters()).dtype;batch=4;box={}
 def hook(_m,_i,o):
  if isinstance(o,(tuple,list)):o=o[0]
  box['x']=o[:,5:,:].detach()
 h=dino.blocks[22].register_forward_hook(hook);start=time.time();images=d['rgb']
 try:
  for s in range(0,len(images),batch):
   rows=[i for i in range(s,min(s+batch,len(images))) if not done[i]]
   if not rows:continue
   pil=[Image.fromarray(np.asarray(images[i]),mode='RGB') for i in rows]
   px=processor.image_processor(images=pil,return_tensors='pt')['pixel_values'][:,:3].to(device=device,dtype=dtype);box.clear()
   with torch.inference_mode():dino(px)
   x=box.get('x')
   if x is None or tuple(x.shape)!=(len(rows),256,1024):raise RuntimeError(f'Native block23 feature mismatch: {None if x is None else tuple(x.shape)}')
   if not torch.isfinite(x).all():raise FloatingPointError('Nonfinite block23 feature')
   mm[rows]=x.float().cpu().numpy().astype(np.float16);mm.flush();done[rows]=1;done.flush()
   atomic_json(OUT/'RUN_STATUS.json',{'status':'running','stage':'block23_feature_extraction','complete_rows':int(done.sum()),'total_rows':len(done),'batch_size':batch,'elapsed_seconds':time.time()-start,'updated_unix':time.time()})
   print(f'[P3_FEATURE] {int(done.sum())}/{len(done)} rows',flush=True)
 finally:h.remove()
 if not np.all(done==1):raise RuntimeError(f'Incomplete block23 extraction: {int(done.sum())}/{len(done)}')
 meta={**expected,'status':'complete','feature_sha256':sha(p3),'complete_rows':len(done),'cache_path':str(p3),'source_row_map_sha256':sha(map_path),'extractor_source_commit':subprocess_commit(ROOT)}
 atomic_json(manifest_path,meta)
 atomic_json(OUT/'feature_cache_validation.json',{'status':'passed','cache_reused':False,'feature_shape':list(mm.shape),'dtype':str(mm.dtype),'feature_sha256':meta['feature_sha256'],
  'source_row_map_sha256':meta['source_row_map_sha256'],'one_dino_forward_per_batch':True,'block23_index':22,'patch_slice':'[:,5:261]','openvla_revision':OPENVLA_REV,
  'policy_rgb_geometry':'exact stored 224x224 policy RGB, processed by same OpenVLA processor as inference','legacy_cache_reused':False,'legacy_cache_incompatibility':expected['reason_legacy_cache_incompatible']})
 atomic_json(OUT/'RUN_STATUS.json',{'status':'complete','stage':'block23_feature_extraction','complete_rows':len(done),'total_rows':len(done),'updated_unix':time.time()})
 print(json.dumps({'status':'complete','features':str(p3),'sha256':meta['feature_sha256'],'rows':len(done)},indent=2))
def subprocess_commit(root):
 import subprocess
 r=subprocess.run(['git','-C',str(root),'rev-parse','HEAD'],capture_output=True,text=True)
 return r.stdout.strip() if r.returncode==0 else 'unavailable'
def train():
 OUT.mkdir(parents=True,exist_ok=True);meta=json.load(open(FEATURES/'feature_manifest.json'))
 if meta.get('status')!='complete':raise RuntimeError('Block23 features must be complete before training')
 p3=np.load(FEATURES/'policy_block23_fp16.npy',mmap_mode='r',allow_pickle=False)
 e3=np.load(E3_FEATURE,mmap_mode='r',allow_pickle=False)
 if sha(E3_FEATURE)!=E3_FEATURE_SHA:raise RuntimeError('Original detector E3-feature cache SHA mismatch')
 d=read_meta();n=len(d['records']);row_map=d['row_map']
 if p3.shape!=(n,256,1024) or e3.shape!=(n,256,1024):raise RuntimeError('P3 or original comparison feature cache has wrong geometry')
 if not np.array_equal(np.load(FEATURES/'source_row_map.npy',allow_pickle=False),row_map):raise RuntimeError('Source row map differs from frozen detector dataset')
 valid=d['valid'];splits={k:v[valid[v]] for k,v in d['split_indices'].items()}
 if len(splits['train'])<4800 or len(splits['development'])<1000 or len(splits['heldout'])<700:raise RuntimeError('Valid detector row counts differ from existing protocol')
 import csv
 sys.path.insert(0,str(ROOT))
 from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import GripperKeypointHead
 dev=splits['development'];held=splits['heldout'];tr=splits['train'];coords=d['coords'];device=torch.device('cuda:0')
 train_sha=hashlib.sha256(np.concatenate([tr,dev,held]).astype(np.int64).tobytes()).hexdigest()
 ckdir=CKPT;ckdir.mkdir(parents=True,exist_ok=True);latest=ckdir/'latest.pt';bestpath=ckdir/'best_dev.pt'
 torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED);torch.cuda.manual_seed_all(SEED)
 model=GripperKeypointHead().to(device);opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
 # A disposable single-update integrity probe. Restore all RNG streams before
 # seeding the actual run so the smoke cannot alter its initial sequence.
 np_state=np.random.get_state();torch_state=torch.get_rng_state();cuda_state=torch.cuda.get_rng_state_all()
 try:
  torch.manual_seed(98765);torch.cuda.manual_seed_all(98765)
  probe_model=GripperKeypointHead().to(device);probe_opt=torch.optim.AdamW(probe_model.parameters(),lr=LR,weight_decay=.01)
  probe_x=torch.as_tensor(np.asarray(p3[tr[:min(BATCH,len(tr))]]),device=device,dtype=torch.float32)
  probe_y=torch.as_tensor(np.asarray(coords[tr[:min(BATCH,len(tr))]]),device=device,dtype=torch.float32)
  axis=torch.arange(16,device=device,dtype=torch.float32)*14+7;yy,xx=torch.meshgrid(axis,axis,indexing='ij');xy=probe_y[:,None,None,:]
  d2=((xx[None]-xy[...,0])/14)**2+((yy[None]-xy[...,1])/14)**2;probe_t=torch.softmax(-d2.reshape(-1,256)/2,dim=-1)
  probe_loss=-(probe_t*F.log_softmax(probe_model(probe_x).float(),dim=-1)).sum(-1).mean()
  if not torch.isfinite(probe_loss):raise FloatingPointError('P3 disposable smoke loss nonfinite')
  probe_loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(probe_model.parameters(),1.0));probe_opt.step()
  if not np.isfinite(gn) or not all(q.grad is not None and torch.isfinite(q.grad).all() for q in probe_model.parameters()):raise RuntimeError('P3 smoke gradient gate failed')
  atomic_json(OUT/'training_smoke_validation.json',{'status':'passed','physical_batch':int(len(probe_x)),'loss':float(probe_loss.detach().cpu()),
   'gradient_norm_before_clipping':gn,'finite_gradients':True,'optimizer_step_completed':True,'disposable_state_only':True})
  del probe_model,probe_opt,probe_x,probe_y,probe_t,probe_loss
 finally:
  np.random.set_state(np_state);torch.set_rng_state(torch_state);torch.cuda.set_rng_state_all(cuda_state)
 torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED);torch.cuda.manual_seed_all(SEED)
 history=[];start_epoch=0;best=float('inf');best_epoch=0;stale=0;best_state=None
 if latest.exists():
  old=torch.load(latest,map_location=device,weights_only=False)
  if old.get('fingerprint')!=meta['feature_sha256'] or old.get('train_indices_sha256')!=train_sha:raise RuntimeError('P3 resumable checkpoint fingerprint/split mismatch')
  model.load_state_dict(old['state_dict']);opt.load_state_dict(old['optimizer']);start_epoch=int(old['epoch']);history=old['history'];best=float(old['best']);best_epoch=int(old['best_epoch']);stale=int(old['stale'])
  if not all(k in old for k in ('epoch_rng_state','numpy_rng_state','torch_rng_state','cuda_rng_state_all','python_rng_state','best_state_dict')):
   raise RuntimeError('Existing P3 checkpoint lacks exact RNG states; refusing scientifically ambiguous resume')
  rng=np.random.default_rng();rng.bit_generator.state=old['epoch_rng_state']
  np.random.set_state(old['numpy_rng_state']);torch.set_rng_state(old['torch_rng_state'])
  torch.cuda.set_rng_state_all(old['cuda_rng_state_all']);random.setstate(old['python_rng_state'])
  best_state=old['best_state_dict']
 else:rng=np.random.default_rng(SEED)
 if latest.exists():
  if best_state is None:raise RuntimeError('P3 latest checkpoint is missing selected-best weights')
  if bestpath.exists():
   prior_best=torch.load(bestpath,map_location='cpu',weights_only=False)
   if prior_best.get('fingerprint')!=meta['feature_sha256'] or prior_best.get('train_indices_sha256')!=train_sha:
    raise RuntimeError('Existing P3 best checkpoint fingerprint/split mismatch')
   if int(prior_best.get('epoch',-1))!=best_epoch:
    atomic_torch_save(bestpath,{'state_dict':best_state,'epoch':best_epoch,'best_dev_mean_error_px':best,'history':history,
     'fingerprint':meta['feature_sha256'],'train_indices_sha256':train_sha,'architecture':'same original GripperKeypointHead, input native block23'})
  else:
   atomic_torch_save(bestpath,{'state_dict':best_state,'epoch':best_epoch,'best_dev_mean_error_px':best,'history':history,
    'fingerprint':meta['feature_sha256'],'train_indices_sha256':train_sha,'architecture':'same original GripperKeypointHead, input native block23'})
 elif bestpath.exists():
  prior_best=torch.load(bestpath,map_location='cpu',weights_only=False)
  if prior_best.get('fingerprint')!=meta['feature_sha256'] or prior_best.get('train_indices_sha256')!=train_sha:
   raise RuntimeError('Existing P3 best checkpoint fingerprint/split mismatch')
  raise RuntimeError('P3 best checkpoint exists without resumable latest state; refusing to restart or overwrite')
 def batch(ix,feature):
  # Both P3 feature tensors and detector targets are in the frozen detector
  # manifest order. row_map is provenance only; it joined each row to the
  # legacy feature cache and is not used to reorder newly extracted features.
  source=feature[ix,:,:]
  return torch.as_tensor(np.asarray(source),device=device,dtype=torch.float32),torch.as_tensor(np.asarray(coords[ix]),device=device,dtype=torch.float32)
 def target(y):
  axis=torch.arange(16,device=device,dtype=torch.float32)*14+7;yy,xx=torch.meshgrid(axis,axis,indexing='ij');xy=y[:,None,None,:]
  d2=((xx[None]-xy[...,0])/14)**2+((yy[None]-xy[...,1])/14)**2
  return torch.softmax(-d2.reshape(-1,256)/2,dim=-1)
 def evaluate(net,feature,indices):
  net.eval();preds=[];confs=[];truth=[]
  with torch.inference_mode():
   for st in range(0,len(indices),64):
    ix=indices[st:st+64];x,y=batch(ix,feature);z=net(x);xy,cf=net.decode(z);preds.append(xy.cpu().numpy());confs.append(cf.cpu().numpy());truth.append(y.cpu().numpy())
  pred=np.concatenate(preds);conf=np.concatenate(confs);truth=np.concatenate(truth);err=np.linalg.norm(pred-truth,axis=-1)
  pg=np.floor(np.clip(pred,0,223.999)/14).astype(int);tg=np.floor(np.clip(truth,0,223.999)/14).astype(int);cheb=np.max(np.abs(pg-tg),axis=-1)
  return {'pred_xy':pred,'confidence':conf,'true_xy':truth,'error':err,'exact_patch':cheb==0,'within_one':cheb<=1,
   'mean_error_px':float(err.mean()),'median_error_px':float(np.median(err)),'p95_error_px':float(np.quantile(err,.95)),
   'exact_patch_accuracy':float(np.mean(cheb==0)),'within_one_patch_accuracy':float(np.mean(cheb<=1))}
 def calibrate(ev):
  good=ev['within_one'];c=ev['confidence'];opts=[]
  for th in np.unique(c):
   a=c>=th
   if a.any() and float(good[a].mean())>=.95:opts.append((float(a.mean()),-float(th),float(th),float(good[a].mean())))
  if opts:
   cov,_,th,acc=max(opts);return {'threshold':th,'accepted_fraction':cov,'accepted_within_one_patch_accuracy':acc,'rule':'max accepted coverage with >=95% within-one-patch accuracy on development'}
  opts=[]
  for th in np.unique(c):
   a=c>=th
   if a.any():opts.append((float(good[a].mean()),float(a.mean()),-float(th),float(th)))
  acc,cov,_,th=max(opts);return {'threshold':th,'accepted_fraction':cov,'accepted_within_one_patch_accuracy':acc,'rule':'no threshold achieves 95%; maximize accepted accuracy then coverage on development'}
 # Evaluate previous detector on exactly the same DEV/held-out rows; this is a paired feature/model comparison.
 original=GripperKeypointHead().to(device).eval();old_manifest=json.load(open(OUT.parent/'../trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/detector_manifest.json'))
 oldpath=Path(old_manifest['checkpoint_path']);
 if sha(oldpath)!=old_manifest['sha256']:raise RuntimeError('Original detector checkpoint integrity failure')
 old_payload=torch.load(oldpath,map_location=device,weights_only=False);original.load_state_dict(old_payload['state_dict'],strict=True)
 old_dev=evaluate(original,e3,dev);old_held=evaluate(original,e3,held);old_cal=calibrate(old_dev)
 start=time.time()
 atomic_json(OUT/'RUN_STATUS.json',{'status':'running','stage':'block23_detector_training','epoch':start_epoch,'max_epochs':EPOCHS,'updated_unix':time.time()})
 for epoch in range(start_epoch,EPOCHS):
  model.train();order=rng.permutation(tr);losses=[]
  for st in range(0,len(order),BATCH):
   ix=order[st:st+BATCH];x,y=batch(ix,p3);t=target(y);opt.zero_grad(set_to_none=True);z=model(x);loss=-(t*F.log_softmax(z.float(),dim=-1)).sum(-1).mean()
   if not torch.isfinite(loss):raise FloatingPointError('Nonfinite P3 keypoint loss')
   loss.backward();grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
   if not torch.isfinite(grad_norm) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
    raise FloatingPointError('Nonfinite P3 detector gradient')
   opt.step();losses.append(float(loss.detach().cpu()))
  ev=evaluate(model,p3,dev);row={'epoch':epoch+1,'train_soft_ce':float(np.mean(losses)),'dev_mean_error_px':ev['mean_error_px'],
   'dev_median_error_px':ev['median_error_px'],'dev_p95_error_px':ev['p95_error_px'],'dev_exact_patch_accuracy':ev['exact_patch_accuracy'],
   'dev_within_one_patch_accuracy':ev['within_one_patch_accuracy']};history.append(row)
  improved=row['dev_mean_error_px']<best
  if improved:
   best=row['dev_mean_error_px'];best_epoch=epoch+1;stale=0
   best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
  else:stale+=1
  atomic_torch_save(latest,{'state_dict':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'best':best,'best_epoch':best_epoch,'stale':stale,'history':history,'fingerprint':meta['feature_sha256'],'train_indices_sha256':train_sha,
   'epoch_rng_state':rng.bit_generator.state,'numpy_rng_state':np.random.get_state(),'torch_rng_state':torch.get_rng_state(),'cuda_rng_state_all':torch.cuda.get_rng_state_all(),'python_rng_state':random.getstate(),'best_state_dict':best_state})
  if improved:atomic_torch_save(bestpath,{'state_dict':best_state,'epoch':best_epoch,'best_dev_mean_error_px':best,'history':history,'fingerprint':meta['feature_sha256'],'train_indices_sha256':train_sha,'architecture':'same original GripperKeypointHead, input native block23'})
  atomic_json(OUT/'RUN_STATUS.json',{'status':'running','stage':'block23_detector_training','epoch':epoch+1,'max_epochs':EPOCHS,'best_epoch':best_epoch,'best_dev_mean_error_px':best,'stale_epochs':stale,'updated_unix':time.time()})
  print('[P3_TRAIN]',json.dumps(row),flush=True)
  if epoch+1>=12 and stale>=PATIENCE:break
 chosen=torch.load(bestpath,map_location=device,weights_only=False);model.load_state_dict(chosen['state_dict']);new_dev=evaluate(model,p3,dev);new_held=evaluate(model,p3,held);new_cal=calibrate(new_dev)
 original_conf=old_held['confidence']>=float(old_manifest['confidence_threshold']);new_conf=new_held['confidence']>=new_cal['threshold']
 def metrics(ev,accepted):return {'mean_error_px':ev['mean_error_px'],'median_error_px':ev['median_error_px'],'p95_error_px':ev['p95_error_px'],
   'exact_patch_accuracy':ev['exact_patch_accuracy'],'within_one_patch_accuracy':ev['within_one_patch_accuracy'],
   'ground_truth_center_inside_predicted_3x3_region':ev['within_one_patch_accuracy'],
   'confidence_mean':float(np.mean(ev['confidence'])),'confidence_median':float(np.median(ev['confidence'])),'confidence_p05':float(np.quantile(ev['confidence'],.05)),
   'detection_rate':float(accepted.mean()),'fallback_rate':float((~accepted).mean()),
   'accepted_within_one_patch_accuracy':float(ev['within_one'][accepted].mean()) if accepted.any() else None}
 oldhm=metrics(old_held,original_conf);newhm=metrics(new_held,new_conf)
 # Predeclared compatibility gate; no evaluation data selects detector or policy parameters.
 gate={'minimum_heldout_within_one_patch_accuracy':oldhm['within_one_patch_accuracy']-.03,
  'minimum_heldout_detection_rate':oldhm['detection_rate']-.05,'maximum_median_error_px':oldhm['median_error_px']+2.0,
  'maximum_p95_error_px':oldhm['p95_error_px']+5.0}
 comparable=(newhm['within_one_patch_accuracy']>=gate['minimum_heldout_within_one_patch_accuracy'] and
  newhm['detection_rate']>=gate['minimum_heldout_detection_rate'] and newhm['median_error_px']<=gate['maximum_median_error_px'] and
  newhm['p95_error_px']<=gate['maximum_p95_error_px'])
 cksha=sha(bestpath);params=sum(p.numel() for p in model.parameters())
 def latency(net,feature,indices,repeats=100):
  net.eval();ix=indices[:min(32,len(indices))];x,_=batch(ix,feature)
  with torch.inference_mode():
   for _ in range(10):net(x)
   torch.cuda.synchronize();events=[]
   for _ in range(repeats):
    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();net(x);b.record();events.append((a,b))
   torch.cuda.synchronize();ms=np.asarray([a.elapsed_time(b)/len(ix) for a,b in events],dtype=np.float64)
  return {'batch_size':len(ix),'repeats':repeats,'mean_ms_per_image':float(ms.mean()),'median_ms_per_image':float(np.median(ms)),
   'p95_ms_per_image':float(np.quantile(ms,.95)),'cuda_event_synchronized':True,'feature_acquisition_included':False}
 old_latency=latency(original,e3,held);new_latency=latency(model,p3,held)
 # Paired overlays from held-out demos use identical images and coordinates.
 from PIL import Image,ImageDraw
 overlay_dir=OUT/'paired_heldout_overlays';overlay_dir.mkdir(parents=True,exist_ok=True)
 imgs=np.load(DATA/'policy_rgb_u8.npy',mmap_mode='r',allow_pickle=False);overlay_ids=held[np.linspace(0,len(held)-1,min(30,len(held))).round().astype(int)]
 for i in overlay_ids:
  ix=np.asarray([i]);old_ev=evaluate(original,e3,ix);new_ev=evaluate(model,p3,ix);im=Image.fromarray(np.asarray(imgs[i]));dr=ImageDraw.Draw(im)
  tx,ty=new_ev['true_xy'][0];ox,oy=old_ev['pred_xy'][0];nx,ny=new_ev['pred_xy'][0]
  dr.ellipse((tx-4,ty-4,tx+4,ty+4),outline=(30,255,50),width=2);dr.ellipse((ox-4,oy-4,ox+4,oy+4),outline=(50,150,255),width=2);dr.ellipse((nx-4,ny-4,nx+4,ny+4),outline=(255,50,30),width=2)
  dr.text((2,2),f'GT green | old blue | block23 red | err {new_ev["error"][0]:.1f}px',fill='white',stroke_width=1,stroke_fill='black')
  im.save(overlay_dir/f'heldout_{int(i):05d}.png')
 summary={'status':'complete','feature_manifest_sha256':sha(FEATURES/'feature_manifest.json'),'block23_feature_sha256':meta['feature_sha256'],
  'original_e3_block24_detector_checkpoint_sha256':old_manifest['sha256'],'new_checkpoint_path':str(bestpath),'new_checkpoint_sha256':cksha,
  'new_checkpoint_size_bytes':bestpath.stat().st_size,'parameter_count':params,'best_epoch':best_epoch,'epochs_run':len(history),
  'train_rows_valid':len(tr),'development_rows_valid':len(dev),'heldout_rows_valid':len(held),'train_dev_heldout_demo_disjoint':True,
  'training_configuration':{'seed':SEED,'max_epochs':EPOCHS,'minimum_epochs':12,'patience':PATIENCE,'batch_size':BATCH,'optimizer':'AdamW','lr':LR,'weight_decay':.01,'gradient_clip':1.0,'loss':'soft-target spatial cross-entropy'},
  'original_detector_dev_calibration':old_cal,'new_detector_dev_calibration':new_cal,'original_detector_heldout':oldhm,'block23_detector_heldout':newhm,
  'detector_head_latency':{'original_e3_block24':old_latency,'native_block23':new_latency},
  'feature_acquisition_cost':'Native block23 features are passively captured during the already-required OpenVLA DINO forward; no additional DINO block or backbone executes.',
  'gripper_region_occupancy_coverage':'unavailable: saved labels are verified center points rather than pixel gripper masks; within-one-patch center accuracy is reported instead.',
  'predeclared_closed_loop_comparability_gate':gate,'passed_closed_loop_gate':bool(comparable),'training_history':history,
  'limitations':'The held-out split is demonstration-disjoint within the original detector dataset but not task-disjoint. It is used only for detector acceptance; if the gate fails no closed-loop detector-swap sweep is launched.'}
 atomic_json(OUT/'detector_comparison.json',summary)
 with (OUT/'detector_training_history.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
 atomic_json(OUT/'RUN_STATUS.json',{'status':'complete','stage':'block23_detector_evaluated','passed_closed_loop_gate':bool(comparable),'best_epoch':best_epoch,'updated_unix':time.time()})
 print(json.dumps({'status':'complete','passed_closed_loop_gate':comparable,'old':oldhm,'new':newhm,'checkpoint_sha256':cksha},indent=2),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['preflight','extract','train']);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
 try:
  if args.stage=='preflight':preflight()
  elif args.stage=='extract':extract(smoke=args.smoke)
  else:train()
 except Exception as e:
  OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/'RUN_STATUS.json',{'status':'failed','stage':args.stage,'error':repr(e),'traceback':traceback.format_exc(),'updated_unix':time.time(),'resume_command':f'python {HERE} {args.stage}'});raise
if __name__=='__main__':main()
