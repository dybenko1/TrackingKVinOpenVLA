#!/usr/bin/env python3
"""Extract exact E3 block-24 features from the stored OpenVLA policy RGB."""
import hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
DATA=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/gripper_keypoint_v1')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation'
E3_PATH=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt')
E3_SHA='7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4'
OPENVLA_REV='962318cec55ac10993ff0f5f43eda9a270b4c873'

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
 with tmp.open('w') as f:json.dump(obj,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)

def main():
 if sha(E3_PATH)!=E3_SHA:raise RuntimeError('E3 epoch-26 checkpoint SHA mismatch')
 import sys;sys.path.insert(0,str(ROOT))
 # Reuse an already complete cache only when its exact checkpoint/revision,
 # geometry, completion flags and on-disk checksum all match.
 existing=OUT/'feature_cache_validation.json'
 feat_existing=DATA/'e3_block24_fp16.npy';done_existing=DATA/'feature_done_u8.npy'
 rgb_existing=DATA/'policy_rgb_u8.npy'
 if existing.is_file() and feat_existing.is_file() and done_existing.is_file() and rgb_existing.is_file():
  prior=json.load(open(existing));done0=np.load(done_existing,mmap_mode='r',allow_pickle=False)
  rgb0=np.load(rgb_existing,mmap_mode='r',allow_pickle=False);feat0=np.load(feat_existing,mmap_mode='r',allow_pickle=False)
  if (prior.get('status')=='passed' and prior.get('openvla_revision')==OPENVLA_REV
      and prior.get('e3_checkpoint_sha256')==E3_SHA and prior.get('shape')==[len(rgb0),256,1024]
      and feat0.shape==(len(rgb0),256,1024) and feat0.dtype==np.float16
      and done0.shape==(len(rgb0),) and np.all(done0==1)
      and prior.get('features_sha256')==sha(feat_existing)
      and np.isfinite(np.asarray(feat0[::max(1,len(rgb0)//100)])).all()):
   atomic_json(OUT/'RUN_STATUS.json',{'status':'complete','stage':'e3_block24_feature_extraction',
    'feature_rows_complete':len(rgb0),'cache_reused':True,'updated_unix':time.time()})
   print(json.dumps({'status':'complete','cache_reused':True,'feature_rows_complete':len(rgb0),
    'openvla_revision':OPENVLA_REV,'e3_checkpoint_sha256':E3_SHA},indent=2),flush=True)
   return
 # Reuse the exact revision-pinned E3/OpenVLA loader used by the live runner.
 # The generic V2 extractor loader does not pin the LIBERO Spatial revision
 # and is therefore not a valid source for detector training features.
 from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
 model,processor,dino,runtime=core.base.load_components()
 meta=runtime['meta']
 if meta.get('resolved_revision')!=OPENVLA_REV:
  raise RuntimeError(f'OpenVLA revision mismatch: {meta.get("resolved_revision")} != {OPENVLA_REV}')
 for p in dino.parameters():p.requires_grad_(False)
 if len(dino.blocks)!=24 or dino.embed_dim!=1024:raise RuntimeError('OpenVLA DINO identifier/dimensions mismatch')
 payload=torch.load(E3_PATH,map_location='cpu',weights_only=False)
 dino.blocks[23].load_state_dict(payload['block'],strict=True);dino.eval()
 images=np.load(DATA/'policy_rgb_u8.npy',mmap_mode='r',allow_pickle=False);n=len(images)
 feats_path=DATA/'e3_block24_fp16.npy';done_path=DATA/'feature_done_u8.npy'
 if feats_path.exists():mm=np.load(feats_path,mmap_mode='r+',allow_pickle=False)
 else:mm=np.lib.format.open_memmap(feats_path,mode='w+',dtype=np.float16,shape=(n,256,1024));mm[:]=0;mm.flush()
 if done_path.exists():done=np.load(done_path,mmap_mode='r+',allow_pickle=False)
 else:done=np.lib.format.open_memmap(done_path,mode='w+',dtype=np.uint8,shape=(n,));done[:]=0;done.flush()
 if mm.shape!=(n,256,1024) or done.shape!=(n,):raise RuntimeError('Bad feature-cache shape')
 device=torch.device('cuda:0');dtype=next(dino.parameters()).dtype;batch=8;start=time.time();idx=0
 handle=None;box={}
 def hook(_m,_i,out):
  if isinstance(out,(tuple,list)):out=out[0]
  box['patches']=dino.norm(out)[:,5:,:].detach()
 handle=dino.blocks[23].register_forward_hook(hook)
 try:
  while idx<n:
   todo=[i for i in range(idx,min(idx+batch,n)) if not done[i]]
   idx=min(idx+batch,n)
   if not todo:continue
   pil=[Image.fromarray(np.asarray(images[i]),mode='RGB') for i in todo]
   pix=processor.image_processor(images=pil,return_tensors='pt')['pixel_values'][:,:3].to(device=device,dtype=dtype)
   box.clear()
   with torch.inference_mode():dino(pix)
   z=box.get('patches')
   if z is None or tuple(z.shape)!=(len(todo),256,1024):raise RuntimeError(f'E3 block feature shape mismatch {None if z is None else tuple(z.shape)}')
   if not torch.isfinite(z).all():raise FloatingPointError('Nonfinite E3 block features')
   mm[todo]=z.float().cpu().numpy().astype(np.float16);mm.flush();done[todo]=1;done.flush()
   if int(done.sum())%128<len(todo) or int(done.sum())==n:
    torch.cuda.synchronize();atomic_json(OUT/'RUN_STATUS.json',{'status':'running','stage':'e3_block24_feature_extraction',
     'feature_rows_complete':int(done.sum()),'feature_rows_total':n,'batch_size':batch,
     'elapsed_seconds':time.time()-start,'cuda_peak_bytes':int(torch.cuda.max_memory_allocated(device)),
     'updated_unix':time.time()})
    print(f'[FEATURES] {int(done.sum())}/{n} rows elapsed={time.time()-start:.1f}s',flush=True)
 finally:handle.remove()
 if not np.all(np.asarray(done)==1):raise RuntimeError(f'Incomplete feature extraction {int(done.sum())}/{n}')
 if not np.isfinite(np.asarray(mm[::max(1,n//100)])).all():raise FloatingPointError('Nonfinite sampled features')
 atomic_json(OUT/'feature_cache_validation.json',{'status':'passed','model':'OpenVLA DINOv2 ViT-L/14-reg4 with frozen E3 epoch-26 block24',
  'openvla_revision':meta['resolved_revision'],'e3_checkpoint_sha256':E3_SHA,'shape':[n,256,1024],'dtype':'float16',
  'preprocessing':'exact stored policy RGB passed to OpenVLA Prismatic image processor; DINO first three channels',
  'hook':'dino.blocks[23] output, frozen dino.norm, spatial positions [:,5:,:]','features_sha256':sha(feats_path),
  'completion_flags_all_set':True,'device':torch.cuda.get_device_name(device),'peak_gpu_memory_bytes':int(torch.cuda.max_memory_allocated(device))})
 atomic_json(OUT/'RUN_STATUS.json',{'status':'complete','stage':'e3_block24_feature_extraction','feature_rows_complete':n,'updated_unix':time.time()})

if __name__=='__main__':main()
