#!/usr/bin/env python3
"""Resumable extraction of exact OpenVLA block-23 inputs and frozen CLIP text."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2');REPO=Path('/opt/openvla')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_expanded'
CACHE=Path('/opt/openvla/cache/datasets/talk2dino_openvla_e3_expanded');COCO=Path('/opt/openvla/cache/datasets/talk2dino/coco2014')
CLIP_SHA='5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
TEMPLATES=('itap of a {}.','a bad photo of a {}.','a origami {}.','a photo of the large {}.','a {} in a video game.','art of the {}.','a photo of the small {}.')

def atomic_json(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 with t.open('w') as f:json.dump(x,f,indent=2,sort_keys=True,default=str);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def load_native():
 sys.path.insert(0,str(ROOT));sys.path.insert(0,str(REPO));import experiments.kv_cache;experiments.kv_cache.__path__.append(str(ROOT/'experiments/kv_cache'));import experiments.kv_cache.experiments;experiments.kv_cache.experiments.__path__.append(str(ROOT/'experiments/kv_cache/experiments'))
 from experiments.kv_cache.experiments.trackb_talk2dino_native import run_libero_e2 as native
 return native
def import_cache_helpers():
 p=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/cache_features.py';s=importlib.util.spec_from_file_location('e3x_old_cache',p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m
def memmap(path,shape,dtype):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():
  a=np.load(p,mmap_mode='r+',allow_pickle=False)
  if tuple(a.shape)!=tuple(shape) or a.dtype!=np.dtype(dtype):raise RuntimeError(f'Cache shape/signature mismatch: {p} {a.shape}/{a.dtype} expected {shape}/{dtype}')
  return a
 return np.lib.format.open_memmap(p,mode='w+',dtype=dtype,shape=shape)
def save_bitmap(path,bitmap):
 tmp=Path(str(path)+'.tmp')
 with tmp.open('wb') as f:np.save(f,np.asarray(bitmap,dtype=bool),allow_pickle=False);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def features_for_images(images,processor,dino,native,torch):
 pixels=processor.image_processor(images=[Image.fromarray(np.asarray(x,dtype=np.uint8),mode='RGB') for x in images],return_tensors='pt')['pixel_values'][:,:3]
 pixels=pixels.to('cuda:0',dtype=next(dino.parameters()).dtype)
 hmod=import_cache_helpers()
 result=hmod.hook_features(dino,pixels,native,torch)
 seq=result['block23_tokens']
 if tuple(seq.shape)!=(len(images),261,1024):raise RuntimeError(f'Expected full 261-token block23 input, got {tuple(seq.shape)}')
 return seq.float().cpu().numpy().astype(np.float16)
def extract_libero(native,processor,dino,torch):
 manifest=json.loads((OUT/'libero_dataset_manifest.json').read_text());rows=manifest['records']
 # Store all splits separately and in exact manifest row order.
 by={s:[r for r in rows if r['split']==s] for s in sorted(set(r['split'] for r in rows))}
 for split,recs in by.items():
  total=sum(int(r['count']) for r in recs);path=CACHE/f'features/block23_libero_{split}.npy';donep=CACHE/f'features/block23_libero_{split}_done.npy'
  x=memmap(path,(total,261,1024),np.float16);done=np.load(donep,mmap_mode='r+',allow_pickle=False) if donep.exists() else np.zeros(total,bool)
  if len(done)!=total:raise RuntimeError(f'LIBERO done bitmap has wrong shape {split}')
  offset=0
  for rec in recs:
   with np.load(rec['path'],allow_pickle=False) as z:rgb=np.asarray(z['rgb'],np.uint8)
   n=len(rgb)
   if not done[offset:offset+n].all():
    for st in range(0,n,2):
     en=min(st+2,n);x[offset+st:offset+en]=features_for_images(rgb[st:en],processor,dino,native,torch);x.flush();done[offset+st:offset+en]=True
     save_bitmap(donep,done)
     print(f'[FEATURE_LIBERO] {split} {offset+en}/{total} {rec["task_id"]}:{rec["demo"]}',flush=True)
   offset+=n
  x.flush();atomic_json(CACHE/f'features/block23_libero_{split}.json',{'rows':total,'shape':[total,261,1024],'dtype':'float16','definition':'normal OpenVLA TIMM forward hook at block23 output; exact 261 token sequence before block24','manifest_sha256':manifest['manifest_sha256']})
def extract_coco_split(native,processor,dino,torch,m,split,ids):
 splitdir='train2014' if split=='train' else 'val2014';imgdir=COCO/splitdir;p=CACHE/f'features/block23_coco_{split}.npy';donep=CACHE/f'features/block23_coco_{split}_done.npy'
 x=memmap(p,(len(ids),261,1024),np.float16);done=np.load(donep,mmap_mode='r+',allow_pickle=False) if donep.exists() else np.zeros(len(ids),bool)
 if len(done)!=len(ids):raise RuntimeError('COCO feature bitmap shape mismatch')
 batch=[];idx=[]
 for i,image_id in enumerate(ids):
  if done[i]:continue
  path=imgdir/f'COCO_{splitdir}_{image_id:012d}.jpg'
  if not path.is_file():raise FileNotFoundError(path)
  with Image.open(path) as im:batch.append(np.asarray(im.convert('RGB')))
  idx.append(i)
  if len(batch)==2 or i==len(ids)-1:
   z=features_for_images(batch,processor,dino,native,torch);x[np.asarray(idx)]=z;x.flush();done[np.asarray(idx)]=True
   save_bitmap(donep,done)
   print(f'[FEATURE_COCO] {split} {int(done.sum())}/{len(done)} last_image_id={ids[idx[-1]]}',flush=True);batch=[];idx=[]
 if batch:
  z=features_for_images(batch,processor,dino,native,torch);x[np.asarray(idx)]=z;x.flush();done[np.asarray(idx)]=True;save_bitmap(donep,done)
 x.flush();atomic_json(CACHE/f'features/block23_coco_{split}.json',{'rows':len(ids),'shape':[len(ids),261,1024],'dtype':'float16','definition':'normal OpenVLA forward hook at block23 output, before block24','openvla_revision':'962318cec55ac10993ff0f5f43eda9a270b4c873','coco_manifest_sha256':m['manifest_sha256']})
def extract_coco(native,processor,dino,torch):
 m=json.loads((OUT/'coco_dataset_manifest.json').read_text())
 for split,ids in [('train',m['selected_image_ids']),('development',m['val2014_dev_image_ids']),('final',m['val2014_final_image_ids'])]:extract_coco_split(native,processor,dino,torch,m,split,ids)
def extract_text(native,torch):
 sys.path.insert(0,str(ROOT));sys.path.insert(0,str(REPO));from experiments.kv_cache.experiments.trackb_talk2dino_native.run_libero_e2 import load_clip_tower,official_clip_tokens
 device=torch.device('cuda:0');clip,meta=load_clip_tower(device);clip.eval()
 m=json.loads((OUT/'coco_dataset_manifest.json').read_text());train_ids=set(m['selected_image_ids'])
 def cache_caps(split,selected):
  cfile=COCO/'annotations2014'/('captions_train2014.json' if split=='train' else 'captions_val2014.json');ann=json.loads(cfile.read_text())['annotations'];caps=[a for a in ann if int(a['image_id']) in selected]
  path=CACHE/f'text/coco_caption_{split}_clip.npy';donep=CACHE/f'text/coco_caption_{split}_clip_done.npy';x=memmap(path,(len(caps),512),np.float16);done=np.load(donep,mmap_mode='r+',allow_pickle=False) if donep.exists() else np.zeros(len(caps),bool)
  if len(done)!=len(caps):raise RuntimeError(f'{split} caption bitmap shape mismatch')
  for st in range(0,len(caps),128):
   en=min(st+128,len(caps));missing=np.flatnonzero(~done[st:en])+st
   if not len(missing):continue
   toks=official_clip_tokens([caps[i]['caption'] for i in missing]).to(device)
   with torch.inference_mode():emb=clip.encode_text(toks).float()
   if tuple(emb.shape)!=(len(missing),512) or not torch.isfinite(emb).all():raise RuntimeError('Malformed CLIP caption embeddings')
   x[missing]=emb.cpu().numpy().astype(np.float16);x.flush();done[missing]=True;save_bitmap(donep,done)
   if en%2048<128:print(f'[TEXT_CAPTIONS] {split} {int(done.sum())}/{len(caps)}',flush=True)
  atomic_json(CACHE/f'text/coco_caption_{split}_manifest.json',{'rows':len(caps),'caption_ids':[int(a['id']) for a in caps],'image_ids':[int(a['image_id']) for a in caps],'feature_path':str(path),'clip_sha256':CLIP_SHA})
 cache_caps('train',train_ids);cache_caps('development',set(m['val2014_dev_image_ids']));cache_caps('final',set(m['val2014_final_image_ids']))
 # 80 official category prompts, 7 prompt templates averaged exactly as prior E2.
 cats=[m['category_names'][str(i)] for i in sorted(map(int,m['category_names']))];prompts=[t.format(c) for c in cats for t in TEMPLATES]
 toks=official_clip_tokens(prompts).to(device)
 with torch.inference_mode():ce=clip.encode_text(toks).float().view(len(cats),len(TEMPLATES),512).mean(1)
 np.save(CACHE/'text/coco_category_clip.npy',ce.cpu().numpy().astype(np.float16))
 # Prompt embeddings per LIBERO task, using language-derived E2 prompts and fixed robot roles.
 helper=__import__('importlib').util
 p=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_siglip/transfer_validation/libero_demo_ground_truth.py';spec=helper.spec_from_file_location('e3x_text_helper',p);mod=helper.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
 lm=json.loads((OUT/'libero_dataset_manifest.json').read_text());tasks={}
 for r in lm['records']:
  if r['task_id'] in tasks:continue
  with np.load(r['path'],allow_pickle=False) as z:specs=json.loads(str(z['queries_json'].item()))
  prompts=[t.format(q['phrase']) for q in specs for t in TEMPLATES];tok=official_clip_tokens(prompts).to(device)
  with torch.inference_mode():em=clip.encode_text(tok).float().view(len(specs),len(TEMPLATES),512).mean(1)
  target=CACHE/f'text/libero_{r["task_id"].replace("/","_")}.npz';target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_suffix('.npz.tmp')
  with tmp.open('wb') as f:np.savez_compressed(f,features=em.cpu().numpy().astype(np.float16),queries_json=np.asarray(json.dumps(specs,sort_keys=True)),clip_sha256=np.asarray(CLIP_SHA),task_id=np.asarray(r['task_id']))
  os.replace(tmp,target);tasks[r['task_id']]=str(target)
 atomic_json(CACHE/'text/text_manifest.json',{'clip_sha256':CLIP_SHA,'text_context':77,'category_prompts':len(cats),'libero_tasks':tasks,'coco_manifest_sha256':m['manifest_sha256']})
 del clip;torch.cuda.empty_cache()
def main():
 p=argparse.ArgumentParser();p.add_argument('--only',choices=['coco','libero','text','all'],default='all');a=p.parse_args();torch=__import__('torch')
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 CACHE.mkdir(parents=True,exist_ok=True);(CACHE/'features').mkdir(exist_ok=True);(CACHE/'text').mkdir(exist_ok=True)
 if a.only in ('coco','libero','all'):
  native=load_native();model,processor,vision,dino,geometry,meta=native.openvla_model(torch.device('cuda:0'));model.eval();dino.eval()
  print(f'[DINO_LOADED] checkpoint={meta.get("resolved_snapshot")} dtype={next(dino.parameters()).dtype}',flush=True)
  if a.only in ('coco','all'):extract_coco(native,processor,dino,torch)
  if a.only in ('libero','all'):extract_libero(native,processor,dino,torch)
  del model,vision,dino;torch.cuda.empty_cache()
 if a.only in ('text','all'):extract_text(load_native(),torch)
 print('[EXTRACTION_COMPLETE]',flush=True)
if __name__=='__main__':main()
