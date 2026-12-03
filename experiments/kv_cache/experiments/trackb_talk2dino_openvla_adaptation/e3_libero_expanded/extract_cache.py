#!/usr/bin/env python3
"""Build resumable, row-aligned FP16 block23/teacher/CLIP feature arrays."""
from __future__ import annotations
import hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2');REPO=Path('/opt/openvla')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded'
CACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded')
S1=Path('/opt/openvla/cache/datasets/object_centric_slot_attention_stage1/features')
SRC=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded'
OLD_OUT=ROOT/'experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1'
OLD_MANIFEST=OLD_OUT/'libero_dataset_manifest.json'
CLIP_SHA='5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
TEMPLATES=("itap of a {}.","a bad photo of a {}.","a origami {}.","a photo of the large {}.","a {} in a video game.","art of the {}.","a photo of the small {}.")
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,sort_keys=True,default=str)+'\n');os.replace(t,p)
def imports():
 sys.path[:0]=[str(ROOT),str(REPO)]
 import experiments.kv_cache;experiments.kv_cache.__path__.append(str(ROOT/'experiments/kv_cache'))
 import experiments.kv_cache.experiments;experiments.kv_cache.experiments.__path__.append(str(ROOT/'experiments/kv_cache/experiments'))
 from experiments.kv_cache.experiments.trackb_talk2dino_native import run_libero_e2 as native
 from experiments.kv_cache.experiments.trackb_talk2dino_native.model import OpenAIClipTextTower,TimmTalk2DINOHook
 return native,OpenAIClipTextTower,TimmTalk2DINOHook
def main():
 import argparse, torch
 p=argparse.ArgumentParser();p.add_argument('--batch',type=int,default=4);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable for DINO feature extraction')
 manifest=json.loads((OUT/'dataset_manifest.json').read_text());records=manifest['records'];n=len(records)
 if manifest['status']!='labels_complete' and not a.smoke:raise RuntimeError('Oracle label manifest is not complete')
 signature={'dataset_manifest_sha256':manifest.get('manifest_sha256'),'record_uid_sha256':hashlib.sha256('\n'.join(r['uid'] for r in records).encode()).hexdigest(),'annotation_schema_version':3,'state_observation_alignment':'observation_t_to_state_t_plus_1','row_count':n,'feature_definition':'openvla-revision-962318cec55ac10993ff0f5f43eda9a270b4c873-block23-raw-261x1024-fp16'}
 sigpath=CACHE/'cache_signature.json'
 if sigpath.exists() and json.loads(sigpath.read_text())!=signature:raise RuntimeError('Refusing to reuse an incompatible E3 LIBERO cache signature')
 if not sigpath.exists():
  tmp=sigpath.with_suffix('.json.tmp');tmp.write_text(json.dumps(signature,indent=2,sort_keys=True)+'\n');os.replace(tmp,sigpath)
 # A completed cache is an immutable reusable artifact. Check its identity,
 # completion flags, row/split counts, file sizes and recorded SHA metadata
 # before importing/loading the multimodal model. This avoids reloading the
 # 7B policy merely to discover that no DINO rows need extraction.
 donep=CACHE/'features_done.npy';cached_manifest=CACHE/'feature_manifest.json'
 if not a.smoke and cached_manifest.is_file() and donep.is_file():
  try:
   cm=json.loads(cached_manifest.read_text());cached_sig=json.loads(sigpath.read_text())
   done_cached=np.load(donep,mmap_mode='r',allow_pickle=False)
   counts={k:int(sum(r['split']==k for r in records)) for k in ('train_old','train_new','development','task_disjoint_final','demo_holdout')}
   arrays_ok=all((CACHE/name).is_file() and (CACHE/name).stat().st_size>0 for name in [x['path'].split('/')[-1] for x in cm.get('arrays',{}).values()])
   if (cm.get('status')=='complete' and cached_sig==signature and cm.get('row_count')==n and cm.get('training_count')==16000 and cm.get('split_counts')==counts and done_cached.shape==(n,) and int(done_cached.sum())==n and arrays_ok):
    print(f'[FEATURE_CACHE_REUSE_VERIFIED] rows={n} training=16000 splits={counts}; recorded SHA256 values retained',flush=True)
    return
  except (OSError,ValueError,KeyError,json.JSONDecodeError) as exc:
   print(f'[FEATURE_CACHE_REUSE_CHECK_FAILED] will validate/extract normally: {exc}',flush=True)
 labels=np.load(manifest['labels_archive'],allow_pickle=False)
 required=('query_targets_fp16','query_valid','query_role_ids','task_targets_fp16','valid_fp16','roles_fp16','instance_targets_fp16','instance_valid','instance_roles','instance_query_ids')
 missing=[k for k in required if k not in labels.files]
 if missing:raise RuntimeError(f'Amended annotation archive missing arrays {missing}; refusing legacy labels')
 qtargets=np.asarray(labels['query_targets_fp16']);qvalid=np.asarray(labels['query_valid']);qroles=np.asarray(labels['query_role_ids']);task=np.asarray(labels['task_targets_fp16']);valid=np.asarray(labels['valid_fp16']);roles=np.asarray(labels['roles_fp16'])
 itargets=np.asarray(labels['instance_targets_fp16']);ivalid=np.asarray(labels['instance_valid']);iroles=np.asarray(labels['instance_roles']);iqids=np.asarray(labels['instance_query_ids'])
 if qtargets.shape!=(n,12,256) or qvalid.shape!=(n,12) or qroles.shape!=(n,12) or task.shape!=(n,256) or valid.shape!=(n,256) or roles.shape!=(n,7,256):raise RuntimeError('Label array alignment mismatch')
 if itargets.shape!=(n,32,256) or ivalid.shape!=(n,32) or iroles.shape!=(n,32) or iqids.shape!=(n,32):raise RuntimeError('Instance-level label alignment mismatch')
 if a.smoke:n=min(n,2);records=records[:n];qtargets=qtargets[:n];qvalid=qvalid[:n];qroles=qroles[:n];task=task[:n];valid=valid[:n];roles=roles[:n];itargets=itargets[:n];ivalid=ivalid[:n];iroles=iroles[:n];iqids=iqids[:n]
 # All new arrays use atomic completion flags. Existing Stage-1 features are
 # indexed by their UID after checking the exact source manifest provenance.
 oldrec=json.loads((S1/'train/records.json').read_text());old_lookup={x['uid']:i for i,x in enumerate(oldrec)}
 oldcache=json.loads((S1/'train/manifest.json').read_text())
 if oldcache.get('native_checkpoint_revision')!='962318cec55ac10993ff0f5f43eda9a270b4c873':raise RuntimeError(f'Unexpected Stage-1 OpenVLA revision: {oldcache.get("native_checkpoint_revision")}')
 if oldcache.get('block23_shape')!=[24000,261,1024] or oldcache.get('teacher_shape')!=[24000,256,1024]:raise RuntimeError('Stage-1 cached tensor identity mismatch')
 d23=np.load(S1/'train/block23_tokens_fp16.npy',mmap_mode='r',allow_pickle=False);teach=np.load(S1/'train/teacher_targets_fp16.npy',mmap_mode='r',allow_pickle=False)
 paths=['block23_fp16','teacher_fp16','text_fp16','query_targets_fp16','task_targets_fp16','valid_fp16','query_valid','query_role_ids','roles_fp16','instance_targets_fp16','instance_valid','instance_roles','instance_query_ids','split']
 shapes={'block23_fp16':(n,261,1024),'teacher_fp16':(n,256,1024),'text_fp16':(n,12,512),'query_targets_fp16':(n,12,256),'task_targets_fp16':(n,256),'valid_fp16':(n,256),'query_valid':(n,12),'query_role_ids':(n,12),'roles_fp16':(n,7,256),'instance_targets_fp16':(n,32,256),'instance_valid':(n,32),'instance_roles':(n,32),'instance_query_ids':(n,32),'split':(n,)}
 mm={}
 for name in paths:
  path=CACHE/f'{name}.npy';CACHE.mkdir(parents=True,exist_ok=True)
  if path.exists():
   x=np.load(path,mmap_mode='r+',allow_pickle=False)
   if x.shape!=shapes[name]:raise RuntimeError(f'Existing cache shape differs: {name} {x.shape}')
   mm[name]=x
  else:
   dtype=np.uint8 if name in ('query_valid','instance_valid','split') else (np.int8 if name in ('query_role_ids','instance_roles','instance_query_ids') else np.float16)
   mm[name]=np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shapes[name]);mm[name][:]=0;mm[name].flush()
 donep=CACHE/'features_done.npy';done=np.lib.format.open_memmap(donep,mode='r+' if donep.exists() else 'w+',dtype=np.uint8,shape=(n,))
 if not donep.exists():done[:]=0;done.flush()
 # Populate labels and text once per task (official seven-template CLIP average).
 for i,r in enumerate(records):
  mm['query_targets_fp16'][i]=qtargets[i];mm['task_targets_fp16'][i]=task[i];mm['valid_fp16'][i]=valid[i];mm['roles_fp16'][i]=roles[i]
  mm['query_valid'][i]=qvalid[i];mm['query_role_ids'][i]=qroles[i];mm['instance_targets_fp16'][i]=itargets[i];mm['instance_valid'][i]=ivalid[i];mm['instance_roles'][i]=iroles[i];mm['instance_query_ids'][i]=iqids[i]
 mm['query_targets_fp16'].flush();mm['task_targets_fp16'].flush();mm['valid_fp16'].flush();mm['roles_fp16'].flush();mm['query_valid'].flush();mm['query_role_ids'].flush();mm['instance_targets_fp16'].flush();mm['instance_valid'].flush();mm['instance_roles'].flush();mm['instance_query_ids'].flush()
 native,ClipTower,Hook=imports();device=torch.device('cuda:0')
 clip_path=Path('/opt/openvla/cache/models/openai/clip/ViT-B-16.pt')
 if sha(clip_path)!=CLIP_SHA:raise RuntimeError('CLIP ViT-B/16 SHA mismatch')
 clip=ClipTower();clip.load_openai_state(clip_path);clip.eval().to(device)
 for p0 in clip.parameters():p0.requires_grad_(False)
 tokenizer=native.official_clip_tokens
 task_query_cache={}
 for r in records:
  key=(r['task_id'],tuple(x['phrase'] for x in r['queries']))
  if key in task_query_cache:continue
  prompts=[t.format(x['phrase']) for x in r['queries'] for t in TEMPLATES];tokens=tokenizer(prompts).to(device)
  with torch.inference_mode():v=clip.encode_text(tokens).float().reshape(len(r['queries']),7,512).mean(1)
  if v.shape!=(len(r['queries']),512) or not torch.isfinite(v).all():raise RuntimeError('CLIP embedding validation failed')
  task_query_cache[key]=v.cpu().numpy().astype(np.float16)
 for i,r in enumerate(records):
  key=(r['task_id'],tuple(x['phrase'] for x in r['queries']));mm['text_fp16'][i,:len(r['queries'])]=task_query_cache[key]
 mm['text_fp16'].flush()
 new_rows=[]
 for i,r in enumerate(records):
  if r['split'] in ('train_old',):
   oi=old_lookup.get(r.get('source_uid'))
   if oi is not None:
    if not done[i]:mm['block23_fp16'][i]=d23[oi];mm['teacher_fp16'][i]=teach[oi];done[i]=1
   elif not done[i]:new_rows.append(i)
  elif not done[i]:new_rows.append(i)
 for name in ('block23_fp16','teacher_fp16'):mm[name].flush()
 done.flush()
 # Load the exact OpenVLA checkpoint on CPU. Only its DINO tower is required
 # for this extraction; leave the 7B policy and Llama weights off the GPU.
 model_bundle=native.openvla_model(torch.device('cpu'));model,processor,vision,dino,geometry,meta=model_bundle
 if meta.get('revision')!='962318cec55ac10993ff0f5f43eda9a270b4c873':raise RuntimeError(f'OpenVLA model revision mismatch {meta.get("revision")}')
 if len(dino.blocks)!=24 or dino.embed_dim!=1024 or getattr(dino,'num_register_tokens',4)!=4:raise RuntimeError('DINO architecture mismatch')
 for p0 in dino.parameters():p0.requires_grad_(False)
 dino=dino.to(device).eval()
 # Drop non-visual policy components before allocating extraction batches.
 del model,vision,model_bundle
 started=time.time();batch=max(1,int(a.batch));j=0
 while j<len(new_rows):
  inds=new_rows[j:j+batch];imgs=[Image.open(records[i]['image_path']).convert('RGB') for i in inds]
  x=processor.image_processor(images=imgs,return_tensors='pt')['pixel_values'][:,:3].to(device=device,dtype=next(dino.parameters()).dtype)
  try:
   with torch.inference_mode(),Hook(dino) as hook:cap=hook.extract_from_one_normal_pass(x)
   seq=cap['block23_tokens'];target=dino.norm(cap['block24_tokens'])[:,5:,:]
   if seq.shape!=(len(inds),261,1024) or target.shape!=(len(inds),256,1024):raise RuntimeError(f'bad DINO output {seq.shape}/{target.shape}')
   # Cached FP16 continuation must agree with the same native final-block output.
   continued=dino.norm(dino.blocks[-1](seq))[:,5:,:];delta=float((continued.float()-target.float()).abs().max())
   if delta>2e-2:raise RuntimeError(f'block23 continuation parity {delta:.5f} exceeds FP16 tolerance')
   mm['block23_fp16'][inds]=seq.float().cpu().numpy().astype(np.float16);mm['teacher_fp16'][inds]=target.float().cpu().numpy().astype(np.float16)
   mm['block23_fp16'].flush();mm['teacher_fp16'].flush();done[inds]=1;done.flush();j+=len(inds)
   if int(done.sum())%128<len(inds) or j==len(new_rows):
    atomic_json(OUT/'RUN_STATUS.json',{'state':'running','stage':'feature_extraction','completed':int(done.sum()),'total':n,'new_extracted':j,'new_total':len(new_rows),'last_uid':records[inds[-1]]['uid'],'continuation_max_abs':delta,'elapsed_seconds':time.time()-started,'cuda_peak_bytes':int(torch.cuda.max_memory_allocated(device))})
    print(f'[FEATURES] total={int(done.sum())}/{n} extracted_new={j}/{len(new_rows)} parity={delta:.5g}',flush=True)
  except torch.cuda.OutOfMemoryError:
   torch.cuda.empty_cache()
   if batch==1:raise
   batch=max(1,batch//2);print(f'[OOM] retry with batch={batch}',flush=True)
 if not np.all(np.asarray(done)==1):raise RuntimeError(f'Incomplete features {int(done.sum())}/{n}')
 # Validate all arrays in bounded chunks and persist the exact training split mapping.
 split_codes={'train_old':0,'train_new':0,'development':1,'task_disjoint_final':2,'demo_holdout':3}
 mm['split'][:]=np.asarray([split_codes[r['split']] for r in records],np.uint8);mm['split'].flush()
 for name in ('block23_fp16','teacher_fp16','text_fp16','query_targets_fp16','task_targets_fp16','valid_fp16','roles_fp16','instance_targets_fp16'):
  for s in range(0,n,256):
   if not np.isfinite(mm[name][s:s+256]).all():raise FloatingPointError(f'Nonfinite cache values in {name} rows {s}')
 # Training rows are exactly 8k original plus 8k additional images.
 train_n=int(np.sum(np.asarray(mm['split'])==0));
 if train_n!=16000:raise RuntimeError(f'Expected exactly 16,000 training rows, got {train_n}')
 # Atomic metadata and cache checksum/identity record.
 old_rows=[r for r in records if r['split']=='train_old'];new_rows_meta=[r for r in records if r['split']!='train_old']
 (CACHE/'records.json').write_text(json.dumps(records,indent=2,sort_keys=True)+'\n')
 exact_split_counts={name:int(sum(r['split']==name for r in records)) for name in ('train_old','train_new','development','task_disjoint_final','demo_holdout')}
 cm={'status':'complete','row_count':n,'training_count':train_n,'split_counts':exact_split_counts,'training_split_code':0,'training_split_code_note':'train_old and train_new are both encoded as code 0 in split.npy; split_counts above preserve their distinct manifest counts','shapes':{k:list(v) for k,v in shapes.items()},'dtype':'float16 features/targets; uint8 masks and split','state_observation_alignment':'labels use simulator state t+1 for HDF5 observation t; terminal unpaired observations excluded/replaced','old_cache_source':str(S1/'train'),'old_source_manifest_sha256':sha(S1/'train/manifest.json'),'old_source_uid_count':len(old_lookup),'reused_old_feature_count':int(sum(r['split']=='train_old' and r.get('source_uid') in old_lookup for r in records)),'new_dino_extraction_count':len(new_rows),'openvla_revision':meta.get('revision'),'openvla_resolved_snapshot':meta.get('resolved_snapshot'),'backbone':'TIMM DINOv2 ViT-L/14-reg4; unmodified OpenVLA weights','cached_sequence':'raw complete 261-token input to block24, before final block; positions 0 CLS, 1:5 registers, 5:261 spatial patches','teacher':'frozen native OpenVLA block24 plus final LayerNorm, spatial positions 5:261','clip':'OpenAI CLIP ViT-B/16 official weights, seven Talk2DINO templates averaged by phrase','clip_sha256':CLIP_SHA,'block24_continuation_parity_tolerance':0.02,'arrays':{k:{'path':str(CACHE/f'{k}.npy'),'shape':list(v),'sha256':sha(CACHE/f'{k}.npy')} for k,v in shapes.items()},'records_path':str(CACHE/'records.json'),'label_archive_sha256':manifest['labels_sha256']}
 atomic_json(CACHE/'feature_manifest.json',cm);atomic_json(OUT/'feature_cache_validation.json',cm);print('[FEATURE_CACHE_COMPLETE]',flush=True)
if __name__=='__main__':main()
