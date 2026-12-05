#!/usr/bin/env python3
"""Supplemental paired evaluation on the saved 90-frame LIBERO benchmark.

This creates only a small evaluation-only native OpenVLA block-23 feature
shard from the exact saved RGB frames. It does not alter training arrays,
labels, splits, or either checkpoint. Both E3 variants consume the same shard.
"""
from __future__ import annotations
import csv, hashlib, importlib.util, json, sys, time
from pathlib import Path
import numpy as np

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
VAR=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_robotics_prompts'
SRC=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded'
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts'
OLDOUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded'
OCACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded')
NCACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_robotics_prompts')
HIST=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_multicategory'
FEATURE_CACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_robotics_prompts/historical90')
MANIFEST=HIST/'frame_manifest.json'
sys.path.insert(0,str(ROOT));sys.path.insert(0,'/opt/openvla')
OLD_TEMPLATES=("itap of a {}.","a bad photo of a {}.","a origami {}.","a photo of the large {}.","a {} in a video game.","art of the {}.","a photo of the small {}.")
ROLE_TO_KEY={'manipulated_object':'manipulated_objects','destination_object':'destination_objects','task_fixture':'task_relevant_fixtures','context_object':'other_objects','robot_arm':'robot_arm','robot_gripper':'robot_gripper','robot_mount':'robot_mount'}

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''): h.update(b)
 return h.hexdigest()
def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=True)+'\n');tmp.replace(path)
def load_train():
 spec=importlib.util.spec_from_file_location('e3_reference_train_historical',SRC/'train.py')
 mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
 mod.CACHE=NCACHE;mod.OUT=OUT
 return mod

def main():
 import torch
 from PIL import Image
 from robotics_prompt_bank import build_text_prompts
 if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; do not substitute another visual encoder')
 OUT.mkdir(parents=True,exist_ok=True);FEATURE_CACHE.mkdir(parents=True,exist_ok=True)
 manifest=json.loads(MANIFEST.read_text());frames=manifest['frame_records']
 if len(frames)!=90 or sum(x['split']=='development' for x in frames)!=30 or sum(x['split']=='evaluation' for x in frames)!=60: raise RuntimeError('Historical frame manifest counts/split changed')
 src_hashes={x['source_rgb_gt_map_file']:x['source_rgb_gt_map_sha256'] for x in frames}
 for p,h in src_hashes.items():
  if not Path(p).is_file() or sha(p)!=h: raise RuntimeError(f'Historical RGB/oracle source hash mismatch: {p}')
 feature_path=FEATURE_CACHE/'block23_fp16.npy';done_path=FEATURE_CACHE/'done.npy'
 if feature_path.exists():
  features=np.load(feature_path,mmap_mode='r+',allow_pickle=False)
  if features.shape!=(90,261,1024) or features.dtype!=np.float16: raise RuntimeError('Cached historical feature shape/dtype mismatch')
 else:
  features=np.lib.format.open_memmap(feature_path,mode='w+',dtype=np.float16,shape=(90,261,1024));features[:]=0;features.flush()
 if done_path.exists(): done=np.load(done_path,mmap_mode='r+',allow_pickle=False)
 else:
  done=np.lib.format.open_memmap(done_path,mode='w+',dtype=np.uint8,shape=(90,));done[:]=0;done.flush()
 if done.shape!=(90,): raise RuntimeError('Historical feature completion bitmap malformed')
 tr=load_train();device=torch.device('cuda:0');native=tr.load_native();visual_meta={}
 missing_rows=np.flatnonzero(np.asarray(done)==0)
 if len(missing_rows):
  # This is the only deviation from the original cache-only instruction: the
  # old 90-frame benchmark never stored block-23 tensors. Reuse its saved RGB
  # and oracle masks exactly; do not generate labels or affect training.
  bundle=native.openvla_model(torch.device('cpu'));model,processor,vision,dino_extract,geometry,visual_meta=bundle
  if visual_meta.get('resolved_revision')!='962318cec55ac10993ff0f5f43eda9a270b4c873': raise RuntimeError('Historical extractor OpenVLA revision mismatch')
  dino_extract=dino_extract.to(device).eval()
  for p in dino_extract.parameters():p.requires_grad_(False)
  del model,vision,bundle
  from experiments.kv_cache.experiments.trackb_talk2dino_native.model import TimmTalk2DINOHook
  started=time.time()
  for row,r in enumerate(frames):
   if done[row]: continue
   src=Path(r['source_rgb_gt_map_file'])
   with np.load(src,allow_pickle=False) as z:
    inds=np.asarray(z['selected_indices']);locs=np.flatnonzero(inds==int(r['selected_frame_index']))
    if len(locs)!=1: raise RuntimeError(f'Frame index is not uniquely present in score map: {r}')
    rgb=np.asarray(z['rgb'][int(locs[0])],dtype=np.uint8)
   if rgb.shape!=(224,224,3): raise RuntimeError(f'Unexpected saved policy RGB geometry: {rgb.shape}')
   x,_=native.make_official_pixels(rgb,processor);x=x.to(device=device,dtype=next(dino_extract.parameters()).dtype)
   with torch.inference_mode(),TimmTalk2DINOHook(dino_extract) as hook:
    cap=hook.extract_from_one_normal_pass(x)
   seq=cap['block23_tokens']
   if tuple(seq.shape)!=(1,261,1024) or not torch.isfinite(seq).all(): raise RuntimeError(f'Bad historical native block-23 tensor {tuple(seq.shape)}')
   features[row]=seq[0].float().cpu().numpy().astype(np.float16);features.flush();done[row]=1;done.flush()
   if int(done.sum())%10==0 or int(done.sum())==90:
    atomic_json(OUT/'historical90_feature_progress.json',{'state':'extracting','completed':int(done.sum()),'total':90,'last_manifest_row':row,'elapsed_seconds':time.time()-started})
  del dino_extract,processor
 if int(done.sum())!=90: raise RuntimeError(f'Historical feature cache incomplete: {int(done.sum())}/90')
 feature_meta={'state':'complete','count':90,'shape':[90,261,1024],'dtype':'float16','sha256':sha(feature_path),'source_manifest_sha256':sha(MANIFEST),'source_score_map_sha256':{Path(k).name:v for k,v in src_hashes.items()},'openvla_revision':'962318cec55ac10993ff0f5f43eda9a270b4c873','preprocessing':'saved original E2 RGB passed through native.make_official_pixels and OpenVLA processor; no labels or source images regenerated','deviation':'evaluation-only feature extraction for the historical 90-frame benchmark because no exact cached block-23 rows existed; main training cache and training protocol unchanged'}
 atomic_json(OUT/'historical90_features_manifest.json',feature_meta)
 # Construct per-frame inputs using the exact historical query text/roles and GT.
 records=[]
 for r in frames:
  with np.load(r['source_rgb_gt_map_file'],allow_pickle=False) as z:
   loc=int(np.flatnonzero(np.asarray(z['selected_indices'])==int(r['selected_frame_index']))[0])
   queries=json.loads(str(z['queries_json'].item()));role_keys=json.loads(str(z['role_keys_json'].item()))
   roles_all=np.asarray(z['role_gt'][loc],dtype=np.float32);role_lookup={k:roles_all[i] for i,k in enumerate(role_keys)}
   roles=np.stack([role_lookup.get(ROLE_TO_KEY[k],np.zeros(256,np.float32)) for k in tr.ROLE_NAMES])
   records.append({'manifest':r,'loc':loc,'queries':queries,'task':np.asarray(z['relevant_gt'][loc],np.float32),'valid':np.asarray(z['valid'][loc],np.float32),'roles':roles,'rgb':np.asarray(z['rgb'][loc],np.uint8)})
 # Cache both text variants per task/query set; one embedding per original query.
 from experiments.kv_cache.experiments.trackb_talk2dino_native.model import OpenAIClipTextTower
 clip=OpenAIClipTextTower();clip.load_openai_state(Path('/opt/openvla/cache/models/openai/clip/ViT-B-16.pt'));clip.eval().to(device)
 for p in clip.parameters():p.requires_grad_(False)
 tokenizer=native.official_clip_tokens;text_cache={'original_e3':{},'robotics_prompts':{}}
 for rec in records:
  task=rec['manifest']['task_id']; key=task
  if key in text_cache['original_e3']:continue
  qs=rec['queries'];phrases=[q['text'] for q in qs]
  oldtexts=[t.format(q) for q in phrases for t in OLD_TEMPLATES]
  newtexts=[p for q in qs for p in build_text_prompts(q['text'],q['role'])]
  with torch.inference_mode():
   old=clip.encode_text(tokenizer(oldtexts).to(device)).float().reshape(len(qs),7,512).mean(1)
   new=clip.encode_text(tokenizer(newtexts).to(device)).float().reshape(len(qs),3,512).mean(1)
  text_cache['original_e3'][key]=old.cpu();text_cache['robotics_prompts'][key]=new.cpu()
 # Load the completed model checkpoints. Original and new use the exact same cached visual features.
 native,dino,block0,norm,proj0,meta=tr.init_models(device)
 if meta.get('openvla_revision')!='962318cec55ac10993ff0f5f43eda9a270b4c873': raise RuntimeError('OpenVLA revision differs from original E3 cache')
 oldck=torch.load(OCACHE/'checkpoints/best_development.pt',map_location='cpu',weights_only=False)
 newck=torch.load(NCACHE/'checkpoints/best_development.pt',map_location='cpu',weights_only=False)
 models={}
 for name,ck in [('original_e3',oldck),('robotics_prompts',newck)]:
  b=__import__('copy').deepcopy(block0).eval();p=__import__('copy').deepcopy(proj0).eval();b.load_state_dict(ck['block']);p.load_state_dict(ck['projection']);models[name]=(b,p)
 qmax=12; imax=32
 predictions={n:{'raw':[],'clean':[],'query_raw':[],'query_clean':[],'query_valid':[],'query_role_ids':[]} for n in models}
 for i,rec in enumerate(records):
  seq=torch.from_numpy(np.asarray(features[i]).copy())[None].to(device=device,dtype=torch.float32)
  for name,(block,proj) in models.items():
   text=text_cache[name][rec['manifest']['task_id']][None].to(device=device,dtype=torch.float32)
   with torch.inference_mode():
    y,att=tr.compute_attention(block,seq);patch=norm(y)[:,5:,:].float();qv=torch.ones((1,text.shape[1]),dtype=torch.bool,device=device)
    _,raw,clean=tr.scores(native,proj,patch,att,text,qv)
   qraw=np.zeros((qmax,256),np.float32);qclean=np.zeros((qmax,256),np.float32);qv=np.zeros(qmax,bool);qr=np.full(qmax,-1,np.int64)
   nq=len(rec['queries'])
   if nq>qmax: raise RuntimeError(f'Historical task has {nq} queries, exceeds original E3 limit {qmax}')
   qraw[:nq]=raw[0].cpu().numpy();qclean[:nq]=clean[0].cpu().numpy();qv[:nq]=True
   for qi,qspec in enumerate(rec['queries']):
    role=qspec['role']
    # The historical benchmark used one intentionally coarser
    # destination_or_fixture prompt. Keep the query in the global union, but
    # do not assign it to either finer role in role-specific diagnostics.
    qr[qi]=tr.ROLE_NAMES.index(role) if role in tr.ROLE_NAMES else -1
   predictions[name]['query_raw'].append(qraw);predictions[name]['query_clean'].append(qclean)
   predictions[name]['query_valid'].append(qv);predictions[name]['query_role_ids'].append(qr)
   predictions[name]['raw'].append(raw.max(1).values[0].cpu().numpy())
   predictions[name]['clean'].append(clean.max(1).values[0].cpu().numpy())
 # Development-only operating-point selection, then paired holdout evaluation.
 dev=np.asarray([i for i,r in enumerate(records) if r['manifest']['split']=='development'],dtype=np.int64)
 evl=np.asarray([i for i,r in enumerate(records) if r['manifest']['split']=='evaluation'],dtype=np.int64)
 task=np.stack([r['task'] for r in records]);valid=np.stack([r['valid'] for r in records]);roles=np.stack([r['roles'] for r in records])
 fixed=[.409,.429,.430,.450,.475,.500];selected={};results=[]
 for name in models:
  devpred={'raw':np.stack(predictions[name]['raw'])[dev],'clean':np.stack(predictions[name]['clean'])[dev],'query_raw':np.stack(predictions[name]['query_raw'])[dev],'query_clean':np.stack(predictions[name]['query_clean'])[dev],'query_valid':np.stack(predictions[name]['query_valid'])[dev],'query_role_ids':np.stack(predictions[name]['query_role_ids'])[dev],'instances':np.zeros((len(dev),imax,256),np.float32),'instance_valid':np.zeros((len(dev),imax),bool),'instance_roles':np.full((len(dev),imax),-1,np.int64),'instance_query_ids':np.full((len(dev),imax),-1,np.int64),'task':task[dev],'valid':valid[dev],'roles':roles[dev]}
  selected[name]=tr.select_operating(devpred)
  for split,idx in [('development',dev),('evaluation',evl)]:
   for post in ('raw','clean'):
    ts=sorted(set(fixed+[float(selected[name][post]['threshold'])]))
    for i in idx:
     pred=np.asarray(predictions[name][post][i],dtype=np.float32)[None]
     for th in ts:
      m=tr.fractional_metrics(pred,task[i:i+1],valid[i:i+1],th)
      b=tr.binary_token_metrics(pred,task[i:i+1],valid[i:i+1],th)
      results.append({'variant':name,'split':split,'map':post,'threshold':th,'uid':f"{records[i]['manifest']['task_id']}|{records[i]['manifest']['demo']}|{records[i]['manifest']['selected_frame_index']}",'task_id':records[i]['manifest']['task_id'],'demo':records[i]['manifest']['demo'],'frame_index':records[i]['manifest']['selected_frame_index'],**{f'frac_{k}':v for k,v in m.items()},**{f'token_{k}':v for k,v in b.items() if k not in ('threshold','tp','fp','fn','tn')},'tp':b['tp'],'fp':b['fp'],'fn':b['fn'],'tn':b['tn']})
 csvpath=OUT/'historical90_paired_per_frame.csv'
 with csvpath.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
 summary={'status':'complete','count':90,'development':30,'evaluation':60,'manifest_sha256':sha(MANIFEST),'feature_manifest':feature_meta,'variants':{n:{'checkpoint_sha256':sha(OCACHE/'checkpoints/best_development.pt') if n=='original_e3' else sha(NCACHE/'checkpoints/best_development.pt'),'development_selected_operating_points':selected[n]} for n in models},'thresholds_fixed':list(fixed),'evaluation_protocol':'same saved RGB, oracle labels, DINO block-23 feature shard, query text/role/order, and DINO processor; model-specific thresholds selected only on 30 development images; 60 heldout images reported independently','training_unchanged':True,'labels_regenerated':False,'visual_feature_regeneration_exception':'90-frame evaluation-only OpenVLA block-23 feature shard generated after main training to enable the explicitly requested historical paired benchmark; neither training visual cache nor model weights changed'}
 for name in models:
  summary['variants'][name]['evaluation_metrics']={}
  for post in ('raw','clean'):
   th=float(selected[name][post]['threshold']);arr=np.stack(predictions[name][post])[evl]
   summary['variants'][name]['evaluation_metrics'][post]={'development_threshold':th,'pooled_fractional':tr.fractional_metrics(arr,task[evl],valid[evl],th),'role_recall':tr.role_recalls(arr,roles[evl],valid[evl],th),'mean_per_frame_fractional':{k:float(np.nanmean([tr.fractional_metrics(arr[j:j+1],task[i:i+1],valid[i:i+1],th)[k] for j,i in enumerate(evl)])) for k in ('fg_recall','fg_precision','fg_iou','bg_recall','bg_precision','bg_iou','bg_coverage')}}
 atomic_json(OUT/'historical90_paired_summary.json',summary)
 print('[HISTORICAL90_PAIRED_COMPLETE]',json.dumps({'eval_frames':60,'orig_raw':summary['variants']['original_e3']['evaluation_metrics']['raw']['pooled_fractional'],'robotics_raw':summary['variants']['robotics_prompts']['evaluation_metrics']['raw']['pooled_fractional']}),flush=True)

if __name__=='__main__':main()
