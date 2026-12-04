#!/usr/bin/env python3
"""Freeze E3 Expanded COCO/LIBERO splits and replay demonstrations into paired labels.

All simulator labels are generated from recorded MuJoCo states; demonstration
actions are never executed. Large data remains in the ignored cache.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, re, sys, time
from pathlib import Path

import h5py
import numpy as np

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
REPO=Path('/opt/openvla')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_expanded'
CACHE=Path('/opt/openvla/cache/datasets/talk2dino_openvla_e3_expanded')
COCO=Path('/opt/openvla/cache/datasets/talk2dino/coco2014')
H5ROOT=Path('/opt/openvla/cache/datasets/libero_ground_truth_v2_official')
TASK_MANIFEST=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_siglip/training_v2_20261118/libero_ground_truth_e2_completion/libero_task_manifest.json'
BENCH_MANIFEST=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_multicategory/frame_manifest.json'
HF_REV='f13aa24a3da8c43c7225569f28c562979fa0e35a'
NOVEL_FILES=[
 'libero_90/KITCHEN_SCENE3_put_the_moka_pot_on_the_stove_demo.hdf5',
 'libero_90/LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray_demo.hdf5',
 'libero_90/LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate_demo.hdf5',
 'libero_90/STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy_demo.hdf5',
 'libero_90/STUDY_SCENE1_pick_up_the_yellow_and_white_mug_and_place_it_to_the_right_of_the_caddy_demo.hdf5',
 'libero_90/KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet_and_put_the_black_bowl_on_top_of_it_demo.hdf5',
]

def sha_file(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''): h.update(b)
 return h.hexdigest()
def atomic_json(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 with t.open('w') as f: json.dump(x,f,indent=2,sort_keys=True,default=str);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def atomic_npz(p,**x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 with t.open('wb') as f:np.savez_compressed(f,**x);f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def slug(s): return re.sub(r'[^A-Za-z0-9_-]','_',s)

def load_helper():
 sys.path.insert(0,str(ROOT));sys.path.insert(0,str(REPO))
 import experiments.kv_cache
 experiments.kv_cache.__path__.append(str(ROOT/'experiments/kv_cache'))
 import experiments.kv_cache.experiments
 experiments.kv_cache.experiments.__path__.append(str(ROOT/'experiments/kv_cache/experiments'))
 path=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_siglip/transfer_validation/libero_demo_ground_truth.py'
 spec=importlib.util.spec_from_file_location('e3x_libero_helper',path)
 m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
 return m

def coco_manifest():
 """Deterministically choose 40k images with per-class quotas and small-object bias."""
 ann_dir=COCO/'annotations2014'; inst=ann_dir/'instances_train2014.json'; caps=ann_dir/'captions_train2014.json'
 if not inst.is_file() or not caps.is_file(): raise FileNotFoundError(f'COCO annotations absent: {inst}, {caps}')
 d=json.loads(inst.read_text()); images={int(i['id']):i for i in d['images']}
 cats={int(c['id']):c['name'] for c in d['categories']}
 rows={i:{'cats':set(),'small':0,'areas':[]} for i in images}
 for a in d['annotations']:
  i=int(a['image_id']); c=int(a['category_id']); area=float(a.get('area',0))
  if i not in rows or int(a.get('iscrowd',0)): continue
  rows[i]['cats'].add(c); rows[i]['areas'].append(area)
  if area < 32*32: rows[i]['small']+=1
 rng=np.random.default_rng(20261129); all_ids=np.array(sorted(images),dtype=np.int64); order=rng.permutation(all_ids)
 rank={int(i):int(j) for j,i in enumerate(order)}
 selected=set()
 # Category-aware reserve; small-object images are preferred within each class.
 for c in sorted(cats):
  candidates=[i for i in rows if c in rows[i]['cats']]
  candidates.sort(key=lambda i:(-rows[i]['small'],rank[i]))
  for i in candidates:
   if len(selected)>=40000: break
   selected.add(i)
   if sum(c in rows[j]['cats'] for j in selected)>=450: break
  if len(selected)>=40000: break
 if len(selected)<40000:
  for i in order:
   selected.add(int(i))
   if len(selected)==40000:break
 ids=sorted(selected,key=lambda i:rank[i])
 cap=json.loads(caps.read_text()); captions=[a for a in cap['annotations'] if int(a['image_id']) in selected]
 cat_freq={str(c):sum(c in rows[i]['cats'] for i in selected) for c in sorted(cats)}
 ann_dist={'small_lt_32sq':0,'medium_32_96sq':0,'large_gt_96sq':0}
 for a in d['annotations']:
  if int(a['image_id']) not in selected or int(a.get('iscrowd',0)):continue
  area=float(a.get('area',0))
  ann_dist['small_lt_32sq' if area<32**2 else ('medium_32_96sq' if area<96**2 else 'large_gt_96sq')]+=1
 val_ids=sorted(int(x['id']) for x in json.loads((ann_dir/'instances_val2014.json').read_text())['images'])
 # Fixed deterministic val2014 partitions, stratified by category presence; this is metadata-only.
 vd=json.loads((ann_dir/'instances_val2014.json').read_text()); present={int(x['id']):set() for x in vd['images']}
 for a in vd['annotations']:
  if not a.get('iscrowd'):present[int(a['image_id'])].add(int(a['category_id']))
 vrng=np.random.default_rng(123); cat_lists={c:[i for i in val_ids if c in present[i]] for c in cats}
 dev=set(); test=set()
 for c,ls in cat_lists.items():
  ls=list(np.array(ls)[vrng.permutation(len(ls))])
  dev.update(map(int,ls[:20]));test.update(map(int,ls[20:120]))
 dev=sorted(dev)[:500];test=sorted(test-set(dev))[:1000]
 if len(dev)<200 or len(test)<500: raise RuntimeError('Insufficient disjoint COCO validation subset')
 manifest={'schema_version':1,'status':'complete','seed':20261129,'selection':'deterministic per-category reserve of 450 images, prioritizing images with small instances, then seeded fill to 40,000','split':'COCO train2014 only; validation drawn separately from val2014','images_total_train':len(images),'selected_train_image_count':len(ids),'selected_image_ids':ids,'caption_count':len(captions),'caption_ids':[int(a['id']) for a in captions],'caption_image_ids':[int(a['image_id']) for a in captions],'category_names':cats,'selected_image_category_presence':cat_freq,'instance_size_counts':ann_dist,'val2014_dev_image_ids':dev,'val2014_final_image_ids':test,'val2014_dev_count':len(dev),'val2014_final_count':len(test),'instances_train_sha256':sha_file(inst),'captions_train_sha256':sha_file(caps),'instances_val_sha256':sha_file(ann_dir/'instances_val2014.json'),'caption_coverage_policy':'all selected-image annotations preserved in the manifest and feature table; per-epoch selection rotates deterministically among image captions'}
 manifest['manifest_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 atomic_json(OUT/'coco_dataset_manifest.json',manifest);atomic_json(CACHE/'coco_dataset_manifest.json',manifest)
 print(f'[COCO_MANIFEST] images={len(ids)} captions={len(captions)} val_dev={len(dev)} val_final={len(test)}',flush=True)
 return manifest

def coco_targets(manifest):
 """Cache per-image/category fractional 16x16 COCO instance occupancy labels."""
 try: from pycocotools.coco import COCO as CocoAPI
 except Exception as e: raise RuntimeError(f'pycocotools required for genuine COCO masks: {e}')
 from PIL import Image
 ann_dir=COCO/'annotations2014'
 categories=manifest['category_names']
 def build(split,ids):
  name='instances_train2014.json' if split=='train' else 'instances_val2014.json';api=CocoAPI(str(ann_dir/name))
  image_meta=api.imgs;anns_by={int(i):[] for i in ids}
  for a in api.dataset['annotations']:
   i=int(a['image_id'])
   if i in anns_by:anns_by[i].append(a)
  targets=[];cats=[];image_idx=[];offsets=[0];valid_rows=[];category_counts={}
  for ix,image_id in enumerate(ids):
   meta=image_meta.get(int(image_id));
   if meta is None: raise RuntimeError(f'COCO image metadata missing: {split}/{image_id}')
   valid=np.ones((224,224),np.float32); unions={}
   for a in anns_by[int(image_id)]:
    mask=api.annToMask(a).astype(np.uint8)
    if mask.shape!=(224,224):mask=np.asarray(Image.fromarray(mask).resize((224,224),Image.Resampling.NEAREST),np.uint8)
    if int(a.get('iscrowd',0)):
     valid*=1-mask.astype(np.float32)
    else:
     c=int(a['category_id']);unions[c]=np.maximum(unions.get(c,np.zeros((224,224),np.uint8)),mask)
   # area pooling follows exact square input geometry and keeps fractional boundaries.
   vp=valid.reshape(16,14,16,14).mean(axis=(1,3)).reshape(256)
   valid_rows.append(vp.astype(np.float16))
   for c,m in sorted(unions.items()):
    yp=m.reshape(16,14,16,14).mean(axis=(1,3)).reshape(256)
    if yp.sum()<=0:continue
    targets.append(yp.astype(np.float16));cats.append(c);image_idx.append(ix);category_counts[str(c)]=category_counts.get(str(c),0)+1
   offsets.append(len(targets))
   if (ix+1)%1000==0:print(f'[COCO_MASKS] {split} {ix+1}/{len(ids)}',flush=True)
  out=CACHE/'targets'/f'coco_{split}_fractional.npz';out.parent.mkdir(parents=True,exist_ok=True)
  atomic_npz(out,image_ids=np.asarray(ids,np.int64),offsets=np.asarray(offsets,np.int64),category_ids=np.asarray(cats,np.int64),image_rows=np.asarray(image_idx,np.int32),targets=np.asarray(targets,np.float16),valid=np.asarray(valid_rows,np.float16),category_counts_json=np.asarray(json.dumps(category_counts,sort_keys=True)),ignore_policy=np.asarray('crowd pixels excluded by fractional valid-region occupancy'),target_geometry=np.asarray('OpenVLA direct resize to 224; nearest mask resize; 14x14 area pooling to 16x16 fractional occupancy'))
  return {'path':str(out),'image_count':len(ids),'category_rows':len(targets),'category_counts':category_counts,'sha256':sha_file(out)}
 return {'train':build('train',manifest['selected_image_ids']),'development':build('val',manifest['val2014_dev_image_ids']),'final':build('val',manifest['val2014_final_image_ids'])}

def task_rows(helper, smoke=False):
 old=json.loads(TASK_MANIFEST.read_text()); old_bench=json.loads(BENCH_MANIFEST.read_text())
 old_dev=[x for x in old['tasks'] if x.get('split')=='development']
 excluded={}
 for r in old_bench.get('selection',old_bench.get('frame_records',[])):
  tid=r.get('task_id') or f"{r.get('suite')}/{r.get('task',r.get('task_name'))}"
  excluded.setdefault(tid,set()).add(str(r.get('demo')))
 rows=[]
 for x in old_dev:
  rec={'suite':x['suite'],'file_name':Path(x['hdf5_repo_path']).name,'task_id':x['task_id'],'hdf5_path':str(H5ROOT/x['hdf5_repo_path']),'hdf5_repo_path':x['hdf5_repo_path'],'instruction':x['instruction'],'bddl_path':str(Path('/opt/LIBERO/libero/libero/bddl_files')/x['suite']/(Path(x['hdf5_repo_path']).name.replace('_demo.hdf5','.bddl'))),'is_new_task_identity':False}
  rows.append(rec)
 # Download only the six selected official LIBERO-90 task archives (about 4.7 GB).
 from huggingface_hub import HfApi, hf_hub_download
 api=HfApi()
 total_expected=0
 metas={}
 for rel in NOVEL_FILES:
  info=api.get_paths_info('yifengzhu-hf/LIBERO-datasets',[rel],repo_type='dataset',revision=HF_REV)[0]
  if not getattr(info,'lfs',None): raise RuntimeError(f'No LFS integrity metadata for {rel}')
  metas[rel]=(int(info.size),str(info.lfs.sha256));total_expected+=int(info.size)
 free=__import__('shutil').disk_usage(CACHE).free if CACHE.exists() else __import__('shutil').disk_usage('/opt/openvla/cache').free
 if free < total_expected+10*1024**3: raise RuntimeError(f'Insufficient space for selected HDF5s: free={free} required={total_expected}')
 downloaded=[]
 for rel in NOVEL_FILES:
  size,sha=metas[rel]; dest=CACHE/'libero_hdf5'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists() or dest.stat().st_size!=size or sha_file(dest)!=sha:
   got=Path(hf_hub_download(repo_id='yifengzhu-hf/LIBERO-datasets',repo_type='dataset',filename=rel,revision=HF_REV,local_dir=str(CACHE/'libero_hdf5')))
   dest=got
  if dest.stat().st_size!=size or sha_file(dest)!=sha: raise RuntimeError(f'HDF5 checksum failed: {rel}')
  downloaded.append({'repo_path':rel,'path':str(dest),'size_bytes':size,'sha256':sha,'revision':HF_REV})
  # Extract instruction from official schema and pair exact installed BDDL.
  with h5py.File(dest,'r') as f:
   info=f['data'].attrs.get('problem_info','{}')
   if isinstance(info,bytes):info=info.decode()
   try:info=json.loads(info)
   except Exception:info={}
   instruction=info.get('language_instruction') or ''
  suite,filename=rel.split('/',1)
  bddl=Path('/opt/LIBERO/libero/libero/bddl_files')/suite/filename.replace('_demo.hdf5','.bddl')
  if not bddl.is_file():raise FileNotFoundError(f'No BDDL for selected HDF5: {bddl}')
  rows.append({'suite':suite,'file_name':filename,'task_id':f"{suite}/{filename.removesuffix('_demo.hdf5')}",'hdf5_path':str(dest),'hdf5_repo_path':rel,'instruction':instruction,'bddl_path':str(bddl),'is_new_task_identity':True,'hdf5_sha256':sha})
 # Verify exact count and task diversity.
 if len(rows)!=12:raise RuntimeError(f'Expected 12 train task identities, got {len(rows)}')
 return rows,excluded,downloaded,old

def make_splits(task, excluded, seed=123):
 with h5py.File(task['hdf5_path'],'r') as f:
  demos=sorted(k for k in f['data'].keys() if re.fullmatch(r'demo_\d+',k))
 available=[d for d in demos if d not in excluded.get(task['task_id'],set())]
 rng=np.random.default_rng(seed+int(hashlib.sha1(task['task_id'].encode()).hexdigest()[:8],16));perm=list(np.array(available)[rng.permutation(len(available))])
 if len(perm)<24:raise RuntimeError(f'Too few demonstrations after exclusions: {task["task_id"]} {len(perm)}')
 return {'train':perm[:16],'development':perm[16:20],'demo_holdout':perm[20:24],'unused':perm[24:]}

def split_reserved_holdout(old_manifest, train_tasks, excluded):
 train_ids={t['task_id'] for t in train_tasks};out=[]
 for t in old_manifest['tasks']:
  if t.get('split')!='held_out' or t['task_id'] in train_ids:continue
  path=H5ROOT/t['hdf5_repo_path']
  if not path.is_file():continue
  with h5py.File(path,'r') as f:demos=sorted(k for k in f['data'] if re.fullmatch(r'demo_\d+',k))
  avail=[d for d in demos if d not in excluded.get(t['task_id'],set())]
  out.append({'task_id':t['task_id'],'suite':t['suite'],'instruction':t['instruction'],'hdf5_path':str(path),'hdf5_repo_path':t['hdf5_repo_path'],'bddl_path':str(Path('/opt/LIBERO/libero/libero/bddl_files')/t['suite']/(Path(t['hdf5_repo_path']).name.replace('_demo.hdf5','.bddl'))),'demos':avail[:4],'hdf5_sha256':t.get('hdf5_sha256')})
 return out

def role_keys(role):
 return {'manipulated_object':['manipulated_objects'],'destination_or_fixture':['destination_objects','task_relevant_fixtures'],'task_fixture':['task_relevant_fixtures'],'mentioned_context_object':['task_relevant_objects'],'instruction_fallback':['task_relevant_objects'],'robot_arm':['robot_arm'],'robot_gripper':['robot_gripper']}.get(role,['task_relevant_objects'])
def query_specs(helper,task):
 q=helper.instruction_phrases(task.get('instruction',''))
 for x in q:x['gt_keys']=role_keys(x['role'])
 return q

def render_libero(helper, tasks, oldmanifest, excluded, smoke=False):
 from pathlib import Path
 cache_root=CACHE/'libero_labels';cache_root.mkdir(parents=True,exist_ok=True)
 geometry={'resize_size':[224,224],'resize_interpolation':3,'crop_size':(224,224),'letterbox':False,'letterbox_fill':None,'resize_strategy':'resize-naive','processor_type':'PrismaticImageProcessor'}
 plans=[]
 for ti,t in enumerate(tasks):
  split=make_splits(t,excluded)
  # 16 x 63 samples gives 1008 images/task: 12,096 total across 12 identities.
  for sp in ('train','development','demo_holdout'):
   demos=split[sp]
   for di,demo in enumerate(demos):plans.append((t,sp,demo,63 if sp=='train' else 48))
 held=split_reserved_holdout(oldmanifest,tasks,excluded)
 for t in held:
  for d in t['demos']:plans.append((t,'task_disjoint_holdout',d,48))
 if smoke: plans=plans[:1]
 status={'status':'running','stage':'libero_render','completed_demos':0,'total_demos':len(plans),'completed_frames':0,'total_frames':sum(x[3] for x in plans)}
 atomic_json(OUT/'libero_render_status.json',status)
 import sys
 sys.path.insert(0,str(ROOT));sys.path.insert(0,str(REPO))
 sys.path.insert(0,'/opt/LIBERO');sys.path.insert(0,'/opt/robosuite')
 from libero.libero import benchmark
 records=[]
 for ti,(task,split,demo,n_pick) in enumerate(plans):
  dest=cache_root/split/slug(task['task_id'])/f'{demo}.npz';dest.parent.mkdir(parents=True,exist_ok=True)
  hs=task.get('hdf5_sha256') or sha_file(task['hdf5_path'])
  if dest.is_file():
   try:
    with np.load(dest,allow_pickle=False) as z:
     if z['rgb'].shape==(n_pick,224,224,3) and str(z['hdf5_sha256'].item())==hs:
      status['completed_demos']+=1;status['completed_frames']+=n_pick;records.append({'task_id':task['task_id'],'split':split,'demo':demo,'path':str(dest),'count':n_pick,'hdf5_sha256':hs,'cached':True});continue
   except Exception:pass
  specs=query_specs(helper,task);role_info=helper.parse_bddl_roles(Path(task['bddl_path']))
  env,bddl=helper.setup_segmentation_env(task,Path('/opt/LIBERO'),224)
  try:
   with h5py.File(task['hdf5_path'],'r') as f:
    g=f[f'data/{demo}'];states=np.asarray(g['states'],np.float64);xml=g.attrs['model_file']
    if isinstance(xml,bytes):xml=xml.decode()
   if len(states)<n_pick:raise RuntimeError(f'{task["task_id"]}:{demo} only {len(states)} states for {n_pick} samples')
   indices=np.unique(np.rint(np.linspace(0,len(states)-1,n_pick)).astype(np.int32))
   if len(indices)!=n_pick:raise RuntimeError('Nonunique evenly-spaced state indices')
   names=helper.prepare_demo_env(env,xml,libero_root=Path('/opt/LIBERO'),robosuite_root=Path('/opt/robosuite'))
   if states.shape[1]!=env.env.sim.get_state().flatten().shape[0]:raise RuntimeError(f'State schema mismatch {task["task_id"]}:{demo}')
   rgb_rows=[];q_rows=[];rel_rows=[];valid_rows=[];role_rows=[]
   for ix in indices:
    env.env.sim.set_state_from_flattened(states[ix]);env.env.sim.forward();env.check_success();env.env._post_process();env.env._update_observables(force=True)
    obs=env.env._get_observations();rgb=np.asarray(obs['agentview_image']).copy();seg=np.asarray(obs['agentview_segmentation_instance']).squeeze(-1).astype(np.int32)
    if rgb.shape!=(224,224,3) or seg.shape!=(224,224):raise RuntimeError(f'Paired render dimensions mismatch {rgb.shape}/{seg.shape}')
    masks,_,joint=helper.grid_masks(seg,names,role_info,geometry);cats=[]
    for spec in specs:
     m=np.zeros(256,np.float32)
     for key in spec['gt_keys']:m=np.maximum(m,np.asarray(masks.get(key,np.zeros(256,np.float32))))
     cats.append(m)
    rgb_rows.append(rgb.astype(np.uint8));q_rows.append(cats);rel_rows.append(np.asarray(joint[0],np.float32));valid_rows.append(np.asarray(joint[1],np.float32))
    role_rows.append(np.stack([np.asarray(masks.get(k,np.zeros(256,np.float32))) for k in ('manipulated_objects','destination_objects','task_relevant_fixtures','robot_arm','robot_gripper')]))
   if not np.asarray(rel_rows).sum():raise RuntimeError(f'Zero task-relevant foreground across chunk {task["task_id"]}:{demo}; role definition must be audited')
   states_sha=hashlib.sha256(np.ascontiguousarray(states[indices]).tobytes()).hexdigest()
   atomic_npz(dest,rgb=np.asarray(rgb_rows),gt=np.asarray(q_rows,np.float16),relevant=np.asarray(rel_rows,np.float16),valid=np.asarray(valid_rows,np.float16),role_masks=np.asarray(role_rows,np.float16),frame_indices=indices,queries_json=np.asarray(json.dumps(specs,sort_keys=True)),instruction=np.asarray(task['instruction']),task_id=np.asarray(task['task_id']),suite=np.asarray(task['suite']),demo=np.asarray(demo),hdf5_sha256=np.asarray(hs),states_sha256=np.asarray(states_sha))
   rec={'task_id':task['task_id'],'split':split,'demo':demo,'path':str(dest),'count':n_pick,'frame_indices':indices.tolist(),'hdf5_sha256':hs,'states_sha256':states_sha,'cached':False};records.append(rec)
   status['completed_demos']+=1;status['completed_frames']+=n_pick;status['current']=f'{task["task_id"]}:{split}:{demo}';atomic_json(OUT/'libero_render_status.json',status)
   print(f'[LIBERO] {status["completed_demos"]}/{len(plans)} {status["current"]} frames={status["completed_frames"]}',flush=True)
  finally:env.close()
 manifest={'schema_version':1,'status':'complete' if not smoke else 'smoke','frame_size':[224,224],'grid':[16,16],'split_unit':'whole demonstration','actions_applied':False,'state_sampling':'uniform unique simulator states; 63 train per demo, 48 dev/holdout','training_image_count':sum(x['count'] for x in records if x['split']=='train'),'target_training_images':12000,'task_identity_count':12,'tasks_train':[t['task_id'] for t in tasks],'task_disjoint_holdout_tasks':[t['task_id'] for t in held],'downloaded_official_tasks':[{'repo_path':x['repo_path'],'sha256':x['sha256'],'revision':x['revision']} for x in oldmanifest.get('new_downloads',[])],'records':records,'source_manifest_sha256':oldmanifest.get('manifest_sha256'),'benchmark_manifest_sha256':sha_file(BENCH_MANIFEST)}
 manifest['manifest_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest();atomic_json(OUT/'libero_dataset_manifest.json',manifest);atomic_json(CACHE/'libero_dataset_manifest.json',manifest)
 return manifest

def main():
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--manifests-only',action='store_true');a=p.parse_args()
 OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
 cm=coco_manifest();cm['mask_targets']=coco_targets(cm);cm['manifest_sha256']=hashlib.sha256(json.dumps(cm,sort_keys=True,separators=(',',':')).encode()).hexdigest();atomic_json(OUT/'coco_dataset_manifest.json',cm);atomic_json(CACHE/'coco_dataset_manifest.json',cm)
 helper=load_helper();tasks,excluded,downloads,old=task_rows(helper,a.smoke)
 # Download integrity provenance and task split are preserved in output.
 plans=[]
 for t in tasks:plans.append({'task_id':t['task_id'],'suite':t['suite'],'instruction':t['instruction'],'hdf5_path':t['hdf5_path'],'hdf5_repo_path':t['hdf5_repo_path'],'hdf5_sha256':t.get('hdf5_sha256') or sha_file(t['hdf5_path']),'is_new_task_identity':t['is_new_task_identity'],'split_demos':make_splits(t,excluded)})
 libero_manifest={'schema_version':1,'status':'planned','source_huggingface_dataset':'yifengzhu-hf/LIBERO-datasets','source_revision':HF_REV,'training_task_count':len(tasks),'training_tasks':plans,'excluded_benchmark_demos':{k:sorted(v) for k,v in excluded.items()},'previously_reserved_task_disjoint_holdout':split_reserved_holdout(old,tasks,excluded),'new_downloads':downloads,'no_actions_applied':True,'target_train_images':12000,'sample_counts':{'train':len(tasks)*16*63,'development':len(tasks)*4*48,'demo_holdout':len(tasks)*4*48}}
 libero_manifest['manifest_sha256']=hashlib.sha256(json.dumps(libero_manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest();atomic_json(OUT/'libero_dataset_manifest.json',libero_manifest);atomic_json(CACHE/'libero_dataset_plan.json',libero_manifest)
 if not a.manifests_only:
  helper=load_helper();rendered=render_libero(helper,tasks,libero_manifest,excluded,a.smoke)
  atomic_json(OUT/'libero_dataset_manifest.json',rendered)
 print('[PREPARE_DONE]',flush=True)
if __name__=='__main__':main()
