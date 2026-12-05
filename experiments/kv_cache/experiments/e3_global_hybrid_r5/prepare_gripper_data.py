#!/usr/bin/env python3
"""Build a demo-disjoint RGB-to-gripper-keypoint set from recorded LIBERO states.

Labels are projected from MuJoCo's gripper0_grip_site (between the fingers),
not inferred from oracle masks. A paired rendered segmentation audit checks
the camera convention and OpenVLA 180-degree/crop mapping on held-out demos.
"""
from __future__ import annotations
import hashlib, json, os, sys, time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
REPO=Path('/opt/openvla')
CACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded')
DATA=CACHE/'gripper_keypoint_v1'
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation'
MANIFEST=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded/dataset_manifest_public.json'
RECORDS=CACHE/'records.json'
TRAIN_COUNT=5000

def sha_file(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
 with tmp.open('w') as f:json.dump(obj,f,indent=2,sort_keys=True,default=str);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def select_balanced(records, target):
 groups=defaultdict(list)
 for r in records: groups[(r['task_id'],r['demo'])].append(r)
 keys=sorted(groups); base,extra=divmod(target,len(keys)); selected=[]
 for i,key in enumerate(keys):
  rows=sorted(groups[key],key=lambda r:int(r['frame_index'])); take=base+(i<extra)
  if len(rows)<take: raise RuntimeError(f'{key} has {len(rows)} frames, needs {take}')
  ix=np.rint(np.linspace(0,len(rows)-1,take)).astype(int)
  selected.extend(rows[int(j)] for j in ix)
 if len(selected)!=target: raise RuntimeError(f'balanced sampler selected {len(selected)} != {target}')
 return selected
def policy_rgb_from_raw(raw):
 from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import policy_image_from_observation
 return policy_image_from_observation({'agentview_image':np.asarray(raw,dtype=np.uint8)},True)

def main():
 sys.path[:0]=[str(ROOT),str(REPO),'/opt/LIBERO','/opt/robosuite']
 from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import project_world_to_camera_pixel,transform_raw_point_to_policy
 from experiments.kv_cache.experiments.oracle_foreground_mask import policy_mask
 from experiments.kv_cache.experiments.trackb_talk2dino_openvla_adaptation.e3_libero_expanded import prepare
 m=json.load(open(MANIFEST)); records=json.load(open(RECORDS))
 new_ids={x['task_id']:x for x in m['new_train_tasks']}
 train_all=[r for r in records if r.get('split')=='train_new' and r['task_id'] in new_ids]
 train=select_balanced(train_all,TRAIN_COUNT)
 dev=[r for r in records if r.get('split')=='development' and r['task_id'] in new_ids]
 held=[r for r in records if r.get('split')=='demo_holdout' and r['task_id'] in new_ids]
 if len({(r['task_id'],r['demo']) for r in train})!=192:raise RuntimeError('Expected 192 unique frozen train demonstrations')
 if ({(r['task_id'],r['demo']) for r in train}&{(r['task_id'],r['demo']) for r in dev+held}):raise RuntimeError('Train/dev/held-out demo leakage')
 rows=train+dev+held
 signature={'schema':1,'train_count':len(train),'dev_count':len(dev),'heldout_count':len(held),
  'manifest_sha256':sha_file(MANIFEST),'records_sha256':sha_file(RECORDS),
  'e3_epoch26_checkpoint_sha256':'7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4',
  'label_source':'MuJoCo site gripper0_grip_site projected into recorded agentview; never policy input',
  'image_transform':'HDF5 agentview RGB; OpenVLA 180-degree rotation, Lanczos resize 224, center crop 0.9 area'}
 DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
 sp=DATA/'dataset_signature.json'
 if sp.exists() and json.load(open(sp))!=signature:raise RuntimeError('Existing detector dataset cache has different fingerprint; refusing reuse')
 atomic_json(sp,signature)
 # A complete, fingerprint-matched dataset must be reusable without replaying
 # all simulator demonstrations when a later detector stage is repaired.
 dataset_manifest=OUT/'detector_dataset_manifest.json'
 alignment_manifest=OUT/'spatial_alignment_validation.json'
 if dataset_manifest.is_file() and alignment_manifest.is_file():
  prior=json.load(open(dataset_manifest));alignment_prior=json.load(open(alignment_manifest))
  done_file=DATA/'label_done_u8.npy';valid_file=DATA/'label_valid_u8.npy'
  if (prior.get('status')=='complete' and prior.get('signature')==signature
      and prior.get('rows')==len(rows) and done_file.is_file() and valid_file.is_file()
      and alignment_prior.get('status')=='passed' and alignment_prior.get('heldout_overlay_count',0)>=30
      and len(list((OUT/'detector_alignment_overlays').glob('*.png')))>=30):
   done_cache=np.load(done_file,mmap_mode='r',allow_pickle=False)
   valid_cache=np.load(valid_file,mmap_mode='r',allow_pickle=False)
   if done_cache.shape==(len(rows),) and valid_cache.shape==(len(rows),) and np.all(done_cache==1):
    print(json.dumps({'status':'reused_complete','rows':len(rows),'valid_keypoints':int(valid_cache.sum()),
     'alignment_overlays':len(list((OUT/'detector_alignment_overlays').glob('*.png')))},indent=2),flush=True)
    return
 n=len(rows);rgbpath=DATA/'policy_rgb_u8.npy';coordpath=DATA/'policy_xy_f32.npy';labelpath=DATA/'label_done_u8.npy';validpath=DATA/'label_valid_u8.npy'
 if rgbpath.exists(): rgb=np.load(rgbpath,mmap_mode='r+',allow_pickle=False)
 else: rgb=np.lib.format.open_memmap(rgbpath,mode='w+',dtype=np.uint8,shape=(n,224,224,3));rgb[:]=0;rgb.flush()
 if coordpath.exists(): xy=np.load(coordpath,mmap_mode='r+',allow_pickle=False)
 else: xy=np.lib.format.open_memmap(coordpath,mode='w+',dtype=np.float32,shape=(n,2));xy[:]=0;xy.flush()
 if labelpath.exists(): done=np.load(labelpath,mmap_mode='r+',allow_pickle=False)
 else: done=np.lib.format.open_memmap(labelpath,mode='w+',dtype=np.uint8,shape=(n,));done[:]=0;done.flush()
 if validpath.exists(): valid=np.load(validpath,mmap_mode='r+',allow_pickle=False)
 else:
  valid=np.lib.format.open_memmap(validpath,mode='w+',dtype=np.uint8,shape=(n,));valid[:]=0
  # Legacy resumable rows were written only after a valid projected point.
  prior=np.asarray(done,dtype=bool);prior_xy=np.asarray(xy)
  valid[prior]=np.isfinite(prior_xy[prior]).all(axis=1)&(prior_xy[prior]>=0).all(axis=1)&(prior_xy[prior]<224).all(axis=1);valid.flush()
 data_rows=[]
 by_task_demo=defaultdict(list)
 for i,r in enumerate(rows):
  task_info=new_ids[r['task_id']]
  hp=CACHE/'hdf5'/task_info['suite']/(r['task_id'].split('/',1)[1]+'_demo.hdf5')
  if not hp.is_file():raise FileNotFoundError(hp)
  by_task_demo[(r['task_id'],str(hp),r['demo'])].append((i,r))
  data_rows.append({'index':i,'split':('train' if i<len(train) else ('development' if i<len(train)+len(dev) else 'heldout')),
   'uid':r['uid'],'task_id':r['task_id'],'suite':r['suite'],'demo':r['demo'],'frame_index':int(r['frame_index']),
   'simulator_state_index':int(r['simulator_state_index']),'hdf5_path':str(hp),'hdf5_sha256':r['hdf5_sha256'],
   'rgb_path':r['image_path'],'rgb_file_sha256':sha_file(r['image_path'])})
 # One recorded-model replay per demo; only render segmentation on 30 held-out
 # audit frames. RGB training samples are the matching recorded observations.
 groups=sorted(by_task_demo.items(),key=lambda x:x[0])
 helper=prepare.helper_load();alignment=[];checked_h5=set();overlay_dir=OUT/'detector_alignment_overlays';overlay_dir.mkdir(parents=True,exist_ok=True)
 audit_indices=set()
 if held:
  # Oversample deterministic audit candidates so a few off-screen gripper
  # centers do not reduce the required number of valid alignment overlays.
  picks=np.unique(np.rint(np.linspace(0,len(held)-1,min(60,len(held)))).astype(int))
  audit_uids={held[int(j)]['uid'] for j in picks}
 else:audit_uids=set()
 for gi,((task_id,hpstr,demo),items) in enumerate(groups):
  hp=Path(hpstr)
  if hp not in checked_h5:
   if sha_file(hp)!=new_ids[task_id]['hdf5_sha256']:raise RuntimeError(f'HDF5 hash mismatch: {hp}')
   checked_h5.add(hp)
  with h5py.File(hp,'r') as f:
   g=f['data/'+demo]; xml=g.attrs['model_file']; states=g['states']; obs_rgb=g['obs/agentview_rgb']
   if isinstance(xml,bytes):xml=xml.decode()
   names_xml=list(states.shape); state_dim=states.shape[1]
  task={'task_id':task_id,'suite':new_ids[task_id]['suite'],'file_name':hp.name,'hdf5_path':str(hp),
        'bddl_path':str(prepare.file_bddl(new_ids[task_id]['suite'],hp.name))}
  env,names,mode=prepare.prepare_replay_env(helper,task,xml)
  try:
   names=list(names)
   if 'PandaGripper0' not in names:raise RuntimeError(f'No PandaGripper0 instance in recorded XML {task_id}/{demo}: {names}')
   inst_label=names.index('PandaGripper0')+1
   sim=env.env.sim;site_id=sim.model.site_name2id('gripper0_grip_site');cam_id=sim.model.camera_name2id('agentview')
   with h5py.File(hp,'r') as f:
    g=f['data/'+demo];states=g['states'];obs_rgb=g['obs/agentview_rgb']
    for idx,r in items:
     # Previously completed cache rows still need to be replayed when they
     # are among the deterministic alignment-audit examples. The keypoint and
     # RGB cache is reused, while the paired segmentation render is regenerated
     # so resumed runs always produce the full 30-example spatial audit.
     needs_audit = r['uid'] in audit_uids
     was_done = bool(done[idx])
     if was_done and not needs_audit:continue
     si=int(r['simulator_state_index']);oi=int(r['frame_index'])
     if si>=len(states) or oi>=len(obs_rgb) or states.shape[1]!=state_dim:raise RuntimeError(f'Invalid HDF5 state join {task_id}/{demo}/{oi}->{si}')
     sim.set_state_from_flattened(np.asarray(states[si],np.float64));sim.forward()
     w=sim.data.site_xpos[site_id].copy();c=sim.data.cam_xpos[cam_id].copy();R=sim.data.cam_xmat[cam_id].reshape(3,3).copy()
     raw=np.asarray(obs_rgb[oi],np.uint8).copy()
     if raw.ndim!=3 or raw.shape[-1]!=3:raise RuntimeError(f'Bad HDF5 RGB {raw.shape}')
     xraw,yraw,depth=project_world_to_camera_pixel(w,c,R,sim.model.cam_fovy[cam_id],raw.shape[1],raw.shape[0])
     # Do not turn an off-screen site into a fake boundary keypoint.
     if not (0<=xraw<raw.shape[1] and 0<=yraw<raw.shape[0]):
      # Off-screen grippers are a valid deployment-time detector failure mode,
      # but they do not provide a finite supervised point target. Mark the row
      # processed/invalid and exclude it from detector optimization/calibration.
      if not was_done:
       done[idx]=1;valid[idx]=0;done.flush();valid.flush()
      continue
     px,py=transform_raw_point_to_policy(xraw,yraw,raw.shape[1],224,.9)
     policy=policy_rgb_from_raw(raw)
     if policy.shape!=(224,224,3):raise RuntimeError(f'Bad policy transform output {policy.shape}')
     if not was_done:
      rgb[idx]=policy;xy[idx]=[px,py];done[idx]=1;valid[idx]=1
     if needs_audit:
      # Paired state render with instance segmentation; this is validation only.
      env.env._post_process();env.env._update_observables(force=True);audit_obs=env.env._get_observations()
      seg=np.asarray(audit_obs['agentview_segmentation_instance']).squeeze().astype(np.int32)
      actual=np.asarray(audit_obs['agentview_image'],np.uint8)
      if seg.shape!=(224,224) or actual.shape!=(224,224,3):raise RuntimeError('Audit rendering has unexpected geometry')
      gt=policy_mask((seg==inst_label)[::-1,::-1],True); yy,xx=np.where(gt)
      dist=float(np.sqrt((xx-px)**2+(yy-py)**2).min()) if len(xx) else float('inf')
      cellx=int(np.clip(px//14,0,15));celly=int(np.clip(py//14,0,15));r0=max(0,celly-1);r1=min(16,celly+2);c0=max(0,cellx-1);c1=min(16,cellx+2)
      patch_gt=gt.reshape(16,14,16,14).any(axis=(1,3));region_coverage=float(patch_gt[r0:r1,c0:c1].sum()/max(1,patch_gt.sum()))
      rgb_img=Image.fromarray(policy); overlay=np.asarray(policy,dtype=np.float32).copy();overlay[gt]=.35*overlay[gt]+.65*np.asarray([20,220,80],np.float32)
      panel=Image.new('RGB',(448,252),'white');panel.paste(rgb_img,(0,24));panel.paste(Image.fromarray(np.uint8(np.clip(overlay,0,255))),(224,24));d=ImageDraw.Draw(panel)
      d.text((3,4),f"{task_id.split('/',1)[0]} | {demo} | frame {oi}",fill='black');d.text((228,4),f"Projected grip site ({px:.1f},{py:.1f})",fill='black')
      d.ellipse((px-4+224,py-4+24,px+4+224,py+4+24),outline='red',width=2)
      d.text((4,235),f'GT gripper pixels green; projected finger-gap site red | d={dist:.1f}px',fill='black')
      panel.save(overlay_dir/f'{len(alignment)+1:02d}_{task_id.split("/",1)[0]}_{demo}_{oi}.png')
      alignment.append({'uid':r['uid'],'task_id':task_id,'demo':demo,'frame_index':oi,'render_mode':mode,
       'projected_policy_xy':[px,py],'distance_to_gripper_mask_pixels':dist,'gripper_patch_region_occupancy_coverage':region_coverage,
       'gripper_mask_nonempty':bool(len(xx)),'policy_rgb_sha256':hashlib.sha256(policy.tobytes()).hexdigest()})
   rgb.flush();xy.flush();done.flush()
  finally:
   env.close(); temp=getattr(env,'_e3_temp_bddl_dir',None)
   if temp is not None:temp.cleanup()
  atomic_json(OUT/'RUN_STATUS.json',{'status':'running','stage':'simulator_keypoint_labels','demonstrations_completed':gi+1,
   'demonstrations_total':len(groups),'labeled_rows':int(done.sum()),'target_rows':n,'updated_unix':time.time()})
  print(f'[LABELS] demos={gi+1}/{len(groups)} rows={int(done.sum())}/{n}',flush=True)
 np.save(DATA/'label_done_u8.npy',np.asarray(done).copy());rgb.flush();xy.flush()
 if not np.all(np.asarray(done)==1):raise RuntimeError(f'Missing keypoint-label processing rows: {int(done.sum())}/{n}')
 if int(valid[:len(train)].sum())<4800:raise RuntimeError(f'Too few visible-gripper training points: {int(valid[:len(train)].sum())}/5000')
 if len(alignment)<30:raise RuntimeError(f'Expected at least 30 valid held-out alignment overlays, got {len(alignment)}')
 distances=np.asarray([r['distance_to_gripper_mask_pixels'] for r in alignment])
 if not np.isfinite(distances).all() or np.quantile(distances,.95)>14.0:
  raise RuntimeError(f'Projection alignment fails 95th percentile one-patch tolerance: {np.quantile(distances,.95):.2f}px')
 atomic_json(OUT/'spatial_alignment_validation.json',{'status':'passed','heldout_overlay_count':len(alignment),'audit_candidates':len(audit_uids),
  'camera_point':'MuJoCo site gripper0_grip_site (midpoint between fingers)','projection':'sim.data.cam_xpos/cam_xmat and camera vertical observation convention; verified against paired segmentation renders',
  'transforms':'same source raw observation → 180° → Lanczos3 resize 224 → centered sqrt(0.9) crop → 16x16 patch indexing',
  'median_projected_point_to_rendered_gripper_distance_px':float(np.median(distances)),
  'p95_projected_point_to_rendered_gripper_distance_px':float(np.quantile(distances,.95)),
  'within_one_14px_patch_fraction':float(np.mean(distances<=14)),
  'mean_3x3_patch_coverage_of_gripper_pixels':float(np.mean([r['gripper_patch_region_occupancy_coverage'] for r in alignment])),
  'examples':alignment})
 for row in data_rows:row['keypoint_valid']=bool(valid[row['index']])
 atomic_json(DATA/'records.json',data_rows)
 atomic_json(OUT/'detector_dataset_manifest.json',{'status':'complete','signature':signature,'rows':n,
  'train_rows':len(train),'development_rows':len(dev),'heldout_rows':len(held),
  'train_valid_keypoints':int(valid[:len(train)].sum()),'development_valid_keypoints':int(valid[len(train):len(train)+len(dev)].sum()),
  'heldout_valid_keypoints':int(valid[len(train)+len(dev):].sum()),'offscreen_or_invalid_keypoint_rows':int(n-valid.sum()),
  'unique_train_demonstrations':len({(r['task_id'],r['demo']) for r in train}),
  'train_task_count':len({r['task_id'] for r in train}),'all_split_demo_disjoint':True,
  'feature_cache':str(DATA/'policy_rgb_u8.npy'),'coordinate_cache':str(DATA/'policy_xy_f32.npy'),
  'split_indices':{'train':[0,len(train)],'development':[len(train),len(train)+len(dev)],'heldout':[len(train)+len(dev),n]},
  'source_hdf5_sha256':{str(p):sha_file(p) for p in sorted({Path(r['hdf5_path']) for r in data_rows})}})
 atomic_json(OUT/'RUN_STATUS.json',{'status':'complete','stage':'simulator_keypoint_labels','labeled_rows':n,
  'train_rows':len(train),'development_rows':len(dev),'heldout_rows':len(held),'valid_keypoints':int(valid.sum()),'updated_unix':time.time()})
 print(json.dumps({'status':'complete','rows':n,'train':len(train),'development':len(dev),'heldout':len(held),'valid_keypoints':int(valid.sum()),
  'alignment_p95_px':float(np.quantile(distances,.95)),'dataset':str(DATA)},indent=2),flush=True)

if __name__=='__main__':main()
