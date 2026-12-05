#!/usr/bin/env python3
"""Train/calibrate the small frozen-feature gripper keypoint head."""
import csv,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset
from PIL import Image,ImageDraw

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
DATA=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/gripper_keypoint_v1')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation'
SEED=7;EPOCHS=30;BATCH=32;LR=3e-4;PATIENCE=6
TRAIN_INDEX_SHA='unset'

def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
 with tmp.open('w') as f:json.dump(obj,f,indent=2,sort_keys=True,default=str);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def save_ckpt(path,model,opt,epoch,best,history,rng):
 tmp=Path(str(path)+'.tmp');torch.save({'state_dict':model.state_dict(),'optimizer':opt.state_dict(),
  'epoch':epoch,'best_dev_mean_error':best,'history':history,'rng_state':rng,
  'architecture':'LayerNorm(1024)-Linear(1024,256)-GELU-Linear(256,1)',
  'seed':SEED,'train_indices_sha256':TRAIN_INDEX_SHA,
  'training_config':{'epochs':EPOCHS,'batch_size':BATCH,'lr':LR,'patience':PATIENCE}},tmp)
 with tmp.open('rb') as f:os.fsync(f.fileno())
 os.replace(tmp,path)
def batch_arrays(features,coords,indices,device):
 x=torch.as_tensor(np.asarray(features[indices]),device=device,dtype=torch.float32)
 y=torch.as_tensor(np.asarray(coords[indices]),device=device,dtype=torch.float32)
 return x,y
def soft_targets(coords,device,sigma=1.0):
 axis=torch.arange(16,device=device,dtype=torch.float32)*14+7
 yy,xx=torch.meshgrid(axis,axis,indexing='ij')
 xy=coords[:,None,None,:]
 d2=((xx[None]-xy[...,0])/14)**2+((yy[None]-xy[...,1])/14)**2
 return torch.softmax(-d2.reshape(-1,256)/(2*sigma*sigma),dim=-1)
def eval_indices(model,features,coords,indices,device,batch=64):
 model.eval();logits=[];truth=[]
 with torch.inference_mode():
  for s in range(0,len(indices),batch):
   ix=indices[s:s+batch];x,y=batch_arrays(features,coords,ix,device);logits.append(model(x).cpu());truth.append(y.cpu())
 z=torch.cat(logits);y=torch.cat(truth)
 pred,conf=model.decode(z.to(device));pred=pred.cpu().numpy();conf=conf.cpu().numpy();truth=y.numpy()
 err=np.linalg.norm(pred-truth,axis=-1)
 pgrid=np.floor(np.clip(pred,0,223.999)/14).astype(int);tgrid=np.floor(np.clip(truth,0,223.999)/14).astype(int)
 cheb=np.max(np.abs(pgrid-tgrid),axis=-1)
 return {'indices':np.asarray(indices),'pred_xy':pred,'true_xy':truth,'confidence':conf,'pixel_error':err,
  'exact_patch_accuracy':float(np.mean(cheb==0)),'within_one_patch_accuracy':float(np.mean(cheb<=1)),
  'within_14px_euclidean_accuracy':float(np.mean(err<=14)),'mean_error_px':float(err.mean()),
  'median_error_px':float(np.median(err)),'p95_error_px':float(np.quantile(err,.95)),
  'peak_grid_error':int(cheb.max()) if len(cheb) else 0}
def choose_threshold(dev,target=.95):
 c=dev['confidence'];err=dev['pixel_error'];xy=dev['pred_xy'];truth=dev['true_xy']
 pg=np.floor(np.clip(xy,0,223.999)/14).astype(int);tg=np.floor(np.clip(truth,0,223.999)/14).astype(int)
 good=np.max(np.abs(pg-tg),axis=-1)<=1
 candidates=np.unique(c)
 feasible=[]
 for threshold in candidates:
  accepted=c>=threshold
  if accepted.any():
   acc=float(good[accepted].mean());coverage=float(accepted.mean())
   if acc>=target:feasible.append((coverage,-threshold,float(threshold),acc))
 if feasible:
  _,_,threshold,acc=max(feasible)
  return {'confidence_threshold':threshold,'dev_accepted_fraction':float(np.mean(c>=threshold)),
   'dev_accepted_within_one_patch':acc,'selection_rule':f'maximum detector coverage subject to >= {target:.0%} within-one-patch accuracy'}
 # Unattainable target: pick best empirical accepted accuracy, then coverage.
 fallback=[]
 for threshold in candidates:
  accepted=c>=threshold
  if accepted.any():fallback.append((float(good[accepted].mean()),float(accepted.mean()),-float(threshold),float(threshold)))
 _,coverage,_,threshold=max(fallback)
 return {'confidence_threshold':threshold,'dev_accepted_fraction':coverage,
  'dev_accepted_within_one_patch':max(x[0] for x in fallback),
  'selection_rule':f'no threshold reached >= {target:.0%}; maximize accepted within-one-patch accuracy, then coverage'}
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def main():
 np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
 sys.path.insert(0,str(ROOT))
 from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import GripperKeypointHead
 meta=json.load(open(OUT/'detector_dataset_manifest.json'));n=meta['rows'];tr0,tr1=meta['split_indices']['train'];dv0,dv1=meta['split_indices']['development'];ho0,ho1=meta['split_indices']['heldout']
 feat=np.load(DATA/'e3_block24_fp16.npy',mmap_mode='r',allow_pickle=False);coords=np.load(DATA/'policy_xy_f32.npy',mmap_mode='r',allow_pickle=False);images=np.load(DATA/'policy_rgb_u8.npy',mmap_mode='r',allow_pickle=False);valid=np.load(DATA/'label_valid_u8.npy',mmap_mode='r',allow_pickle=False).astype(bool)
 if feat.shape!=(n,256,1024) or coords.shape!=(n,2) or images.shape!=(n,224,224,3):raise RuntimeError('Detector cache dimensions mismatch')
 if valid.shape!=(n,):raise RuntimeError('Detector valid-label flag shape mismatch')
 tr=np.arange(tr0,tr1);dev=np.arange(dv0,dv1);held=np.arange(ho0,ho1)
 tr=tr[valid[tr]];dev=dev[valid[dev]];held=held[valid[held]]
 if len(tr)<4800 or not len(dev) or not len(held):raise RuntimeError(f'Insufficient valid gripper-point splits: train/dev/held={len(tr)}/{len(dev)}/{len(held)}')
 global TRAIN_INDEX_SHA
 TRAIN_INDEX_SHA=hashlib.sha256(np.concatenate((tr,dev,held)).astype(np.int64).tobytes()).hexdigest()
 device=torch.device('cuda:0')
 model=GripperKeypointHead().to(device);opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
 ckpt_dir=OUT/'detector_checkpoints';ckpt_dir.mkdir(parents=True,exist_ok=True);latest=ckpt_dir/'latest.pt';bestpath=ckpt_dir/'best_dev.pt'
 history=[];best=float('inf');best_epoch=0;stale=0;start_epoch=0
 if latest.exists():
  saved=torch.load(latest,map_location=device,weights_only=False)
  if saved.get('train_indices_sha256')!=TRAIN_INDEX_SHA:raise RuntimeError('Detector checkpoint indices differ from the frozen valid-label split')
  model.load_state_dict(saved['state_dict']);opt.load_state_dict(saved['optimizer']);
  start_epoch=int(saved['epoch']);history=saved['history'];best=float(saved['best_dev_mean_error']);best_epoch=int(min(history,key=lambda r:r['dev_mean_error_px'])['epoch'])
 rng=np.random.default_rng(SEED+start_epoch);start=time.time()
 atomic_json(OUT/'RUN_STATUS.json',{'status':'running','stage':'gripper_detector_training','start_epoch':start_epoch,'updated_unix':time.time()})
 for epoch in range(start_epoch,EPOCHS):
  model.train();order=rng.permutation(tr);losses=[]
  for s in range(0,len(order),BATCH):
   # rng.permutation(tr) already returns absolute cache-row indices.
   ix=order[s:s+BATCH];x,y=batch_arrays(feat,coords,ix,device);target=soft_targets(y,device)
   opt.zero_grad(set_to_none=True);z=model(x);loss=-(target*F.log_softmax(z.float(),dim=-1)).sum(-1).mean()
   if not torch.isfinite(loss):raise FloatingPointError('nonfinite keypoint training loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();losses.append(float(loss.detach().cpu()))
  de=eval_indices(model,feat,coords,dev,device)
  row={'epoch':epoch+1,'train_soft_ce':float(np.mean(losses)),'dev_mean_error_px':de['mean_error_px'],
   'dev_median_error_px':de['median_error_px'],'dev_p95_error_px':de['p95_error_px'],
   'dev_exact_patch_accuracy':de['exact_patch_accuracy'],'dev_within_one_patch_accuracy':de['within_one_patch_accuracy'],
   'dev_accepted_candidate_confidence':float(np.mean(de['confidence']))}
  history.append(row)
  if row['dev_mean_error_px']<best:
   best=row['dev_mean_error_px'];best_epoch=epoch+1;stale=0
   save_ckpt(bestpath,model,opt,epoch+1,best,history,torch.get_rng_state())
  else:stale+=1
  save_ckpt(latest,model,opt,epoch+1,best,history,torch.get_rng_state())
  atomic_json(OUT/'RUN_STATUS.json',{'status':'running','stage':'gripper_detector_training','epoch':epoch+1,
   'epochs_max':EPOCHS,'best_epoch':best_epoch,'best_dev_mean_error_px':best,'stale_epochs':stale,'updated_unix':time.time()})
  print('[TRAIN]',json.dumps(row),flush=True)
  if epoch+1>=12 and stale>=PATIENCE:break
 # Development selection/calibration only. The held-out demos are evaluated after both are frozen.
 chosen=torch.load(bestpath,map_location=device,weights_only=False);model.load_state_dict(chosen['state_dict']);model.eval()
 dev_metrics=eval_indices(model,feat,coords,dev,device);cal=choose_threshold(dev_metrics,.95);threshold=cal['confidence_threshold']
 held_metrics=eval_indices(model,feat,coords,held,device)
 hacc=held_metrics['confidence']>=threshold
 pg=np.floor(np.clip(held_metrics['pred_xy'],0,223.999)/14).astype(int);tg=np.floor(np.clip(held_metrics['true_xy'],0,223.999)/14).astype(int)
 within1=np.max(np.abs(pg-tg),axis=-1)<=1
 held_metrics['accepted_fraction']=float(hacc.mean());held_metrics['fallback_fraction']=float((~hacc).mean())
 held_metrics['accepted_within_one_patch_accuracy']=float(within1[hacc].mean()) if hacc.any() else None
 held_metrics['ground_truth_center_inside_predicted_3x3_fraction']=float(within1.mean())
 # Synchronized detector-head-only latency; live runner separately records complete selection timing.
 probe=torch.as_tensor(np.asarray(feat[held[:min(32,len(held))]]),device=device,dtype=torch.float32)
 for _ in range(10):model(probe)
 torch.cuda.synchronize();ev0=torch.cuda.Event(enable_timing=True);ev1=torch.cuda.Event(enable_timing=True);times=[]
 for _ in range(100):
  ev0.record();model(probe);ev1.record();ev1.synchronize();times.append(float(ev0.elapsed_time(ev1))/len(probe))
 overlays=OUT/'detector_validation_overlays';overlays.mkdir(parents=True,exist_ok=True)
 recs=json.load(open(DATA/'records.json'));held_aligned=json.load(open(OUT/'spatial_alignment_validation.json'))['examples'];uid_to_idx={r['uid']:r['index'] for r in recs}
 for item in held_aligned:
  i=uid_to_idx[item['uid']];pred=eval_indices(model,feat,coords,np.asarray([i]),device)
  image=Image.fromarray(np.asarray(images[i]));d=ImageDraw.Draw(image);tx,ty=pred['true_xy'][0];px,py=pred['pred_xy'][0]
  d.ellipse((tx-5,ty-5,tx+5,ty+5),outline=(30,255,60),width=2);d.ellipse((px-5,py-5,px+5,py+5),outline=(255,50,40),width=2)
  d.text((3,3),f"GT green / predicted red | err {pred['pixel_error'][0]:.1f}px | conf {pred['confidence'][0]:.3f}",fill='white',stroke_width=1,stroke_fill='black')
  image.save(overlays/f"{uid_to_idx[item['uid']]:05d}_{item['task_id'].split('/')[0]}_{item['demo']}_{item['frame_index']}.png")
 params=sum(p.numel() for p in model.parameters());ckpt_sha=sha(bestpath)
 summary={'status':'complete','checkpoint_path':str(bestpath),'checkpoint_sha256':ckpt_sha,'checkpoint_size_bytes':bestpath.stat().st_size,
  'parameter_count':params,'best_epoch':best_epoch,'epochs_run':len(history),'train_count':len(tr),'development_count':len(dev),'heldout_count':len(held),
  'selected_split_rows_before_offscreen_filter':{'train':tr1-tr0,'development':dv1-dv0,'heldout':ho1-ho0},
  'excluded_offscreen_or_invalid_keypoints':{'train':(tr1-tr0)-len(tr),'development':(dv1-dv0)-len(dev),'heldout':(ho1-ho0)-len(held)},
  'confidence_calibration':cal,'development_metrics':{k:v for k,v in dev_metrics.items() if k not in ('indices','pred_xy','true_xy','confidence','pixel_error')},
  'heldout_metrics':{k:v for k,v in held_metrics.items() if k not in ('indices','pred_xy','true_xy','confidence','pixel_error')},
  'heldout_foreground_center_point_error':{'mean_px':held_metrics['mean_error_px'],'median_px':held_metrics['median_error_px'],'p95_px':held_metrics['p95_error_px'],
    'exact_16x16_patch_accuracy':held_metrics['exact_patch_accuracy'],'within_one_patch_accuracy_chebyshev':held_metrics['within_one_patch_accuracy'],
    'within_14px_euclidean_accuracy':held_metrics['within_14px_euclidean_accuracy']},
  'head_only_latency_ms_per_image':{'mean':float(np.mean(times)),'p50':float(np.median(times)),'p95':float(np.quantile(times,.95))},
  'head_peak_gpu_memory_bytes':int(torch.cuda.max_memory_allocated(device)),
  'training_history':history,'limitations':'Detector operates on the frozen E3 DINO features computed from RGB by the already-required OpenVLA visual forward; no simulator state, segmentation mask, language or policy output is used at deployment.'}
 atomic_json(OUT/'detector_validation.json',summary)
 with (OUT/'detector_training_history.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
 atomic_json(OUT/'detector_manifest.json',{'model':'RGB-derived frozen E3/OpenVLA DINO patch features + lightweight keypoint heatmap head',
  'checkpoint_path':str(bestpath),'sha256':ckpt_sha,'bytes':bestpath.stat().st_size,'parameters':params,
  'head':'LayerNorm(1024)->Linear(1024,256)->GELU->Linear(256,1)','output':'softmax over 256 patch logits, soft-argmax center and peak probability confidence',
  'target':'MuJoCo gripper0_grip_site projected between gripper fingers','confidence_threshold':threshold,
  'confidence_threshold_rule':cal['selection_rule'],'training_examples':len(tr),'development_examples':len(dev),'heldout_examples':len(held),
  'heldout_demos_disjoint':True,'learned_backbone':'none; OpenVLA DINO features frozen and reused from live visual forward'})
 (OUT/'detector_training_report.md').write_text(
  '# Lightweight gripper keypoint detector\n\n'
  'This separately trained head consumes the native frozen E3/OpenVLA DINO patch features already produced from the policy RGB. It does not execute a second visual backbone and does not modify E3, DINOv2, SigLIP, or OpenVLA. Training labels are simulator-projected `gripper0_grip_site` points from complete demonstrations disjoint from the detector development and held-out demonstrations.\n\n'
  'The head is `LayerNorm(1024) → Linear(1024,256) → GELU → Linear(256,1)`, followed by a 256-way spatial softmax and soft-argmax coordinate. Development-only confidence calibration maximizes accepted coverage subject to at least 95% within-one-patch accuracy when attainable; otherwise the fallback selection rule in `detector_validation.json` is used. Below-threshold detections force a full visual refresh.\n\n'
  f'- Parameters: {params:,}\n- Checkpoint: `{bestpath}`\n- SHA-256: `{ckpt_sha}`\n- Epoch selected by development mean keypoint error: {best_epoch}\n- Train/development/held-out valid keypoints: {len(tr)}/{len(dev)}/{len(held)}; off-screen/invalid rows excluded: {(tr1-tr0)-len(tr)}/{(dv1-dv0)-len(dev)}/{(ho1-ho0)-len(held)}\n'
  f'- Held-out center error: mean {held_metrics["mean_error_px"]:.2f}px, median {held_metrics["median_error_px"]:.2f}px, P95 {held_metrics["p95_error_px"]:.2f}px\n'
  f'- Held-out exact patch accuracy: {held_metrics["exact_patch_accuracy"]:.3f}; within-one-patch accuracy: {held_metrics["within_one_patch_accuracy"]:.3f}\n'
  f'- Held-out detector acceptance/detection rate at frozen threshold: {held_metrics["accepted_fraction"]:.3f}; fallbacks: {held_metrics["fallback_fraction"]:.3f}\n'
  f'- Head-only CUDA latency: {np.mean(times):.3f} ms/image; live end-to-end overhead is separately measured during policy evaluation.\n\n'
  'See `detector_validation_overlays/` for RGB-space predicted (red) and simulator-projected (green) center comparisons. The live rollout role-mask diagnostics quantify how much rendered gripper occupancy lies inside the predicted 3×3 patch neighborhood.\n')
 atomic_json(OUT/'RUN_STATUS.json',{'status':'complete','stage':'detector_frozen_and_validated','best_epoch':best_epoch,'updated_unix':time.time()})
 print(json.dumps({'status':'complete','best_epoch':best_epoch,'threshold':threshold,'heldout':summary['heldout_foreground_center_point_error'],'checkpoint_sha256':ckpt_sha},indent=2),flush=True)

if __name__=='__main__':main()
