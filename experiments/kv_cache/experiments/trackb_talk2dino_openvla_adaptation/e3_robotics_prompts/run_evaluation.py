#!/usr/bin/env python3
"""Paired original-vs-robotics prompt evaluation on frozen E3 split rows."""
import csv,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
SRC=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded'
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts'
OCACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded')
NCACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_robotics_prompts')
OOUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def weighted_quantile(values,weights,qs):
 v=np.asarray(values,dtype=np.float64).reshape(-1);w=np.asarray(weights,dtype=np.float64).reshape(-1);ok=np.isfinite(v)&np.isfinite(w)&(w>0);v=v[ok];w=w[ok]
 if not len(v):return [None for _ in qs]
 order=np.argsort(v,kind='stable');v=v[order];w=w[order];c=np.cumsum(w);c/=c[-1]
 return [float(v[min(len(v)-1,np.searchsorted(c,q,side='left'))]) for q in qs]
def load_train():
 spec=importlib.util.spec_from_file_location('e3_reference_train_eval',SRC/'train.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);m.CACHE=NCACHE;m.OUT=OUT;return m
def main():
 import torch
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable for paired evaluation')
 OUT.mkdir(parents=True,exist_ok=True);tr=load_train();tr.CACHE=OCACHE;arr_orig=tr.load_arrays();tr.CACHE=NCACHE;arr_new=tr.load_arrays();records=json.loads((NCACHE/'records.json').read_text());dev=np.flatnonzero(np.asarray(arr_new['split'])==1)
 native,dino,block,norm,proj,meta=tr.init_models(torch.device('cuda:0'))
 orig=torch.load(OCACHE/'checkpoints/best_development.pt',map_location='cpu',weights_only=False)
 new=torch.load(NCACHE/'checkpoints/best_development.pt',map_location='cpu',weights_only=False)
 block_orig=__import__('copy').deepcopy(block);proj_orig=__import__('copy').deepcopy(proj);block_orig.load_state_dict(orig['block']);proj_orig.load_state_dict(orig['projection']);block_orig.eval();proj_orig.eval()
 block_new=__import__('copy').deepcopy(block);proj_new=__import__('copy').deepcopy(proj);block_new.load_state_dict(new['block']);proj_new.load_state_dict(new['projection']);block_new.eval();proj_new.eval()
 variants=[('original_e3',block_orig,proj_orig,arr_orig),('robotics_prompts',block_new,proj_new,arr_new)]
 splits={'development':dev,'demo_holdout':np.flatnonzero(np.asarray(arr_new['split'])==3),'task_disjoint_final':np.flatnonzero(np.asarray(arr_new['split'])==2)}
 fixed=[.409,.429,.430,.450,.475,.500];summary={'protocol':'Same frozen visual features, labels, record order, model architecture, original score implementation, and split rows. Dev thresholds selected by original train.select_operating; thresholds frozen before holdout/final evaluation.','splits':{},'variants':{},'thresholds_fixed':fixed,'historical_paired_90':'pending artifact compatibility audit'}
 sweeps=[];rows=[];roles_rows=[];curve_cache={};latency=[]
 selected={}
 # Calibrate each model independently on development only using original E3 selection.
 for name,b,p,arr in variants:
  torch.cuda.synchronize();t0=time.perf_counter();ev=tr.evaluate(native,b,norm,p,arr,dev,torch.device('cuda:0'));torch.cuda.synchronize();dt=time.perf_counter()-t0;latency.append({'variant':name,'split':'development_calibration','images':len(dev),'seconds':dt,'ms_per_image':1000*dt/max(1,len(dev))});op=tr.select_operating(ev);selected[name]=op
  summary['variants'][name]={'best_checkpoint_epoch':int((orig if name=='original_e3' else new).get('epoch',0)),'best_checkpoint_sha256':sha(OCACHE/'checkpoints/best_development.pt') if name=='original_e3' else sha(NCACHE/'checkpoints/best_development.pt'),'development_selected_operating_points':op}
  curve_cache[name]={'development':ev}
 for split,indices in splits.items():
  summary['splits'][split]={'rows':len(indices),'threshold_metrics':{}}
  if not len(indices):continue
  for name,b,p,arr in variants:
   ev=curve_cache[name].get(split)
   if ev is None:
    torch.cuda.synchronize();t0=time.perf_counter();ev=tr.evaluate(native,b,norm,p,arr,indices,torch.device('cuda:0'));torch.cuda.synchronize();dt=time.perf_counter()-t0;latency.append({'variant':name,'split':split,'images':len(indices),'seconds':dt,'ms_per_image':1000*dt/max(1,len(indices))})
   curve_cache[name][split]=ev
   for kind in ('raw','clean'):
    thresholds=sorted(set(fixed+[float(selected[name][kind]['threshold'])]))
    metrics=tr.sweep_fractional_metrics(ev[kind],ev['task'],ev['valid'],ev['roles'],thresholds)
    for m in metrics:sweeps.append({'variant':name,'split':split,'map':kind,**m})
    chosen=float(selected[name][kind]['threshold'])
    summary['splits'][split]['threshold_metrics'].setdefault(name,{})[kind]={}
    for threshold in thresholds:
     idxm=next(m for m in metrics if abs(m['threshold']-threshold)<1e-10)
     summary['splits'][split]['threshold_metrics'][name][kind][f'{threshold:.3f}']=idxm
    use=next(m for m in metrics if abs(m['threshold']-chosen)<1e-10)
    score=np.asarray(ev[kind],dtype=np.float64);target=np.asarray(ev['task'],dtype=np.float64).clip(0,1);valid=np.asarray(ev['valid'],dtype=np.float64).clip(0,1)
    summary['splits'][split]['threshold_metrics'][name][kind]['score_distributions']={'foreground':{'weighted_quantiles_p10_p50_p90':weighted_quantile(score,target*valid,[.1,.5,.9]),'weighted_mean':float((score*target*valid).sum()/max(1e-12,(target*valid).sum()))},'background':{'weighted_quantiles_p10_p50_p90':weighted_quantile(score,(1-target)*valid,[.1,.5,.9]),'weighted_mean':float((score*(1-target)*valid).sum()/max(1e-12,((1-target)*valid).sum()))}}
    selected_diag=tr.role_diagnostics(ev,kind,chosen)
    summary['splits'][split]['threshold_metrics'][name][kind]['role_diagnostics']=selected_diag
    for ri,rn in enumerate(tr.ROLE_NAMES):
     rgt=np.asarray(ev['roles'][:,ri,:],dtype=np.float64);vv=np.asarray(ev['valid'],dtype=np.float64);den=float((rgt*vv).sum());num=float((rgt*vv*(np.asarray(ev[kind])>=chosen)).sum());rd=selected_diag['roles'][rn]
     roles_rows.append({'variant':name,'split':split,'map':kind,'threshold':chosen,'uid':'__split_aggregate__','task_id':'__all__','role':rn,'positive_fractional_patch_mass':den,'global_union_recall':num/den if den else float('nan'),'own_query_recall':rd.get('own_query_recall'),'complete_instance_misses':rd.get('complete_instance_misses'),'partial_instance_misses':rd.get('partial_instance_misses'),'visible_instances':rd.get('valid_instances')})
    if split!='development':
     pooled=tr.fractional_metrics(ev[kind],ev['task'],ev['valid'],chosen);pooled.update(tr.role_recalls(ev[kind],ev['roles'],ev['valid'],chosen))
     summary['splits'][split]['threshold_metrics'][name][kind]['development_selected']=pooled
    for j,rowidx in enumerate(indices):
     rec=records[int(rowidx)];score=ev[kind][j:j+1]
     for threshold in fixed+[chosen]:
      fm=tr.fractional_metrics(score,ev['task'][j:j+1],ev['valid'][j:j+1],threshold)
      bm=tr.binary_token_metrics(score,ev['task'][j:j+1],ev['valid'][j:j+1],threshold)
      rows.append({'variant':name,'split':split,'map':kind,'threshold':threshold,'row_index':int(rowidx),'uid':rec['uid'],'suite':rec['suite'],'task_id':rec['task_id'],'demo':rec['demo'],'frame_index':rec['frame_index'],**{f'frac_{k}':v for k,v in fm.items()},**{f'token_{k}':v for k,v in bm.items() if k not in ('threshold','tp','fp','fn','tn')},'tp':bm['tp'],'fp':bm['fp'],'fn':bm['fn'],'tn':bm['tn']})
   print(f'[EVAL] {split} {name} rows={len(indices)} raw_threshold={selected[name]["raw"]["threshold"]:.3f}',flush=True)
 # Save compact selected score maps for deterministic visual diagnostics (8 rows per eval split/model).
 figdir=OUT/'visual_gallery';figdir.mkdir(exist_ok=True)
 for split in ('demo_holdout','task_disjoint_final'):
  ix=splits[split]
  if not len(ix):continue
  sel=ix[np.linspace(0,len(ix)-1,min(8,len(ix)),dtype=int)]
  for name,b,p,arr in variants:
   ev=tr.evaluate(native,b,norm,p,arr,sel,torch.device('cuda:0'))
   np.savez_compressed(figdir/f'{split}_{name}_scores.npz',row_indices=sel,raw=ev['raw'].astype(np.float16),clean=ev['clean'].astype(np.float16),query_raw=ev['query_raw'].astype(np.float16),task=ev['task'].astype(np.float16),valid=ev['valid'].astype(np.float16),roles=ev['roles'].astype(np.float16),query_targets=ev['query_targets'].astype(np.float16),query_valid=ev['query_valid'].astype(np.uint8))
 def write(name,data):
  if not data:return
  with (OUT/name).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 write('threshold_sweep.csv',sweeps);write('per_frame_metrics.csv',rows);write('per_role_metrics.csv',roles_rows)
 comparisons=[]
 metric_names=('frac_fg_recall','frac_fg_precision','frac_fg_iou','frac_bg_precision','frac_bg_coverage','frac_bg_recall','frac_bg_iou')
 for split in splits:
  for kind in ('raw','clean'):
   for th in fixed:
    for metric in metric_names:
     by_uid={}
     for r in rows:
      if r['split']==split and r['map']==kind and abs(float(r['threshold'])-th)<1e-8:by_uid.setdefault(r['variant'],{})[r['uid']]=float(r[metric])
     left=by_uid.get('original_e3',{});right=by_uid.get('robotics_prompts',{});common=set(left)&set(right)
     if common:comparisons.append({'split':split,'map':kind,'threshold':th,'metric':metric,'paired_rows':len(common),'original_mean':float(np.mean([left[u] for u in common])),'robotics_mean':float(np.mean([right[u] for u in common])),'paired_mean_difference':float(np.mean([right[u]-left[u] for u in common]))})
    for role in tr.ROLE_NAMES:
     left=next((x for x in sweeps if x['variant']=='original_e3' and x['split']==split and x['map']==kind and abs(float(x['threshold'])-th)<1e-8),None)
     right=next((x for x in sweeps if x['variant']=='robotics_prompts' and x['split']==split and x['map']==kind and abs(float(x['threshold'])-th)<1e-8),None)
     if left and right:comparisons.append({'split':split,'map':kind,'threshold':th,'metric':role+'_recall','paired_rows':len(splits[split]),'original_mean':left[role+'_recall'],'robotics_mean':right[role+'_recall'],'paired_mean_difference':right[role+'_recall']-left[role+'_recall']})
 write('original_vs_robotics_comparison.csv',comparisons)
 matched={}
 for split in splits:
  matched[split]={}
  for kind in ('raw','clean'):
   left=[x for x in sweeps if x['variant']=='original_e3' and x['split']==split and x['map']==kind]
   right=[x for x in sweeps if x['variant']=='robotics_prompts' and x['split']==split and x['map']==kind]
   def interp(rows,xfield,yfield,target):
    xy=sorted((float(x[xfield]),float(x[yfield])) for x in rows if np.isfinite(float(x.get(xfield,float('nan')))) and np.isfinite(float(x.get(yfield,float('nan')))))
    if not xy or target<xy[0][0] or target>xy[-1][0]:return None
    xs=[];ys=[]
    for x,y in xy:
     if xs and abs(xs[-1]-x)<1e-10:ys[-1]=(ys[-1]+y)/2
     else:xs.append(x);ys.append(y)
    return float(np.interp(target,xs,ys))
   matched[split][kind]={'robotics_bg_coverage_at_original_fg_recall':[],'robotics_bg_coverage_at_original_bg_precision':[]}
   for x in left:
    yc=interp(right,'fg_recall','bg_coverage',float(x['fg_recall']))
    if yc is not None:matched[split][kind]['robotics_bg_coverage_at_original_fg_recall'].append({'original_threshold':x['threshold'],'target_fg_recall':x['fg_recall'],'original_bg_coverage':x['bg_coverage'],'robotics_bg_coverage':yc,'delta':yc-x['bg_coverage']})
    yp=interp(right,'bg_precision','bg_coverage',float(x['bg_precision']))
    if yp is not None:matched[split][kind]['robotics_bg_coverage_at_original_bg_precision'].append({'original_threshold':x['threshold'],'target_bg_precision':x['bg_precision'],'original_bg_coverage':x['bg_coverage'],'robotics_bg_coverage':yp,'delta':yp-x['bg_coverage']})
 summary['matched_operating_points_descriptive_only']=matched
 # Synchronized component timing on a fixed four-image batch; validation-only,
 # no outputs are used for model or threshold selection.
 component_latency=[];sample_ix=dev[:4]
 for name,b,p,arr in variants:
  seq=tr.batch_t(arr['block23_fp16'],sample_ix,torch.device('cuda:0'),torch.float32);txt=tr.batch_t(arr['text_fp16'],sample_ix,torch.device('cuda:0'),torch.float32);qv=tr.batch_t(arr['query_valid'],sample_ix,torch.device('cuda:0'),torch.bool)
  def timed(fn,reps=10):
   for _ in range(2):fn()
   torch.cuda.synchronize();t0=time.perf_counter()
   for _ in range(reps):fn()
   torch.cuda.synchronize();return (time.perf_counter()-t0)*1000/reps
  def block_call():
   y,att=tr.compute_attention(b,seq);return norm(y)[:,5:,:].float(),att
  patches,att=block_call();normpatch=torch.nn.functional.normalize(patches.float(),dim=-1);text=txt.float()
  def project():return torch.nn.functional.normalize(p(text).float(),dim=-1)
  projected=project()
  def raw_sim():return torch.einsum('bqd,bpd->bqp',projected,normpatch).sigmoid().amax(dim=1)
  def raw_clean():return tr.scores(native,p,patches,att,text,qv)
  tblock=timed(block_call,5);tproj=timed(project,20);traw=timed(raw_sim,20);tfull=timed(raw_clean,10)
  component_latency.append({'variant':name,'sample_batch':4,'block24_plus_attention_ms_per_batch':tblock,'projection_ms_per_batch':tproj,'raw_patch_query_similarity_ms_per_batch':traw,'raw_and_clean_scoring_ms_per_batch':tfull,'approx_clean_and_other_extra_ms_per_batch':max(0.0,tfull-tproj-traw),'timing':'CUDA synchronized; fixed dev sample; diagnostic only'})
  del seq,txt,qv,patches,att,normpatch,text,projected
 (OUT/'latency_metrics.json').write_text(json.dumps({'evaluation_passes':latency,'component_profile':component_latency,'gpu_peak_allocated_bytes':int(torch.cuda.max_memory_allocated()),'gpu_peak_reserved_bytes':int(torch.cuda.max_memory_reserved()),'text_preparation':json.loads((OUT/'text_embedding_analysis.json').read_text()),'text_cache_size_bytes':int((NCACHE/'text_fp16.npy').stat().st_size)},indent=2,sort_keys=True,allow_nan=True)+'\n')
 # Deliberately disclose that historical-paired source rows are not in the primary training cache; no new images are created here.
 hist=OOUT/'historical_benchmark_per_frame.csv';hval=OUT/'historical_benchmark_validation.json'
 summary['historical_paired_90']=json.loads(hval.read_text()) if hval.exists() else {'status':'audit_missing','legacy_per_frame_metrics_available':hist.exists()}
 (OUT/'evaluation_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=True)+'\n')
 print('[EVALUATION_COMPLETE]',flush=True)
if __name__=='__main__':main()
