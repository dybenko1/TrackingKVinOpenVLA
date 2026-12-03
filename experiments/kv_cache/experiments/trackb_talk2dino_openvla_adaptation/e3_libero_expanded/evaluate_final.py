#!/usr/bin/env python3
"""Development calibration and one-pass task-disjoint evaluation."""
from __future__ import annotations
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded'
CACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded')
SRC=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded'
sys.path.insert(0,str(SRC))
import train

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def state_sha(state):
 h=hashlib.sha256()
 for k,v in sorted(state.items()):
  h.update(k.encode());h.update(np.ascontiguousarray(v.detach().cpu().numpy()).tobytes())
 return h.hexdigest()

def metrics(scores, y, valid):
 return train.fractional_metrics(scores,y,valid,0.5)

def sweep_metrics(scores, y, valid, roles, thresholds):
 # Sort once; cumulative fractional masses make a fine sweep inexpensive.
 p=np.asarray(scores,dtype=np.float64).reshape(-1); y=np.asarray(y,dtype=np.float64).clip(0,1).reshape(-1); v=np.asarray(valid,dtype=np.float64).clip(0,1).reshape(-1)
 order=np.argsort(-p,kind='stable'); sp=p[order]
 fg=y*v; bg=(1-y)*v
 c_fg=np.r_[0.,np.cumsum(fg[order])]; c_bg=np.r_[0.,np.cumsum(bg[order])]; c_v=np.r_[0.,np.cumsum(v[order])]
 total_fg=float(fg.sum()); total_bg=float(bg.sum()); total_v=float(v.sum())
 role_arrays=np.asarray(roles,dtype=np.float64); valid2=np.asarray(valid,dtype=np.float64)
 role_pair_values=[[] for _ in range(role_arrays.shape[1])]
 role_thresholds=np.asarray(thresholds,dtype=np.float64)
 for bi in range(role_arrays.shape[0]):
  row_order=np.argsort(-np.asarray(scores[bi],dtype=np.float64),kind='stable'); row_scores=np.asarray(scores[bi],dtype=np.float64)[row_order]
  counts=np.searchsorted(-row_scores,-role_thresholds,side='right')
  for ri in range(role_arrays.shape[1]):
   rw=role_arrays[bi,ri,row_order]*valid2[bi,row_order];den=float(rw.sum())
   if den>1e-9:role_pair_values[ri].append(np.r_[0.,np.cumsum(rw)][counts]/den)
 result=[]
 for th in thresholds:
  n=int(np.searchsorted(-sp,-float(th),side='right'))
  tp=float(c_fg[n]); fp=float(c_bg[n]); pv=float(c_v[n]); fn=total_fg-tp; tn=total_bg-fp
  row={'threshold':float(th),'fg_recall':tp/max(1e-12,tp+fn),'fg_precision':tp/max(1e-12,tp+fp),'fg_iou':tp/max(1e-12,tp+fp+fn),'bg_precision':tn/max(1e-12,tn+fn),'bg_coverage':(total_v-pv)/max(1e-12,total_v),'bg_recall':tn/max(1e-12,tn+fp),'bg_iou':tn/max(1e-12,tn+fp+fn)}
  for i,name in enumerate(train.ROLE_NAMES): row[name+'_recall']=float(np.mean(np.stack(role_pair_values[i])[:,len(result)])) if role_pair_values[i] else float('nan')
  result.append(row)
 return result

def interp_curve(curve,xkey,ykey,target):
    """Descriptive interpolation only; never feeds threshold/checkpoint selection."""
    pairs=[(float(r[xkey]),float(r[ykey])) for r in curve
           if np.isfinite(r.get(xkey,np.nan)) and np.isfinite(r.get(ykey,np.nan))]
    if not pairs:return None
    pairs.sort(key=lambda z:z[0]);xs=[];ys=[]
    for x,yv in pairs:
        if xs and abs(xs[-1]-x)<1e-10:ys[-1]=(ys[-1]+yv)/2
        else:xs.append(x);ys.append(yv)
    if target<xs[0] or target>xs[-1]:return None
    return float(np.interp(target,xs,ys))

def main():
 import torch
 import copy
 if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable for final model evaluation')
 arrays=train.load_arrays(); device=torch.device('cuda:0')
 native,dino,adapted_block,norm,e2proj,meta=train.init_models(device)
 ckptdir=CACHE/'checkpoints';bestpath=ckptdir/'best_development.pt';finalpath=ckptdir/'final.pt';epoch0path=ckptdir/'epoch_000.pt'
 for p in (bestpath,finalpath,epoch0path):
  if not p.is_file(): raise FileNotFoundError(f'Missing required checkpoint {p}')
 dev=np.flatnonzero(np.asarray(arrays['split'])==1); final=np.flatnonzero(np.asarray(arrays['split'])==2)
 if not len(dev) or not len(final): raise RuntimeError(f'Missing dev/final split: {len(dev)}/{len(final)}')
 records=json.loads((CACHE/'records.json').read_text()); thresholds=np.linspace(.35,.75,401)
 e2_state={k:v.detach().clone() for k,v in e2proj.state_dict().items()}
 trained=torch.load(bestpath,map_location='cpu',weights_only=False);adapted_block.load_state_dict(trained['block'],strict=True);adapted_block.eval()
 final_ck=torch.load(finalpath,map_location='cpu',weights_only=False)
 best_epoch=int(trained.get('epoch',trained.get('epoch_index',0)))
 final_epoch=int(final_ck.get('epoch',0))
 # If epoch zero won, preserve one genuinely trained checkpoint as a diagnostic.
 diagnostic_path=ckptdir/'best_trained_diagnostic.pt'
 if best_epoch==0 and diagnostic_path.is_file():
  diag=torch.load(diagnostic_path,map_location='cpu',weights_only=False)
  diagnostic_epoch=int(diag.get('epoch',0))
  diag_block=copy.deepcopy(adapted_block);diag_block.load_state_dict(diag['block']);diag_proj=copy.deepcopy(e2proj);diag_proj.load_state_dict(diag['projection'])
 else:diag=None;diagnostic_epoch=None
 # Four fixed component combinations, with no tuning on final rows.
 original_block=copy.deepcopy(dino.blocks[23]).float().to(device).eval()
 expanded_proj=copy.deepcopy(e2proj);expanded_proj.load_state_dict(trained['projection'],strict=True);expanded_proj.eval()
 combos=[('original_block__e2_mlp',original_block,e2proj,'E2 reference'),('adapted_block__e2_mlp',adapted_block,e2proj,'selected adapted block with E2 MLP'),('original_block__expanded_mlp',original_block,expanded_proj,'expanded MLP with original block'),('adapted_block__expanded_mlp',adapted_block,expanded_proj,'selected expanded pair')]
 if diag is not None:
  diag_block.eval();diag_proj.eval()
  combos.append(('best_trained_diagnostic__expanded_pair',diag_block,diag_proj,'best genuinely trained checkpoint; diagnostic because epoch zero won'))
 sweep=[];outrows=[];role_rows=[];curves={};summary={'evaluation_split':'task_disjoint_final','development_rows':len(dev),'final_rows':len(final),'combinations':{},'protocol':'Development-only independent RAW/CLEAN calibration for each fixed block/MLP combination; all thresholds frozen before final evaluation. Final score curves are descriptive matched-operating-point analyses only and are not used to choose any threshold/checkpoint. The historical 30-dev/60-eval benchmark remains separate.','final_unique_task_ids':len({records[int(i)]['task_id'] for i in final}),'final_unique_demonstrations':len({(records[int(i)]['task_id'],records[int(i)]['demo']) for i in final})}
 for name,block,proj,interpretation in combos:
  block.eval();proj.eval();evdev=train.evaluate(native,block,norm,proj,arrays,dev,device);ops=train.select_operating(evdev);frozen={}
  for kind in ('raw','clean'):
   frozen[kind]=ops[kind]
   for m in sweep_metrics(evdev[kind],evdev['task'],evdev['valid'],evdev['roles'],thresholds):sweep.append({'combination':name,'split':'development','score_map':kind,**m})
  # The final split is evaluated only after both development thresholds are frozen.
  ev=train.evaluate(native,block,norm,proj,arrays,final,device)
  curves[name]={}
  block_state={k:v.detach().cpu() for k,v in block.state_dict().items()}
  projection_state={k:v.detach().cpu() for k,v in proj.state_dict().items()}
  is_diag=name.startswith('best_trained_diagnostic')
  component_epoch=diagnostic_epoch if is_diag else best_epoch
  component_path=diagnostic_path if is_diag else bestpath
  summary['combinations'][name]={'interpretation':interpretation,
   'block24_state_sha256':state_sha(block_state),'projection_state_sha256':state_sha(projection_state),
   'selected_checkpoint_epoch':component_epoch,'checkpoint_file_sha256':sha(component_path) if not name.startswith('original_block') else None,
   'projection_source':'E2 epoch 9' if 'e2_mlp' in name else ('best-trained diagnostic' if is_diag else 'selected expanded checkpoint'),
   'e2_projection_file_sha256':train.E2_SHA,'development_frozen_thresholds':frozen,'final':{}}
  for kind in ('raw','clean'):
   # Test curves are reported for paired scientific comparisons only; the
   # deployed threshold remains the one frozen on development above.
   final_curve=sweep_metrics(ev[kind],ev['task'],ev['valid'],ev['roles'],thresholds)
   curves[name][kind]=final_curve
   for m in final_curve:sweep.append({'combination':name,'split':'final_descriptive_only','score_map':kind,**m})
   th=float(frozen[kind]['threshold']);sc=ev[kind];ys=ev['task'];valid=ev['valid'];pooled=train.fractional_metrics(sc,ys,valid,th)
   pooled.update(train.role_recalls(sc,ev['roles'],valid,th));diag= train.role_diagnostics(ev,kind,th);pooled['role_diagnostics']=diag
   per=[]
   for j,idx in enumerate(final):
    fm=train.fractional_metrics(sc[j:j+1],ys[j:j+1],valid[j:j+1],th);rec=records[int(idx)];per.append(fm)
    local={k:np.asarray(v)[j:j+1] for k,v in ev.items()}
    rd=train.role_diagnostics(local,kind,th)
    row={'combination':name,'score_map':kind,'threshold':th,'row_index':int(idx),'uid':rec['uid'],'suite':rec['suite'],'task_id':rec['task_id'],'demo':rec['demo'],'frame_index':rec['frame_index'],**fm}
    for role_name,role_data in rd['roles'].items():
     row[f'{role_name}_union_recall']=role_data['union_protection_recall'];row[f'{role_name}_own_query_recall']=role_data['own_query_recall'];row[f'{role_name}_complete_misses']=role_data['complete_instance_misses'];row[f'{role_name}_valid_instances']=role_data['valid_instances']
    outrows.append(row)
   for rid,role in enumerate(train.ROLE_NAMES):
    rgt=ev['roles'][:,rid,:];den=(rgt*valid).sum();num=(rgt*valid*(sc>=th)).sum();rd=diag['roles'][role]
    role_rows.append({'combination':name,'score_map':kind,'threshold':th,'role':role,'pooled_union_recall':float(num/max(1e-12,den)),'mean_visible_frame_union_recall':float(rd['union_protection_recall']),'own_query_recall':float(rd['own_query_recall']),'complete_instance_misses':int(rd['complete_instance_misses']),'valid_instances':int(rd['valid_instances']),'query_win_fraction_of_role_patch_mass':float(rd['query_win_fraction_of_role_patch_mass']),'frames_with_role':int(np.sum((rgt*valid).sum(axis=1)>0))})
   pooled['mean_per_frame']={k:float(np.nanmean([x[k] for x in per])) for k in ('fg_recall','fg_precision','fg_iou','bg_precision','bg_coverage','bg_recall','bg_iou')}
   summary['combinations'][name]['final'][kind]=pooled
 baseline='original_block__e2_mlp';matched={}
 if baseline in curves:
  for name in curves:
   if name==baseline:continue
   matched[name]={}
   for kind in ('raw','clean'):
    ref=summary['combinations'][baseline]['final'][kind];other_curve=curves[name][kind]
    matched[name][kind]={'at_baseline_test_bg_coverage':{'target_bg_coverage':ref['bg_coverage']}}
    for metric in ('fg_recall','manipulated_object_recall','destination_object_recall','task_fixture_recall','robot_arm_recall','robot_gripper_recall'):
     val=interp_curve(other_curve,'bg_coverage',metric,float(ref['bg_coverage']))
     matched[name][kind]['at_baseline_test_bg_coverage'][metric]=val
     matched[name][kind]['at_baseline_test_bg_coverage'][metric+'_delta_vs_e2']=None if val is None else val-ref.get(metric,float('nan'))
    matched[name][kind]['bg_coverage_at_baseline_protection']={}
    for metric in ('fg_recall','manipulated_object_recall','destination_object_recall','task_fixture_recall','robot_arm_recall','robot_gripper_recall'):
     target=ref.get(metric)
     val=interp_curve(other_curve,metric,'bg_coverage',float(target)) if target is not None and np.isfinite(target) else None
     matched[name][kind]['bg_coverage_at_baseline_protection'][metric]={'target':target,'candidate_bg_coverage':val,'delta_vs_e2':None if val is None else val-ref['bg_coverage']}
 summary['matched_test_operating_points_descriptive_only']=matched
 print(f"[EVAL] development={len(dev)} task_disjoint_final={len(final)} combinations={len(combos)}",flush=True)
 with (OUT/'threshold_sweep.csv').open('w',newline='') as f:
  keys=list(sweep[0]);w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(sweep)
 with (OUT/'per_frame_metrics.csv').open('w',newline='') as f:
  keys=list(outrows[0]);w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(outrows)
 with (OUT/'role_metrics.csv').open('w',newline='') as f:
  keys=list(role_rows[0]);w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(role_rows)
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=True)+'\n')
 (OUT/'RUN_STATUS.json').write_text(json.dumps({'state':'complete','stage':'final_evaluation_complete','evaluation_rows':len(final),'summary_sha256':sha(OUT/'summary.json')},indent=2)+'\n')
 print('[EVAL_COMPLETE]',flush=True)

if __name__=='__main__': main()
