#!/usr/bin/env python3
"""Four-arm 0.475 gripper/task-relevance ablation on the validated BG-streak runner."""
from __future__ import annotations
import csv,hashlib,json,os,sys,time,traceback
import subprocess
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation'
E3_PATH=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt')
E3_SHA='7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4'
THRESHOLD=.475;TASKS=(4,5,7);STATES=(0,1,2);SEED=7;HORIZON=220;SETTLING=10;STREAK_LIMIT=5
ARMS={'baseline':{'detector':False,'attention_fraction':.10},
      'gripper':{'detector':True,'attention_fraction':.10},
      'relevance20':{'detector':False,'attention_fraction':.20},
      'combined':{'detector':True,'attention_fraction':.20}}

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
 with tmp.open('w') as f:json.dump(obj,f,indent=2,sort_keys=True,default=str);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def atomic_csv(path,rows):
 rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 keys=list(dict.fromkeys(k for r in rows for k in r))
 tmp=path.with_suffix(path.suffix+'.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)

def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
 OUT.mkdir(parents=True,exist_ok=True)
 sys.path.insert(0,str(ROOT))
 from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
 from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import (
  GripperKeypointHead,gripper_protection_mask,select_tokens)
 import experiments.kv_cache.experiments.e3_global_hybrid_r5.e3_bg_streak5 as coremod
 import experiments.kv_cache.experiments.adaptive_hybrid_kv_runner as kvmod
 import experiments.kv_cache.experiments.trackb_talk2dino_siglip.transfer_validation.libero_demo_ground_truth as gt
 from experiments.kv_cache.experiments.oracle_foreground_mask import rendered_label_mapping,policy_mask
 from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import seed_everything
 from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
 from experiments.kv_cache.experiments.e3_global_hybrid_r5.e3_bg_streak5 import E3Block24Tap as OriginalTap
 from experiments.kv_cache.experiments.e3_global_hybrid_r5.run import role_masks_for_obs
 from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call

 alignment=json.load(open(OUT/'spatial_alignment_validation.json'))
 if alignment.get('status')!='passed' or alignment.get('heldout_overlay_count',0)<30:
  raise RuntimeError('The 30-frame same-state gripper alignment gate has not passed')
 validation=json.load(open(OUT/'detector_validation.json'));manifest=json.load(open(OUT/'detector_manifest.json'))
 detector_threshold=float(manifest['confidence_threshold']);head_path=Path(manifest['checkpoint_path'])
 if not head_path.is_file() or sha(head_path)!=manifest['sha256']:raise RuntimeError('Frozen gripper detector checksum mismatch')
 if sha(E3_PATH)!=E3_SHA:raise RuntimeError('E3 epoch-26 checkpoint checksum mismatch')
 head=GripperKeypointHead().eval().to('cuda:0');saved=torch.load(head_path,map_location='cuda:0',weights_only=False);head.load_state_dict(saved['state_dict'],strict=True)
 for q in head.parameters():q.requires_grad_(False)
 CONFIGS={k:dict(v) for k,v in ARMS.items()}
 src_sha=sha(Path(__file__));config_base={'experiment':'E3 Global @0.475 gripper protection and task relevance ablation',
  'e3_threshold':THRESHOLD,'scoring':'unchanged E3 RAW sigmoid cosine','e3_epoch26_checkpoint_sha256':E3_SHA,
  'detector_sha256':manifest['sha256'],'detector_confidence_threshold':detector_threshold,'detector_grid':'3x3 centered at soft-argmax gripper0_grip_site coordinate',
  'task_relevance_layer_index':15,'task_relevance_source':'previous decision assembled Q/K; same existing RefreshAttentionSidecar and ranking',
  'streak_limit':STREAK_LIMIT,'cache':'existing rolling per-token BG-streak-5; independent rolling K/V source; full Q and true K/V skip all 32 layers',
  'tasks':list(TASKS),'states':list(STATES),'seed':SEED,'settling_steps':SETTLING,'horizon':HORIZON,
  'source_commit':os.popen('git -C '+str(ROOT)+' rev-parse HEAD').read().strip(),'runner_sha256':src_sha,
  'note':'Detector is absent from OpenVLA policy features; it consumes frozen RGB-derived DINO tokens already captured by one native visual forward. No extra DINO pass.'}
 atomic_json(OUT/'experiment_configuration.json',{**config_base,'arms':CONFIGS,'smoke_only':bool(a.smoke)})
 # Compare the new selector with the old 10% selector before replacing the
 # callable. Only the gripper-disabled 10% arm is the exact baseline.
 rng=np.random.default_rng(321);scores=rng.uniform(.01,.99,(6,256)).astype(np.float32);att=rng.random(256).astype(np.float32);streak=rng.integers(0,5,256,dtype=np.int16)
 coremod.THRESHOLD=THRESHOLD;coremod.ATTENTION_FRACTION=.10;coremod.TASK_RELEVANCE_ENABLED=True
 # Avoid model math in the comparison: call both selector paths with identical
 # scores via a temporary provider wrapper.
 old_prob=coremod.current_e3_probabilities;coremod.current_e3_probabilities=lambda *_:scores
 try: _,old_choice=coremod.choose_mask(None,None,att,streak)
 finally:coremod.current_e3_probabilities=old_prob
 new=select_tokens(scores,THRESHOLD,streak,att,.10,None,detection_valid=True,
   top_background_fn=lambda rel,fg,frac:core.base.protect_top_background(rel,fg,frac))
 mask_eq={k:bool(np.array_equal(old_choice[oldk],newv)) for k,oldk,newv in [
  ('semantic_foreground','foreground',new.semantic_fg),('attention','attention_protected',new.attention),
  ('streak_due','bg_streak_refresh',new.streak_due),('fresh','fresh',new.fresh),('reused','reused',new.reused),
  ('streak_after','bg_streak_after',new.streak_after)]}
 if not all(mask_eq.values()):raise RuntimeError(f'Baseline selector mismatch: {mask_eq}')
 preflight={'baseline_mask_selection_equivalence':mask_eq,'threshold':THRESHOLD,
  'attention_fraction':.10,'candidate_domain':'semantic background only','gripper_center_token_test':{
   'interior_count':int(gripper_protection_mask(112,112).sum()),'edge_count':int(gripper_protection_mask(0,0).sum())},
  'detector_checkpoint_sha256':manifest['sha256'],'e3_checkpoint_sha256':E3_SHA}
 atomic_json(OUT/'preflight_validation.json',preflight)

 model,processor,dino,runtime=core.base.load_components()
 runtime['unnorm_key']=core.base.resolve_unnorm_key(model,'libero_spatial')
 if runtime['meta'].get('resolved_revision')!=core.base.OPENVLA_REV:raise RuntimeError('OpenVLA checkpoint revision mismatch')
 dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True)
 # Full-refresh parity with instrumentation against the same simulator state.
 task,states,env=core.make_env_and_task(4)
 try:
  seed_everything(SEED);env.reset();obs=env.set_init_state(states[0]);from experiments.kv_analysis.experiments.extract_libero_image import DEFAULT_STEP_ACTION
  for _ in range(SETTLING):obs,_,done,_=env.step(DEFAULT_STEP_ACTION)
  image=core.policy_image_from_observation(obs,True);prompt=f"In: What action should the robot take to {task.language.lower()}?\nOut:"
  ref,_,_= _policy_call(model,processor,image,prompt,torch.device('cuda:0'),runtime['unnorm_key'],None,monitor=True)
  sidecar=RefreshAttentionSidecar(model);tap=OriginalTap(dino)
  with tap,sidecar:
   instrumented,_,_= _policy_call(model,processor,image,prompt,torch.device('cuda:0'),runtime['unnorm_key'],None,monitor=True)
  if not torch.equal(ref['logits'],instrumented['logits']) or ref['action_token_ids']!=instrumented['action_token_ids'] or not np.array_equal(ref['policy_action'],instrumented['policy_action']):
   raise RuntimeError('Instrumented full-refresh logits/action parity failed')
  if tap.calls!=1 or tuple(tap.features.shape)!=(1,256,1024):raise RuntimeError('DINO passive feature capture is not single-pass/native 256-token')
  parity={'status':'passed','task_id':4,'state_id':0,'action_token_ids_exact':True,'prefill_logits_bitwise_equal':True,
   'policy_action_bitwise_equal':True,'native_dino_feature_shape':list(tap.features.shape),'dino_forward_calls':tap.calls,
   'layer15_attention_shape':list(sidecar.scores.shape),'attention_row_sum_max_error':sidecar.row_sum_max_error}
 finally:env.close()
 atomic_json(OUT/'full_refresh_parity_validation.json',parity)

 # BDDL role masks are measurement-only. A wrapper records simulator masks and
 # policy RGB, while the selector never receives any of these labels.
 ACTIVE={};ROLE_CACHE={};ORIG_MAKE=coremod.make_env_and_task;ORIG_IMAGE=coremod.policy_image_from_observation
 ORIG_SAVE=coremod._save_decision_artifact;ORIG_TAP=coremod.E3Block24Tap;ORIG_CHOOSE=coremod.choose_mask
 ORIG_MERGE=kvmod.rolling_merge_rows
 def timed_merge(*args,**kwargs):
  t=time.perf_counter();result=ORIG_MERGE(*args,**kwargs)
  ACTIVE['cache_assembly_cpu_ms']=ACTIVE.get('cache_assembly_cpu_ms',0.0)+(time.perf_counter()-t)*1000
  return result
 kvmod.rolling_merge_rows=timed_merge
 def wrapped_make(task_id):
  task,states,env=ORIG_MAKE(task_id);ACTIVE['task']=task;ACTIVE['env']=env
  ACTIVE['mapping']=rendered_label_mapping(env.env.model.instances_to_ids)
  return task,states,env
 def role_occupancy(obs):
  task=ACTIVE.get('task');mapping=ACTIVE.get('mapping')
  if task is None or mapping is None:return None
  key=(getattr(task,'problem_folder',''),getattr(task,'bddl_file',''),task.language)
  if key not in ROLE_CACHE:
   from libero.libero import get_libero_path
   bddl=Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
   role=gt.parse_bddl_roles(bddl);gt.add_instruction_named_fixtures(role,task.language);ROLE_CACHE[key]=role
  role_info=ROLE_CACHE[key];seg=np.asarray(obs['agentview_segmentation_instance'])
  if seg.ndim==3:seg=seg[...,0]
  role_names=('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount')
  names=[name for _,name in sorted(mapping.items())];instance_roles={name:gt.role_for_instance(name,role_info) for name in names}
  vals=[]
  for wanted in role_names:
   pix=np.zeros(seg.shape,bool)
   for label,name in mapping.items():
    role=instance_roles.get(name)
    if role==wanted:pix|=(seg==label)
   if pix.any():
    aligned=policy_mask(pix[::-1,::-1],True)
    vals.append(aligned.reshape(16,14,16,14).mean((1,3)).reshape(-1).astype(np.float32))
   else:vals.append(np.zeros(256,np.float32))
  return np.stack(vals),[bool(x.sum()>0) for x in vals]
 def wrapped_image(obs,crop):
  ACTIVE['cache_assembly_cpu_ms']=0.0;ACTIVE['attention_ranking_ms']=0.0
  ACTIVE['role_occ']=role_occupancy(obs);ACTIVE['policy_rgb']=ORIG_IMAGE(obs,crop)
  return ACTIVE['policy_rgb']
 class DetectorTap(ORIG_TAP):
  def __init__(self,dino0,callback=None):
   def combined(features):
    start=time.perf_counter();ACTIVE['detection']={'valid':True,'confidence':None,'xy':None,'mask':np.zeros(256,bool),'fallback':False,'inference_ms':0.0}
    if ACTIVE.get('detector_enabled',False):
     with torch.inference_mode():logit=head(features.float());xy,conf=head.decode(logit)
     torch.cuda.synchronize();xy=xy[0].detach().cpu().numpy();conf=float(conf[0].detach().cpu())
     valid=bool(np.isfinite(xy).all() and np.isfinite(conf) and conf>=detector_threshold)
     mask=gripper_protection_mask(float(xy[0]),float(xy[1])) if valid else np.zeros(256,bool)
     ACTIVE['detection']={'valid':valid,'confidence':conf,'xy':xy.astype(np.float32),'mask':mask,'fallback':not valid,'inference_ms':(time.perf_counter()-start)*1000}
    if callback is not None:callback(features)
    torch.cuda.synchronize();ACTIVE['selection_overhead_ms']=(time.perf_counter()-start)*1000
   super().__init__(dino0,combined)
 def choose(features,projected,last_attention,bg_streak):
  start=time.perf_counter();det=ACTIVE.get('detection') or {'valid':False,'mask':np.zeros(256,bool),'fallback':True}
  scores=coremod.current_e3_probabilities(features,projected)
  fraction=float(ACTIVE['attention_fraction'])
  def rank(rel,mandatory,budget):
   t=time.perf_counter();r=core.base.protect_top_background(rel,mandatory,budget)
   ACTIVE['attention_ranking_ms']=(time.perf_counter()-t)*1000;return r
  sel=select_tokens(scores,THRESHOLD,bg_streak,last_attention,fraction,
   det['mask'] if det['valid'] else np.zeros(256,bool),detection_valid=bool(det['valid']),
   streak_limit=STREAK_LIMIT,top_background_fn=rank)
  semantic=sel.semantic_fg;grip=sel.gripper;mandatory=sel.mandatory_fg;att=sel.attention;due=sel.streak_due
  choice={'foreground':semantic,'background':~mandatory,'gripper_protected':grip,'mandatory_foreground':mandatory,
   'attention_protected':att,'bg_streak_before':np.asarray(bg_streak,np.int16).copy(),
   'bg_streak_current':sel.streak_now,'bg_streak_refresh':due,'fresh':sel.fresh,'reused':sel.reused,
   'bg_streak_after':sel.streak_after,'detector_fallback':sel.fallback,
   'counts':{'foreground':int(semantic.sum()),'semantic_background':int((~semantic).sum()),
    'gripper_protected':int(grip.sum()),'gripper_additional':int((grip&~semantic).sum()),
    'mandatory_foreground':int(mandatory.sum()),'eligible_background':int((~mandatory).sum()),
    'attention_protected':int(att.sum()),'bg_streak_refresh':int(due.sum()),
    'streak_attention_overlap':int((due&att).sum()),'streak_foreground_overlap':int((due&semantic).sum()),
    'attention_gripper_overlap':int((att&grip).sum()),'gripper_semantic_overlap':int((grip&semantic).sum()),
    'fresh_union':int(sel.fresh.sum()),'reused':int(sel.reused.sum()),'detector_fallback':int(sel.fallback)}}
  ACTIVE['choice']=choice;torch.cuda.synchronize();ACTIVE['selection_overhead_ms']=(time.perf_counter()-start)*1000
  return scores,choice
 def save_artifact(directory,step,image,pre_state,scores,choice,action_tokens,policy_action,env_action):
  result=ORIG_SAVE(directory,step,image,pre_state,scores,choice,action_tokens,policy_action,env_action)
  if result is None:return None
  path=Path(result['path']);arrays={}
  with np.load(path,allow_pickle=False) as z:arrays={k:np.asarray(z[k]) for k in z.files}
  det=ACTIVE.get('detection') or {}; arrays['gripper_mask']=np.asarray(det.get('mask',np.zeros(256,bool)),bool)
  arrays['detector_valid']=np.asarray(bool(det.get('valid',False)));arrays['detector_fallback']=np.asarray(bool(det.get('fallback',False)))
  arrays['detector_confidence']=np.asarray(det.get('confidence') if det.get('confidence') is not None else np.nan,np.float32)
  xy=det.get('xy');arrays['detector_xy']=np.asarray(xy if xy is not None else [np.nan,np.nan],np.float32)
  for k in ('gripper_protected','mandatory_foreground','attention_protected','bg_streak_refresh','fresh','reused'):
   if k in choice:arrays[k]=np.asarray(choice[k],bool)
  role=ACTIVE.get('role_occ');arrays['oracle_role_occupancy']=np.asarray(role[0] if role else np.zeros((7,256),np.float32),np.float32)
  arrays['oracle_role_valid']=np.asarray(role[1] if role else [False]*7,bool)
  arrays['selection_overhead_ms']=np.asarray(ACTIVE.get('selection_overhead_ms',0),np.float32)
  arrays['detector_inference_ms']=np.asarray(det.get('inference_ms',0),np.float32)
  arrays['attention_ranking_ms']=np.asarray(ACTIVE.get('attention_ranking_ms',0),np.float32)
  arrays['cache_assembly_cpu_ms']=np.asarray(ACTIVE.get('cache_assembly_cpu_ms',0),np.float32)
  tmp=path.with_suffix('.npz.tmp')
  with tmp.open('wb') as f:np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
  os.replace(tmp,path);result['artifact_sha256']=sha(path);return result

 coremod.make_env_and_task=wrapped_make;coremod.policy_image_from_observation=wrapped_image
 coremod.E3Block24Tap=DetectorTap;coremod.choose_mask=choose;coremod._save_decision_artifact=save_artifact
 if not coremod.TASK_RELEVANCE_ENABLED:raise RuntimeError('BG-streak runner unexpectedly disables attention')
 parity['preflight_selector_baseline_equivalence']='passed';atomic_json(OUT/'preflight_validation.json',preflight)
 atomic_json(OUT/'full_refresh_parity_validation.json',parity)
 # Four independent arms; no training/checkpoint changes after this point.
 order=[(t,s) for t in TASKS for s in STATES];scenario_rows=[];decision_rows=[];role_rows=[];skip_rows=[]
 status_path=OUT/'RUN_STATUS.json'
 for arm,cfg in CONFIGS.items():
  armout=(OUT/'smoke'/arm if a.smoke else OUT/arm);armout.mkdir(parents=True,exist_ok=True);coremod.OUT=armout;coremod.DIAGNOSTIC_DIR=armout/'diagnostics'
  coremod.THRESHOLD=THRESHOLD;coremod.ATTENTION_FRACTION=cfg['attention_fraction'];coremod.TASK_RELEVANCE_ENABLED=True
  ACTIVE.update({'detector_enabled':cfg['detector'],'attention_fraction':cfg['attention_fraction']})
  fp=hashlib.sha256(json.dumps({**config_base,'arm':arm,'arm_config':cfg,'smoke_only':bool(a.smoke)},sort_keys=True).encode()).hexdigest()
  episodes=[]
  for i,(tid,sid) in enumerate(order):
   ep_path=armout/'episodes'/f'task{tid}_state{sid}.json'
   if a.resume and ep_path.exists():
    old=json.load(open(ep_path))
    if old.get('status')=='complete' and old.get('run_fingerprint')==fp:
     episodes.append(old);continue
   atomic_json(status_path,{'status':'running','stage':'policy_evaluation','active_arm':arm,'active_scenario':{'task_id':tid,'state_id':sid},
    'completed_scenarios':len(scenario_rows),'total_scenarios':36,'run_fingerprint':fp,'updated_unix':time.time(),
    'resume_command':f'python {HERE}/run_gripper_relevance_ablation.py --resume'})
   coremod.RUN_FINGERPRINT=fp;coremod.ATTENTION_FRACTION=cfg['attention_fraction'];coremod.ARMS=(arm,)
   ep=coremod.run_episode(tid,sid,model,processor,dino,runtime,smoke_steps=6 if a.smoke else None)
   ep.update({'arm':arm,'run_fingerprint':fp,'configuration':cfg})
   # Attach per-step detector, component masks and aligned role metrics from
   # the paired artifact. Dataset labels are report-only, never selection input.
   for rec in ep['records']:
    art=rec.get('diagnostic_artifact')
    with np.load(art,allow_pickle=False) as z:
     get=lambda k:np.asarray(z[k]) if k in z.files else None
     semantic=get('semantic_fg');grip=get('gripper_mask');att=get('attention_protected');streak=get('streak_refresh');fresh=get('fresh_mask');reuse=get('reuse_mask');occ=get('oracle_role_occupancy');valid=get('oracle_role_valid')
     detvalid=bool(get('detector_valid').item());fallback=bool(get('detector_fallback').item());conf=float(get('detector_confidence').item());xy=get('detector_xy').tolist()
     names=('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount')
     role={}
     for ri,name in enumerate(names):
      if not bool(valid[ri]):role[name]={'valid':False,'protected_fraction':None,'reused_fraction':None,'gripper_region_coverage':None};continue
      weights=occ[ri].astype(np.float64);total=float(weights.sum())
      role[name]={'valid':True,'foreground_patch_equivalents':total,
       'semantic_protected_fraction':float((weights*semantic).sum()/total) if total else None,
       'gripper_region_coverage':float((weights*grip).sum()/total) if total else None,
       'attention_protected_fraction':float((weights*att).sum()/total) if total else None,
       'streak_refresh_fraction':float((weights*streak).sum()/total) if total else None,
       'actual_fresh_protection_fraction':float((weights*fresh).sum()/total) if total else None,
       'reused_fraction':float((weights*reuse).sum()/total) if total else None}
     rec.update({'detector_valid':detvalid,'detector_fallback':fallback,'detector_confidence':conf,
       'detector_center_policy_xy':xy,'detector_inference_ms':float(get('detector_inference_ms').item()),
       'selection_overhead_ms':float(get('selection_overhead_ms').item()),'attention_ranking_ms':float(get('attention_ranking_ms').item()),
       'cache_assembly_cpu_ms':float(get('cache_assembly_cpu_ms').item()),
       'gripper_protected_count':int(grip.sum()),'gripper_additional_count':int((grip&~semantic).sum()),
       'mandatory_foreground_count':int((semantic|grip).sum()),'eligible_background_count':int((~(semantic|grip)).sum()),
       'attention_gripper_overlap':int((att&grip).sum()),'attention_streak_overlap':int((att&streak).sum()),
       'attention_protected_count':int(att.sum()),'streak_refresh_count':int(streak.sum()),
       'detector_fallback_forces_full_refresh':bool(fallback),'role_metrics':role})
     # Full-refresh detection failures still have a full refresh from the normal
     # initial-step rule. Other failures force every visual token fresh.
     if fallback and rec['step']>0:
      if not bool(fresh.all()):raise RuntimeError('Detector fallback did not force full visual refresh')
      rec['refresh_reason']='gripper_detector_fallback_full_refresh'
     elif bool(fresh.all()) and rec['step']>0:
      rec['refresh_reason']='all_tokens_selected_full_refresh'
     for role_name,values in role.items():
      role_rows.append({'arm':arm,'task_id':tid,'state_id':sid,'step':rec['step'],'role':role_name,**values})
     skip_rows.append({'arm':arm,'task_id':tid,'state_id':sid,'step':rec['step'],
       'visual_tokens_fresh':int(fresh.sum()),'visual_tokens_reused':int(reuse.sum()),
       'actual_k_rows_skipped':rec['k_projection_rows_skipped'],'actual_v_rows_skipped':rec['v_projection_rows_skipped'],
       'detector_fallback':fallback})
    decision_rows.append({'arm':arm,**rec})
   ep['run_fingerprint']=fp;atomic_json(ep_path,ep);episodes.append(ep)
   scenario_rows.append({'arm':arm,'task_id':tid,'state_id':sid,'success':bool(ep['success']),'steps':int(ep['steps']),
    'termination':ep['termination'],'mean_reuse_coverage':float(np.mean([x['actual_reuse_coverage'] for x in ep['records']])),
    'mean_latency_ms':float(np.mean([x['policy_latency_ms'] for x in ep['records']])),'run_fingerprint':fp})
   atomic_csv(OUT/'scenario_results.csv',scenario_rows);atomic_csv(OUT/'per_decision_metrics.csv',decision_rows);atomic_csv(OUT/'role_protection_metrics.csv',role_rows);atomic_csv(OUT/'projection_skip_metrics.csv',skip_rows)
   atomic_json(status_path,{'status':'running','stage':'policy_evaluation','active_arm':arm,'completed_scenarios':len(scenario_rows),
    'total_scenarios':36,'last_completed_scenario':{'task_id':tid,'state_id':sid,'success':bool(ep['success']),'steps':ep['steps']},
    'updated_unix':time.time(),'resume_command':f'python {HERE}/run_gripper_relevance_ablation.py --resume'})
   print(f'[EPISODE] {arm} task={tid} state={sid} success={ep["success"]} steps={ep["steps"]} done={len(scenario_rows)}/36',flush=True)
   if a.smoke:break
 if a.smoke:
  if len(scenario_rows)!=len(CONFIGS):raise RuntimeError(f'Smoke expected one episode per arm, got {len(scenario_rows)}')
  subprocess.run([sys.executable,str(HERE/'validate_hybrid_dense_substitution.py')],check=True)
  atomic_json(OUT/'smoke_validation.json',{'status':'passed','episodes':scenario_rows,
   'mechanism':'six-decision CUDA integration smoke for all four arms plus per-arm independent dense-project-then-source-substitution validation',
   'note':'Smoke execution is not closed-loop policy evaluation.'})
  atomic_json(status_path,{'status':'smoke_passed','stage':'policy_smoke','updated_unix':time.time()});return
 # Final summary is regenerated from completed per-arm episode records on resume.
 scenario_rows=[];decision_rows=[];role_rows=[];skip_rows=[]
 for arm in CONFIGS:
  armout=OUT/arm
  for ep_path in sorted((armout/'episodes').glob('task*_state*.json')):
   ep=json.load(open(ep_path));
   if ep.get('status')!='complete':continue
   scenario_rows.append({'arm':arm,'task_id':ep['task_id'],'state_id':ep['state_id'],'success':bool(ep['success']),'steps':ep['steps'],
    'termination':ep['termination'],'mean_reuse_coverage':float(np.mean([x['actual_reuse_coverage'] for x in ep['records']])),
    'mean_latency_ms':float(np.mean([x['policy_latency_ms'] for x in ep['records']])),'run_fingerprint':ep['run_fingerprint']})
   for r in ep['records']:
    decision_rows.append({'arm':arm,**r})
    for role_name,values in (r.get('role_metrics') or {}).items():
     role_rows.append({'arm':arm,'task_id':ep['task_id'],'state_id':ep['state_id'],'step':r['step'],'role':role_name,**values})
    skip_rows.append({'arm':arm,'task_id':ep['task_id'],'state_id':ep['state_id'],'step':r['step'],
     'visual_tokens_reused':r['actual_reused_tokens'],'actual_k_rows_skipped':r['k_projection_rows_skipped'],
     'actual_v_rows_skipped':r['v_projection_rows_skipped'],'detector_fallback':r.get('detector_fallback',False)})
 atomic_csv(OUT/'scenario_results.csv',scenario_rows);atomic_csv(OUT/'per_decision_metrics.csv',decision_rows);atomic_csv(OUT/'role_protection_metrics.csv',role_rows);atomic_csv(OUT/'projection_skip_metrics.csv',skip_rows)
 summary=[]
 for arm,cfg in CONFIGS.items():
  sr=[r for r in scenario_rows if r['arm']==arm];dr=[r for r in decision_rows if r['arm']==arm]
  selective=[r for r in dr if r['step']>0];detector_fallback=sum(bool(r.get('detector_fallback',False)) for r in dr)
  k=sum(int(r['k_projection_rows_skipped']) for r in dr);v=sum(int(r['v_projection_rows_skipped']) for r in dr)
  summary.append({'configuration':arm,'detector_enabled':cfg['detector'],'attention_fraction_of_eligible_bg':cfg['attention_fraction'],
   'successes':sum(bool(x['success']) for x in sr),'episodes':len(sr),'mean_steps':float(np.mean([x['steps'] for x in sr])),
   'mean_semantic_fg_coverage':float(np.mean([r['semantic_fg_count']/256 for r in dr])),
   'mean_mandatory_fg_coverage':float(np.mean([r['mandatory_foreground_count']/256 for r in dr])),
   'mean_gripper_protected_tokens':float(np.mean([r['gripper_protected_count'] for r in dr])),
   'mean_additional_gripper_tokens':float(np.mean([r['gripper_additional_count'] for r in dr])),
   'mean_attention_protected_tokens':float(np.mean([r['attention_protected_count'] for r in dr])),
   'mean_streak_refreshed_tokens':float(np.mean([r['streak_refresh_count'] for r in dr])),
   'actual_reuse_all_decisions':float(np.mean([r['actual_reused_tokens']/256 for r in dr])),
   'actual_reuse_selective_decisions':float(np.mean([r['actual_reused_tokens']/256 for r in selective])) if selective else 0.,
   'actual_k_projection_rows_skipped':k,'actual_v_projection_rows_skipped':v,
   'detector_fallback_decisions':detector_fallback,'detector_fallback_fraction':detector_fallback/len(dr) if dr else None,
   'mean_selection_overhead_ms':float(np.mean([r['selection_overhead_ms'] for r in dr])),
   'mean_detector_inference_ms':float(np.mean([r['detector_inference_ms'] for r in dr])),
   'mean_attention_ranking_ms':float(np.mean([r['attention_ranking_ms'] for r in dr])),
   'mean_end_to_end_latency_ms':float(np.mean([r['policy_latency_ms'] for r in dr])),
   'median_end_to_end_latency_ms':float(np.median([r['policy_latency_ms'] for r in dr])),
   'p95_end_to_end_latency_ms':float(np.quantile([r['policy_latency_ms'] for r in dr],.95)),
   'mean_full_refresh_latency_ms':float(np.mean([r['policy_latency_ms'] for r in dr if r['step']==0])),
   'mean_selective_latency_ms':float(np.mean([r['policy_latency_ms'] for r in selective])) if selective else None,
   'mean_token_age':float(np.mean([r['token_age_mean'] for r in dr])),'max_token_age':max(r['token_age_max'] for r in dr),
   'scenario_results':sr})
 atomic_json(OUT/'configuration_summary.json',{'status':'complete','configs':summary,'comparison_basis':'same nine task/state/seed regression cells; independently diverging trajectories'})
 atomic_json(OUT/'latency_metrics.json',{'configs':[{k:r[k] for k in ('configuration','mean_selection_overhead_ms','mean_detector_inference_ms','mean_attention_ranking_ms','mean_end_to_end_latency_ms','median_end_to_end_latency_ms','p95_end_to_end_latency_ms','mean_full_refresh_latency_ms','mean_selective_latency_ms')} for r in summary],
  'timing_note':'Policy-call latency includes detector callback on DINO features and model prefill. Standalone detector head validation latency is reported in detector_validation.json. No end-to-end speedup is inferred from row skipping.'})
 atomic_json(status_path,{'status':'complete_pending_report','stage':'policy_evaluation','completed_scenarios':len(scenario_rows),'total_scenarios':36,'updated_unix':time.time()})
 print(json.dumps({'status':'complete_pending_report','summary':summary},indent=2),flush=True)

if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/'RUN_STATUS.json',{'status':'failed','error':repr(e),'traceback':traceback.format_exc(),'updated_unix':time.time(),'resume_command':f'python {HERE}/run_gripper_relevance_ablation.py --resume'});raise
