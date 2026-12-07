#!/usr/bin/env python3
"""Contemporaneous standard Fresh OpenVLA control for the P2 nine-cell matrix."""
from __future__ import annotations
import hashlib,json,os,sys,time,traceback
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve();ROOT=HERE.parents[4]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
BASE_OUT=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse/policy_matrix'
OUT=BASE_OUT/'Fresh_OpenVLA'
TASKS=(4,5,7);STATES=(0,1,2);SEED=7;HORIZON=220;SETTLE=10
def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
 with tmp.open('w') as f:json.dump(obj,f,indent=2,sort_keys=True,default=str);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def main():
 global OUT
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
 if args.smoke:
  OUT=BASE_OUT/'smoke'/'Fresh_OpenVLA'
 from experiments.kv_cache.experiments.e3_global_hybrid_r5 import run as base
 from experiments.kv_cache.experiments.stage3b_oracle_full_kv_matrix import make_env_and_task
 from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import policy_image_from_observation,seed_everything
 from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _action_for_env,_policy_call
 from experiments.kv_analysis.experiments.extract_libero_image import DEFAULT_STEP_ACTION
 model,processor,dino,runtime=base.load_components();runtime['unnorm_key']=base.resolve_unnorm_key(model,'libero_spatial')
 cfg={'condition':'Fresh OpenVLA standard unmodified prefill; no KV intervention, no E3 block swap, no segmentation sidecar',
  'tasks':[TASKS[0]] if args.smoke else list(TASKS),'states':[STATES[0]] if args.smoke else list(STATES),
  'seed':SEED,'settling_steps':SETTLE,'horizon':6 if args.smoke else HORIZON,
  'smoke_only':bool(args.smoke),
  'openvla_revision':runtime['meta'].get('resolved_revision'),'fresh_checkpoint_path':base.MODEL_PATH if hasattr(base,'MODEL_PATH') else 'OpenVLA source checkpoint from validated runtime',
  'measurement':'ProjectionRowMonitor plus synchronized _policy_call; no selective K/V hooks'}
 cfg['fingerprint']=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest();atomic_json(OUT/'configuration.json',cfg)
 (OUT/'episodes').mkdir(parents=True,exist_ok=True);rows=[]
 for tid in cfg['tasks']:
  for sid in cfg['states']:
   ep_path=OUT/'episodes'/f'task{tid}_state{sid}.json'
   if args.resume and ep_path.exists():
    old=json.load(open(ep_path))
    if old.get('status')=='complete' and old.get('fingerprint')==cfg['fingerprint']:
     rows.append(old['summary']);continue
   seed_everything(SEED);task,states,env=make_env_and_task(tid);prompt=f'In: What action should the robot take to {task.language.lower()}?\nOut:'
   records=[];done=False;start=time.time()
   try:
    env.reset();obs=env.set_init_state(states[sid])
    for _ in range(SETTLE):obs,_,done,_=env.step(DEFAULT_STEP_ACTION)
    for step in range(cfg['horizon']):
     rgb=policy_image_from_observation(obs,True)
     pred,lat,monitor=_policy_call(model,processor,rgb,prompt,torch.device('cuda:0'),runtime['unnorm_key'],None,monitor=True)
     if monitor is not None:monitor.validate(prefill_length=pred['prefill_length'],projected_kv_rows=pred['prefill_length'])
     action=_action_for_env(pred)
     if not np.isfinite(action).all():raise FloatingPointError('Nonfinite Fresh policy action')
     obs,_,done,_=env.step(action.tolist())
     records.append({'step':step,'policy_latency_ms':float(lat),'action_token_ids':pred['action_token_ids'],
       'policy_action':np.asarray(pred['policy_action']).tolist(),'environment_action':np.asarray(action).tolist(),
       'q_rows':int(pred['prefill_length']),'k_rows':int(pred['prefill_length']),'v_rows':int(pred['prefill_length']),'done':bool(done)})
     atomic_json(OUT/'partial'/f'task{tid}_state{sid}.json',{'status':'running','task_id':tid,'state_id':sid,'steps_completed':len(records),'records':records})
     if done:break
    summary={'task_id':tid,'state_id':sid,'success':bool(done),'steps':len(records),'mean_latency_ms':float(np.mean([r['policy_latency_ms'] for r in records])),
      'p50_latency_ms':float(np.median([r['policy_latency_ms'] for r in records])),'p95_latency_ms':float(np.quantile([r['policy_latency_ms'] for r in records],.95)),
      'total_runtime_seconds':time.time()-start,'full_refresh_decisions':len(records),'visual_reuse':0.0}
    atomic_json(ep_path,{'status':'complete','fingerprint':cfg['fingerprint'],'summary':summary,'records':records});rows.append(summary)
    atomic_json(OUT/'RUN_STATUS.json',{'status':'running','stage':'fresh_control','completed_scenarios':len(rows),'target_scenarios':9,'last_completed':summary,'updated_unix':time.time()})
    print(f"Fresh task{tid}/state{sid} success={done} steps={len(records)} done={len(rows)}/9",flush=True)
   finally:env.close()
 target=1 if args.smoke else 9
 result={'status':'smoke_passed' if args.smoke and len(rows)==target else ('complete' if len(rows)==target else 'incomplete'),'scenarios':rows,'successes':sum(x['success'] for x in rows),
  'mean_steps':float(np.mean([x['steps'] for x in rows])),'mean_latency_ms_equal_scenario':float(np.mean([x['mean_latency_ms'] for x in rows])),
  'measurement_note':'Contemporaneous Fresh full prefill, normal OpenVLA vision and action path. Timing includes row monitor instrumentation; report separately from historical timing.'}
 atomic_json(OUT/'summary.json',result);atomic_json(OUT/'RUN_STATUS.json',{'status':result['status'],'stage':'fresh_control_smoke' if args.smoke else 'fresh_control','completed_scenarios':len(rows),'target_scenarios':target,'summary':'summary.json','updated_unix':time.time()})
 print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  atomic_json(OUT/'RUN_STATUS.json',{'status':'failed','error':repr(e),'traceback':traceback.format_exc(),'updated_unix':time.time(),'resume_command':f'python {HERE} --resume'});raise
