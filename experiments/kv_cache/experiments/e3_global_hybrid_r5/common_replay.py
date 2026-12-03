#!/usr/bin/env python3
"""Frozen model replay on contemporaneous Fresh observations; no simulator actions."""
import csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run as exp
from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
from experiments.kv_cache.experiments.static_reuse_experiment import prepare_inputs, resolve_unnorm_key

def main():
 status=json.loads((exp.OUT/'RUN_STATUS.json').read_text())
 if status.get('status') not in ('episodes_complete_analysis_pending','analysis_complete_pending_replay_and_publication','replay_running'):
  raise RuntimeError(f"Expected completed episodes before replay, got {status.get('status')}")
 model,processor,dino,runtime=exp.load_components(); key=resolve_unnorm_key(model,'libero_spatial')
 taskinfo={x['task_id']:x for x in json.loads((exp.OUT/'task_query_manifest.json').read_text())['tasks']}
 records=[]
 for p in sorted((exp.OUT/'episodes'/'fresh').glob('*.json')):
  e=json.loads(p.read_text())
  if e.get('status')!='complete' or e.get('run_fingerprint')!=status['run_fingerprint']: continue
  records.extend(e['records'])
 if len(records)==0: raise RuntimeError('No contemporaneous Fresh diagnostic observations')
 done=0; outrows=[]; outdir=exp.OUT/'common_replay'; outdir.mkdir(parents=True,exist_ok=True)
 status.update({'status':'replay_running','replay_total':len(records),'replay_completed':0,'replay_active':None});exp.atomic_json(exp.OUT/'RUN_STATUS.json',status)
 from experiments.kv_analysis.experiments.extract_libero_image import DEFAULT_STEP_ACTION
 runtime['default_step_action']=DEFAULT_STEP_ACTION;runtime['unnorm_key']=key;runtime['task_query_cache']={}
 for ri,r in enumerate(records):
  recpath=Path(r['diagnostic_artifact']['path'])
  if not recpath.is_file(): raise FileNotFoundError(recpath)
  with np.load(recpath,allow_pickle=False) as z:
   image=z['policy_rgb']; roles=z['role_occupancy'].astype(np.float32); input_sha=hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
  task=taskinfo[int(r['task_id'])]; desc=task['instruction']; cache=exp.cached_task_queries(desc,runtime); specs=cache['specs']
  dest=outdir/r['episode_id']/f"{int(r['step']):04d}.npz";dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.is_file():
   try:
    with np.load(dest,allow_pickle=False) as z:
     if str(z['input_sha256'].item())==input_sha and str(z['run_fingerprint'].item())==status['run_fingerprint']:
      item=json.loads(str(z['row_json'].item()));outrows.append(item);done+=1;continue
   except Exception: pass
  status.update({'replay_active':{'episode':r['episode_id'],'step':r['step']},'replay_completed':done});exp.atomic_json(exp.OUT/'RUN_STATUS.json',status)
  prompt=f'In: What action should the robot take to {desc.lower()}?\nOut:'
  # The one full policy inference replays original block 24 and captures exact Llama layer-15
  # relevance from the assembled forward. It does not advance a simulator or save actions.
  dino.blocks[23].load_state_dict(runtime['original_block'],strict=True)
  tap=exp.Block24Tap(dino); sidecar=RefreshAttentionSidecar(model)
  t0=time.perf_counter()
  with tap:
   pred,policy_ms,_=_policy_call(model,processor,image,prompt,torch.device('cuda:0'),key,sidecar,monitor=False)
  if tap.calls!=1 or sidecar.scores is None or sidecar.scores.shape!=(256,):raise RuntimeError('Replay feature/attention capture failed')
  e2_scores=exp.raw_maps(dino.norm(tap.output)[:,5:,:][0],cache['projected']['e2_r5'],None).detach().cpu().numpy().astype(np.float32)
  e2_ms=(time.perf_counter()-t0)*1000
  # Run only the existing DINO featurizer to evaluate E3 block 24 on exactly the
  # same processor-produced DINO pixels. OpenVLA's action branch remains original.
  inp=prepare_inputs(processor,prompt,Image.fromarray(image).convert('RGB'),torch.device('cuda:0'))
  # OpenVLA's processor packs DINO RGB in the first three channels of the
  # fused pixel tensor; `pixel_values` is a Tensor, not a modality dict.
  dpix=inp['pixel_values'][:,:3]
  dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True)
  etap=exp.Block24Tap(dino); t1=time.perf_counter()
  with torch.inference_mode(),etap: dino.forward_features(dpix)
  if etap.calls!=1: raise RuntimeError('E3 DINO-only replay did not execute block 24 once')
  e3_scores=exp.raw_maps(dino.norm(etap.output)[:,5:,:][0],cache['projected']['e3_global_r5'],None).detach().cpu().numpy().astype(np.float32)
  e3_ms=(time.perf_counter()-t1)*1000
  dino.blocks[23].load_state_dict(runtime['original_block'],strict=True)
  attention=np.asarray(sidecar.scores,dtype=np.float32); threshold={'e2_r5':.417,'e3_global_r5':.409}
  rowbase={'episode_id':r['episode_id'],'task_id':r['task_id'],'state_id':r['state_id'],'step':r['step'],'input_sha256':input_sha,
   'run_fingerprint':status['run_fingerprint'],'fresh_policy_replay_ms':float(policy_ms),'e2_scoring_total_ms':float(e2_ms),
   'e3_dino_replay_scoring_ms':float(e3_ms),'attention_capture_ms':sidecar.capture_ms,
   'attention_peak_memory_delta_bytes':sidecar.peak_memory_delta_bytes}
  masks={}; scores={'e2_r5':e2_scores,'e3_global_r5':e3_scores}
  for name,sc in scores.items():
   fg=sc.max(axis=0)>=threshold[name]; protected,_=exp.protect_top_background(attention,fg,exp.ATTENTION_FRACTION)
   mask=fg|protected;masks[name]=mask
   rowbase[name+'_semantic_fg_count']=int(fg.sum());rowbase[name+'_protected_bg_count']=int(protected.sum());rowbase[name+'_reuse_candidate_count']=int((~mask).sum())
   for ri2,role in enumerate(('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount')):
    mass=roles[ri2]; rowbase[name+'_recall_'+role]=float(mass[fg].sum()/mass.sum()) if mass.sum()>0 else None
  # Explicit current-vs-refresh comparison on the *same Fresh observation*, not the diverged live-cache stream.
  overlap=int(np.sum(masks['e2_r5']&masks['e3_global_r5']))
  rowbase['semantic_mask_jaccard_e2_e3']=float(overlap/max(np.sum(masks['e2_r5']|masks['e3_global_r5']),1))
  rowbase['relevance_mask_sha256']=hashlib.sha256(attention.tobytes()).hexdigest()
  tmp=dest.with_suffix('.npz.tmp')
  with tmp.open('wb') as f:
   np.savez_compressed(f,e2_scores=e2_scores,e3_scores=e3_scores,attention=attention,
    e2_refresh=masks['e2_r5'].astype(np.uint8),e3_refresh=masks['e3_global_r5'].astype(np.uint8),
    input_sha256=np.asarray(input_sha),run_fingerprint=np.asarray(status['run_fingerprint']),row_json=np.asarray(json.dumps(rowbase,default=float)))
   f.flush();os.fsync(f.fileno())
  os.replace(tmp,dest);rowbase['replay_artifact']=str(dest);rowbase['replay_artifact_sha256']=exp.sha(dest)
  # Rewrite row into archive to bind its final artifact hash.
  tmp=dest.with_suffix('.npz.tmp')
  with tmp.open('wb') as f:
   np.savez_compressed(f,e2_scores=e2_scores,e3_scores=e3_scores,attention=attention,
    e2_refresh=masks['e2_r5'].astype(np.uint8),e3_refresh=masks['e3_global_r5'].astype(np.uint8),
    input_sha256=np.asarray(input_sha),run_fingerprint=np.asarray(status['run_fingerprint']),row_json=np.asarray(json.dumps(rowbase,default=float)))
   f.flush();os.fsync(f.fileno())
  os.replace(tmp,dest);rowbase['replay_artifact_sha256']=exp.sha(dest)
  outrows.append(rowbase);done+=1
  if done%10==0 or done==len(records):
   exp.atomic_csv(exp.OUT/'common_observation_replay.csv',outrows)
   exp.atomic_json(exp.OUT/'RUN_STATUS.json',{**status,'replay_completed':done,'replay_total':len(records),'replay_updated_unix':time.time()})
 exp.atomic_csv(exp.OUT/'common_observation_replay.csv',outrows)
 exp.atomic_json(exp.OUT/'instrumented_replay_latency.json',{'status':'complete','observations':len(outrows),
  'timing_scope':'instrumented common-Fresh observations; one full policy forward with layer-15 sidecar and original DINO block24, plus a DINO-only E3 block24 replay and RAW scoring. This is not closed-loop end-to-end latency.',
  'mean_full_policy_attention_ms':float(np.mean([x['fresh_policy_replay_ms'] for x in outrows])),
  'mean_e2_replay_scoring_ms':float(np.mean([x['e2_scoring_total_ms'] for x in outrows])),
  'mean_e3_dino_replay_scoring_ms':float(np.mean([x['e3_dino_replay_scoring_ms'] for x in outrows])),
  'mean_attention_capture_ms':float(np.mean([x['attention_capture_ms'] for x in outrows if x['attention_capture_ms'] is not None]))})
 status.update({'status':'analysis_complete_pending_publication','replay_completed':len(outrows),'replay_total':len(outrows),'active':None});exp.atomic_json(exp.OUT/'RUN_STATUS.json',status)
 print(f"[COMMON_REPLAY_COMPLETE] {len(outrows)}")
if __name__=='__main__':main()
