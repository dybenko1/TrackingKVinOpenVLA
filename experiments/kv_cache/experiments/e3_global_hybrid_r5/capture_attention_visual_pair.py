#!/usr/bin/env python3
"""Capture one paired Fresh/assembled attention map on an existing saved RGB pair."""
import sys
from pathlib import Path
import numpy as np,torch
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2');OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis';SRC=ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5'
sys.path[:0]=[str(ROOT),'/opt/openvla',str(SRC)]
import run as base
import e3_bg_streak5 as streak
from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip
from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache

def main():
 tid,sid,tau=4,1,'0.475';folder=OUT/'reconstructed'/f'tau_{tau.replace(".","p")}'/f'task{tid}_state{sid}'
 with np.load(folder/'0000.npz',allow_pickle=False) as z:im0=np.asarray(z['policy_rgb'])
 with np.load(folder/'0001.npz',allow_pickle=False) as z:im1=np.asarray(z['policy_rgb']);roles=np.asarray(z['role_occupancy'],np.float32)
 task,_,env=base.make_env_and_task(tid);env.close();prompt=f'In: What action should the robot take to {task.language.lower()}?\nOut:';device=torch.device('cuda:0')
 model,processor,dino,runtime=base.load_components();dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True);projected=base.cached_task_queries(task.language,runtime)['projected']['e3_global_r5']
 side0=RefreshAttentionSidecar(model);p0,_,_=_policy_call(model,processor,im0,prompt,device,None,side0,monitor=False)
 sidef=RefreshAttentionSidecar(model);box={}
 def hook(_m,_i,o):
  if isinstance(o,(tuple,list)):o=o[0]
  box['features']=dino.norm(o)[:,5:,:].detach()
 h=dino.blocks[23].register_forward_hook(hook)
 try:fresh,_,_=_policy_call(model,processor,im1,prompt,device,None,sidef,monitor=False)
 finally:h.remove()
 if tuple(box['features'].shape)!=(1,256,1024) or side0.scores is None or sidef.scores is None:raise RuntimeError('Missing native features or attention')
 scores=streak.current_e3_probabilities(box['features'],projected);fg=scores.max(0)>=float(tau);protected,_=base.protect_top_background(np.asarray(side0.scores),fg,base.ATTENTION_FRACTION);streak_now=np.where(~fg,1,0).astype(np.int16);due=streak_now>=streak.BG_STREAK_LIMIT;mask=fg|protected|due
 manager=AdaptiveRollingKVSkip(model,clone_prefill_cache(p0['cache']),dict(p0['layout']));manager.set_mask(mask)
 pred,_,_=_policy_call(model,processor,im1,prompt,device,None,manager,monitor=False);manager.validate(pred['cache'])
 if manager.scores is None:raise RuntimeError('Missing assembled attention')
 p=OUT/'visual_gallery'/'fresh_assembled_attention_pair.npz';p.parent.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(p,rgb=im1,role_occupancy=roles,semantic_scores=scores.astype(np.float32),semantic_fg=fg.astype(np.uint8),attention_protected=protected.astype(np.uint8),streak_due=due.astype(np.uint8),refresh_mask=mask.astype(np.uint8),reuse_mask=(~mask).astype(np.uint8),attention_fresh_scores=np.asarray(sidef.scores,np.float32),attention_assembled_scores=np.asarray(manager.scores,np.float32),fresh_action_tokens=np.asarray(fresh['action_token_ids']),selective_action_tokens=np.asarray(pred['action_token_ids']))
 print(p)
if __name__=='__main__':main()
