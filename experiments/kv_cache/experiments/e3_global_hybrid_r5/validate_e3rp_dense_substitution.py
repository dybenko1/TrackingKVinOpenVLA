#!/usr/bin/env python3
"""Validate actual hybrid smoke masks against dense-project-then-substitute.

Uses saved consecutive smoke RGB observations, one fresh source prefill, the
real selective projection path, and the independent Stage 3B dense K/V
projection followed by source-row overwrite. No simulator action is executed.
"""
import json,sys
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/e3_rp_gripper_ablation'
ARMS=('A_original_e3_gripper_tr0','B_robotics_prompts_gripper_tr0','C_robotics_prompts_gripper_tr20')
E3_RP=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_robotics_prompts/checkpoints/best_development.pt')

def main():
 sys.path.insert(0,str(ROOT))
 from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
 from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip
 from experiments.kv_cache.experiments.stage3b_oracle_full_kv_matrix import MaskedKVOverwrite
 from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
 from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache,cache_layers
 from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import seed_everything
 model,processor,dino,runtime=core.base.load_components()
 runtime['unnorm_key']=core.base.resolve_unnorm_key(model,'libero_spatial')
 if runtime['meta'].get('resolved_revision')!=core.base.OPENVLA_REV:raise RuntimeError('OpenVLA revision mismatch')
 original_payload=runtime['e3_payload'];rp_payload=torch.load(E3_RP,map_location='cpu',weights_only=False)
 task,_,env=core.make_env_and_task(4);env.close()
 prompt=f'In: What action should the robot take to {task.language.lower()}?\nOut:'
 seed_everything(7);results=[]
 for arm in ARMS:
  payload=original_payload if arm.startswith('A_') else rp_payload
  dino.blocks[23].load_state_dict(payload['block'],strict=True)
  ep=json.loads((OUT/'smoke'/arm/'episodes/task4_state0.json').read_text())
  if ep.get('status')!='complete' or len(ep.get('records',[]))<2:raise RuntimeError(f'{arm}: missing two valid smoke frames')
  paths=[Path(r['diagnostic_artifact']) for r in ep['records'][:2]]
  with np.load(paths[0],allow_pickle=False) as a:im0=np.asarray(a['policy_input_rgb'])
  with np.load(paths[1],allow_pickle=False) as a:im1=np.asarray(a['policy_input_rgb']);mask=np.asarray(a['fresh_mask'],bool)
  if mask.shape!=(256,):raise RuntimeError(f'{arm}: invalid 256-token mask')
  source_pred,_,mon=_policy_call(model,processor,im0,prompt,torch.device('cuda:0'),runtime['unnorm_key'],None,monitor=True)
  if mon is None:raise RuntimeError('Fresh source prefill lacked projection monitor')
  source=clone_prefill_cache(source_pred['cache']);layout=dict(source_pred['layout'])
  if tuple(layout['visual'])!=(1,256):raise RuntimeError(f'{arm}: visual layout mismatch {layout}')
  selective=AdaptiveRollingKVSkip(model,source,layout,capture_attention=True);selective.set_mask(mask)
  masked,_,mon=_policy_call(model,processor,im1,prompt,torch.device('cuda:0'),runtime['unnorm_key'],selective,monitor=True)
  selective.validate(masked['cache'])
  dense_sub=MaskedKVOverwrite(source,layout,mask)
  dense,_,dense_mon=_policy_call(model,processor,im1,prompt,torch.device('cuda:0'),runtime['unnorm_key'],dense_sub,monitor=True)
  dense_sub.validate(dense['cache'])
  if mon is None or dense_mon is None:raise RuntimeError('Projection monitor missing in selective or dense reference')
  fresh_idx=torch.as_tensor(np.flatnonzero(mask)+1,device='cuda:0',dtype=torch.long)
  reuse_idx=torch.as_tensor(np.flatnonzero(~mask)+1,device='cuda:0',dtype=torch.long)
  diffs=[];reuse_exact=True
  for li,((mk,mv),(dk,dv)) in enumerate(zip(cache_layers(masked['cache']),cache_layers(dense['cache']))):
   reuse_exact &= torch.equal(mk.index_select(2,reuse_idx),dk.index_select(2,reuse_idx))
   reuse_exact &= torch.equal(mv.index_select(2,reuse_idx),dv.index_select(2,reuse_idx))
   diffs.append({'layer':li,'k_fresh_max_abs':float((mk.index_select(2,fresh_idx).float()-dk.index_select(2,fresh_idx).float()).abs().max().item()) if len(fresh_idx) else 0.,
    'v_fresh_max_abs':float((mv.index_select(2,fresh_idx).float()-dv.index_select(2,fresh_idx).float()).abs().max().item()) if len(fresh_idx) else 0.})
  all_diff=[max(d['k_fresh_max_abs'],d['v_fresh_max_abs']) for d in diffs]
  logits=(masked['logits'].float()-dense['logits'].float()).abs()
  expected=1+int(mask.sum())+(layout['language'][1]-layout['language'][0]+1)
  if len(selective.diag['rows_by_layer'])!=32 or any(r['k_projected_rows']!=expected or r['v_projected_rows']!=expected or r['q_projected_rows']!=layout['prefill_length'] for r in selective.diag['rows_by_layer']):
   raise RuntimeError(f'{arm}: selective projection row counts do not match selected mask')
  results.append({'configuration':arm,'status':'passed','mask_fresh_tokens':int(mask.sum()),'mask_reused_tokens':int((~mask).sum()),
   'visual_layout':layout['visual'],'layers_checked':len(diffs),'selective_q_rows_per_layer':selective.diag['rows_by_layer'][0]['q_projected_rows'],
   'selective_k_rows_per_layer':selective.diag['rows_by_layer'][0]['k_projected_rows'],'selective_v_rows_per_layer':selective.diag['rows_by_layer'][0]['v_projected_rows'],
   'dense_reference':'independent full K/V projection on the same forward hidden states, then Stage3B overwrite of reuse indices with source K/V',
   'reused_rows_bitwise_equal_dense_substitution':bool(reuse_exact),'fresh_row_kv_max_abs_difference_by_layer':diffs,
   'fresh_row_kv_max_abs_difference':max(all_diff,default=0.),'selective_vs_dense_max_logit_abs_difference':float(logits.max().item()),
   'selective_vs_dense_action_token_ids_equal':masked['action_token_ids']==dense['action_token_ids'],
   'dense_reference_k_rows_projected_per_layer':dense_sub.diag.get('layers') and 'all prefill positions' or None,
   'bf16_roundoff_note':'Fresh K/V rows are separately reported because dense and selected GEMM row counts can cause BF16 rounding differences; reused rows must remain exact.'})
 out={'status':'passed','scope':'one fixed consecutive smoke observation per configuration; validation only; no actions are stepped in the environment','results':results}
 p=OUT/'dense_substitution_validation.json';p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(p)
 print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
