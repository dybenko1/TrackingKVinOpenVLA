#!/usr/bin/env python3
"""Matched nine-scenario detector-feature substitution against P2's best arm."""
from __future__ import annotations
import csv,hashlib,json,os,sys,time,traceback,copy
import platform
import subprocess
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
OUT=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector/policy_swap'
REFERENCE_OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation'
E3_PATH=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt')
E3_SHA='7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4'
E3_RP_PATH=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_robotics_prompts/checkpoints/best_development.pt')
E3_RP_SHA='631836a645eccc5a6c7bb3b1913f0ba24384f87a83458871ee2cec06ca6b664a'
THRESHOLD=.475;TASKS=(4,5,7);STATES=(0,1,2);SEED=7;HORIZON=220;SETTLING=10;STREAK_LIMIT=5
ARMS={'S0_semantic_gripper_tr0':{'semantic_model':'original_e3','detector':True,'attention_fraction':0.0,'temporal_gate':False},
      'S1_semantic_gripper_tr20':{'semantic_model':'original_e3','detector':True,'attention_fraction':.20,'temporal_gate':False},
      'T0_semantic_temporal_gripper_tr0':{'semantic_model':'original_e3','detector':True,'attention_fraction':0.0,'temporal_gate':True},
      'T1_semantic_temporal_gripper_tr20':{'semantic_model':'original_e3','detector':True,'attention_fraction':.20,'temporal_gate':True}}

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
 global OUT
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true')
 p.add_argument('--arm',choices=tuple(ARMS),required=True);p.add_argument('--detector-checkpoint',required=True)
 p.add_argument('--detector-comparison',required=True);p.add_argument('--output-dir',default=str(OUT));a=p.parse_args()
 OUT=Path(a.output_dir)
 OUT.mkdir(parents=True,exist_ok=True)
 sys.path.insert(0,str(ROOT))
 from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
 from experiments.kv_cache.experiments.e3_global_hybrid_r5.semantic_temporal_selection import cosine_by_token
 from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import (
  GripperKeypointHead,gripper_protection_mask,select_tokens)
 import experiments.kv_cache.experiments.e3_global_hybrid_r5.e3_bg_streak5 as coremod
 import experiments.kv_cache.experiments.adaptive_hybrid_kv_runner as kvmod
 import experiments.kv_cache.experiments.trackb_talk2dino_siglip.transfer_validation.libero_demo_ground_truth as gt
 from experiments.kv_cache.experiments.oracle_foreground_mask import rendered_label_mapping,policy_mask
 from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import seed_everything
 from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
 from experiments.kv_cache.experiments.e3_global_hybrid_r5.e3_bg_streak5 import E3Block24Tap as OriginalTap
 p2out=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse'
 calibration=json.load(open(p2out/'temporal_gate_calibration.json'))
 if calibration.get('status')!='complete':raise RuntimeError('P2 offline replay/gate calibration is not complete')
 gate=calibration['selected_offline_candidate'];FEATURE_SPACE=str(gate['feature_space']);SIM_THRESHOLD=float(gate['similarity_threshold'])
 if FEATURE_SPACE not in ('block23','e3_block24','siglip','fused','projected') or not 0.0<SIM_THRESHOLD<=1.0:
  raise RuntimeError(f'Invalid selected temporal gate: {gate}')
 from experiments.kv_cache.experiments.e3_global_hybrid_r5.run import role_masks_for_obs
 from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
 rp_src=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_robotics_prompts';sys.path.insert(0,str(rp_src))
 from robotics_prompt_bank import bank_payload, fingerprint as prompt_fingerprint
 from inference_text import encode_robotics_query_specs
 from experiments.kv_cache.experiments.trackb_talk2dino_siglip.transfer_validation.libero_demo_ground_truth import instruction_phrases
 from experiments.kv_cache.experiments.trackb_talk2dino_native.model import Talk2DINOProjection

 alignment=json.load(open(REFERENCE_OUT/'spatial_alignment_validation.json'))
 if alignment.get('status')!='passed' or alignment.get('heldout_overlay_count',0)<30:
  raise RuntimeError('The 30-frame same-state gripper alignment gate has not passed')
 original_validation=json.load(open(REFERENCE_OUT/'detector_validation.json'));original_manifest=json.load(open(REFERENCE_OUT/'detector_manifest.json'))
 block23_summary=json.load(open(a.detector_comparison));head_path=Path(a.detector_checkpoint)
 if not block23_summary.get('passed_closed_loop_gate'):raise RuntimeError('Block23 detector has not passed its preregistered heldout comparability gate')
 if Path(block23_summary['new_checkpoint_path']).resolve()!=head_path.resolve():raise RuntimeError('P3 comparison and supplied block23 checkpoint paths differ')
 detector_threshold=float(block23_summary['new_detector_dev_calibration']['threshold'])
 manifest={**original_manifest,'checkpoint_path':str(head_path),'sha256':block23_summary['new_checkpoint_sha256'],'confidence_threshold':detector_threshold}
 metrics=block23_summary['block23_detector_heldout']
 validation={'heldout_metrics':{'accepted_fraction':metrics['detection_rate'],'mean_error_px':metrics['mean_error_px'],
  'median_error_px':metrics['median_error_px'],'p95_error_px':metrics['p95_error_px'],
  'within_one_patch_accuracy':metrics['within_one_patch_accuracy'],
  'ground_truth_center_inside_predicted_3x3_fraction':metrics['within_one_patch_accuracy']}}
 if not head_path.is_file() or sha(head_path)!=manifest['sha256']:raise RuntimeError('Frozen gripper detector checksum mismatch')
 if sha(E3_PATH)!=E3_SHA:raise RuntimeError('E3 epoch-26 checkpoint checksum mismatch')
 rp_manifest=json.load(open(ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts/checkpoint_manifest.json'))
 bank=json.load(open(ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts/template_bank.json'))
 text_manifest=json.load(open(ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts/text_cache_manifest.json'))
 if sha(E3_RP_PATH)!=E3_RP_SHA or rp_manifest.get('checkpoint_sha256')!=E3_RP_SHA:raise RuntimeError('E3-RP epoch-26 checkpoint checksum mismatch')
 if rp_manifest.get('prompt_variant')!='robotics_specific_clipped_templates' or rp_manifest.get('selected_epoch') not in (None,26):raise RuntimeError('E3-RP checkpoint metadata/epoch mismatch')
 if bank!=bank_payload():raise RuntimeError('E3-RP template bank differs from the published frozen template bank')
 if text_manifest.get('status')!='complete' or rp_manifest.get('prompt_bank_fingerprint')!=text_manifest.get('fingerprint'):raise RuntimeError('E3-RP prompt-bank fingerprint mismatch')
 if prompt_fingerprint(text_manifest['dataset_manifest_sha256'],text_manifest['clip_sha256'])!=text_manifest['fingerprint']:raise RuntimeError('E3-RP template fingerprint recomputation failed')
 head=GripperKeypointHead().eval().to('cuda:0');saved=torch.load(head_path,map_location='cuda:0',weights_only=False);head.load_state_dict(saved['state_dict'],strict=True)
 for q in head.parameters():q.requires_grad_(False)
 CONFIGS={a.arm:dict(ARMS[a.arm])}
 src_sha=sha(Path(__file__));source_proc=subprocess.run(['git','-C',str(ROOT),'rev-parse','HEAD'],capture_output=True,text=True)
 source_commit=source_proc.stdout.strip() if source_proc.returncode==0 else os.environ.get('TRACKB_SOURCE_COMMIT','6f0efdc36f258efa21fe000c5f9749aa506d159e')
 config_base={'experiment':'P3 native block23 gripper detector substitution on selected P2 arm',
  'e3_threshold':THRESHOLD,'scoring':'unchanged E3 RAW sigmoid cosine','e3_epoch26_checkpoint_sha256':E3_SHA,
  'e3_rp_epoch26_checkpoint_sha256':E3_RP_SHA,'e3_rp_prompt_bank_fingerprint':rp_manifest['prompt_bank_fingerprint'],
  'detector_sha256':manifest['sha256'],'detector_confidence_threshold':detector_threshold,'detector_grid':'3x3 centered at soft-argmax gripper0_grip_site coordinate',
  'detector_feature_source':'raw native OpenVLA DINO block23 output at block24 input, spatial positions [5:261]; no additional DINO block or backbone',
  'matched_reference_arm':a.arm,'matched_reference_detector_checkpoint_sha256':original_manifest['sha256'],
  'task_relevance_layer_index':15,'task_relevance_source':'previous decision assembled Q/K; same existing RefreshAttentionSidecar and ranking',
  'temporal_gate_feature_space':FEATURE_SPACE,'temporal_gate_similarity_threshold':SIM_THRESHOLD,
  'temporal_gate_source':'feature at each visual token’s actual latest K/V recomputation step',
  'streak_limit':STREAK_LIMIT,'cache':'existing rolling per-token BG-streak-5; independent rolling K/V source; full Q and true K/V skip all 32 layers',
  'tasks':list(TASKS),'states':list(STATES),'seed':SEED,'settling_steps':SETTLING,'horizon':HORIZON,
  'source_commit':source_commit,'container_git_metadata_available':source_proc.returncode==0,'runner_sha256':src_sha,
  'software_versions':{'python':platform.python_version(),'torch':torch.__version__,'cuda_runtime':torch.version.cuda,
   'gpu':torch.cuda.get_device_name(0),'openvla_revision':core.base.OPENVLA_REV},
  'detector_feature_source':'native OpenVLA block23 output captured at the existing block24 pre-hook, no extra block execution',
  'note':'Policy DINO is single-pass. The semantic and temporal configuration is copied from the matched P2 arm. Only detector feature source/checkpoint/confidence differs; block23 features are passively captured during the normal visual forward.'}
 atomic_json(OUT/'experiment_configuration.json',{**config_base,'arms':CONFIGS,'smoke_only':bool(a.smoke)})
 # Validate the inherited selector for the unchanged historical 10% rule,
 # then independently check the exact 0% and 20% semantics used in this run.
 rng=np.random.default_rng(321);scores=rng.uniform(.01,.99,(6,256)).astype(np.float32);att=rng.random(256).astype(np.float32);streak=rng.integers(0,5,256,dtype=np.int16)
 coremod.THRESHOLD=THRESHOLD;coremod.ATTENTION_FRACTION=.10;coremod.TASK_RELEVANCE_ENABLED=True
 old_prob=coremod.current_e3_probabilities;coremod.current_e3_probabilities=lambda *_:scores
 try: _,old_choice=coremod.choose_mask(None,None,att,streak)
 finally:coremod.current_e3_probabilities=old_prob
 new=select_tokens(scores,THRESHOLD,streak,att,.10,None,detection_valid=True,
   top_background_fn=lambda rel,fg,frac:core.base.protect_top_background(rel,fg,frac))
 mask_eq={k:bool(np.array_equal(old_choice[oldk],newv)) for k,oldk,newv in [
  ('semantic_foreground','foreground',new.semantic_fg),('attention','attention_protected',new.attention),
  ('streak_due','bg_streak_refresh',new.streak_due),('fresh','fresh',new.fresh),('reused','reused',new.reused),
  ('streak_after','bg_streak_after',new.streak_after)]}
 if not all(mask_eq.values()):raise RuntimeError(f'Inherited 10% selector equivalence failed: {mask_eq}')
 center=gripper_protection_mask(112,112);edge=gripper_protection_mask(0,0)
 zero=select_tokens(scores,THRESHOLD,streak,None,0.0,center,detection_valid=True,streak_limit=STREAK_LIMIT)
 if zero.attention.any() or not np.array_equal(zero.fresh,zero.mandatory_fg|zero.streak_due):raise RuntimeError('0% attention mask is not disabled exactly')
 twenty=select_tokens(scores,THRESHOLD,streak,att,.20,center,detection_valid=True,streak_limit=STREAK_LIMIT,
   top_background_fn=lambda rel,fg,frac:core.base.protect_top_background(rel,fg,frac))
 expected20,_=core.base.protect_top_background(att,twenty.mandatory_fg,.20)
 if not np.array_equal(twenty.attention,expected20) or np.any(twenty.reused&center):raise RuntimeError('20% selector or gripper mandatory mask mismatch')
 preflight={'historical_10pct_selection_equivalence':mask_eq,'threshold':THRESHOLD,
  'task_relevance_disabled_exactly':bool(not zero.attention.any() and np.array_equal(zero.fresh,zero.mandatory_fg|zero.streak_due)),
  'task_relevance_20pct_matches_existing_ranker':bool(np.array_equal(twenty.attention,expected20)),
  'gripper_protection_forces_recomputation':bool(not np.any(twenty.reused&center)),'candidate_domain':'semantic and gripper background only','gripper_center_token_test':{
   'interior_count':int(center.sum()),'edge_count':int(edge.sum())},
  'detector_checkpoint_sha256':manifest['sha256'],'e3_checkpoint_sha256':E3_SHA,'e3_rp_checkpoint_sha256':E3_RP_SHA,
  'attention_ranking_fraction_config_c':.20,'streak_limit':STREAK_LIMIT}
 atomic_json(OUT/'preflight_validation.json',preflight)

 model,processor,dino,runtime=core.base.load_components()
 runtime['unnorm_key']=core.base.resolve_unnorm_key(model,'libero_spatial')
 if runtime['meta'].get('resolved_revision')!=core.base.OPENVLA_REV:raise RuntimeError('OpenVLA checkpoint revision mismatch')
 native_policy_block={k:v.detach().clone() for k,v in dino.blocks[23].state_dict().items()}
 e3_payload=runtime['e3_payload'];rp_payload=torch.load(E3_RP_PATH,map_location='cpu',weights_only=False)
 if int(rp_payload.get('epoch',-1))!=26:raise RuntimeError('E3-RP checkpoint is not the selected epoch 26')
 rp_projection=Talk2DINOProjection().eval().to('cuda:0');rp_projection.load_state_dict(rp_payload['projection'],strict=True)
 for q in rp_projection.parameters():q.requires_grad_(False)
 runtime['rp_payload']=rp_payload;runtime['rp_projection']=rp_projection
 ACTIVE={'model':model,'temporal_feature_space':FEATURE_SPACE,'temporal_threshold':SIM_THRESHOLD}
 # The detector consumes the already available block-23 output at the block-24
 # input; do not execute another DINO block or clone an unused block-24 module.
 checkpoint_identity={'status':'verified','original_e3':{'path':str(E3_PATH),'sha256':sha(E3_PATH),'epoch':int(e3_payload['epoch']),'templates_per_query':7},
  'robotics_prompts':{'path':str(E3_RP_PATH),'sha256':sha(E3_RP_PATH),'epoch':int(rp_payload['epoch']),'prompt_variant':rp_manifest['prompt_variant'],
   'prompt_bank_fingerprint':rp_manifest['prompt_bank_fingerprint'],'templates_per_query':3},
  'clip_sha256':core.base.CLIP_SHA,'detector_sha256':manifest['sha256'],'detector_confidence_threshold':detector_threshold,
  'openvla_revision':runtime['meta'].get('resolved_revision'),'threshold_fixed':THRESHOLD}
 atomic_json(OUT/'checkpoint_identity_validation.json',checkpoint_identity)
 # Runtime text dispatch is explicit: original E3 keeps seven templates; E3-RP
 # uses only the manifest-bound role-routed three-template bank.
 original_query_cache=core.base.cached_task_queries
 def task_queries_for_active_model(description,runtime0):
  if ACTIVE.get('semantic_model','original_e3')=='original_e3':
   return original_query_cache(description,runtime0)
  cache=runtime0.setdefault('robotics_task_query_cache',{})
  if description not in cache:
   specs=instruction_phrases(description)
   emb=encode_robotics_query_specs(runtime0['clip'],runtime0['tokenizer'],specs,torch.device('cuda:0'))
   projected=F.normalize(runtime0['rp_projection'](emb.float()).float(),dim=-1).detach()
   if projected.shape!=(len(specs),1024) or not torch.isfinite(projected).all():raise RuntimeError('Invalid E3-RP projected task query embeddings')
   cache[description]={'specs':specs,'raw_text':emb.detach(),'projected':{'e3_global_r5':projected},'setup_ms':None,
    'template_count_per_query':3,'prompt_bank_fingerprint':rp_manifest['prompt_bank_fingerprint']}
  return cache[description]
 core.base.cached_task_queries=task_queries_for_active_model
 dino.blocks[23].load_state_dict(e3_payload['block'],strict=True)
 # Full-refresh parity with instrumentation against the same simulator state.
 task,states,env=core.make_env_and_task(4)
 try:
  seed_everything(SEED);env.reset();obs=env.set_init_state(states[0]);from experiments.kv_analysis.experiments.extract_libero_image import DEFAULT_STEP_ACTION
  for _ in range(SETTLING):obs,_,done,_=env.step(DEFAULT_STEP_ACTION)
  image=core.policy_image_from_observation(obs,True);prompt=f"In: What action should the robot take to {task.language.lower()}?\nOut:"
  dino.blocks[23].load_state_dict(native_policy_block,strict=True)
  seed_everything(SEED);native_ref,_,_=_policy_call(model,processor,image,prompt,torch.device('cuda:0'),runtime['unnorm_key'],None,monitor=True)
  dino.blocks[23].load_state_dict(e3_payload['block'],strict=True)
  block_input={}
  def capture_block_input(_module,inp):block_input['x']=inp[0].detach().clone()
  prehandle=dino.blocks[23].register_forward_pre_hook(capture_block_input)
  seed_everything(SEED);ref,_,_= _policy_call(model,processor,image,prompt,torch.device('cuda:0'),runtime['unnorm_key'],None,monitor=True)
  prehandle.remove()
  sidecar=RefreshAttentionSidecar(model);tap=OriginalTap(dino)
  with tap,sidecar:
   instrumented,_,_= _policy_call(model,processor,image,prompt,torch.device('cuda:0'),runtime['unnorm_key'],None,monitor=True)
  dino.blocks[23].load_state_dict(rp_payload['block'],strict=True);seed_everything(SEED)
  rp_action,_,_=_policy_call(model,processor,image,prompt,torch.device('cuda:0'),runtime['unnorm_key'],None,monitor=True)
  if not torch.equal(ref['logits'],instrumented['logits']) or ref['action_token_ids']!=instrumented['action_token_ids'] or not np.array_equal(ref['policy_action'],instrumented['policy_action']):
   raise RuntimeError('Instrumented full-refresh logits/action parity failed')
  if ref['action_token_ids']!=native_ref['action_token_ids'] or not np.array_equal(ref['policy_action'],native_ref['policy_action']) or not torch.equal(ref['logits'],native_ref['logits']):raise RuntimeError('Original E3 block24 changed Fresh OpenVLA action/logit outputs')
  if rp_action['action_token_ids']!=native_ref['action_token_ids'] or not np.array_equal(rp_action['policy_action'],native_ref['policy_action']) or not torch.equal(rp_action['logits'],native_ref['logits']):raise RuntimeError('E3-RP block24 changed Fresh OpenVLA action/logit outputs')
  if tap.calls!=1 or tuple(tap.features.shape)!=(1,256,1024):raise RuntimeError('DINO passive feature capture is not single-pass/native 256-token')
  pre=block_input.get('x')
  if pre is None or tuple(pre.shape)!=(1,261,1024):raise RuntimeError('Did not capture exact 261-token input to DINO block24')
  with torch.inference_mode():
   detector_features=pre[:,5:,:].detach()
   rp_sequence=dino.blocks[23](pre)
   if isinstance(rp_sequence,(tuple,list)):rp_sequence=rp_sequence[0]
   rp_features=dino.norm(rp_sequence)[:,5:,:].detach()
   orig_specs,orig_text=core.base.query_manifest(task.language,runtime['clip'],runtime['tokenizer'])
   rp_specs=instruction_phrases(task.language)
   if [(x['phrase'],x['role']) for x in orig_specs]!=[(x['phrase'],x['role']) for x in rp_specs]:raise RuntimeError('Original and robotics prompt query identities/order differ')
   rp_text=encode_robotics_query_specs(runtime['clip'],runtime['tokenizer'],rp_specs,torch.device('cuda:0'))
   orig_projected=F.normalize(runtime['projections']['e3_global_r5'](orig_text.float()).float(),dim=-1)
   rp_projected=F.normalize(rp_projection(rp_text.float()).float(),dim=-1)
   semantic_features=tap.features[0]
   orig_scores=core.base.raw_maps(semantic_features,orig_projected,None).float()
   rp_scores=core.base.raw_maps(rp_features[0],rp_projected,None).float()
   det_logits_a=head(detector_features.float());det_logits_b=head(detector_features.float())
   xy_a,conf_a=head.decode(det_logits_a);xy_b,conf_b=head.decode(det_logits_b)
  detector_same=bool(torch.equal(det_logits_a,det_logits_b) and torch.equal(xy_a,xy_b) and torch.equal(conf_a,conf_b))
  if not detector_same:raise RuntimeError('Detector output changed across semantic variants on shared reference features')
  orig_fg=orig_scores.max(0).values.cpu().numpy()>=THRESHOLD;rp_fg=rp_scores.max(0).values.cpu().numpy()>=THRESHOLD
  inter=int((orig_fg&rp_fg).sum());union=int((orig_fg|rp_fg).sum())
  comparison={'task_id':4,'state_id':0,'step_after_settling':0,'instruction':task.language,'threshold':THRESHOLD,
   'query_identities_and_order_equal':True,'query_count':len(orig_specs),'policy_rgb_geometry':'same observation and OpenVLA preprocessing','block23_sequence_shape':list(pre.shape),
   'semantic_feature_shapes':{'original_e3':list(semantic_features.shape),'robotics_prompts':list(rp_features.shape)},
   'block23_detector_feature_shape':list(detector_features.shape),
   'detector_source':'raw native block23 output captured at the block24 pre-hook','detector_outputs_repeatable':detector_same,
   'original_semantic_fg_tokens':int(orig_fg.sum()),'robotics_semantic_fg_tokens':int(rp_fg.sum()),
   'semantic_fg_iou':float(inter/union) if union else 1.0,'original_only_fg_tokens':int((orig_fg&~rp_fg).sum()),'robotics_only_fg_tokens':int((rp_fg&~orig_fg).sum()),
   'original_score_mean':float(orig_scores.mean().cpu()),'robotics_score_mean':float(rp_scores.mean().cpu()),
   'detector_center_policy_xy':xy_a[0].cpu().tolist(),'detector_confidence':float(conf_a[0].cpu()),
   'detector_mask_tokens':int(gripper_protection_mask(*xy_a[0].cpu().tolist()).sum()),
   'detector_mask_overlap_original_fg':int((gripper_protection_mask(*xy_a[0].cpu().tolist())&orig_fg).sum()),
   'detector_mask_overlap_robotics_fg':int((gripper_protection_mask(*xy_a[0].cpu().tolist())&rp_fg).sum()),
   'dense_features_single_dino_pass':True,'additional_full_dino_forward':False,'policy_fresh_parity_native_e3_e3rp':True}
  atomic_csv(OUT/'common_observation_comparison.csv',[comparison])
  atomic_json(OUT/'detector_compatibility_validation.json',{'status':'passed','detector_checkpoint_sha256':manifest['sha256'],
   'detector_training_feature_source':'raw native OpenVLA block23 output, positions [5:261] before block24/final norm',
   'live_detector_feature_source':'same block23 output captured passively as the block24 input, positions [5:261]',
   'feature_shape':[1,256,1024],'feature_space_same_for_original_e3_and_e3rp':False,'detector_logits_and_decoded_output_bitwise_equal':detector_same,
   'detector_confidence_threshold':detector_threshold,'heldout_detection_rate':validation['heldout_metrics']['accepted_fraction'],
   'heldout_mean_center_error_px':validation['heldout_metrics']['mean_error_px'],'heldout_median_center_error_px':validation['heldout_metrics']['median_error_px'],
   'heldout_p95_center_error_px':validation['heldout_metrics']['p95_error_px'],'heldout_within_one_patch':validation['heldout_metrics']['within_one_patch_accuracy'],
   'heldout_ground_truth_center_inside_3x3':validation['heldout_metrics']['ground_truth_center_inside_predicted_3x3_fraction'],
   'additional_full_dinov2_forward':False,'extra_frozen_block24_operation_per_decision':False})
  preflight.update({'common_observation_comparison':'passed','detector_compatibility':'passed',
   'fresh_action_logit_parity_across_original_and_rp':'passed','attention_disabled_exactly_in_a_b':True,
   'configuration_c_uses_existing_20pct_ranker':'passed'})
  atomic_json(OUT/'preflight_validation.json',preflight)
  np.savez_compressed(OUT/'common_observation_scores.npz',policy_rgb=np.asarray(image),original_scores=orig_scores.cpu().numpy().astype(np.float16),
   robotics_scores=rp_scores.cpu().numpy().astype(np.float16),original_fg=orig_fg,rp_fg=rp_fg,detector_feature=detector_features[0].float().cpu().numpy().astype(np.float16),
   rp_feature=rp_features[0].float().cpu().numpy().astype(np.float16),detector_mask=gripper_protection_mask(*xy_a[0].cpu().tolist()))
  parity={'status':'passed','task_id':4,'state_id':0,'action_token_ids_exact':True,'prefill_logits_bitwise_equal':True,
   'policy_action_bitwise_equal':True,'native_dino_feature_shape':list(tap.features.shape),'dino_forward_calls':tap.calls,
   'layer15_attention_shape':list(sidecar.scores.shape),'attention_row_sum_max_error':sidecar.row_sum_max_error,
   'fresh_openvla_action_logit_parity_original_e3_and_e3rp':True,'shared_capture_sequence_shape':list(pre.shape),
   'detector_outputs_repeatable_on_identical_native_block23_features':detector_same,'full_dino_passes_for_detector':0,'extra_operation':'none; detector head consumes block23 features at block24 input'}
 finally:env.close()
 atomic_json(OUT/'full_refresh_parity_validation.json',parity)

 # BDDL role masks are measurement-only. A wrapper records simulator masks and
 # policy RGB, while the selector never receives any of these labels.
 ROLE_CACHE={};ORIG_MAKE=coremod.make_env_and_task;ORIG_IMAGE=coremod.policy_image_from_observation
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
  ACTIVE['cache_assembly_cpu_ms']=0.0;ACTIVE['attention_ranking_ms']=0.0;ACTIVE['selection_overhead_ms']=0.0
  ACTIVE['role_occ']=role_occupancy(obs);ACTIVE['policy_rgb']=ORIG_IMAGE(obs,crop)
  return ACTIVE['policy_rgb']
 class DetectorTap(ORIG_TAP):
  def __init__(self,dino0,callback=None):
   self.dino=dino0;self.callback=callback;self.features=None;self.calls=0;self.handles=[];self.callback_done=False
   self.feature_cache={}
  def deliver_gate_feature(self,space,x):
   x=x[0] if isinstance(x,(tuple,list)) else x
   if not torch.is_tensor(x):raise RuntimeError(f'{space} gate capture was not a tensor')
   x=x.detach()
   if x.ndim==3 and x.shape[0]==1:x=x[0]
   if x.ndim!=2 or x.shape[0]!=256 or not torch.isfinite(x).all():
    raise RuntimeError(f'{space} gate feature must be finite [256,D], got {tuple(x.shape)}')
   arr=x.float().cpu().numpy().astype(np.float32,copy=True)
   ACTIVE['gate_current_features']=arr
   if ACTIVE.get('source_features') is None:
    ACTIVE['source_features']=arr.copy();ACTIVE['source_steps']=np.zeros(256,np.int32);ACTIVE['current_step']=0
    initial={'similarity':np.ones(256,np.float32),'unsafe':np.zeros(256,bool),'source_steps':np.zeros(256,np.int32),
      'source_age':np.zeros(256,np.int32),'current_step':0}
    ACTIVE['temporal_current']=initial;ACTIVE.setdefault('temporal_diagnostics',[]).append(initial)
   else:
    ACTIVE['current_step']=int(ACTIVE.get('current_step',0))+1
   if self.callback is not None and not self.callback_done:
    self.callback(self.features);self.callback_done=True
  def __enter__(self):
   def block22(_module,_inputs,output):
    if isinstance(output,(tuple,list)):output=output[0]
    self.feature_cache['block23']=self.dino.norm(output)[:,5:,:]
   def before(_module,inputs):
    if not ACTIVE.get('detector_enabled',True):raise RuntimeError('All declared arms require the frozen gripper detector')
    x=inputs[0];block_t=time.perf_counter()
    detector_features=x[:,5:,:].detach()
    torch.cuda.synchronize();block_ms=(time.perf_counter()-block_t)*1000
    if tuple(detector_features.shape)!=(1,256,1024):raise RuntimeError(f'Native block23 detector feature geometry mismatch: {tuple(detector_features.shape)}')
    det_t=time.perf_counter()
    with torch.inference_mode():logit=head(detector_features.float());xy,conf=head.decode(logit)
    torch.cuda.synchronize();xy=xy[0].detach().cpu().numpy();conf=float(conf[0].detach().cpu())
    valid=bool(np.isfinite(xy).all() and np.isfinite(conf) and conf>=detector_threshold)
    mask=gripper_protection_mask(float(xy[0]),float(xy[1])) if valid else np.zeros(256,bool)
    ACTIVE['detection']={'valid':valid,'confidence':conf,'xy':xy.astype(np.float32),'mask':mask,'fallback':not valid,
     'inference_ms':(time.perf_counter()-det_t)*1000,'feature_block_ms':block_ms}
    ACTIVE['detector_reference_features']=detector_features
   def after(_module,_inputs,output):
    if isinstance(output,(tuple,list)):output=output[0]
    self.calls+=1;self.features=dino.norm(output)[:,5:,:].detach()
    if tuple(self.features.shape)!=(1,256,1024):raise RuntimeError('Semantic feature shape mismatch')
    self.feature_cache['e3_block24']=self.features
    if FEATURE_SPACE in ('block23','e3_block24'):
     self.deliver_gate_feature(FEATURE_SPACE,self.feature_cache[FEATURE_SPACE])
   self.handles=[self.dino.blocks[22].register_forward_hook(block22),
      self.dino.blocks[23].register_forward_pre_hook(before),self.dino.blocks[23].register_forward_hook(after)]
   model0=ACTIVE['model']
   if FEATURE_SPACE in ('siglip','fused'):
    vis=model0.vision_backbone
    if FEATURE_SPACE=='siglip':
     featurizer=getattr(vis,'fused_featurizer',None)
     if featurizer is None:raise RuntimeError('Selected SigLIP feature tap is unavailable')
     self.handles.append(featurizer.register_forward_hook(lambda _m,_i,o:self.feature_cache.__setitem__('siglip',o[0] if isinstance(o,(tuple,list)) else o)))
    def visual_output(_module,_inputs,output):
     value=output[0] if isinstance(output,(tuple,list)) else output
     if FEATURE_SPACE=='fused':self.deliver_gate_feature('fused',value)
     elif FEATURE_SPACE=='siglip':self.deliver_gate_feature('siglip',self.feature_cache['siglip'])
    self.handles.append(vis.register_forward_hook(visual_output))
   elif FEATURE_SPACE=='projected':
    self.handles.append(model0.projector.register_forward_hook(lambda _m,_i,o:self.deliver_gate_feature('projected',o)))
   return self
  def __exit__(self,*_):
   for h in self.handles:h.remove()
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
  current=np.asarray(ACTIVE.get('gate_current_features'),np.float32);source=np.asarray(ACTIVE.get('source_features'),np.float32)
  if current.ndim!=2 or source.shape!=current.shape:raise RuntimeError('Missing/misaligned source-aligned gate features')
  sim=cosine_by_token(current,source);unsafe=(~mandatory)&(sim<SIM_THRESHOLD) if ACTIVE.get('temporal_gate',False) else np.zeros(256,bool)
  fresh=sel.fresh|unsafe;reused=~fresh;streak_after=sel.streak_after.copy();streak_after[fresh]=0
  choice={'foreground':semantic,'background':~mandatory,'gripper_protected':grip,'mandatory_foreground':mandatory,
   'attention_protected':att,'bg_streak_before':np.asarray(bg_streak,np.int16).copy(),
   'bg_streak_current':sel.streak_now,'bg_streak_refresh':due,'fresh':fresh,'reused':reused,
   'bg_streak_after':streak_after,'detector_fallback':sel.fallback,'temporally_unsafe':unsafe,
   'feature_similarity':sim,'temporal_source_steps_before':ACTIVE['source_steps'].copy(),
   'counts':{'foreground':int(semantic.sum()),'semantic_background':int((~semantic).sum()),
    'gripper_protected':int(grip.sum()),'gripper_additional':int((grip&~semantic).sum()),
    'mandatory_foreground':int(mandatory.sum()),'eligible_background':int((~mandatory).sum()),
    'attention_protected':int(att.sum()),'bg_streak_refresh':int(due.sum()),
    'streak_attention_overlap':int((due&att).sum()),'streak_foreground_overlap':int((due&semantic).sum()),
    'attention_gripper_overlap':int((att&grip).sum()),'gripper_semantic_overlap':int((grip&semantic).sum()),
    'temporally_unsafe':int(unsafe.sum()),'temporal_attention_overlap':int((unsafe&att).sum()),
    'temporal_streak_overlap':int((unsafe&due).sum()),'fresh_union':int(fresh.sum()),'reused':int(reused.sum()),'detector_fallback':int(sel.fallback)}}
  ACTIVE['source_features'][fresh]=current[fresh];ACTIVE['source_steps'][fresh]=int(ACTIVE['current_step'])
  ACTIVE['temporal_current']={'similarity':sim.copy(),'unsafe':unsafe.copy(),'source_steps':ACTIVE['source_steps'].copy(),
   'source_age':int(ACTIVE['current_step'])-ACTIVE['source_steps'].copy(),'current_step':int(ACTIVE['current_step'])}
  ACTIVE.setdefault('temporal_diagnostics',[]).append(ACTIVE['temporal_current'])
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
  arrays['detector_feature_block_ms']=np.asarray(det.get('feature_block_ms',0),np.float32)
  arrays['attention_ranking_ms']=np.asarray(ACTIVE.get('attention_ranking_ms',0),np.float32)
  arrays['cache_assembly_cpu_ms']=np.asarray(ACTIVE.get('cache_assembly_cpu_ms',0),np.float32)
  temporal=ACTIVE.get('temporal_current') or {}
  arrays['temporal_similarity']=np.asarray(temporal.get('similarity',np.ones(256)),np.float32)
  arrays['temporally_unsafe']=np.asarray(temporal.get('unsafe',np.zeros(256,bool)),bool)
  arrays['temporal_source_steps']=np.asarray(temporal.get('source_steps',np.zeros(256)),np.int32)
  arrays['temporal_source_age']=np.asarray(temporal.get('source_age',np.zeros(256)),np.int32)
  tmp=path.with_suffix('.npz.tmp')
  with tmp.open('wb') as f:np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
  os.replace(tmp,path);result['artifact_sha256']=sha(path);return result

 coremod.make_env_and_task=wrapped_make;coremod.policy_image_from_observation=wrapped_image
 coremod.E3Block24Tap=DetectorTap;coremod.choose_mask=choose;coremod._save_decision_artifact=save_artifact
 parity['preflight_selector_baseline_equivalence']='passed';atomic_json(OUT/'preflight_validation.json',preflight)
 atomic_json(OUT/'full_refresh_parity_validation.json',parity)
 # Three independent arms; no training/checkpoint changes after this point.
 order=[(t,s) for t in TASKS for s in STATES];scenario_rows=[];decision_rows=[];role_rows=[];skip_rows=[]
 status_path=OUT/'RUN_STATUS.json'
 for arm,cfg in CONFIGS.items():
  armout=(OUT/'smoke'/arm if a.smoke else OUT/arm);armout.mkdir(parents=True,exist_ok=True);coremod.OUT=armout;coremod.DIAGNOSTIC_DIR=armout/'diagnostics'
  coremod.THRESHOLD=THRESHOLD;coremod.ATTENTION_FRACTION=cfg['attention_fraction'];coremod.TASK_RELEVANCE_ENABLED=bool(cfg['attention_fraction'])
  ACTIVE.update({'detector_enabled':cfg['detector'],'attention_fraction':cfg['attention_fraction'],'semantic_model':cfg['semantic_model'],
   'temporal_gate':bool(cfg.get('temporal_gate',False))})
  runtime['e3_payload']=e3_payload if cfg['semantic_model']=='original_e3' else rp_payload
  runtime['projections']['e3_global_r5']=runtime['projections']['e3_global_r5'] if cfg['semantic_model']=='original_e3' else rp_projection
  dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True)
  fp=hashlib.sha256(json.dumps({**config_base,'arm':arm,'arm_config':cfg,'smoke_only':bool(a.smoke)},sort_keys=True).encode()).hexdigest()
  episodes=[]
  for i,(tid,sid) in enumerate(order):
   ep_path=armout/'episodes'/f'task{tid}_state{sid}.json'
   if a.resume and ep_path.exists():
    old=json.load(open(ep_path))
    if old.get('status')=='complete' and old.get('run_fingerprint')==fp:
     episodes.append(old);continue
   atomic_json(status_path,{'status':'running','stage':'policy_evaluation','active_arm':arm,'active_scenario':{'task_id':tid,'state_id':sid},
    'completed_scenarios':len(scenario_rows),'total_scenarios':len(CONFIGS)*len(order),'run_fingerprint':fp,'updated_unix':time.time(),
    'resume_command':f'python {HERE} --resume'})
   ACTIVE.update({'source_features':None,'source_steps':None,'current_step':0,'temporal_diagnostics':[],'temporal_current':None})
   coremod.RUN_FINGERPRINT=fp;coremod.ATTENTION_FRACTION=cfg['attention_fraction'];coremod.ARMS=(arm,)
   ep=coremod.run_episode(tid,sid,model,processor,dino,runtime,smoke_steps=6 if a.smoke else None)
   temporal_rows=ACTIVE.get('temporal_diagnostics',[])
   if len(temporal_rows)!=len(ep['records']):raise RuntimeError(f'Temporal source capture count mismatch {len(temporal_rows)} != {len(ep["records"])}')
   for rec,td in zip(ep['records'],temporal_rows):
    logged=np.asarray(rec['source_steps'],np.int32);tracked=np.asarray(td['source_steps'],np.int32)
    if not np.array_equal(logged,tracked):raise RuntimeError(f'Temporal source feature/KV source mismatch task{tid} state{sid} step{rec["step"]}')
    rec.update({'temporal_gate_enabled':bool(cfg.get('temporal_gate',False)),
      'temporal_feature_space':FEATURE_SPACE,'temporal_similarity_threshold':SIM_THRESHOLD,
      'temporally_unsafe_count':int(np.asarray(td['unsafe']).sum()),
      'temporal_source_similarity_mean':float(np.mean(td['similarity'])),
      'temporal_source_similarity_p05':float(np.quantile(td['similarity'],.05)),
      'temporal_source_age_mean':float(np.mean(td['source_age'])),'temporal_source_age_max':int(np.max(td['source_age']))})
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
       'detector_feature_block_ms':float(get('detector_feature_block_ms').item()),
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
    'total_scenarios':len(CONFIGS)*len(order),'last_completed_scenario':{'task_id':tid,'state_id':sid,'success':bool(ep['success']),'steps':ep['steps']},
    'updated_unix':time.time(),'resume_command':f'python {HERE} --resume'})
   print(f'[EPISODE] {arm} task={tid} state={sid} success={ep["success"]} steps={ep["steps"]} done={len(scenario_rows)}/9',flush=True)
   if a.smoke:break
 if a.smoke:
  if len(scenario_rows)!=len(CONFIGS):raise RuntimeError(f'Smoke expected one episode for the selected arm, got {len(scenario_rows)}')
  atomic_json(OUT/'smoke_validation.json',{'status':'passed','episodes':scenario_rows,
   'mechanism':'six-decision CUDA integration smoke for the selected matched P2 arm using the frozen block23 detector and source-aligned feature gate',
   'gate_feature_space':FEATURE_SPACE,'similarity_threshold':SIM_THRESHOLD,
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
   'temporal_gate_enabled':bool(cfg.get('temporal_gate',False)),'temporal_gate_feature_space':FEATURE_SPACE,
   'temporal_gate_similarity_threshold':SIM_THRESHOLD,
   'successes':sum(bool(x['success']) for x in sr),'episodes':len(sr),'mean_steps':float(np.mean([x['steps'] for x in sr])),
   'mean_semantic_fg_coverage':float(np.mean([r['semantic_fg_count']/256 for r in dr])),
   'mean_mandatory_fg_coverage':float(np.mean([r['mandatory_foreground_count']/256 for r in dr])),
   'mean_gripper_protected_tokens':float(np.mean([r['gripper_protected_count'] for r in dr])),
   'mean_additional_gripper_tokens':float(np.mean([r['gripper_additional_count'] for r in dr])),
   'mean_attention_protected_tokens':float(np.mean([r['attention_protected_count'] for r in dr])),
   'mean_temporally_unsafe_tokens':float(np.mean([r.get('temporally_unsafe_count',0) for r in dr])),
   'mean_temporal_source_similarity':float(np.mean([r.get('temporal_source_similarity_mean',1.0) for r in dr])),
   'mean_temporal_source_age':float(np.mean([r.get('temporal_source_age_mean',0.0) for r in dr])),
   'mean_streak_refreshed_tokens':float(np.mean([r['streak_refresh_count'] for r in dr])),
   'actual_reuse_all_decisions':float(np.mean([r['actual_reused_tokens']/256 for r in dr])),
   'actual_reuse_selective_decisions':float(np.mean([r['actual_reused_tokens']/256 for r in selective])) if selective else 0.,
   'actual_k_projection_rows_skipped':k,'actual_v_projection_rows_skipped':v,
   'detector_fallback_decisions':detector_fallback,'detector_fallback_fraction':detector_fallback/len(dr) if dr else None,
   'mean_selection_overhead_ms':float(np.mean([r['selection_overhead_ms'] for r in dr])),
   'mean_detector_inference_ms':float(np.mean([r['detector_inference_ms'] for r in dr])),
   'mean_detector_feature_block_ms':float(np.mean([r['detector_feature_block_ms'] for r in dr])),
   'mean_attention_ranking_ms':float(np.mean([r['attention_ranking_ms'] for r in dr])),
   'mean_attention_capture_ms':float(np.mean([r.get('attention_capture_ms',0.0) for r in dr])),
   'mean_end_to_end_latency_ms':float(np.mean([r['policy_latency_ms'] for r in dr])),
   'median_end_to_end_latency_ms':float(np.median([r['policy_latency_ms'] for r in dr])),
   'p95_end_to_end_latency_ms':float(np.quantile([r['policy_latency_ms'] for r in dr],.95)),
   'mean_full_refresh_latency_ms':float(np.mean([r['policy_latency_ms'] for r in dr if r['step']==0])),
   'mean_selective_latency_ms':float(np.mean([r['policy_latency_ms'] for r in selective])) if selective else None,
   'mean_token_age':float(np.mean([r['token_age_mean'] for r in dr])),'max_token_age':max(r['token_age_max'] for r in dr),
   'scenario_results':sr})
 atomic_json(OUT/'configuration_summary.json',{'status':'complete','configs':summary,'comparison_basis':'same nine task/state/seed regression cells; independently diverging trajectories'})
 atomic_csv(OUT/'configuration_summary.csv',summary)
 atomic_json(OUT/'latency_metrics.json',{'configs':[{k:r[k] for k in ('configuration','mean_selection_overhead_ms','mean_detector_inference_ms','mean_detector_feature_block_ms','mean_attention_ranking_ms','mean_attention_capture_ms','mean_end_to_end_latency_ms','median_end_to_end_latency_ms','p95_end_to_end_latency_ms','mean_full_refresh_latency_ms','mean_selective_latency_ms')} for r in summary],
  'timing_note':'Policy-call latency includes detector callback on DINO features and model prefill. Standalone detector head validation latency is reported in detector_validation.json. No end-to-end speedup is inferred from row skipping.'})
 atomic_json(status_path,{'status':'complete_pending_report','stage':'block23_detector_swap','completed_scenarios':len(scenario_rows),'total_scenarios':len(CONFIGS)*9,'updated_unix':time.time(),
  'matched_reference_arm':a.arm,'detector_checkpoint_sha256':manifest['sha256']})
 print(json.dumps({'status':'complete_pending_report','summary':summary},indent=2),flush=True)

if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/'RUN_STATUS.json',{'status':'failed','error':repr(e),'traceback':traceback.format_exc(),'updated_unix':time.time(),'resume_command':f'python {HERE} --resume'});raise
