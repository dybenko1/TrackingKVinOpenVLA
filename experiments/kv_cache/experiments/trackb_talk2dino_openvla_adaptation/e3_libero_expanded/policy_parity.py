#!/usr/bin/env python3
"""Offline action/output parity with epoch-40-style adapted block in slot 24."""
import copy, hashlib, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
CACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded'
SRC=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 import torch
 sys.path[:0]=[str(ROOT),'/opt/openvla']
 import experiments.kv_cache;experiments.kv_cache.__path__.append(str(ROOT/'experiments/kv_cache'))
 import experiments.kv_cache.experiments;experiments.kv_cache.experiments.__path__.append(str(ROOT/'experiments/kv_cache/experiments'))
 from experiments.kv_cache.experiments.trackb_talk2dino_native import run_libero_e2 as native
 from experiments.kv_cache.experiments.static_reuse_experiment import prepare_inputs,resolve_unnorm_key
 device=torch.device('cuda:0');model,processor,vision,dino,_,meta=native.openvla_model(device);model.eval()
 ckpt=CACHE/'checkpoints/best_development.pt';payload=torch.load(ckpt,map_location='cpu',weights_only=False)
 before={k:v.detach().cpu().clone() for k,v in dino.blocks[23].state_dict().items()}
 records=json.loads((CACHE/'records.json').read_text());chosen=[];row_indices=[];seen=set()
 for row_index,r in enumerate(records):
  if r.get('split') in ('development','task_disjoint_final') and r['task_id'] not in seen:
   chosen.append(r);row_indices.append(row_index);seen.add(r['task_id'])
  if len(chosen)>=3:break
 if len(chosen)<3:raise RuntimeError('Need three task-distinct observations for policy parity')
 key=resolve_unnorm_key(model,'libero_spatial');results=[]
 for rec in chosen:
  image=Image.open(rec['image_path']).convert('RGB');inputs=prepare_inputs(processor,rec['instruction'],image,device)
  fused=[];penultimate=[];projected=[];final_calls=[]
  handles=[
   vision.register_forward_hook(lambda _m,_i,o:fused.append(o.detach().cpu())),
   dino.blocks[22].register_forward_hook(lambda _m,_i,o:penultimate.append(o.detach().cpu())),
   model.projector.register_forward_hook(lambda _m,_i,o:projected.append(o.detach().cpu())),
   dino.blocks[23].register_forward_hook(lambda _m,_i,_o:final_calls.append(1)),
  ]
  with torch.inference_mode():
   torch.cuda.synchronize();t=time.perf_counter();base=model.predict_action(**inputs,unnorm_key=key,do_sample=False);torch.cuda.synchronize();base_ms=(time.perf_counter()-t)*1000
  fb=fused[-1];base_calls=len(final_calls)
  for p in dino.blocks[23].parameters():p.requires_grad_(False)
  dino.blocks[23].load_state_dict(payload['block'],strict=True);fused.clear()
  with torch.inference_mode():
   torch.cuda.synchronize();t=time.perf_counter();adapted=model.predict_action(**inputs,unnorm_key=key,do_sample=False);torch.cuda.synchronize();adapted_ms=(time.perf_counter()-t)*1000
  fa=fused[-1]
  for handle in handles:handle.remove()
  native_equal=len(penultimate)==2 and torch.equal(*penultimate)
  projector_equal=len(projected)==2 and torch.equal(*projected)
  adapted_calls=len(final_calls)-base_calls
  base_np=np.asarray(base);adapted_np=np.asarray(adapted);diff=float(np.max(np.abs(base_np-adapted_np)))
  f_diff=float((fb-fa).abs().max());bitwise=bool(np.array_equal(base_np,adapted_np))
  results.append({'task_id':rec['task_id'],'suite':rec['suite'],'uid':rec['uid'],'action_bitwise_equal':bitwise,'action_max_abs_diff':diff,'fused_features_bitwise_equal':bool(torch.equal(fb,fa)),'fused_features_max_abs_diff':f_diff,'baseline_action_ms':base_ms,'adapted_block_action_ms':adapted_ms,'fused_shape':list(fb.shape)})
  results[-1].update({'block23_bitwise_equal':native_equal,'projector_bitwise_equal':projector_equal,'baseline_block24_calls':base_calls,'adapted_block24_calls':adapted_calls})
  if not (bitwise and torch.equal(fb,fa) and native_equal and projector_equal and base_calls==adapted_calls==1):raise RuntimeError(f'OpenVLA parity failure: {results[-1]}')
  dino.blocks[23].load_state_dict(before,strict=True)
 # Measure sidecar work on cached block-23 input tokens and cached task text.
 import train as training
 scoring,_=native.load_projection(device);scoring.load_state_dict(payload['projection'],strict=True);scoring.eval().to(device)
 for p in scoring.parameters():p.requires_grad_(False)
 side=copy.deepcopy(dino.blocks[23]).float().to(device).eval();side.load_state_dict(payload['block'],strict=True)
 # Match the FP32 segmentation evaluator without changing the policy's BF16 norm.
 side_norm=copy.deepcopy(dino.norm).float().to(device).eval()
 block23=np.load(CACHE/'block23_fp16.npy',mmap_mode='r',allow_pickle=False);texts=np.load(CACHE/'text_fp16.npy',mmap_mode='r',allow_pickle=False);qvalid=np.load(CACHE/'query_valid.npy',mmap_mode='r',allow_pickle=False)
 timing=[]
 for idx in row_indices:
  seq=torch.from_numpy(np.asarray(block23[idx]).copy()).unsqueeze(0).to(device=device,dtype=torch.float32)
  text=torch.from_numpy(np.asarray(texts[idx]).copy()).unsqueeze(0).to(device=device,dtype=torch.float32)
  qv=torch.from_numpy(np.asarray(qvalid[idx]).copy()).unsqueeze(0).to(device=device,dtype=torch.bool)
  def work():
   y,att=training.compute_attention(side,seq);patch=side_norm(y)[:,5:,:];maps=training.scores(native,scoring,patch,att,text,qv)
   return y,att,patch,maps
  with torch.inference_mode():
   work();torch.cuda.synchronize();full=[]
   for _ in range(5):
    t=time.perf_counter();y,att,patch,maps=work();torch.cuda.synchronize();full.append((time.perf_counter()-t)*1000)
   score=[]
   for _ in range(5):
    t=time.perf_counter();training.scores(native,scoring,patch,att,text,qv);torch.cuda.synchronize();score.append((time.perf_counter()-t)*1000)
  timing.append({'uid':records[idx]['uid'],'full_one_block_plus_attention_and_scoring_ms_mean':float(np.mean(full)),'full_one_block_plus_attention_and_scoring_ms_p50':float(np.median(full)),'scoring_from_captured_features_ms_mean':float(np.mean(score)),'scoring_from_captured_features_ms_p50':float(np.median(score))})
 atomic={'status':'passed','policy_checkpoint_revision':meta.get('revision'),'adapted_block_source':str(ckpt),'adapted_block_sha256':sha(ckpt),'observations':results,'action_and_fused_outputs_equal':True,'interpretation':'The modified block-24 checkpoint was substituted only in the existing final-block slot. The OpenVLA fused features and deterministic actions remained equal; no policy weights were saved or changed.'}
 (OUT/'policy_parity_validation.json').write_text(json.dumps(atomic,indent=2,sort_keys=True)+'\n')
 latency={'device':torch.cuda.get_device_name(0),'observations':timing,'peak_allocated_bytes':int(torch.cuda.max_memory_allocated(device)),'peak_reserved_bytes':int(torch.cuda.max_memory_reserved(device)),'policy_action_latency_ms':{'baseline_mean':float(np.mean([x['baseline_action_ms'] for x in results])),'adapted_block_mean':float(np.mean([x['adapted_block_action_ms'] for x in results]))},'interpretation':'Standalone block+attention+scoring is an upper-bound sidecar measurement because OpenVLA already executes block 24 in its normal visual pass. Scoring-from-captured-features estimates the additional language/postprocessing stage; it is not end-to-end policy acceleration.'}
 (OUT/'latency_metrics.json').write_text(json.dumps(latency,indent=2,sort_keys=True)+'\n')
 print('[POLICY_PARITY_PASS]',json.dumps({'observations':len(results),'max_action_delta':max(x['action_max_abs_diff'] for x in results),'max_fused_delta':max(x['fused_features_max_abs_diff'] for x in results)}),flush=True)
if __name__=='__main__':main()
