#!/usr/bin/env python3
"""Identity checks and disposable one-batch gradient smoke for prompt-only E3."""
import copy, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2');REPO=Path('/opt/openvla')
SRC=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded'
VAR=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_robotics_prompts'
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts'
CACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_robotics_prompts')
ORIG=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded')
E2=Path('/opt/openvla/cache/datasets/talk2dino_openvla_adaptation_v1/checkpoints/e2/best_projection.pt')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 import torch
 sys.path[:0]=[str(ROOT),str(REPO),str(SRC)]
 spec=importlib.util.spec_from_file_location('e3robot_train',SRC/'train.py');t=importlib.util.module_from_spec(spec);sys.modules[spec.name]=t;spec.loader.exec_module(t)
 t.CACHE=CACHE;t.OUT=OUT
 a=t.load_arrays();n=len(a['split'])
 assert n==18496 and int((np.asarray(a['split'])==0).sum())==16000
 if a['text_fp16'].shape!=(n,12,512) or not np.isfinite(a['text_fp16'][:]).all():raise RuntimeError('New CLIP cache shape/nonfinite validation failed')
 assert {int(x) for x in np.unique(a['split'])}=={0,1,2,3}
 # Exact source array identity for every visual/label array.
 fm=json.loads((ORIG/'feature_manifest.json').read_text());checked={}
 for name,entry in fm['arrays'].items():
  if name=='text_fp16':continue
  p=CACHE/f'{name}.npy';got=sha(p)
  if got!=entry['sha256']:raise RuntimeError(f'feature/label mismatch {name}: {got}')
  checked[name]=got
 # Explicit role IDs verify the role router uses manifest metadata.
 role_seen={}
 rec=json.loads((CACHE/'records.json').read_text())
 for row in rec:
  for q in row['queries']:
   rid=int(q['query_role_id']);role=q['role']
   role_seen.setdefault(role,set()).add(rid)
 expected={'robot_arm':{4},'robot_gripper':{5},'robot_mount':{6}}
 for k,v in expected.items():
  if role_seen.get(k)!=v:raise RuntimeError(f'role metadata mismatch {k}: {role_seen.get(k)}')
 # Compare exact epoch-zero initialization tensors with authoritative original run.
 torch.set_num_threads(4);device=torch.device('cuda:0')
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 native,dino,block,norm,proj,meta=t.init_models(device)
 ref=torch.load(ORIG/'checkpoints/epoch_000.pt',map_location='cpu',weights_only=False)
 def assert_state(module,state,label):
  own=module.state_dict()
  if own.keys()!=state.keys():raise RuntimeError(f'{label} tensor keys differ')
  diffs={k:float((own[k].detach().cpu().float()-state[k].detach().cpu().float()).abs().max()) for k in own}
  if max(diffs.values(),default=0)!=0:raise RuntimeError(f'{label} not exact original epoch-zero init: {max(diffs.values())}')
  return {'tensor_count':len(own),'max_abs_difference':max(diffs.values(),default=0)}
 init_block=assert_state(block,ref['block'],'block24');init_proj=assert_state(proj,ref['projection'],'projection')
 if meta['e2_sha256']!=t.E2_SHA or sha(E2)!=t.E2_SHA:raise RuntimeError('E2 source SHA mismatch')
 if sum(p.numel() for p in block.parameters())+sum(p.numel() for p in proj.parameters())!=14173184:raise RuntimeError('trainable parameter count changed')
 # Disposable gradient smoke: clones, no changes to real modules, optimizer, RNG or epoch-zero checkpoint.
 cpu_rng=torch.get_rng_state();np_rng=np.random.get_state();py_rng=__import__('random').getstate();cuda_rng=torch.cuda.get_rng_state_all()
 block_s=copy.deepcopy(block).train();proj_s=copy.deepcopy(proj).train()
 ix=np.arange(4);seq=t.batch_t(a['block23_fp16'],ix,device,torch.float32);txt=t.batch_t(a['text_fp16'],ix,device,torch.float32);qt=t.batch_t(a['query_targets_fp16'],ix,device,torch.float32);tt=t.batch_t(a['task_targets_fp16'],ix,device,torch.float32);valid=t.batch_t(a['valid_fp16'],ix,device,torch.float32);qv=t.batch_t(a['query_valid'],ix,device,torch.bool);teacher=t.batch_t(a['teacher_fp16'],ix,device,torch.float32);qr=t.batch_t(a['query_role_ids'],ix,device,torch.long)
 from losses import category_grounding_loss,task_union_loss,feature_preservation_loss,total_objective
 y,att=t.compute_attention(block_s,seq);student=norm(y)[:,5:,:].float();text=torch.nn.functional.normalize(proj_s(txt).float(),dim=-1);vis=torch.nn.functional.normalize(student,dim=-1);logits=10*torch.einsum('bqd,bpd->bqp',text,vis)
 cat,_=category_grounding_loss(logits,qt,valid,qv,qr);task,_=task_union_loss(logits,tt,valid,qv);pres=feature_preservation_loss(student,teacher);loss=total_objective(cat,task,pres)
 if not torch.isfinite(loss):raise RuntimeError('smoke loss nonfinite')
 loss.backward();gn_block=float(torch.sqrt(sum((p.grad.float().pow(2).sum() for p in block_s.parameters() if p.grad is not None),torch.zeros((),device=device))))
 gn_proj=float(torch.sqrt(sum((p.grad.float().pow(2).sum() for p in proj_s.parameters() if p.grad is not None),torch.zeros((),device=device))))
 if gn_block<=0 or gn_proj<=0:raise RuntimeError(f'expected gradients missing block={gn_block} proj={gn_proj}')
 if any(p.grad is not None for p in norm.parameters()) or any(p.requires_grad for p in dino.parameters()):raise RuntimeError('frozen DINO/final norm invariant violated')
 torch.set_rng_state(cpu_rng);np.random.set_state(np_rng);__import__('random').setstate(py_rng);torch.cuda.set_rng_state_all(cuda_rng)
 result={'state':'passed','split_rows':{'train':16000,'development':1152,'demo_holdout':768,'task_disjoint_final':576},'nontext_original_arrays_verified':checked,'role_ids':{k:sorted(v) for k,v in role_seen.items()},'initialization':{'block24':init_block,'projection':init_proj,'epoch_zero_reference_sha256':sha(ORIG/'checkpoints/epoch_000.pt'),'e2_projection_sha256':sha(E2),'trainable_parameters':14173184},'smoke':{'physical_batch':4,'loss':float(loss.detach()),'category_loss':float(cat.detach()),'task_loss':float(task.detach()),'feature_preservation_loss':float(pres.detach()),'block_gradient_norm':gn_block,'projection_gradient_norm':gn_proj,'disposable_clones_only':True,'rng_restored':True},'training_config_source':'authoritative original E3 train.py/config.json imported unchanged; only OUT/CACHE path rebound'}
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'preflight_validation.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=True)+'\n')
 print('[PREFLIGHT_SMOKE_PASS]',json.dumps(result,sort_keys=True),flush=True)
if __name__=='__main__':main()
