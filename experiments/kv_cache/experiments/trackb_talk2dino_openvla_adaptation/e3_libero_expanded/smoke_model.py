#!/usr/bin/env python3
"""Bounded CUDA compatibility/gradient smoke using cached real LIBERO tokens."""
import json,sys,time,importlib.util
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2');SRC=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded';OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded';CACHE=Path('/opt/openvla/cache/datasets/object_centric_slot_attention_stage1/features/train')
sys.path.insert(0,str(SRC));from train import init_models,compute_attention
from losses import category_grounding_loss,task_union_loss,feature_preservation_loss,total_objective
def main():
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--batch',type=int,default=1);args=parser.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 t0=time.time();device=torch.device('cuda:0');free,total=torch.cuda.mem_get_info(device);native,dino,block,norm,proj,meta=init_models(device)
 records=json.loads((CACHE/'records.json').read_text());idx=next(i for i,r in enumerate(records) if r['uid'].startswith('libero:'))
 seq=np.load(CACHE/'block23_tokens_fp16.npy',mmap_mode='r')[idx:idx+1].copy();teacher=np.load(CACHE/'teacher_targets_fp16.npy',mmap_mode='r')[idx:idx+1].copy()
 x=torch.from_numpy(seq.astype(np.float32)).to(device).repeat(args.batch,1,1);target=torch.from_numpy(teacher.astype(np.float32)).to(device).repeat(args.batch,1,1)
 text_tower,clip_meta=native.load_clip_tower(device)
 hp=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_siglip/transfer_validation/libero_demo_ground_truth.py';sp=importlib.util.spec_from_file_location('e3_smoke_prompts',hp);helper=importlib.util.module_from_spec(sp);sp.loader.exec_module(helper);specs=helper.instruction_phrases('pick up the black bowl and place it on the plate')
 # A real official CLIP embedding, using the same seven-template average as training.
 templates=("itap of a {}.","a bad photo of a {}.","a origami {}.","a photo of the large {}.","a {} in a video game.","art of the {}.","a photo of the small {}.")
 prompts=[t.format(s['phrase']) for s in specs for t in templates]
 tokens=native.official_clip_tokens(prompts).to(device)
 with torch.inference_mode():txt= text_tower.encode_text(tokens).float().reshape(len(specs),7,512).mean(1)[None]
 txt=txt.clone().repeat(args.batch,1,1)  # normal frozen tensors for MLP autograd
 block.zero_grad(set_to_none=True);proj.zero_grad(set_to_none=True);dino.zero_grad(set_to_none=True)
 y,att=compute_attention(block,x);patch=norm(y)[:,5:,:].float();v=torch.nn.functional.normalize(patch,dim=-1);t=torch.nn.functional.normalize(proj(txt).float(),dim=-1);logits=10*torch.einsum('bqd,bpd->bqp',t,v)
 qtarget=torch.zeros_like(logits);qtarget[:,:,40:70]=.7;qtarget[:,:,100:110]=.2;task=qtarget.max(1).values;valid=torch.ones_like(task);qv=torch.ones(logits.shape[:2],device=device,dtype=torch.bool)
 cat,_=category_grounding_loss(logits,qtarget,valid,qv);tl,_=task_union_loss(logits,task,valid,qv);pres=feature_preservation_loss(patch,target);loss=total_objective(cat,tl,pres)
 if not torch.isfinite(loss):raise FloatingPointError('Nonfinite synthetic objective with real model features')
 loss.backward();bg=sum(float(p.grad.float().norm()) for p in block.parameters() if p.grad is not None);pg=sum(float(p.grad.float().norm()) for p in proj.parameters() if p.grad is not None)
 if bg<=0 or pg<=0:raise RuntimeError(f'Gradient did not reach both trainable components: block={bg}, MLP={pg}')
 if any(p.grad is not None for p in dino.parameters()):raise RuntimeError('Frozen base DINO received gradients')
 if any(p.grad is not None for p in norm.parameters()):raise RuntimeError('Frozen final norm received gradients')
 allowed={id(p) for p in list(block.parameters())+list(proj.parameters())};opt=torch.optim.AdamW([{'params':block.parameters(),'lr':1e-6,'weight_decay':.01},{'params':proj.parameters(),'lr':1e-5,'weight_decay':0.0}])
 opt_ids={id(p) for g in opt.param_groups for p in g['params']}
 if opt_ids!=allowed:raise RuntimeError('Optimizer contains parameters outside block24 and projection')
 torch.cuda.synchronize();result={'status':'passed','elapsed_seconds':time.time()-t0,'device':torch.cuda.get_device_name(device),'cuda_free_before_bytes':int(free),'cuda_total_bytes':int(total),'cuda_peak_allocated_bytes':int(torch.cuda.max_memory_allocated(device)),'cuda_peak_reserved_bytes':int(torch.cuda.max_memory_reserved(device)),'trainable_parameter_metadata':meta,'base_dino_frozen_gradients':False,'final_norm_frozen_gradients':False,'clip_text_model':clip_meta,'real_cached_input_shape':list(x.shape),'adapted_patch_shape':list(patch.shape),'attention_shape':list(att.shape),'mlp_output_shape':list(t.shape),'losses':{'category':float(cat.detach()),'task':float(tl.detach()),'preserve':float(pres.detach()),'total':float(loss.detach())},'gradient_norm_sums':{'block24':bg,'projection':pg},'optimizer_only_block24_and_mlp':True,'policy_forward_called':False}
 result['physical_batch_size']=args.batch
 out=OUT/'preflight_smoke_validation.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
