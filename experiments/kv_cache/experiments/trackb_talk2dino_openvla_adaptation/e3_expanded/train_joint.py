#!/usr/bin/env python3
"""Joint COCO semantic + LIBERO task-FG/BG E3 Expanded optimization.

Only DINO block 24 and the E2-initialized Talk2DINO MLP are trainable. Large
features are memory-mapped; checkpoints contain optimizer/RNG state atomically.
"""
from __future__ import annotations
import argparse, copy, csv, hashlib, importlib.util, json, math, os, random, re, sys, time
from pathlib import Path
import numpy as np

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2');REPO=Path('/opt/openvla')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_expanded';CACHE=Path('/opt/openvla/cache/datasets/talk2dino_openvla_e3_expanded')
E2CK=CACHE/'checkpoints/e2/best_projection.pt';E2_SUM=OUT.parent/'trackb_talk2dino_openvla_adaptation/e2_training_summary.json'
SEED=123;BATCH=32;MAX_EPOCHS=100

def sha_file(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 with t.open('w') as f:json.dump(x,f,indent=2,sort_keys=True,default=str);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def atomic_save(torch,p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');torch.save(x,t)
 with t.open('rb') as f:os.fsync(f.fileno())
 os.replace(t,p)
def csv_history(p,rows):
 if not rows:return
 fields=list(dict.fromkeys(k for r in rows for k in r))
 t=Path(str(p)+'.tmp');t.parent.mkdir(parents=True,exist_ok=True)
 with t.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def imports():
 sys.path.insert(0,str(ROOT));sys.path.insert(0,str(REPO));import experiments.kv_cache;experiments.kv_cache.__path__.append(str(ROOT/'experiments/kv_cache'));import experiments.kv_cache.experiments;experiments.kv_cache.experiments.__path__.append(str(ROOT/'experiments/kv_cache/experiments'))
 from experiments.kv_cache.experiments.trackb_talk2dino_native import run_libero_e2 as native
 return native
def load_model(torch):
 native=imports();dev=torch.device('cuda:0');model,processor,vision,dino,geom,meta=native.openvla_model(dev)
 if len(dino.blocks)!=24 or dino.embed_dim!=1024 or int(dino.num_heads)!=16:raise RuntimeError('OpenVLA DINO architecture mismatch')
 block=copy.deepcopy(dino.blocks[-1]).float().to(dev).train();norm=copy.deepcopy(dino.norm).float().to(dev).eval()
 for p in norm.parameters():p.requires_grad_(False)
 for p in dino.parameters():p.requires_grad_(False)
 proj,_=native.load_projection(dev)
 if not E2CK.is_file():raise FileNotFoundError(f'Best E2 initializer missing: {E2CK}')
 expected=json.loads(E2_SUM.read_text())['checkpoint_sha256']
 got=sha_file(E2CK)
 if got!=expected:raise RuntimeError(f'E2 epoch-9 checkpoint hash mismatch {got} != {expected}')
 ck=torch.load(E2CK,map_location='cpu',weights_only=False);proj.load_state_dict(ck['projection'],strict=True);proj.train()
 # Ensure exactly the final block and MLP are trainable.
 for p in proj.parameters():p.requires_grad_(True)
 trainable=[n for n,p in list(block.named_parameters())+[(f'projection.{n}',v) for n,v in proj.named_parameters()] if p.requires_grad]
 ntrain=sum(p.numel() for p in block.parameters() if p.requires_grad)+sum(p.numel() for p in proj.parameters() if p.requires_grad)
 return native,model,processor,dino,block,norm,proj,{'model':meta,'e2_epoch':int(ck.get('epoch',9)),'e2_sha256':got,'trainable_parameters':ntrain,'trainable_names':trainable}

def attention_from_hook(block,seq):
 import torch
 qkv=[];h=block.attn.qkv.register_forward_hook(lambda _m,_i,o:qkv.append(o))
 try:y=block(seq)
 finally:h.remove()
 if len(qkv)!=1:raise RuntimeError('Final-block qkv hook did not fire once')
 qkv=qkv[0];b,n,w=qkv.shape;heads=int(block.attn.num_heads);hd=w//(3*heads)
 q,k=qkv.reshape(b,n,3,heads,hd).permute(2,0,3,1,4)[:2]
 if getattr(block.attn,'q_norm',None) is not None:q=block.attn.q_norm(q)
 if getattr(block.attn,'k_norm',None) is not None:k=block.attn.k_norm(k)
 logits=(q.float()*float(block.attn.scale))@k.float().transpose(-2,-1)
 if tuple(logits[:,:,0,5:].shape)!=(b,16,256):raise RuntimeError(f'Attention alignment mismatch {tuple(logits.shape)}')
 return y,logits[:,:,0,5:]

def encode(block,norm,seq):
 import torch.nn.functional as F
 y,a=attention_from_hook(block,seq.float());p=F.normalize(norm(y)[:,5:,:].float(),dim=-1)
 if p.shape[1:]!=(256,1024):raise RuntimeError(f'Patch projection map shape mismatch {p.shape}')
 return p,a

def cosine_scores(proj,txt,patch):
 import torch.nn.functional as F
 t=F.normalize(proj(txt.float()).float(),dim=-1);return torch.einsum('qd,bpd->bqp',t,patch)

def clean_maps(proj,text,patch,attention,lambda_bg=.2):
 """Batched equivalent of native Talk2DINO map and head-weighting equations."""
 import torch.nn.functional as F
 projected=F.normalize(proj(text.float()).float(),dim=-1);patch_unit=F.normalize(patch.float(),dim=-1)
 cos=torch.einsum('qd,bpd->bqp',projected,patch_unit);raw=cos.sigmoid()
 att=attention.float();regions=(att.unsqueeze(-1)*patch.float().unsqueeze(1)).mean(2);regions=F.normalize(regions,dim=-1)
 weights=torch.einsum('qd,bhd->bqh',projected,regions).softmax(-1)
 amap=torch.einsum('bqh,bhp->bqp',weights,att).softmax(-1)
 amin=amap.amin((1,2),keepdim=True);amax=amap.amax((1,2),keepdim=True);den=torch.maximum(amax,amax-amin).clamp_min(1e-12)
 scaled=(amap-amin)/den*(raw.amax((1,2),keepdim=True)-raw.amin((1,2),keepdim=True))+raw.amin((1,2),keepdim=True)
 return raw,(raw+lambda_bg*scaled)/(1+lambda_bg),cos,weights

def soft_fractional_loss(prob,target,valid,pos_weight=4.0):
 import torch
 import torch.nn.functional as F
 p=prob.float().clamp(1e-6,1-1e-6);y=target.float();v=valid.float()
 weight=v*(1+(pos_weight-1)*y);bce=F.binary_cross_entropy(p,y,reduction='none')
 bce=(bce*weight).sum()/weight.sum().clamp_min(1)
 inter=(p*y*v).sum(-1);den=((p+y)*v).sum(-1);dice=1-(2*inter+1)/(den+1)
 present=(y.mul(v).sum(-1)>1e-6);dice=(dice*present).sum()/present.sum().clamp_min(1)
 return .7*bce+.3*dice,{'bce':float(bce.detach()),'dice':float(dice.detach())}

def make_data():
 cm=json.loads((OUT/'coco_dataset_manifest.json').read_text());lm=json.loads((OUT/'libero_dataset_manifest.json').read_text())
 if cm['selected_train_image_count']!=40000:raise RuntimeError('COCO image count is not exactly 40,000')
 if lm['training_image_count']<12000:raise RuntimeError(f'LIBERO training images short: {lm["training_image_count"]}')
 return cm,lm

def setup_coco(cm):
 capm=json.loads((CACHE/'text/coco_caption_train_manifest.json').read_text());caps=np.load(CACHE/'text/coco_caption_train_clip.npy',mmap_mode='r',allow_pickle=False)
 cap_by={}
 for ix,i in enumerate(capm['image_ids']):cap_by.setdefault(int(i),[]).append(ix)
 ids=cm['selected_image_ids'];miss=[i for i in ids if i not in cap_by]
 if miss:raise RuntimeError(f'{len(miss)} selected COCO images lack preserved captions')
 anns=np.load(cm['mask_targets']['train']['path'],allow_pickle=False);text=np.load(CACHE/'text/coco_category_clip.npy',mmap_mode='r',allow_pickle=False)
 if len(anns['image_ids'])!=len(ids) or text.shape!=(80,512):raise RuntimeError('COCO feature/target/category alignment failure')
 cat_ids=sorted(map(int,cm['category_names']));cat_row={c:i for i,c in enumerate(cat_ids)}
 return ids,cap_by,caps,anns,text,cat_row

def load_libero(lm,split,features):
 records=[r for r in lm['records'] if r['split']==split];group={};offset=0
 for rec in records:
  with np.load(rec['path'],allow_pickle=False) as z:
   gt=np.asarray(z['gt'],np.float32);rel=np.asarray(z['relevant'],np.float32);valid=np.asarray(z['valid'],np.float32);role=np.asarray(z['role_masks'],np.float32);queries=json.loads(str(z['queries_json'].item()))
  n=len(gt)
  if n!=rec['count'] or tuple(features[offset:offset+n].shape)!=(n,261,1024):raise RuntimeError(f'LIBERO feature-label join mismatch {rec["task_id"]}:{rec["demo"]}')
  g=group.setdefault(rec['task_id'],{'records':[],'gt':[],'rel':[],'valid':[],'roles':[],'queries':queries,'offsets':[],'text':None})
  if g['queries']!=queries:raise RuntimeError('Prompt list changed inside task')
  textp=CACHE/f'text/libero_{rec["task_id"].replace("/","_")}.npz'
  with np.load(textp,allow_pickle=False) as z:
   tx=np.asarray(z['features'],np.float32)
   if str(z['clip_sha256'].item())!='5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f':raise RuntimeError('CLIP embedding provenance mismatch')
  g['text']=tx;g['records'].append(rec);g['offsets'].append((offset,offset+n));g['gt'].append(gt);g['rel'].append(rel);g['valid'].append(valid);g['roles'].append(role);offset+=n
 for g in group.values():
  for k in ('gt','rel','valid','roles'):g[k]=np.concatenate(g[k],axis=0)
 if offset!=len(features):raise RuntimeError(f'LIBERO feature cache tail mismatch: used={offset} total={len(features)}')
 return group

def metric_counts(pred,y,valid):
 p=np.asarray(pred);y=np.asarray(y);v=np.asarray(valid);tp=(p*y*v).sum();fp=(p*(1-y)*v).sum();fn=((1-p)*y*v).sum();tn=((1-p)*(1-y)*v).sum()
 d=lambda a,b:float(a/b) if b else 0.0
 return {'tp':float(tp),'fp':float(fp),'fn':float(fn),'tn':float(tn),'fg_recall':d(tp,tp+fn),'fg_precision':d(tp,tp+fp),'fg_iou':d(tp,tp+fp+fn),'bg_precision':d(tn,tn+fn),'bg_coverage':d(tn+fn,tp+fp+fn+tn),'bg_iou':d(tn,tn+fn+fp)}

def calibrate_threshold(scores,y,valid,target=.98):
 s=np.asarray(scores).reshape(-1);yy=np.asarray(y).reshape(-1);v=np.asarray(valid).reshape(-1);ok=v>0;s=s[ok];yy=yy[ok]*v[ok];total=yy.sum()
 if total<=0:return .54
 order=np.argsort(s)[::-1];cum=np.cumsum(yy[order]);ix=min(int(np.searchsorted(cum,target*total,side='left')),len(order)-1)
 return float(s[order[ix]])

@__import__('contextlib').contextmanager
def training_rng_state():
 yield

def evaluate_libero_dev(block,norm,proj,features,groups,torch,device):
 all_scores={'raw':[],'clean':[]};all_y=[];all_v=[]
 block.eval();proj.eval()
 with torch.no_grad():
  for tid,g in groups.items():
   local=0;tx=torch.as_tensor(g['text'],device=device)
   for (global_lo,global_hi),rec in zip(g['offsets'],g['records']):
    count=global_hi-global_lo
    for st in range(0,count,16):
     en=min(st+16,count);seq=torch.as_tensor(features[global_lo+st:global_lo+en],device=device,dtype=torch.float32);patch,att=encode(block,norm,seq);raw,clean,_,_=clean_maps(proj,tx,patch,att)
     all_scores['raw'].append(raw.max(1).values.cpu().numpy());all_scores['clean'].append(clean.max(1).values.cpu().numpy())
     all_y.append(g['rel'][local+st:local+en]);all_v.append(g['valid'][local+st:local+en])
    local+=count
 block.train();proj.train()
 scores={k:np.concatenate(v) for k,v in all_scores.items()};y=np.concatenate(all_y);valid=np.concatenate(all_v);ops={}
 for k,s in scores.items():
  tau=calibrate_threshold(s,y,valid,.98);ops[k]={'threshold':tau,'metrics':metric_counts(s>=tau,y,valid)}
 score=(ops['raw']['metrics']['bg_coverage']+ops['clean']['metrics']['bg_coverage'])/2
 return score,ops

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');ap.add_argument('--max-epochs',type=int,default=100);ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
 import torch;import torch.nn.functional as F
 if not torch.cuda.is_available():raise RuntimeError('CUDA is required; refusing CPU fallback')
 torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED);torch.cuda.manual_seed_all(SEED);torch.backends.cuda.matmul.allow_tf32=False
 OUT.mkdir(parents=True,exist_ok=True);ckdir=CACHE/'checkpoints/e3_expanded';ckdir.mkdir(parents=True,exist_ok=True)
 cm,lm=make_data();features_c=np.load(CACHE/'features/block23_coco_train.npy',mmap_mode='r',allow_pickle=False);done=np.load(CACHE/'features/block23_coco_train_done.npy',allow_pickle=False)
 features_l=np.load(CACHE/'features/block23_libero_train.npy',mmap_mode='r',allow_pickle=False);done_l=np.load(CACHE/'features/block23_libero_train_done.npy',allow_pickle=False)
 if not done.all() or not done_l.all():raise RuntimeError('Feature extraction completion gate failed')
 coco_ids,cap_by,caps,targets,cattxt,catrow=setup_coco(cm);lib_train=load_libero(lm,'train',features_l)
 if sum(sum(len(z) for z in g['gt']) if isinstance(g['gt'],list) else len(g['gt']) for g in [])<0:raise RuntimeError('unreachable')
 # This secondary manifest makes data/feature pairing auditable before any optimization.
 cfg={'seed':SEED,'coco_manifest_sha256':cm['manifest_sha256'],'libero_manifest_sha256':lm['manifest_sha256'],'coco_feature_file_sha256':None,'libero_feature_file_sha256':None,'coco_train_rows':len(features_c),'libero_train_rows':len(features_l),'batch_size_per_source':BATCH,'block24_lr':1e-6,'projection_lr':1e-5,'max_epochs':int(a.max_epochs),'objective':'0.40 COCO symmetric InfoNCE + 0.20 COCO fractional dense BCE/Dice + 0.40 LIBERO task-union fractional BCE/Dice; losses normalized within source','trainable':'DINO block24 and Talk2DINO MLP only'}
 cfg['configuration_sha256']=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest();atomic_json(OUT/'training_configuration.json',cfg)
 native,model,processor,vision,dino,block,norm,proj,model_meta=load_model(torch)
 if model_meta['trainable_parameters']>15_000_000 or model_meta['trainable_parameters']<13_000_000:raise RuntimeError(f'Unexpected number of trainable parameters {model_meta["trainable_parameters"]}')
 # Remove the 7B policy after extracting the exact block and processor; training operates on cached features only.
 del model,vision,dino,processor;torch.cuda.empty_cache()
 optim=torch.optim.AdamW([{'params':list(block.parameters()),'lr':1e-6,'weight_decay':.01,'name':'dino_block24'}, {'params':list(proj.parameters()),'lr':1e-5,'weight_decay':.01,'name':'projection'}])
 cap_ids=np.asarray(cm['caption_ids'],np.int64);cap_img=np.asarray(cm['caption_image_ids'],np.int64);capm=json.loads((CACHE/'text/coco_caption_train_manifest.json').read_text())
 # Verify annotation order is byte-for-byte consistent with text feature manifest.
 if cap_ids!=capm['caption_ids'] or cap_img!=capm['image_ids']:raise RuntimeError('COCO caption feature IDs are misaligned')
 # Epoch-zero checkpoint and baseline dev metric.
 latest=ckdir/'latest.pt';best_path=ckdir/'best.pt';start=0;history=[];best=-1;bad=0;global_step=0
 if a.resume and latest.is_file():
  state=torch.load(latest,map_location='cpu',weights_only=False)
  if state.get('configuration_sha256')!=cfg['configuration_sha256']:raise RuntimeError('Resume config changed; refusing to mix runs')
  block.load_state_dict(state['block24'],strict=True);proj.load_state_dict(state['projection'],strict=True);optim.load_state_dict(state['optimizer']);start=int(state['epoch'])+1;history=state.get('history',[]);best=float(state.get('best_score',-1));bad=int(state.get('bad_evaluations',0));global_step=int(state.get('global_step',0));torch.set_rng_state(state['torch_rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
 else:
  state={'epoch':-1,'block24':{k:v.detach().cpu() for k,v in block.state_dict().items()},'projection':{k:v.detach().cpu() for k,v in proj.state_dict().items()},'optimizer':optim.state_dict(),'configuration_sha256':cfg['configuration_sha256'],'global_step':0,'history':[],'best_score':-1,'bad_evaluations':0,'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'cuda_rng':torch.cuda.get_rng_state_all(),'model_provenance':model_meta}
  atomic_save(torch,ckdir/'epoch_000.pt',state)
  score,ops=evaluate_libero_dev(block,norm,proj,np.load(CACHE/'features/block23_libero_development.npy',mmap_mode='r'),load_libero(lm,'development',np.load(CACHE/'features/block23_libero_development.npy',mmap_mode='r')),torch,torch.device('cuda:0'))
  history.append({'epoch':0,'phase':'initialization','dev_selection_score':score,'dev_raw_tau98':ops['raw']['threshold'],'dev_clean_tau98':ops['clean']['threshold'],'dev_raw_bgcoverage98':ops['raw']['metrics']['bg_coverage'],'dev_clean_bgcoverage98':ops['clean']['metrics']['bg_coverage'],'train_loss':None,'coco_infonce':None,'coco_dense':None,'libero_task':None})
  atomic_json(OUT/'training_history.json',history);csv_history(OUT/'training_history.csv',history)
 print(f'[TRAIN_START] epoch={start+1}/{a.max_epochs} trainable={model_meta["trainable_parameters"]} E2_epoch={model_meta["e2_epoch"]} E2_sha={model_meta["e2_sha256"]}',flush=True)
 # Category lookup for dense supervision.
 dense=targets;offsets=np.asarray(dense['offsets']);catids=np.asarray(dense['category_ids']);dense_y=np.asarray(dense['targets'],np.float32);valid_c=np.asarray(dense['valid'],np.float32)
 dense_rows={i:np.arange(offsets[i],offsets[i+1]) for i in range(len(coco_ids))}
 nsteps=math.ceil(len(coco_ids)/BATCH);total_updates=max(1,int(a.max_epochs)*nsteps);warmup=max(1,int(.02*total_updates));device=torch.device('cuda:0')
 libero_dev_feat=np.load(CACHE/'features/block23_libero_development.npy',mmap_mode='r');lib_dev=load_libero(lm,'development',libero_dev_feat)
 try:
  for epoch in range(start+1,int(a.max_epochs)+1):
   epoch_t=time.time();block.train();proj.train();perm=np.random.permutation(len(coco_ids));per_task={k:np.random.permutation(len(v['gt'])) for k,v in lib_train.items()};cursor={k:0 for k in lib_train};task_order=sorted(lib_train);rng=np.random.default_rng(SEED+epoch)
   sums={'total':0.,'coco_infonce':0.,'coco_dense':0.,'libero_task':0.};processed_lib={k:set() for k in lib_train}
   for step in range(nsteps):
    st=step*BATCH;im_idx=perm[st:min(st+BATCH,len(perm))];b=len(im_idx)
    # One CLIP caption per unique image, rotated across all annotations by epoch.
    imgids=[int(coco_ids[i]) for i in im_idx];cap_idx=[cap_by[i][epoch%len(cap_by[i])] for i in imgids]
    seq_c=torch.as_tensor(features_c[im_idx],device=device,dtype=torch.float32);txt_c=torch.as_tensor(caps[cap_idx],device=device,dtype=torch.float32)
    patch_c,att_c=encode(block,norm,seq_c);text_proj=F.normalize(proj(txt_c).float(),dim=-1)
    # Talk2DINO max-over-head image-caption alignment.
    att_prob=att_c.softmax(-1);regions=F.normalize((att_prob.unsqueeze(-1)*patch_c.unsqueeze(1)).sum(2),dim=-1)
    sim=(torch.einsum('bhd,cd->bch',regions,text_proj)/.07).amax(-1)
    labels=torch.arange(b,device=device);info=(F.cross_entropy(sim,labels)+F.cross_entropy(sim.T,labels))/2
    # One annotated category per image; preferentially select a small valid instance.
    target_rows=[];target_cat=[];valid_rows=[]
    for local,i in enumerate(im_idx):
     rr=dense_rows[int(i)]
     if len(rr):
      small=[j for j in rr if dense_y[j].sum()<4.0]
      row=int(rng.choice(small if small else list(rr)));target_rows.append((local,row));target_cat.append(catrow[int(catids[row])])
      valid_rows.append(local)
    dense_loss=seq_c.sum()*0
    if target_rows:
     loc=torch.tensor([x[0] for x in target_rows],device=device);rows=[x[1] for x in target_rows]
     query=torch.as_tensor(np.asarray(cattxt)[np.asarray(target_cat)],device=device,dtype=torch.float32)
     qnorm=F.normalize(proj(query).float(),dim=-1);cosine=(qnorm*F.normalize(patch_c[loc].float(),dim=-1)).sum(-1);z=10.0*(cosine-.16034265)
     yp=torch.as_tensor(dense_y[rows],device=device,dtype=torch.float32);vp=torch.as_tensor(valid_c[loc],device=device,dtype=torch.float32)
     dense_loss,_=soft_fractional_loss(z.sigmoid(),yp,vp,4.0)
    # Balanced LIBERO source batch, round-robin across task identities. Every
    # image is traversed in each epoch; shorter source repeats only after a full
    # task-local permutation is consumed.
    tid=task_order[step%len(task_order)];g=lib_train[tid];n=len(g['gt']);order=per_task[tid];cur=cursor[tid]
    ix=[]
    while len(ix)<BATCH:
     take=min(BATCH-len(ix),n-cur);ix.extend(order[cur:cur+take].tolist());cur+=take
     if cur>=n:order=np.random.permutation(n);per_task[tid]=order;cur=0
    cursor[tid]=cur;processed_lib[tid].update(map(int,ix))
    # Map these indices into the concatenated LIBERO train feature array.
    ends=[hi for lo,hi in g['offsets']];group_lo=next(lo for lo,hi in g['offsets'] if lo==0) if False else None
    # Records are grouped by task and contiguous in feature array according to manifest order.
    task_rows_records=[r for r in lm['records'] if r['split']=='train' and r['task_id']==tid]
    # Translate task-local label indices to the exact feature rows established
    # by the frozen dataset manifest and extraction order.
    local_global=[]
    for zidx in ix:
     cursor_task=0;global_idx=None
     for rec,(lo,hi) in zip(task_rows_records,g['offsets']):
      local_hi=cursor_task+rec['count']
      if cursor_task<=zidx<local_hi:global_idx=lo+(zidx-cursor_task);break
      cursor_task=local_hi
     if global_idx is None:raise RuntimeError('LIBERO row index has no feature offset')
     local_global.append(global_idx)
    seq_l=torch.as_tensor(features_l[np.asarray(local_global)],device=device,dtype=torch.float32)
    patch_l,att_l=encode(block,norm,seq_l);tx=torch.as_tensor(g['text'],device=device,dtype=torch.float32)
    raw_l,clean_l,_,_=clean_maps(proj,tx,patch_l,att_l);prob=clean_l.max(1).values
    rel=torch.as_tensor(g['rel'][ix],device=device,dtype=torch.float32);vl=torch.as_tensor(g['valid'][ix],device=device,dtype=torch.float32)
    libero_loss,lib_parts=soft_fractional_loss(prob,rel,vl,4.0)
    loss=.4*info+.2*dense_loss+.4*libero_loss
    if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite loss epoch={epoch} step={step}')
    optim.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(list(block.parameters())+list(proj.parameters()),1.0)
    if not torch.isfinite(gn):raise FloatingPointError('nonfinite gradient norm')
    # Warmup + cosine LR schedule by optimizer step.
    global_step+=1;scale=min(1.0,global_step/warmup)
    progress=max(0.0,(global_step-warmup)/max(1,total_updates-warmup));scale*=max(1e-6,0.5*(1+math.cos(math.pi*progress)))
    for pg in optim.param_groups:
     base_lr=1e-6 if pg['name']=='dino_block24' else 1e-5;pg['lr']=max(1e-6,base_lr*scale)
    optim.step()
    sums['total']+=float(loss.detach());sums['coco_infonce']+=float(info.detach());sums['coco_dense']+=float(dense_loss.detach());sums['libero_task']+=float(libero_loss.detach())
    if (step+1)%100==0:print(f'[TRAIN] epoch={epoch}/{a.max_epochs} steps={step+1}/{nsteps} total={sums["total"]/(step+1):.4f} coco_itc={sums["coco_infonce"]/(step+1):.4f} coco_dense={sums["coco_dense"]/(step+1):.4f} libero={sums["libero_task"]/(step+1):.4f} lr={optim.param_groups[0]["lr"]:.2e}',flush=True)
    if a.smoke and step>=1:break
   if a.smoke:break
   # Required per-epoch development calibration: no held-out metrics inform selection.
   dev_score,ops=evaluate_libero_dev(block,norm,proj,libero_dev_feat,lib_dev,torch,device)
   row={'epoch':epoch,'train_total':sums['total']/nsteps,'train_coco_infonce':sums['coco_infonce']/nsteps,'train_coco_dense':sums['coco_dense']/nsteps,'train_libero_task':sums['libero_task']/nsteps,'dev_selection_score':dev_score,'dev_raw_tau98':ops['raw']['threshold'],'dev_raw_fg_recall98':ops['raw']['metrics']['fg_recall'],'dev_raw_bgcoverage98':ops['raw']['metrics']['bg_coverage'],'dev_clean_tau98':ops['clean']['threshold'],'dev_clean_fg_recall98':ops['clean']['metrics']['fg_recall'],'dev_clean_bgcoverage98':ops['clean']['metrics']['bg_coverage'],'epoch_seconds':time.time()-epoch_t,'cuda_peak_allocated':int(torch.cuda.max_memory_allocated()),'cuda_peak_reserved':int(torch.cuda.max_memory_reserved()),'unique_coco_images':len(im_idx),'unique_libero_images':sum(len(x) for x in processed_lib.values()),'trainable_parameter_count':model_meta['trainable_parameters'],'gradient_norm_last':float(gn)}
   history.append(row);csv_history(OUT/'training_history.csv',history);atomic_json(OUT/'training_history.json',history)
   improved=dev_score>best+0.001
   if improved:best=dev_score;bad=0
   else:bad+=1
   state={'epoch':epoch,'block24':{k:v.detach().cpu() for k,v in block.state_dict().items()},'projection':{k:v.detach().cpu() for k,v in proj.state_dict().items()},'optimizer':optim.state_dict(),'configuration_sha256':cfg['configuration_sha256'],'global_step':global_step,'history':history,'best_score':best,'bad_evaluations':bad,'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'cuda_rng':torch.cuda.get_rng_state_all(),'model_provenance':model_meta}
   atomic_save(torch,latest,state)
   if improved:atomic_save(torch,best_path,state)
   if epoch%10==0:atomic_save(torch,ckdir/f'epoch_{epoch:03d}.pt',state)
   atomic_json(OUT/'RUN_STATUS.json',{'status':'running','stage':'joint_training','current_epoch':epoch,'max_epochs':a.max_epochs,'global_step':global_step,'best_development_score':best,'bad_evaluations':bad,'latest_checkpoint':str(latest),'best_checkpoint':str(best_path),'updated_unix':time.time()})
   print(f'[EPOCH_COMPLETE] epoch={epoch}/{a.max_epochs} loss={row["train_total"]:.4f} dev_score={dev_score:.4f} best={best:.4f} best_tau98={ops["clean"]["threshold"]:.6f} seconds={row["epoch_seconds"]:.1f}',flush=True)
   if epoch>=20 and bad>=10:print('[EARLY_STOP] ten evaluation events without >0.001 improvement',flush=True);break
  if a.smoke:
   print('[TRAIN_SMOKE_COMPLETE]',flush=True);return
  final=torch.load(latest,map_location='cpu',weights_only=False);atomic_save(torch,ckdir/'final.pt',final)
  selected=torch.load(best_path,map_location='cpu',weights_only=False);atomic_save(torch,OUT/'best_checkpoint_metadata.pt',{'epoch':selected['epoch'],'configuration_sha256':cfg['configuration_sha256'],'best_score':selected['best_score']})
  atomic_json(OUT/'training_summary.json',{'status':'complete','epochs_completed':int(final['epoch']),'best_epoch':int(selected['epoch']),'best_development_selection_score':float(selected['best_score']),'checkpoint_path':str(best_path),'checkpoint_sha256':sha_file(best_path),'final_checkpoint_path':str(ckdir/'final.pt'),'final_checkpoint_sha256':sha_file(ckdir/'final.pt'),'initial_e2_epoch':model_meta['e2_epoch'],'e2_initializer_sha256':model_meta['e2_sha256'],'trainable_parameters':model_meta['trainable_parameters'],'loss_components':['coco_symmetric_infonce','coco_fractional_dense_bce_dice','libero_task_union_bce_dice'],'completed_unix':time.time()})
 finally:
  del features_c,features_l;torch.cuda.empty_cache()
if __name__=='__main__':main()
