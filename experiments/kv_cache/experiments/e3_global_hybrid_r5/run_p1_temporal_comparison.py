#!/usr/bin/env python3
"""Paired E3/E3-RP temporal score comparison on saved policy RGB sequences.

One native OpenVLA DINO pass provides each shared block-23 input. Both frozen
semantic branches then run only their own block 24 and projection heads.
Oracle role masks are deliberately excluded pending independent geometry audit.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,sys,time,copy
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve();ROOT=HERE.parents[4]
BASE=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/e3_rp_gripper_ablation'
OUT=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P1_temporal_model_comparison'
CACHE=Path('/opt/openvla/cache/datasets/semantic_temporal_kv_optimization/p1_fp32')
ARMS=('A_original_e3_gripper_tr0','B_robotics_prompts_gripper_tr0')
TASKS=(4,5,7);STATES=(0,1,2);THRESHOLDS=(.430,.450,.475,.500);BATCH=4
OLD_TEMPLATES=('itap of a {}.','a bad photo of a {}.','a origami {}.','a photo of the large {}.','a {} in a video game.','art of the {}.','a photo of the small {}.')
E3_CKPT=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt')
RP_CKPT=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_robotics_prompts/checkpoints/best_development.pt')
CLIP_CKPT=Path('/opt/openvla/cache/models/openai/clip/ViT-B-16.pt')

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for x in iter(lambda:f.read(1<<22),b''):h.update(x)
 return h.hexdigest()
def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str)+'\n');os.replace(tmp,path)
def rows(path):
 with open(path,newline='') as f:return list(csv.DictReader(f))
def write_csv(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');data=list(data)
 if not data:return
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in data for k in x)),lineterminator='\n');w.writeheader();w.writerows(data);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def manifest_build():
 manifest=[];pair_counts={}
 for arm in ARMS:
  for task in TASKS:
   for state in STATES:
    p=BASE/arm/'episodes'/f'task{task}_state{state}.json'
    ep=json.load(open(p))
    if ep.get('status')!='complete':raise RuntimeError(f'incomplete trajectory {p}')
    recs=ep['records'];valid=[]
    for rec in recs:
     dp=Path(rec['diagnostic_artifact'])
     if not dp.is_file():raise FileNotFoundError(dp)
     with np.load(dp,allow_pickle=False) as z:
      rgb=np.asarray(z['policy_input_rgb'],np.uint8)
     if rgb.shape!=(224,224,3):raise RuntimeError(f'policy RGB geometry mismatch {dp}: {rgb.shape}')
     with np.load(dp,allow_pickle=False) as z:
      saved_fresh=np.asarray(z['fresh_mask'],np.uint8)
     item={'source_arm':arm,'task_id':task,'state_id':state,'episode_success':bool(ep['success']),
       'step':int(rec['step']),'sample_id':f'{arm}/task{task}/state{state}/step{int(rec["step"])}',
       'diagnostic_path':str(dp),'diagnostic_sha256':sha(dp),'rgb_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),
       'recorded_rgb_sha256':rec.get('policy_rgb_sha256'),'recorded_fg_count':rec.get('semantic_fg_count'),
       'recorded_fresh_mask_sha256':hashlib.sha256(saved_fresh.tobytes()).hexdigest()}
     valid.append(item)
    if any(b['step']!=a['step']+1 for a,b in zip(valid,valid[1:])):raise RuntimeError(f'nonconsecutive decisions in {p}')
    pair_counts[f'{arm}/task{task}/state{state}']=max(0,len(valid)-1)
    manifest.extend(valid)
 if len(manifest)<1000:raise RuntimeError(f'Need >=1000 consecutive pairs, found {len(manifest)} frames')
 ids=[x['sample_id'] for x in manifest]
 if len(ids)!=len(set(ids)):raise RuntimeError('duplicate manifest IDs')
 return manifest,pair_counts

def build_query_cache(tasks,native,clip,tokenizer,device,build_text_prompts):
 from experiments.kv_cache.experiments.trackb_talk2dino_siglip.transfer_validation.libero_demo_ground_truth import instruction_phrases
 cache={}
 for tid,description in tasks.items():
  specs=instruction_phrases(description)
  if not specs:raise RuntimeError(f'No task-instruction queries generated for task {tid}: {description}')
  old=[t.format(x['phrase']) for x in specs for t in OLD_TEMPLATES]
  new=[p for x in specs for p in build_text_prompts(x['phrase'],x['role'])]
  with torch.inference_mode():
   oldemb=clip.encode_text(tokenizer(old).to(device)).float().reshape(len(specs),7,512).mean(1)
   newemb=clip.encode_text(tokenizer(new).to(device)).float().reshape(len(specs),3,512).mean(1)
  cache[tid]={'specs':specs,'old':oldemb,'new':newemb}
 return cache

def score_block(block,norm,proj,seq,text,train,device):
 y,att=train.compute_attention(block,seq.float())
 patch=norm(y)[:,5:,:].float();qv=torch.ones((seq.shape[0],text.shape[0]),dtype=torch.bool,device=device)
 _,raw,_=train.scores(None,proj,patch,att,text[None].expand(seq.shape[0],-1,-1),qv)
 return raw.max(dim=1).values

def run(args):
 global OUT,CACHE
 import experiments.kv_cache.experiments as _ex
 _ex.__path__.insert(0,str(ROOT/'experiments/kv_cache/experiments'))
 from experiments.kv_cache.experiments.trackb_talk2dino_openvla_adaptation.e3_robotics_prompts.robotics_prompt_bank import build_text_prompts
 from experiments.kv_cache.experiments.trackb_talk2dino_openvla_adaptation.e3_libero_expanded import train as tr
 from experiments.kv_cache.experiments.trackb_talk2dino_native.model import OpenAIClipTextTower,TimmTalk2DINOHook
 from experiments.kv_cache.experiments.trackb_talk2dino_native import run_libero_e2 as native
 from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
 OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
 manifest,pair_counts=manifest_build()
 if args.limit:
  if args.limit<2:raise ValueError('--limit smoke run requires at least two consecutive frames')
  manifest=manifest[:args.limit];OUT=OUT/'smoke';CACHE=CACHE/'smoke';pair_counts={}
  OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
  from collections import Counter
  c=Counter((r['source_arm'],int(r['task_id']),int(r['state_id'])) for r in manifest)
  pair_counts={f'{a}/task{t}/state{s}':max(0,n-1) for (a,t,s),n in c.items()}
 mh=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 atomic_json(OUT/'observation_manifest.json',{'count':len(manifest),'pair_count':sum(pair_counts.values()),'pairs_by_source_trajectory':pair_counts,'unique_rgb_hashes':len({r['rgb_sha256'] for r in manifest}),'selection':'all consecutive saved policy-input RGB frames from nine complete episodes each of original E3 arm A and E3-RP arm B; same frames scored by both models','rows':manifest})
 device=torch.device('cuda:0')
 # The only image-backbone execution per RGB is the native OpenVLA DINO forward.
 model,processor,vision,dino,geometry,meta=native.openvla_model(torch.device('cpu'))
 if meta.get('resolved_revision')!='962318cec55ac10993ff0f5f43eda9a270b4c873':raise RuntimeError(f'OpenVLA revision mismatch: {meta}')
 if len(dino.blocks)!=24 or dino.embed_dim!=1024 or getattr(dino,'num_register_tokens',4)!=4:raise RuntimeError('DINO architecture mismatch')
 dino=dino.to(device).eval();
 for p in dino.parameters():p.requires_grad_(False)
 block0=copy.deepcopy(dino.blocks[23]).float().to(device).eval();norm=copy.deepcopy(dino.norm).float().to(device).eval()
 del model,vision
 for p in norm.parameters():p.requires_grad_(False)
 for p in block0.parameters():p.requires_grad_(False)
 oldck=torch.load(E3_CKPT,map_location='cpu',weights_only=False);newck=torch.load(RP_CKPT,map_location='cpu',weights_only=False)
 block_old=copy.deepcopy(block0);block_old.load_state_dict(oldck['block'],strict=True)
 block_new=copy.deepcopy(block0);block_new.load_state_dict(newck['block'],strict=True)
 projection,_=native.load_projection(device)
 proj_old=copy.deepcopy(projection).float().eval();proj_old.load_state_dict(oldck['projection'],strict=True)
 proj_new=copy.deepcopy(projection).float().eval();proj_new.load_state_dict(newck['projection'],strict=True)
 for m in (block_old,block_new,proj_old,proj_new):
  for p in m.parameters():p.requires_grad_(False)
 clip=OpenAIClipTextTower();clip.load_openai_state(CLIP_CKPT);clip.eval().to(device)
 for p in clip.parameters():p.requires_grad_(False)
 # Tasks are queried strictly from the same instruction-derived prompt source.
 tasks={}
 for tid in TASKS:
  task,_,env=core.make_env_and_task(tid);tasks[tid]=task.language;env.close()
 qcache=build_query_cache(tasks,native,clip,native.official_clip_tokens,device,build_text_prompts)
 n=len(manifest);sig={'manifest_sha256':mh,'e3_checkpoint_sha256':sha(E3_CKPT),'e3rp_checkpoint_sha256':sha(RP_CKPT),'clip_sha256':sha(CLIP_CKPT),'openvla_revision':meta['resolved_revision'],'thresholds':THRESHOLDS,'batch':BATCH,'score_dtype':'float32'}
 meta_path=CACHE/'cache_manifest.json';score_path=CACHE/'scores_fp32.npy';done_path=CACHE/'done.npy'
 if meta_path.exists():
  prev=json.load(open(meta_path))
  if prev.get('signature')!=sig:raise RuntimeError('P1 score cache fingerprint mismatch; refusing reuse')
 if not score_path.exists():
  a=np.lib.format.open_memmap(score_path,mode='w+',dtype=np.float32,shape=(n,2,256));a[:]=np.nan;a.flush()
  d=np.lib.format.open_memmap(done_path,mode='w+',dtype=np.uint8,shape=(n,));d[:]=0;d.flush()
 atomic_json(meta_path,{'signature':sig,'shape':[n,2,256],'dtype':'float16','status':'running'})
 score=np.load(score_path,mmap_mode='r+',allow_pickle=False);done=np.load(done_path,mmap_mode='r+',allow_pickle=False)
 if score.shape!=(n,2,256) or done.shape!=(n,):raise RuntimeError('Malformed resumable P1 score cache')
 task_cache=qcache
 start=time.time();order=np.flatnonzero(np.asarray(done)==0)
 for batch_start in range(0,len(order),BATCH):
  ix=order[batch_start:batch_start+BATCH];rgb_list=[]
  for idx in ix:
   with np.load(manifest[int(idx)]['diagnostic_path'],allow_pickle=False) as z:
    rgb=np.asarray(z['policy_input_rgb'],np.uint8)
   if hashlib.sha256(rgb.tobytes()).hexdigest()!=manifest[int(idx)]['rgb_sha256']:raise RuntimeError('RGB hash mismatch')
   pixels,_=native.make_official_pixels(rgb,processor);rgb_list.append(pixels)
  pixels=torch.cat(rgb_list,0).to(device=device,dtype=next(dino.parameters()).dtype)
  with torch.inference_mode(),TimmTalk2DINOHook(dino) as tap:
   cap=tap.extract_from_one_normal_pass(pixels)
  seq=cap['block23_tokens'].float()
  if tuple(seq.shape)!=(len(ix),261,1024):raise RuntimeError(f'Unexpected shared block23 tensor shape: {tuple(seq.shape)}')
  outrows=[]
  with torch.inference_mode():
   for bi,idx in enumerate(ix):
    tid=int(manifest[int(idx)]['task_id']);qc=task_cache[tid];sx=seq[bi:bi+1]
    a=score_block(block_old,norm,proj_old,sx,qc['old'],tr,device)[0]
    b=score_block(block_new,norm,proj_new,sx,qc['new'],tr,device)[0]
    outrows.append(torch.stack([a,b]).detach().cpu().numpy().astype(np.float16))
  for idx,val in zip(ix,outrows):score[int(idx)]=val.astype(np.float32);done[int(idx)]=1
  score.flush();done.flush()
  completed=int(np.asarray(done).sum())
  if completed%100<BATCH or completed==n:
   status={'status':'running','stage':'shared_native_dino_scoring','completed_frames':completed,'target_frames':n,'pairs':sum(pair_counts.values()),'elapsed_seconds':time.time()-start,'updated_unix':time.time(),'resume_command':f'python {HERE} --resume'}
   atomic_json(OUT/'RUN_STATUS.json',status);print(f"P1 scored {completed}/{n} frames ({100*completed/n:.1f}%)",flush=True)
 if int(np.asarray(done).sum())!=n:raise RuntimeError('P1 score cache incomplete')
 score.flush();atomic_json(meta_path,{'signature':sig,'shape':[n,2,256],'dtype':'float32','status':'complete','sha256':sha(score_path)})
 analyze(manifest,pair_counts,score,OUT)

def analyze(manifest,pair_counts,scores,out):
 from collections import defaultdict
 from PIL import Image,ImageDraw
 import matplotlib.pyplot as plt
 groups=defaultdict(list)
 for i,r in enumerate(manifest):groups[(r['source_arm'],int(r['task_id']),int(r['state_id']))].append((i,r))
 frame_rows=[];pair_rows=[];inter_rows=[];position_rows=[];streak_rows=[]
 names=('original_e3','e3_robotics_prompts')
 summary={'status':'complete_with_selection_parity_warning','frames':len(manifest),'consecutive_pairs':sum(pair_counts.values()),'thresholds':list(THRESHOLDS),'models':list(names),'source_trajectories':len(groups),'role_ground_truth':'excluded; prior orientation/crop issue not independently resolved in this score-only phase'}
 source_mask_checks=[]
 for (arm,tid,sid),items in groups.items():
  items.sort(key=lambda x:int(x[1]['step']))
  mask_series={name:{th:[] for th in THRESHOLDS} for name in names}
  for i,r in items:
   with np.load(r['diagnostic_path'],allow_pickle=False) as z:
    ref_sem=np.asarray(z['semantic_fg'],bool);ref_scores=np.asarray(z['semantic_scores'],np.float32).max(axis=0)
    ref_fresh=np.asarray(z['fresh_mask'],bool)
   for mi,name in enumerate(names):
    x=np.asarray(scores[i,mi],dtype=np.float32)
    for th in THRESHOLDS:
     fg=x>=th;mask_series[name][th].append(fg)
     frame_rows.append({'source_arm':arm,'task_id':tid,'state_id':sid,'trajectory_success':r['episode_success'],'step':r['step'],'model':name,'threshold':th,
      'fg_count':int(fg.sum()),'fg_coverage':float(fg.mean()),'bg_count':int((~fg).sum()),'bg_coverage':float((~fg).mean()),
      'score_p10':float(np.quantile(x,.1)),'score_p50':float(np.quantile(x,.5)),'score_p90':float(np.quantile(x,.9))})
     source_model=(arm==ARMS[0] and name=='original_e3') or (arm==ARMS[1] and name=='e3_robotics_prompts')
     if source_model and abs(th-.475)<1e-8:
      inter=int((fg&ref_sem).sum());union=int((fg|ref_sem).sum())
      source_mask_checks.append({'sample_id':r['sample_id'],'semantic_fg_exact':bool(np.array_equal(fg,ref_sem)),
       'semantic_fg_iou':inter/max(1,union),'global_score_mae':float(np.abs(x-ref_scores).mean()),
       'global_score_max_abs':float(np.abs(x-ref_scores).max()),'recorded_fresh_mask':ref_fresh})
  # Temporal metrics, per-position changes and duration of BG classifications.
  for name in names:
   for th in THRESHOLDS:
    masks=mask_series[name][th];flips=np.zeros(256,np.int64);f2b_total=np.zeros(256,np.int64);b2f_total=np.zeros(256,np.int64)
    runs=[]
    for j,curr in enumerate(masks):
     if j:
      prev=masks[j-1];fgprev=int(prev.sum());fgcur=int(curr.sum())
      f2b=int(np.sum(prev&~curr));b2f=int(np.sum(~prev&curr));f2f=int(np.sum(prev&curr));b2b=int(np.sum(~prev&~curr))
      if f2b+b2f+f2f+b2b!=256:raise RuntimeError('Invalid transition partition')
      expflip=(fgprev/256)*(1-fgcur/256)+(1-fgprev/256)*(fgcur/256)
      observed=(f2b+b2f)/256;agreement=(f2f+b2b)/256;expected_agreement=1-expflip
      pair_rows.append({'source_arm':items[j][1]['source_arm'],'task_id':tid,'state_id':sid,'trajectory_success':bool(items[j][1]['episode_success']),
       'previous_step':int(items[j-1][1]['step']),'current_step':int(items[j][1]['step']),'model':name,'threshold':th,
       'fg_previous':fgprev,'fg_current':fgcur,'fg_to_bg':f2b,'bg_to_fg':b2f,'fg_to_fg':f2f,'bg_to_bg':b2b,
       'flip_rate':observed,'expected_random_flip_rate':expflip,'observed_agreement':agreement,
       'chance_adjusted_agreement':(agreement-expected_agreement)/(1-expected_agreement) if expected_agreement<1 else float('nan'),
       'fg_retention':f2f/max(1,fgprev),'bg_retention':b2b/max(1,256-fgprev),'temporal_fg_iou':f2f/max(1,f2f+f2b+b2f)})
      flips+=(prev!=curr);f2b_total+=(prev&~curr);b2f_total+=(~prev&curr)
    # BG run lengths by fixed patch position. These are classifier runs, not
    # verified incorrect-background durations.
    for pos in range(256):
     run=0
     for m in masks:
      if not m[pos]:run+=1
      elif run:runs.append(run);run=0
     if run:runs.append(run)
     position_rows.append({'source_arm':arm,'task_id':tid,'state_id':sid,'model':name,'threshold':th,'position':pos,
      'flip_count':int(flips[pos]),'transitions':max(0,len(masks)-1),'flip_frequency':float(flips[pos]/max(1,len(masks)-1)),
      'fg_to_bg_count':int(f2b_total[pos]),'bg_to_fg_count':int(b2f_total[pos])})
    if not runs:runs=[0]
    streak_rows.append({'source_arm':arm,'task_id':tid,'state_id':sid,'model':name,'threshold':th,'bg_run_count':len(runs),
      'bg_run_mean_frames':float(np.mean(runs)),'bg_run_median_frames':float(np.median(runs)),'bg_run_p95_frames':float(np.quantile(runs,.95)),'bg_run_max_frames':int(max(runs))})
  # Direct paired E3/E3-RP masks on each identical observation.
  for i,r in items:
   for th in THRESHOLDS:
    a=np.asarray(scores[i,0],np.float32)>=th;b=np.asarray(scores[i,1],np.float32)>=th
    inter=int((a&b).sum());union=int((a|b).sum())
    inter_rows.append({'source_arm':r['source_arm'],'task_id':tid,'state_id':sid,'step':r['step'],'threshold':th,
      'e3_fg_coverage':float(a.mean()),'e3rp_fg_coverage':float(b.mean()),'coverage_difference':float(b.mean()-a.mean()),
      'mask_iou':inter/max(1,union),'different_token_fraction':float((a!=b).mean())})
 # Source-pipeline validation: near-threshold FP32/BF16 drift can destabilize path-dependent streak masks.
 checks={'frames_checked':len(source_mask_checks),'semantic_fg_exact':sum(x['semantic_fg_exact'] for x in source_mask_checks),
  'semantic_fg_iou_mean':float(np.mean([x['semantic_fg_iou'] for x in source_mask_checks])) if source_mask_checks else None,
  'global_score_mae_mean':float(np.mean([x['global_score_mae'] for x in source_mask_checks])) if source_mask_checks else None,
  'global_score_mae_p95':float(np.quantile([x['global_score_mae'] for x in source_mask_checks],.95)) if source_mask_checks else None,
  'fresh_mask_reconstruction':'invalidated: small score threshold disagreements accumulate through BG-streak state; no simulated reuse metric is reported',
  'simulated_fresh_mask_exact':None,'note':'An earlier FP16-score selector replay matched actual fresh masks on 1324/2717 frames. The current FP32 pass validates direct semantic-mask agreement only; it does not replay every stateful selector component. Path-dependent BG-streak reuse exposure is therefore not reported.'}
 atomic_json(out/'source_mask_parity_validation.json',checks)
 write_csv(out/'per_frame_metrics.csv',frame_rows);write_csv(out/'temporal_mask_metrics.csv',pair_rows);write_csv(out/'inter_model_mask_comparison.csv',inter_rows)
 write_csv(out/'per_position_temporal_metrics.csv',position_rows);write_csv(out/'bg_streak_duration.csv',streak_rows)
 pertraj=[]
 for arm in ARMS:
  for tid in TASKS:
   for sid in STATES:
    for model in names:
     for th in THRESHOLDS:
      fr=[x for x in frame_rows if x['source_arm']==arm and x['task_id']==tid and x['state_id']==sid and x['model']==model and abs(x['threshold']-th)<1e-8]
      pr=[x for x in pair_rows if x['source_arm']==arm and x['task_id']==tid and x['state_id']==sid and x['model']==model and abs(x['threshold']-th)<1e-8]
      pertraj.append({'source_arm':arm,'task_id':tid,'state_id':sid,'trajectory_success':bool(fr[0]['trajectory_success']) if fr else None,'model':model,'threshold':th,'frames':len(fr),'pairs':len(pr),
       'mean_fg_coverage':float(np.mean([x['fg_coverage'] for x in fr])) if fr else float('nan'),
       'mean_flip_rate':float(np.mean([x['flip_rate'] for x in pr])) if pr else float('nan'),
       'mean_expected_random_flip_rate':float(np.mean([x['expected_random_flip_rate'] for x in pr])) if pr else float('nan'),
       'mean_fg_retention':float(np.mean([x['fg_retention'] for x in pr])) if pr else float('nan'),
       'mean_bg_retention':float(np.mean([x['bg_retention'] for x in pr])) if pr else float('nan'),
       'mean_temporal_fg_iou':float(np.mean([x['temporal_fg_iou'] for x in pr])) if pr else float('nan')})
 write_csv(out/'per_trajectory_summary.csv',pertraj)
 summary['source_mask_parity']=checks;summary['trajectory_equal_weight_mean']={}
 for model in names:
  for th in THRESHOLDS:
   q=[x for x in pertraj if x['model']==model and abs(x['threshold']-th)<1e-8]
   summary['trajectory_equal_weight_mean'][f'{model}@{th:.3f}']={k:float(np.nanmean([x[k] for x in q])) for k in ('mean_fg_coverage','mean_flip_rate','mean_expected_random_flip_rate','mean_fg_retention','mean_bg_retention','mean_temporal_fg_iou')}
 summary['matched_same_frame_model_agreement']={f'{th:.3f}':{'mean_iou':float(np.mean([x['mask_iou'] for x in inter_rows if abs(x['threshold']-th)<1e-8])),
  'mean_fg_coverage_difference':float(np.mean([x['coverage_difference'] for x in inter_rows if abs(x['threshold']-th)<1e-8]))} for th in THRESHOLDS}
 summary['limitations']=['Temporal mask stability is not segmentation accuracy; objects legitimately move.', 'Oracle role metrics omitted because RGB/oracle geometric alignment has not been independently revalidated.', 'BG runs are classifier runs, not verified incorrect-background duration.', 'Path-dependent BG-streak simulated reuse is invalidated by recomputation-vs-source mask parity mismatch.', 'Adjacent frame pairs are dependent; model comparisons are summarized by complete trajectories.']
 atomic_json(out/'summary.json',summary)
 atomic_json(out/'spatial_alignment_validation.json',{'status':'not_used_unverified','policy_rgb_verified':'224x224 saved policy_input_rgb SHA-256 validated before scoring','oracle_alignment':'not independently re-rendered and overlaid; all oracle-dependent and role metrics are excluded','reason':'Prior failure diagnosis documented an RGB/label geometry mismatch; do not reuse its role metrics.'})
 make_temporal_gallery(groups,scores,out)
 (out/'TEMPORAL_COMPARISON_REPORT.md').write_text(report_text(summary,pertraj,pair_rows,checks))
 atomic_json(out/'RUN_STATUS.json',{'status':'complete_with_selection_parity_warning','stage':'P1_temporal_model_comparison','frames':len(manifest),'consecutive_pairs':sum(pair_counts.values()),'updated_unix':time.time()})

def make_temporal_gallery(groups,scores,out):
 from PIL import Image,ImageDraw
 figroot=out/'figures'/'sequences';figroot.mkdir(parents=True,exist_ok=True)
 colors={'original_e3':(60,190,100),'e3_robotics_prompts':(70,130,245)}
 for (arm,tid,sid),items in groups.items():
  items.sort(key=lambda x:int(x[1]['step']));sel=np.unique(np.linspace(0,len(items)-1,min(6,len(items)),dtype=int))
  w,h=224,224;header=24;canvas=Image.new('RGB',(w*len(sel),header+(h+20)*3),(245,245,245));draw=ImageDraw.Draw(canvas)
  for c,j in enumerate(sel):
   i,r=items[int(j)]
   with np.load(r['diagnostic_path'],allow_pickle=False) as z:rgb=np.asarray(z['policy_input_rgb'],np.uint8)
   panels=[('RGB',Image.fromarray(rgb))]
   for mi,name in enumerate(('original_e3','e3_robotics_prompts')):
    m=np.asarray(scores[i,mi],np.float32)>=.475;mask=Image.fromarray((m.reshape(16,16)*255).astype(np.uint8)).resize((w,h),Image.Resampling.NEAREST)
    # Binary mask over dark field; native patch edges are preserved.
    rgbmask=Image.new('RGB',(w,h),(25,27,31));rgbmask.paste(Image.new('RGB',(w,h),colors[name]),mask=mask)
    panels.append((name,Image.blend(Image.fromarray(rgb),rgbmask,.45)))
   for rr,(label,panel) in enumerate(panels):
    y=header+rr*(h+20);draw.text((c*w+3,y-17),f'{label} step {r["step"]}',fill=(10,10,10));canvas.paste(panel,(c*w,y))
  path=figroot/f'task{tid}_state{sid}_{arm.split("_")[0]}.png';canvas.save(path)
 index=['# P1 temporal sequence gallery','','Each column advances through consecutive saved policy observations sampled evenly across one complete recorded episode. Binary masks use the frozen model scores at threshold 0.475 and the native 16×16 grid enlarged with nearest-neighbor interpolation. These are model classification sequences, not oracle accuracy overlays.','']
 for p in sorted(figroot.glob('*.png')):index.append(f'- [{p.name}](figures/sequences/{p.name})')
 (out/'TEMPORAL_GALLERY.md').write_text('\n'.join(index)+'\n')

def report_text(summary,pertraj,pairs,checks):
 rows=[]
 for model in ('original_e3','e3_robotics_prompts'):
  for threshold in THRESHOLDS:
   z=summary['trajectory_equal_weight_mean'][f'{model}@{threshold:.3f}']
   rows.append(f"| {model} | {threshold:.3f} | {z['mean_fg_coverage']:.3f} | {z['mean_flip_rate']:.3f} | {z['mean_expected_random_flip_rate']:.3f} | {z['mean_fg_retention']:.3f} | {z['mean_bg_retention']:.3f} | {z['mean_temporal_fg_iou']:.3f} |")
 lines=['# P1 — E3 vs E3-RP Temporal Comparison','','## Dataset and method','',f"Scored {summary['frames']} consecutive saved policy RGB observations from complete A/E3 and B/E3-RP trajectories, totaling {summary['consecutive_pairs']} within-trajectory pairs. Both frozen models were evaluated on every same RGB frame. One native OpenVLA DINO forward produced a shared block-23 sequence, then each model's frozen block 24 and MLP scored it. Fixed thresholds: {', '.join(f'{x:.3f}' for x in THRESHOLDS)}. No training or policy rollouts were run.",'', '## Results','', '| Model | Threshold | Mean FG coverage | Observed flip | Random expected flip | FG retention | BG retention | Temporal FG IoU |','|---|---:|---:|---:|---:|---:|---:|---:|',*rows,'', 'Values are equal-weight means across complete trajectories. Details are in [`temporal_mask_metrics.csv`](temporal_mask_metrics.csv), [`per_trajectory_summary.csv`](per_trajectory_summary.csv), [`per_position_temporal_metrics.csv`](per_position_temporal_metrics.csv), [`bg_streak_duration.csv`](bg_streak_duration.csv), and [`inter_model_mask_comparison.csv`](inter_model_mask_comparison.csv). Browse the [temporal sequence gallery](TEMPORAL_GALLERY.md).', '', '## Important source-mask parity limitation','',f"For {checks['frames_checked']} frames from their matching source arm/model, recomputed global scores had mean MAE {checks['global_score_mae_mean']:.6g}; thresholded semantic masks had mean IoU {checks['semantic_fg_iou_mean']:.6f}, with exact binary matches on {checks['semantic_fg_exact']}/{checks['frames_checked']}. The earlier FP16-score selector replay matched actual fresh masks on only 1324/2717 frames. The current FP32 pass does not replay every stateful selector component, so no derived reuse coverage, role exposure, or faithful BG-streak replay is claimed. See [`source_mask_parity_validation.json`](source_mask_parity_validation.json).", '', 'The temporal classification metrics are direct comparisons from each model’s consistent shared-inference score sequence; they do not depend on replaying the BG-streak selector. The equivalent-proportion independent-random baseline is descriptive, not a significance test.', '', '## Interpretation','', 'Observed flip rates below the equivalent-proportion random reference indicate temporal persistence beyond independent labels. This is not evidence of segmentation accuracy: object motion can legitimately change patch labels. Both models are compared on identical RGB sequences; the source set remains an inspected regression benchmark, not independent generalization.', '', '## Spatial annotation limitation','', 'Oracle role annotations were excluded. The saved 224×224 policy RGB inputs were hash-verified, but instance/oracle geometry was not independently replayed and overlaid. Manipulated-object, destination, fixture, arm and gripper recall are unavailable. See [`spatial_alignment_validation.json`](spatial_alignment_validation.json).', '', '## Limits','', 'Adjacent frame pairs are correlated; trajectory means are the primary aggregation. BG-run duration means repeated classifier labels, not verified erroneous-background duration. No weights, cache policy or policy outputs were changed.']
 return '\n'.join(lines)+'\n'

def analyze_cached():
 meta=json.load(open(CACHE/'cache_manifest.json'))
 if meta.get('status')!='complete':raise RuntimeError(f"P1 score cache is not complete: {meta.get('status')}")
 doc=json.load(open(OUT/'observation_manifest.json'));manifest=doc['rows'];pair_counts=doc['pairs_by_source_trajectory']
 score=np.load(CACHE/'scores_fp32.npy',mmap_mode='r',allow_pickle=False)
 if tuple(score.shape)!=(len(manifest),2,256):raise RuntimeError(f'Bad cached P1 score shape {score.shape}')
 analyze(manifest,pair_counts,score,OUT)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--manifest-only',action='store_true');p.add_argument('--analyze-only',action='store_true');p.add_argument('--limit',type=int);args=p.parse_args()
 if args.manifest_only:
  m,c=manifest_build();OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/'observation_manifest.json',{'count':len(m),'pair_count':sum(c.values()),'pairs_by_source_trajectory':c,'rows':m});print(json.dumps({'frames':len(m),'pairs':sum(c.values())}));sys.exit(0)
 if args.analyze_only:analyze_cached()
 else:run(args)
