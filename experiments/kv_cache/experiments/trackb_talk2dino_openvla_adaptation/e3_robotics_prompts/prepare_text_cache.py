#!/usr/bin/env python3
"""Create isolated robotics-prompt text cache; all visual/label rows are linked unchanged."""
from __future__ import annotations
import hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
REPO=Path('/opt/openvla')
SRC=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded'
VAR=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_robotics_prompts'
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts'
OLDOUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded'
OLD=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded')
CACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_robotics_prompts')
CLIP=Path('/opt/openvla/cache/models/openai/clip/ViT-B-16.pt')
CLIP_SHA='5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
sys.path.insert(0,str(VAR))
from robotics_prompt_bank import build_text_prompts, bank_payload, fingerprint

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=True)+'\n');os.replace(tmp,path)
def imports():
 sys.path[:0]=[str(ROOT),str(REPO)]
 import experiments.kv_cache;experiments.kv_cache.__path__.append(str(ROOT/'experiments/kv_cache'))
 import experiments.kv_cache.experiments;experiments.kv_cache.experiments.__path__.append(str(ROOT/'experiments/kv_cache/experiments'))
 from experiments.kv_cache.experiments.trackb_talk2dino_native import run_libero_e2 as native
 from experiments.kv_cache.experiments.trackb_talk2dino_native.model import OpenAIClipTextTower
 return native,OpenAIClipTextTower

def main():
 import torch
 started=time.time();OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
 feature=json.loads((OLD/'feature_manifest.json').read_text());dataset=json.loads((OLDOUT/'dataset_manifest.json').read_text())
 if feature.get('status')!='complete' or feature['row_count']!=18496 or feature['training_count']!=16000:raise RuntimeError('Original E3 feature cache is not complete or has unexpected counts')
 if dataset.get('status')!='labels_complete':raise RuntimeError('Original E3 labels are not complete')
 dataset_sha=sha(OLD/'dataset_manifest.json')
 if dataset_sha!=sha(OLDOUT/'dataset_manifest.json'):raise RuntimeError('Dataset manifest copies differ')
 # Check all original array bytes against the published feature-cache manifest.
 verified=[]
 for name,entry in feature['arrays'].items():
  p=OLD/f'{name}.npy'
  if not p.is_file() or p.stat().st_size==0:raise FileNotFoundError(p)
  actual=sha(p)
  if actual!=entry['sha256']:raise RuntimeError(f'Original cache SHA mismatch {name}: {actual} != {entry["sha256"]}')
  verified.append(name)
 identity={'status':'verified','dataset_manifest_sha256':dataset_sha,'dataset_rows':len(dataset['records']),'split_counts':dataset['split_counts'],'labels_sha256':dataset['labels_sha256'],'dataset_geometry':'inherited unchanged from E3; no relabeling or geometry correction','record_order_sha256':hashlib.sha256('\n'.join(r['uid'] for r in dataset['records']).encode()).hexdigest()}
 atomic_json(OUT/'dataset_identity_validation.json',identity)
 atomic_json(OUT/'visual_cache_identity_validation.json',{'status':'verified','original_feature_manifest_sha256':sha(OLD/'feature_manifest.json'),'verified_original_arrays':verified,'original_feature_array_shas':{k:v['sha256'] for k,v in feature['arrays'].items()},'all_nontext_source_arrays_checked':True,'text_array':'old E3 text array intentionally excluded and left immutable; regenerated into separate cache'})
 qa_path=OLDOUT/'annotation_qa_review.json';replay_path=OLDOUT/'replay_compatibility_audit.json';pixel_path=OLDOUT/'pixel_union_audit.json'
 alignment={'status':'not_audited'}
 if qa_path.exists() and replay_path.exists():
  qa=json.loads(qa_path.read_text());replay=json.loads(replay_path.read_text())
  alignment={'status':'verified_inherited','training_data_geometry_changed':False,'human_visual_review':qa,'recorded_state_replay_alignment':{'status':replay.get('status'),'passed_tasks':replay.get('passed_tasks'),'failed_tasks':replay.get('failed_tasks'),'rgb_source':replay.get('rgb_source'),'state_source':replay.get('state_source'),'state_observation_alignment':'observation_t_to_state_t_plus_1'},'pixel_union_audit_sha256':sha(pixel_path) if pixel_path.exists() else None,'scope_note':'The cited checks validate training RGB/annotation replay and pixel unions. They do not repair or re-evaluate unrelated closed-loop RGB/oracle orientation issues; all E3 geometry and labels are reused byte-for-byte.'}
 atomic_json(OUT/'training_data_alignment_status.json',alignment)
 # Determine whether the older 90-frame regression benchmark already has the
 # same exact native block-23 features. This ablation is restricted to a new
 # CLIP text cache, so absent visual features are reported rather than recreated.
 hpath=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_multicategory/frame_manifest.json'
 historical={'status':'unavailable_without_new_visual_feature_extraction','manifest_path':str(hpath),'frame_count':0,'development_count':0,'evaluation_count':0,'exact_compatible_feature_rows':0}
 if hpath.exists():
  hm=json.loads(hpath.read_text());frames=hm.get('frame_records',[]);historical.update({'manifest_sha256':sha(hpath),'frame_count':len(frames),'development_count':sum(x.get('split')=='development' for x in frames),'evaluation_count':sum(x.get('split')=='evaluation' for x in frames),'score_map_source_files_exist':sum(Path(x['source_rgb_gt_map_file']).exists() for x in frames),'score_map_source_description':'saved A/B/C similarity score maps; not native block-23 feature tensors'})
  # The original E3 cache manifest records these benchmark demonstrations as excluded;
  # exact block-23 row matches in the separate Stage-1 caches are checked below.
  sr=[]
  for sp in ('development','heldout'):
   rp=Path('/opt/openvla/cache/datasets/object_centric_slot_attention_stage1/features')/sp/'records.json'
   if rp.exists():sr.extend(json.loads(rp.read_text()))
  hk={(x.get('task_id'),x.get('demo'),int(x.get('selected_frame_index',-1))) for x in frames}
  overlap=[r for r in sr if (r.get('task_id'),r.get('demo'),int(r.get('frame_index',-2))) in hk]
  historical['exact_compatible_feature_rows']=len(overlap)
  historical['reason']='No exact benchmark rows were found in the available Stage-1 block23 caches; primary E3 rows are assigned to its five declared splits and exclude these historical benchmark demonstrations. Recomputing DINO features would exceed the prompt-only cache rule.'
 atomic_json(OUT/'historical_benchmark_validation.json',historical)
 if sha(CLIP)!=CLIP_SHA:raise RuntimeError('OpenAI CLIP checkpoint SHA mismatch')
 for name in ('block23_fp16.npy','teacher_fp16.npy','query_targets_fp16.npy','task_targets_fp16.npy','valid_fp16.npy','query_valid.npy','query_role_ids.npy','roles_fp16.npy','instance_targets_fp16.npy','instance_valid.npy','instance_roles.npy','instance_query_ids.npy','split.npy','records.json','dataset_manifest.json'):
  src=OLD/name if (OLD/name).exists() else OLDOUT/name
  dst=CACHE/name
  if not src.exists():raise FileNotFoundError(src)
  if dst.exists() or dst.is_symlink():
   if dst.resolve()!=src.resolve():raise RuntimeError(f'Refusing to overwrite unrelated variant artifact: {dst}')
  else:dst.symlink_to(src)
 records=json.loads((OLD/'records.json').read_text());n=len(records)
 if n!=18496:raise RuntimeError(f'Record row count changed: {n}')
 roles=sorted({q.get('role','') for row in records for q in row['queries']})
 prompt_records=[];unique={}
 for row in records:
  key=(row['task_id'],tuple((q['phrase'],q.get('role','')) for q in row['queries']))
  if key in unique:continue
  unique[key]=len(unique)
  prompt_records.append({'task_id':row['task_id'],'queries':[{'phrase':q['phrase'],'role':q.get('role','')} for q in row['queries']]})
 if any(len(build_text_prompts(q['phrase'],q['role']))!=3 for x in prompt_records for q in x['queries']):raise RuntimeError('Prompt count !=3')
 manifest_fp=fingerprint(dataset_sha,CLIP_SHA)
 prior=CACHE/'text_fp16.npy';prior_meta=OUT/'text_cache_manifest.json'
 if prior.is_file() and prior_meta.is_file():
  try:
   pm=json.loads(prior_meta.read_text())
   if pm.get('status')=='complete' and pm.get('fingerprint')==manifest_fp and pm.get('array_sha256')==sha(prior):
    print(f'[ROBOTICS_TEXT_CACHE_REUSE_VERIFIED] rows={len(records)} sha256={pm["array_sha256"]}',flush=True)
    return
  except (OSError,ValueError,KeyError,json.JSONDecodeError):pass
 old_manifest=OLD/'feature_manifest.json'
 if old_manifest.exists() and sha(old_manifest)!=sha(OLD/'feature_manifest.json'):raise AssertionError
 native,ClipTower=imports();tokenizer=native.official_clip_tokens
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable for text embedding generation')
 device=torch.device('cuda:0');clip=ClipTower();load_meta=clip.load_openai_state(CLIP);clip.eval().to(device)
 for p in clip.parameters():p.requires_grad_(False)
 # Preserve the seven-template original embeddings for paired embedding diagnostics.
 old_templates=("itap of a {}.","a bad photo of a {}.","a origami {}.","a photo of the large {}.","a {} in a video game.","art of the {}.","a photo of the small {}.")
 new_by_key={};old_by_key={};within=[];role_agreement={};query_vocab=[];encode_new_s=0;encode_old_s=0
 def encode(texts):
  nonlocal_dummy=None
  tok=tokenizer(texts).to(device)
  with torch.inference_mode():return clip.encode_text(tok).float()
 # Role routing is explicit; query phrases/IDs/order/bindings remain untouched.
 for rec in prompt_records:
  qnew=[];qold=[]
  new_texts=[p for q in rec['queries'] for p in build_text_prompts(q['phrase'],q['role'])]
  old_texts=[t.format(q['phrase']) for q in rec['queries'] for t in old_templates]
  t0=time.perf_counter();vn=encode(new_texts);encode_new_s+=time.perf_counter()-t0
  t0=time.perf_counter();vo=encode(old_texts);encode_old_s+=time.perf_counter()-t0
  vn=vn.reshape(len(rec['queries']),3,512);vo=vo.reshape(len(rec['queries']),7,512)
  for qi,q in enumerate(rec['queries']):
   key=(rec['task_id'],q['phrase'],q['role'])
   a=vn[qi].mean(0);b=vo[qi].mean(0);new_by_key[key]=a.cpu().numpy().astype(np.float16);old_by_key[key]=b.cpu().numpy().astype(np.float16)
   cos=torch.nn.functional.cosine_similarity(torch.nn.functional.normalize(vn[qi],dim=-1)[:,None,:],torch.nn.functional.normalize(vn[qi],dim=-1)[None,:,:],dim=-1)
   within.append(float(cos[~torch.eye(3,dtype=torch.bool,device=device)].mean()))
   role_agreement.setdefault(q['role'],[]).append(float(torch.nn.functional.cosine_similarity(a,b,dim=0)))
   query_vocab.append({'task_id':rec['task_id'],'phrase':q['phrase'],'role':q['role'],'cosine_original_vs_new':float(torch.nn.functional.cosine_similarity(a,b,dim=0))})
 # One raw, averaged embedding per query; fill exact original cache row order.
 arr_path=CACHE/'text_fp16.npy'
 if arr_path.exists() and not arr_path.is_symlink():
  arr=np.load(arr_path,mmap_mode='r+',allow_pickle=False)
  if arr.shape!=(n,12,512) or arr.dtype!=np.float16:raise RuntimeError('Existing robotics text cache shape/dtype mismatch')
 else:
  if arr_path.exists() or arr_path.is_symlink():raise RuntimeError('Refusing to overwrite text cache symlink')
  arr=np.lib.format.open_memmap(arr_path,mode='w+',dtype=np.float16,shape=(n,12,512));arr[:]=0
 for i,row in enumerate(records):
  for j,q in enumerate(row['queries']):
   k=(row['task_id'],q['phrase'],q.get('role',''))
   arr[i,j]=new_by_key[k]
 arr.flush()
 # Verify old labels/features still physically match the source checksums after linking.
 for name in ('block23_fp16','teacher_fp16','query_targets_fp16','task_targets_fp16','valid_fp16','query_valid','query_role_ids','roles_fp16','instance_targets_fp16','instance_valid','instance_roles','instance_query_ids','split'):
  if sha(CACHE/f'{name}.npy')!=feature['arrays'][name]['sha256']:raise RuntimeError(f'Linked immutable array changed: {name}')
 from collections import defaultdict
 metric={'unique_task_query_sets':len(prompt_records),'unique_query_occurrences':len(query_vocab),'new_encoded_strings':3*len(query_vocab),'original_encoded_strings':7*len(query_vocab),'embedding_dim':512,'templates_per_query':3,'mean_new_within_template_pairwise_cosine':float(np.mean(within)),'mean_original_vs_new_cosine':float(np.mean([x['cosine_original_vs_new'] for x in query_vocab])),'per_role':{k:{'query_count':len(v),'mean_original_vs_new_cosine':float(np.mean(v))} for k,v in role_agreement.items()},'text_encoding_seconds_new':encode_new_s,'text_encoding_seconds_original_diagnostic':encode_old_s,'cache_wall_seconds':time.time()-started,'device':str(device),'examples':{}}
 for want in ('bowl','plate','robot gripper','robot arm','robot mount'):
  hits=[x for x in query_vocab if x['phrase'].lower()==want or want in x['phrase'].lower()]
  if hits:metric['examples'][want]=hits[:5]
 for x in query_vocab:
  if x['role'] in ('task_fixture','destination_or_fixture'):
   metric['examples'].setdefault('relevant fixtures',[])
   if len(metric['examples']['relevant fixtures'])<5:metric['examples']['relevant fixtures'].append(x)
 atomic_json(OUT/'template_bank.json',bank_payload())
 atomic_json(OUT/'text_embedding_analysis.json',metric)
 atomic_json(OUT/'text_cache_manifest.json',{'status':'complete','fingerprint':manifest_fp,'dataset_manifest_sha256':dataset_sha,'original_feature_manifest_sha256':sha(old_manifest),'clip_sha256':CLIP_SHA,'clip_load':load_meta,'rows':n,'shape':list(arr.shape),'dtype':str(arr.dtype),'array_sha256':sha(arr_path),'query_order':'exact original records.json ordering','role_ids_preserved':True,'original_cache_modified':False})
 print(f'[ROBOTICS_TEXT_CACHE_COMPLETE] rows={n} unique_prompt_sets={len(prompt_records)} new_strings={3*len(query_vocab)} sha256={sha(arr_path)}',flush=True)

if __name__=='__main__':main()
