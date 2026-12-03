#!/usr/bin/env python3
"""Prepare paired LIBERO RGB, role masks and task splits from recorded states.

Demonstration actions are never applied. Existing 8k Stage-1 images are paired
to their exact source HDF5 states; additional train/dev/final demonstrations
are selected deterministically from official LIBERO-10/90 archives.
"""
from __future__ import annotations
import hashlib, importlib.util, json, os, re, shutil, sys, time
from pathlib import Path
import h5py
import numpy as np

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2');REPO=Path('/opt/openvla')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded'
CACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded')
S1=ROOT/'experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1'
H5ROOT=Path('/opt/openvla/cache/datasets/libero_ground_truth_v2_official')
TASK_MANIFEST=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_siglip/training_v2_dense_20261118/libero_ground_truth_e2_completion/libero_task_manifest.json'
BENCH=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_multicategory/frame_manifest.json'
HF_REV='f13aa24a3da8c43c7225569f28c562979fa0e35a';HF_REPO='yifengzhu-hf/LIBERO-datasets'
MAX_Q=12;MAX_INSTANCES=32;SEED=123
ROLE_NAMES=('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount')
QUERY_ROLE_ID={'manipulated_object':0,'destination_or_fixture':1,'task_fixture':2,'mentioned_context_object':3,'instruction_fallback':3,'robot_arm':4,'robot_gripper':5,'robot_mount':6}

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 with t.open('w') as f:json.dump(x,f,indent=2,sort_keys=True,default=str);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def atomic_npz(p,**arrays):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.npz.tmp')
 with t.open('wb') as f:np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def slug(s):return re.sub(r'[^A-Za-z0-9_-]','_',s)
def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def helper_load():
 sys.path[:0]=[str(ROOT),str(REPO),'/opt/LIBERO','/opt/robosuite']
 import experiments.kv_cache;experiments.kv_cache.__path__.append(str(ROOT/'experiments/kv_cache'))
 import experiments.kv_cache.experiments;experiments.kv_cache.experiments.__path__.append(str(ROOT/'experiments/kv_cache/experiments'))
 return module(ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_siglip/transfer_validation/libero_demo_ground_truth.py','e3l_helper')
def _tokens(text):
 words=set(re.findall(r'[a-z]+',str(text).lower().replace('_',' ')))
 words-={'the','and','put','place','pick','up','grab','move','it','of','a','an','with','from','into','on','in','inside','onto','to','at','right','left','front','back','top','bottom','between','near','next','side','both','black','white','yellow','red','wooden','small','large'}
 if 'cup' in words:words.add('mug')
 if 'mug' in words:words.add('cup')
 return words
def _entity_tokens(name,role_info):
 out=_tokens(name)
 for table in ('objects_by_type','fixtures_by_type'):
  for typ,names in role_info.get(table,{}).items():
   if name in names:out|=_tokens(typ)
 return out
def query_specs(helper,instruction,role_info,instance_names):
 """Bind instruction-only phrases to exact BDDL instances; ambiguous matches
 are marked invalid rather than silently trained as background. A canonical
 BDDL-type phrase is added only when a foreground instance otherwise lacks an
 independent query; the manifest records that fallback provenance."""
 rows=helper.instruction_phrases(instruction)
 rows.append({'phrase':'robot mount','role':'robot_mount','source':'fixed_robot_role_prompt','rule':'fixed-context-role'})
 roles=role_info.get('role_instance_names',{})
 all_role={name:helper.role_for_instance(name,role_info) for name in instance_names}
 by_prompt_role={
  'manipulated_object':set(roles.get('manipulated_objects',[])),
  'destination_or_fixture':set(roles.get('destination_objects',[]))|set(roles.get('task_relevant_fixtures',[])),
  'task_fixture':set(roles.get('task_relevant_fixtures',[])),
  'mentioned_context_object':set(roles.get('task_relevant_objects',[])),
  'instruction_fallback':set(roles.get('task_relevant_objects',[])),
  'robot_arm':{n for n,r in all_role.items() if r=='robot_arm'},
  'robot_gripper':{n for n,r in all_role.items() if r=='robot_gripper'},
  'robot_mount':{n for n,r in all_role.items() if r=='robot_mount'},
 }
 matched=set()
 for spec in rows:
  spec['query_role_id']=QUERY_ROLE_ID.get(spec.get('role',''),3)
  phrase_tokens=_tokens(spec['phrase']); candidates=[]
  for name in sorted(by_prompt_role.get(spec.get('role',''),set())):
   overlap=phrase_tokens&_entity_tokens(name,role_info)
   if overlap:candidates.append((len(overlap),name,overlap))
  if candidates:
   best=max(x[0] for x in candidates);winners=[x[1] for x in candidates if x[0]==best]
   winner_types={tuple(sorted(_entity_tokens(n,role_info))) for n in winners}
   # Identical-category instances may share a category query; distinct types
   # tied by a broad phrase remain ambiguous and are excluded from that loss.
   if len(winner_types)==1:
    semantic_roles={all_role.get(n,'') for n in winners}
    if spec.get('role')=='destination_or_fixture' and len(semantic_roles)>1:
     spec['canonical_instance_ids']=[];spec['annotation_status']='ambiguous_object_fixture_union';spec['ambiguous_candidates']=winners
    else:
     spec['canonical_instance_ids']=winners;spec['annotation_status']='matched';matched.update(winners)
     if spec.get('role')=='destination_or_fixture' and semantic_roles=={'task_relevant_fixtures'}:spec['query_role_id']=QUERY_ROLE_ID['task_fixture']
     elif spec.get('role')=='destination_or_fixture' and semantic_roles=={'destination_objects'}:spec['query_role_id']=QUERY_ROLE_ID['destination_or_fixture']
   else:
    spec['canonical_instance_ids']=[];spec['annotation_status']='ambiguous_role_match';spec['ambiguous_candidates']=winners
  else:
   spec['canonical_instance_ids']=[];spec['annotation_status']='no_instance_match'
 # Every BDDL foreground instance, including arm/gripper, must be reachable by
 # at least one independent language query. Add category-only fallback text,
 # never a simulator identity string, and record it for auditability.
 foreground={n for role in ('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects') for n in roles.get(role,[])}
 foreground|=by_prompt_role['robot_arm']|by_prompt_role['robot_gripper']|by_prompt_role['robot_mount']
 for name in sorted(foreground-matched):
  r=all_role.get(name,'')
  role=('manipulated_object' if r=='manipulated_objects' else 'destination_or_fixture' if r=='destination_objects' else 'task_fixture' if r=='task_relevant_fixtures' else 'mentioned_context_object' if r=='task_relevant_objects' else r)
  # Prefer BDDL type names to simulator instance IDs, stripping instance suffix.
  type_name=next((typ for table in ('objects_by_type','fixtures_by_type') for typ,names in role_info.get(table,{}).items() if name in names),name)
  phrase=re.sub(r'_[0-9]+$','',type_name).replace('_',' ')
  if r=='robot_arm':phrase='robot arm'
  elif r=='robot_gripper':phrase='robot gripper'
  elif r=='robot_mount':phrase='robot mount'
  spec={'phrase':phrase,'role':role,'source':'canonical_bddl_type_fallback','rule':'ensure_foreground_instance_query','canonical_instance_ids':[name],'annotation_status':'matched_fallback','query_role_id':QUERY_ROLE_ID.get(role,3)}
  rows.append(spec);matched.add(name)
 if foreground-matched:raise RuntimeError(f'Foreground instances lack an independent text query: {sorted(foreground-matched)}')
 # Exact duplicate prompts of the same semantic role are grouped only when
 # they have the same natural-language phrase; their instance IDs are explicit.
 merged=[];index={}
 for spec in rows:
  key=(spec['phrase'],spec['role'])
  if key not in index:index[key]=len(merged);merged.append(spec)
  else:
   old=merged[index[key]];old['canonical_instance_ids']=sorted(set(old['canonical_instance_ids'])|set(spec['canonical_instance_ids']))
   old['annotation_status']='matched' if old['canonical_instance_ids'] else old['annotation_status']
 if len(merged)>MAX_Q:raise RuntimeError(f'Instruction plus required foreground queries produced {len(merged)} prompts, exceeds MAX_Q={MAX_Q}: {instruction}')
 return merged
def build_pixel_targets(helper,seg,names,role_info,specs,geometry,oracle_joint):
 """Construct all labels from same-state simulator instance pixels first.

  Returns fractional 16x16 masks only after pixel-level role unions are made.
  Unknown simulator labels are invalid, not background. `oracle_joint` comes
  from the separate established E2 grid-mask path and is used for parity audit.
 """
 from experiments.kv_cache.experiments.trackb_talk2dino_siglip.training_v2_dense.masks import apply_mask_geometry,fractional_grid
 role_names=ROLE_NAMES
 role_order={r:i for i,r in enumerate(role_names)}
 inst_roles=helper.bddl_instance_roles(names,role_info)
 type_by_name={n:t for table in ('objects_by_type','fixtures_by_type') for t,ns in role_info.get(table,{}).items() for n in ns}
 relevant={n:r for n,r in inst_roles.items() if r in role_order}
 if len(relevant)>MAX_INSTANCES:raise RuntimeError(f'{len(relevant)} visible/relevant simulator instances exceed MAX_INSTANCES={MAX_INSTANCES}')
 role_pixels={r:np.zeros(seg.shape,np.uint8) for r in role_names}
 fg_pixels=np.zeros(seg.shape,np.uint8);unknown_pixels=np.zeros(seg.shape,np.uint8)
 instance_pixels={};instance_meta=[]
 for label,name in enumerate(names,start=1):
  pix=(seg==label).astype(np.uint8);count=int(pix.sum());role=inst_roles.get(name,'unresolved_instance')
  if role=='unresolved_instance':
   if count:unknown_pixels|=pix
   continue
  if role not in role_order or name not in relevant:continue
  if count:
   role_pixels[role]|=pix;fg_pixels|=pix;instance_pixels[name]=pix
  instance_meta.append({'canonical_instance_id':name,'canonical_object_type':type_by_name.get(name,'unknown_type'),'semantic_role':role,'visible_pixel_count':count,'visibility_status':'visible' if count else 'occluded_or_out_of_view','instance_index':len(instance_meta) if count else None})
 # Labels outside the simulator instance table are unclassified and excluded.
 if int(seg.max())>len(names):unknown_pixels|=(seg>len(names)).astype(np.uint8)
 valid_pixels=(unknown_pixels==0).astype(np.uint8)
 task_grid=fractional_grid(apply_mask_geometry(fg_pixels,geometry)).astype(np.float32)
 valid_grid=fractional_grid(apply_mask_geometry(valid_pixels,geometry)).astype(np.float32)
 role_grid=np.stack([fractional_grid(apply_mask_geometry(role_pixels[r],geometry)) for r in role_names]).astype(np.float32)
 query_grid=np.zeros((MAX_Q,256),np.float32);query_valid=np.zeros(MAX_Q,np.uint8);query_role_ids=np.full(MAX_Q,-1,np.int8)
 for qi,spec in enumerate(specs):
  ids=spec.get('canonical_instance_ids',[])
  status=spec.get('annotation_status','no_instance_match')
  pixels=np.zeros(seg.shape,np.uint8)
  for name in ids:pixels|=instance_pixels.get(name,np.zeros(seg.shape,np.uint8))
  visible=bool(pixels.any())
  if status.startswith('ambiguous'):
   spec['visibility_status']='ambiguous_role_union';query_valid[qi]=0
  elif not ids:
   spec['visibility_status']='confirmed_absent_in_bddl' if status=='no_instance_match' else 'missing_or_unresolved_label';query_valid[qi]=0
  elif not visible:
   spec['visibility_status']='occluded_or_out_of_view';query_valid[qi]=0
  else:
   spec['visibility_status']='visible';query_valid[qi]=1
   query_grid[qi]=fractional_grid(apply_mask_geometry(pixels,geometry))
  query_role_ids[qi]=int(spec.get('query_role_id',3))
 # Individual-instance targets support complete-miss and query-ownership metrics.
 inst_targets=np.zeros((MAX_INSTANCES,256),np.float16);inst_valid=np.zeros(MAX_INSTANCES,np.uint8);inst_roles_id=np.full(MAX_INSTANCES,-1,np.int8);inst_query_id=np.full(MAX_INSTANCES,-1,np.int8)
 for ii,item in enumerate(instance_meta):
  name=item['canonical_instance_id'];role=item['semantic_role'];pix=instance_pixels.get(name)
  if pix is None:continue
  inst_targets[ii]=fractional_grid(apply_mask_geometry(pix,geometry)).astype(np.float16)
  inst_valid[ii]=1;inst_roles_id[ii]=role_order[role]
  matches=[qi for qi,s in enumerate(specs) if query_valid[qi] and name in s.get('canonical_instance_ids',[])]
  if matches:inst_query_id[ii]=matches[0]
  item['instance_index']=ii;item['query_indices']=matches
 # Independent oracle comparison.  The historical helper first pools each
 # semantic role to 16x16 and then takes max(role_grid).  That operation
 # undercounts a true pixel-level union when different roles occupy the same
 # patch.  Keep the historical result for provenance, but validate the new
 # required target against the sum of independently constructed role masks.
 oracle=np.asarray(oracle_joint[0],np.float32)
 delta=task_grid-oracle
 role_sum=role_grid.sum(axis=0,dtype=np.float32)
 role_max=role_grid.max(axis=0)
 pixel_union_role_sum_mae=float(np.abs(task_grid-role_sum).mean())
 legacy_role_oracle_residual_mae=float(np.abs(oracle-role_max).mean())
 cross_role_patch_overlap=np.maximum(role_sum-role_max,0.0)
 explained_cross_role_patch_equivalents=float(cross_role_patch_overlap.sum())
 mixed_count=0
 if instance_pixels:
  occupancy=np.stack([fractional_grid(apply_mask_geometry(x,geometry))>0 for x in instance_pixels.values()])
  mixed_count=int(np.sum(occupancy.sum(axis=0)>1))
 audit={'pixel_foreground_fraction':float(fg_pixels.mean()),'unknown_pixel_fraction':float(unknown_pixels.mean()),
        'oracle_fg_patch_equivalents':float(oracle.sum()),'pixel_union_fg_patch_equivalents':float(task_grid.sum()),
        'unexplained_fg_patch_equivalents':float(np.maximum(delta,0).sum()),'missing_fg_patch_equivalents':float(np.maximum(-delta,0).sum()),
        'oracle_union_patch_mae':float(np.abs(delta).mean()),'legacy_rolewise_oracle_patch_mae':legacy_role_oracle_residual_mae,
        'pixel_union_vs_independent_role_sum_patch_mae':pixel_union_role_sum_mae,
        'expected_cross_role_pooling_underestimate_patch_equivalents':explained_cross_role_patch_equivalents,
        'mixed_instance_patch_count':mixed_count,
        'foreground_instances':int(len(instance_meta)),'visible_foreground_instances':int(sum(x['visibility_status']=='visible' for x in instance_meta))}
 return {'task_fg':task_grid,'task_fg_pixels':fg_pixels,'valid':valid_grid,'query_targets':query_grid.astype(np.float16),'query_valid':query_valid,
         'query_role_ids':query_role_ids,'roles':role_grid.astype(np.float16),'instance_targets':inst_targets,
         'instance_valid':inst_valid,'instance_roles':inst_roles_id,'instance_query_ids':inst_query_id,
         'instance_meta':instance_meta,'audit':audit}
def file_bddl(suite,name):return Path('/opt/LIBERO/libero/libero/bddl_files')/suite/(name.replace('_demo.hdf5','.bddl'))
def task_instruction(h5path):
 with h5py.File(h5path,'r') as f:
  raw=f['data'].attrs.get('problem_info','{}')
  if isinstance(raw,bytes):raw=raw.decode()
  try:info=json.loads(raw)
  except Exception:info={}
  return str(info.get('language_instruction') or '')
def replace_unreplayable_terminal_samples(samples,assignments):
 """Replace terminal obs rows without a stored state t+1, preserving count."""
 by_demo={}
 for row in samples:by_demo.setdefault((row['task_id'],row['demo']),[]).append(row)
 replacements=[];result=[]
 for (task_id,demo),group in by_demo.items():
  assignment=assignments[task_id]
  with h5py.File(assignment['hdf5_path'],'r') as f:
   g=f[f'data/{demo}'];nobs=len(g['obs/agentview_rgb']);nstates=len(g['states'])
   if nobs!=nstates:raise RuntimeError(f'Expected LIBERO obs/state row counts to match before offset for {task_id}/{demo}: obs={nobs} states={nstates}')
   bad=[r for r in group if int(r['frame_index'])+1>=nstates]
   used={int(r['frame_index']) for r in group if r not in bad}
   for row in sorted(bad,key=lambda r:r['uid']):
    candidates=[ix for ix in range(max(0,nstates-1)) if ix not in used]
    if not candidates:raise RuntimeError(f'No unused state-aligned replacement observation for terminal row {row["uid"]}')
    def rank(ix):
     distance=min((abs(ix-j) for j in used),default=nstates)
     tie=hashlib.sha256(f'{SEED}:{row["uid"]}:{ix}'.encode()).hexdigest()
     return distance,tie
    new_ix=max(candidates,key=rank);used.add(new_ix)
    new=dict(row);new['frame_index']=int(new_ix);new['uid']=f'libero:{task_id}:{demo}:{new_ix}'
    new['image_sha256']=hashlib.sha256(np.asarray(g['obs/agentview_rgb'][new_ix]).tobytes()).hexdigest()
    new['replaces_terminal_unpaired_observation']=row['uid']
    replacements.append({'replaced_uid':row['uid'],'replacement_uid':new['uid'],'task_id':task_id,'demo':demo,
                         'old_observation_index':int(row['frame_index']),'new_observation_index':int(new_ix),
                         'mapped_state_index':int(new_ix)+1})
    result.append(new)
   result.extend(r for r in group if r not in bad)
 if len(result)!=len(samples) or len({r['uid'] for r in result})!=len(result):
  raise RuntimeError('Terminal observation replacement changed row count or introduced duplicate image UIDs')
 return result,replacements
def historical_excluded():
 excluded={}
 sources=(BENCH,ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_multicategory_libero/frame_manifest.json',ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_siglip/training_v2_dense_20261118/libero_ground_truth_e2_completion/libero_task_manifest.json')
 for p in sources:
  if not p.is_file():continue
  d=json.loads(p.read_text());rows=d.get('selection',d.get('frame_records',d.get('tasks',[])))
  for r in rows:
   task=r.get('task_id') or f"{r.get('suite')}/{r.get('task',r.get('task_name',''))}"
   demo=str(r.get('demo',''))
   if task and demo:excluded.setdefault(task,set()).add(demo)
   elif task and (r.get('split') in ('heldout','held_out','evaluation','test') or 'task_id' in r):excluded.setdefault(task,set())
 return excluded
def select_official_tasks(existing_ids, historical_ids, download=True):
 from huggingface_hub import HfApi, hf_hub_download
 api=HfApi();plan_path=OUT/'dataset_plan_preflight.json'
 cached_plan=None
 candidates=[]
 if plan_path.is_file():
  candidate_plan=json.loads(plan_path.read_text())
  if candidate_plan.get('source_dataset')==HF_REPO and candidate_plan.get('revision')==HF_REV:
   cached_plan=candidate_plan
 if cached_plan:
  # The deterministic official-revision plan was already recorded before
  # download. Reuse it on resume; this avoids repeatedly hitting the Hub API.
  train_plan=[tuple(x) for x in cached_plan['training_tasks']]
  final_plan=[tuple(x) for x in cached_plan['task_disjoint_final_tasks']]
  task_rows=train_plan+final_plan
  if any(row[2] in existing_ids or row[2] in historical_ids for row in train_plan):
   raise RuntimeError('Cached training task plan intersects prior/historical task identities')
  if {row[2] for row in train_plan}&{row[2] for row in final_plan}:
   raise RuntimeError('Cached task-disjoint final split overlaps training task identities')
 else:
  paths=api.list_repo_files(HF_REPO,repo_type='dataset',revision=HF_REV)
  candidates=[]
  for rel in paths:
   m=re.fullmatch(r'(libero_10|libero_90)/([^/]+_demo\.hdf5)',rel)
   if not m:continue
   suite,name=m.groups();tid=f'{suite}/{name[:-10]}'
   if tid in existing_ids or tid in historical_ids:continue
   bddl=file_bddl(suite,name)
   if bddl.is_file():candidates.append((suite,name,tid,str(bddl)))
 # Stable lexical-diversity selection reduces redundant object/action wording.
 candidates.sort(key=lambda x:hashlib.sha256((str(SEED)+x[2]).encode()).hexdigest())
 stop={'the','and','put','place','pick','up','in','on','to','it','of','a','an','with','from','into','right','left','top','bottom','front','back','side','close','open','move','turn','off'}
 def words(x):return set(re.findall(r'[a-z]+',x[1].lower().replace('_demo.hdf5','')))-stop
 def diverse(pool,k,seeded=()):
  chosen=list(seeded);remaining=list(pool);out=[]
  while remaining and len(out)<k:
   if not chosen:pick=remaining[0]
   else:
    def score(x):
     wx=words(x);jac=[]
     for y in chosen:
      wy=words(y);jac.append(len(wx&wy)/max(1,len(wx|wy)))
     novelty=len(wx-set().union(*(words(y) for y in chosen)))
     return (min((1-j for j in jac),default=0)+0.02*novelty,hashlib.sha256((str(SEED)+x[2]).encode()).hexdigest())
    pick=max(remaining,key=score)
   remaining.remove(pick);chosen.append(pick);out.append(pick)
  return out
 # Four LIBERO-10 plus eight LIBERO-90 training tasks; six further novel task
 # identities form the task-disjoint final holdout.
 if cached_plan:
  train,final=train_plan,final_plan
 else:
  train=diverse([x for x in candidates if x[0]=='libero_10'],4)
  train.extend(diverse([x for x in candidates if x[0]=='libero_90'],8,seeded=train))
  if len(train)!=12:raise RuntimeError(f'Only {len(train)}/12 compatible new train tasks have official HDF5+installed BDDL')
  used={x[2] for x in train};final=diverse([x for x in candidates if x[0]=='libero_90' and x[2] not in used],6,seeded=train)
  if len(final)<6:final.extend(diverse([x for x in candidates if x[2] not in used and x[2] not in {a[2] for a in final}],6-len(final),seeded=train+final))
  if len(final)!=6:raise RuntimeError(f'Only {len(final)}/6 new task-disjoint evaluation tasks available')
 free=shutil.disk_usage(CACHE if CACHE.exists() else '/opt/openvla/cache').free
 metas=[]
 for suite,name,tid,bddl in train+final:
  rel=f'{suite}/{name}';dst=CACHE/'hdf5'/rel
  cache_meta=CACHE/'hdf5/.cache/huggingface/download'/f'{rel}.metadata'
  if dst.is_file() and cache_meta.is_file():
   meta_lines=cache_meta.read_text().splitlines();revision=meta_lines[0] if meta_lines else '';etag=meta_lines[1].strip('"') if len(meta_lines)>1 else ''
   if revision!=HF_REV or not re.fullmatch(r'[0-9a-f]{64}',etag):raise RuntimeError(f'Cached Hugging Face metadata is not pinned to expected revision/checksum: {rel}')
   size_bytes=dst.stat().st_size;expected_sha=etag
  else:
   info=api.get_paths_info(HF_REPO,[rel],repo_type='dataset',revision=HF_REV)[0];lfs=getattr(info,'lfs',None)
   if not lfs:raise RuntimeError(f'Official LFS checksum missing: {rel}')
   size_bytes=int(info.size);expected_sha=str(lfs.sha256)
  metas.append({'suite':suite,'file_name':name,'task_id':tid,'bddl_path':bddl,'repo_path':rel,'size_bytes':size_bytes,'sha256':expected_sha,'hdf5_sha256':expected_sha,'instruction':''})
 required=sum(x['size_bytes'] for x in metas)
 if free<required+20*(1<<30):raise RuntimeError(f'Insufficient disk for selected official demos: {free} free, {required} downloads + 20 GiB reserve')
 if not download:return train,final,metas
 def fetch_one(row):
  dst=CACHE/'hdf5'/row['repo_path'];dst.parent.mkdir(parents=True,exist_ok=True)
  valid=dst.is_file() and dst.stat().st_size==row['size_bytes'] and sha(dst)==row['sha256']
  if not valid:
   src=Path(hf_hub_download(repo_id=HF_REPO,repo_type='dataset',filename=row['repo_path'],revision=HF_REV,local_dir=str(CACHE/'hdf5')))
   if src.resolve()!=dst.resolve():dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
   if dst.stat().st_size!=row['size_bytes'] or sha(dst)!=row['sha256']:raise RuntimeError(f'Official HDF5 checksum mismatch: {row["repo_path"]}')
  row['hdf5_path']=str(dst);row['instruction']=task_instruction(dst)
  if not row['instruction']:raise RuntimeError(f'HDF5 has no language instruction: {row["repo_path"]}')
  row['bddl_path']=str(file_bddl(row['suite'],row['file_name']))
  return row
 from concurrent.futures import ThreadPoolExecutor, as_completed
 OUT.mkdir(parents=True,exist_ok=True)
 atomic_json(OUT/'RUN_STATUS.json',{'state':'running','stage':'download_official_hdf5','files_total':len(metas),'files_complete':0,'download_size_bytes':required,'mirror':'https://hf-mirror.com','updated_unix':time.time()})
 completed=0
 with ThreadPoolExecutor(max_workers=4,thread_name_prefix='libero-h5') as pool:
  futures=[pool.submit(fetch_one,row) for row in metas]
  for future in as_completed(futures):
   row=future.result();completed+=1
   atomic_json(OUT/'RUN_STATUS.json',{'state':'running','stage':'download_official_hdf5','files_total':len(metas),'files_complete':completed,'current_file':row['repo_path'],'download_size_bytes':required,'mirror':'https://hf-mirror.com','updated_unix':time.time()})
   print(f'[HDF5_DOWNLOAD] {completed}/{len(metas)} {row["repo_path"]} SHA256 verified',flush=True)
 by_id={row['task_id']:row for row in metas}
 return [by_id[x[2]] for x in train],[by_id[x[2]] for x in final],metas
def prepare_replay_env(helper,task,xml):
 """Load the exact recorded scene; allow one verified BDDL/XML name alias.

 The official demonstrations use ``salad_dressing_1`` in the saved MuJoCo
 XML while this installed LIBERO BDDL calls that same instance
 ``new_salad_dressing_1``. A fresh BDDL scene is not an acceptable substitute
 because its qpos ordering / scene initialization can differ. For this one
 known naming mismatch, use a temporary BDDL copy with only that object name
 rewritten, then load the unchanged recorded XML and replay its exact state.
 The returned instance ordering follows the recorded XML; callers canonicalize
 the one alias for annotation lookup.
 """
 import tempfile
 from libero.libero.envs import SegmentationRenderEnv
 bddl=Path(task.get('bddl_path') or (Path('/opt/LIBERO')/'libero/libero/bddl_files'/task['suite']/(task['file_name'].removesuffix('_demo.hdf5')+'.bddl')))
 original=bddl.read_text()
 # Detect the known alias before constructing an environment. A failed
 # partial reset can leave MuJoCo/EGL process state dirty, so do not first
 # instantiate the incompatible BDDL and then retry.
 bddl_uses_new='new_salad_dressing_1' in original
 xml_uses_new='new_salad_dressing_1_g' in xml
 xml_uses_old=('salad_dressing_1_g' in xml and not xml_uses_new)
 alias_from=alias_to=None
 if bddl_uses_new and xml_uses_old:
  alias_from,alias_to='new_salad_dressing','salad_dressing'
  instance_aliases={'salad_dressing_1':'new_salad_dressing_1'}
 elif (not bddl_uses_new) and xml_uses_new and 'salad_dressing_1' in original:
  alias_from,alias_to='salad_dressing','new_salad_dressing'
  instance_aliases={'new_salad_dressing_1':'salad_dressing_1'}
 if alias_from is not None:
  temp_dir=tempfile.TemporaryDirectory(prefix='e3_bddl_alias_')
  temp_bddl=Path(temp_dir.name)/bddl.name
  if alias_from not in original:raise RuntimeError(f'Expected BDDL alias source {alias_from!r} missing')
  temp_bddl.write_text(original.replace(alias_from,alias_to))
  env=SegmentationRenderEnv(bddl_file_name=str(temp_bddl),robots=['Panda'],controller='OSC_POSE',
   use_camera_obs=True,has_renderer=False,has_offscreen_renderer=True,render_camera='agentview',
   camera_names=['agentview'],camera_heights=224,camera_widths=224,camera_depths=False,
   camera_segmentations='instance',control_freq=20,horizon=1000,ignore_done=True,
   hard_reset=True,renderer='mujoco')
  try:
   names=helper.prepare_demo_env(env,xml,libero_root=Path('/opt/LIBERO'),robosuite_root=Path('/opt/robosuite'))
   env_alias=next(iter(instance_aliases))
   if env_alias not in names:raise RuntimeError(f'Recorded XML alias load lacks expected instance {env_alias}: {names}')
   env._e3_temp_bddl_dir=temp_dir;env._e3_instance_aliases=instance_aliases
   return env,names,'recorded_model_xml_with_verified_bddl_name_alias'
  except Exception:
   env.close();temp_dir.cleanup();raise
 env,_=helper.setup_segmentation_env(task,Path('/opt/LIBERO'),224)
 try:
  names=helper.prepare_demo_env(env,xml,libero_root=Path('/opt/LIBERO'),robosuite_root=Path('/opt/robosuite'))
  env._e3_temp_bddl_dir=None;env._e3_instance_aliases={}
  return env,names,'recorded_model_xml'
 except ValueError as exc:
  env.close();raise

def canonical_instance_names(env,names,task):
 """Map a verified environment/XML alias back to the official BDDL instance."""
 aliases=getattr(env,'_e3_instance_aliases',{})
 bddl=Path(task.get('bddl_path') or (Path('/opt/LIBERO')/'libero/libero/bddl_files'/task['suite']/(task['file_name'].removesuffix('_demo.hdf5')+'.bddl'))).read_text()
 canonical=[aliases.get(name,name) for name in names]
 if len(canonical)!=len(set(canonical)):
  raise RuntimeError(f'Instance alias is not one-to-one: {canonical}')
 for source,target in aliases.items():
  if source not in names or target not in bddl:
   raise RuntimeError(f'Alias provenance check failed: {source} -> {target}')
 return canonical

def direct_mapping_audit(env,obs,instance_names,size):
 """Validate same-state camera orientation with tiny RGB tolerance and exact IDs."""
 from robosuite import macros
 from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
 conv=IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
 sim=env.env.sim;model=env.env.model
 raw=sim.render(camera_name='agentview',width=size,height=size,depth=False)
 if isinstance(raw,tuple):raw=raw[0]
 direct_rgb=raw[::conv,:,:]
 obs_rgb=np.asarray(obs['agentview_image'])
 if direct_rgb.shape!=obs_rgb.shape:raise RuntimeError(f'Direct RGB shape mismatch: {direct_rgb.shape}/{obs_rgb.shape}')
 rgb_diff=np.abs(direct_rgb.astype(np.int16)-obs_rgb.astype(np.int16))
 rgb_mae=float(rgb_diff.mean());rgb_max=int(rgb_diff.max());rgb_changed=int(np.count_nonzero(np.any(rgb_diff!=0,axis=-1)))
 # MuJoCo's repeated EGL render can differ at a handful of edge pixels even
 # without a state change. Require very low aggregate error and a tiny changed
 # pixel fraction; orientation/camera mismatches exceed this by orders.
 if rgb_mae>0.05 or rgb_changed>max(16,int(size*size*0.0005)):
  candidates={'raw':raw,'vertical':raw[::-1],'horizontal':raw[:,::-1],'both':raw[::-1,::-1]}
  orientation_mae={key:float(np.abs(value.astype(np.int16)-obs_rgb.astype(np.int16)).mean()) for key,value in candidates.items()}
  raise RuntimeError(f'Same-state direct RGB render is not aligned: MAE={rgb_mae:.5f}, max_channel_diff={rgb_max}, changed_pixels={rgb_changed}, convention={conv}, candidates={orientation_mae}')
 raw_seg=sim.render(camera_name='agentview',width=size,height=size,depth=False,segmentation=True)
 if isinstance(raw_seg,tuple):raw_seg=raw_seg[0]
 if raw_seg.ndim!=3 or raw_seg.shape[-1]<2:raise RuntimeError(f'Unexpected segmentation render shape {raw_seg.shape}')
 raw_geom=raw_seg[::conv,:,1]
 name_to_idx={name:i for i,name in enumerate(instance_names)}
 geom_to_idx={int(gid):name_to_idx[name] for gid,name in model.geom_ids_to_instances.items() if name in name_to_idx}
 expected=np.fromiter((geom_to_idx.get(int(g),-1) for g in raw_geom.ravel()),dtype=np.int32,count=raw_geom.size).reshape(size,size)+1
 actual=np.asarray(obs['agentview_segmentation_instance']).squeeze(-1).astype(np.int32)
 if expected.shape!=actual.shape:
  raise RuntimeError(f'Same-state geom-to-instance map shape mismatch: {expected.shape}/{actual.shape}')
 label_diff=expected!=actual;label_changed=int(label_diff.sum())
 label_limit=max(8,int(size*size*0.0002))
 if label_changed>label_limit:
  pairs,counts=np.unique(np.stack((expected[label_diff],actual[label_diff]),axis=1),axis=0,return_counts=True)
  raise RuntimeError(f'Same-state geom-to-instance map differs beyond boundary tolerance: pixels={label_changed}>{label_limit}, pairs={list(zip(pairs.tolist(),counts.tolist()))}')
 return {'image_convention':str(macros.IMAGE_CONVENTION),'vertical_slice_step':conv,
  'rgb_direct_render_mae':rgb_mae,'rgb_direct_render_max_channel_diff':rgb_max,
  'rgb_direct_render_changed_pixels':rgb_changed,'rgb_direct_render_aligned':True,
  'direct_geom_to_instance_changed_pixels':label_changed,'direct_geom_to_instance_boundary_tolerance':label_limit,
  'direct_geom_to_instance_mapping_valid':True,'rendered_label_convention':'instance_order_index + 1; 0 background',
  'environment_instance_name_order':instance_names}

def render_demo(helper,task,demo,indices,split,records_out,old_image_paths=None,source_uid_by_frame=None):
 from PIL import Image
 sys.path[:0]=['/opt/LIBERO','/opt/robosuite']
 from libero.libero import benchmark
 shard=CACHE/'label_shards_aligned_v3'/split/slug(task['task_id'])/f'{demo}.npz'
 if shard.is_file():
  with np.load(shard,allow_pickle=False) as z:
   meta=json.loads(str(z['metadata'].item()))
   if meta.get('annotation_schema_version')==3 and meta.get('hdf5_sha256')==task['hdf5_sha256'] and meta.get('frame_indices')==[int(x) for x in indices] and meta.get('state_alignment')=='observation_t_to_state_t_plus_1':
    valid=np.asarray(z['valid'],np.float16);task_fg=np.asarray(z['task_fg'],np.float16);qt=np.asarray(z['query_targets'],np.float16);roles=np.asarray(z['roles'],np.float16)
    if valid.shape!=(len(indices),256) or task_fg.shape!=valid.shape or qt.shape!=(len(indices),MAX_Q,256) or roles.shape!=(len(indices),7,256):raise RuntimeError(f'Corrupt label shard {shard}')
    for j,old in enumerate(meta['records']):
     row=dict(old);row['valid']=valid[j];row['task_fg']=task_fg[j];row['query_targets']=qt[j];row['roles']=roles[j]
     row['query_valid']=np.asarray(z['query_valid'][j],np.uint8);row['query_role_ids']=np.asarray(z['query_role_ids'][j],np.int8)
     row['instance_targets']=np.asarray(z['instance_targets'][j],np.float16);row['instance_valid']=np.asarray(z['instance_valid'][j],np.uint8)
     row['instance_roles']=np.asarray(z['instance_roles'][j],np.int8);row['instance_query_ids']=np.asarray(z['instance_query_ids'][j],np.int8);records_out.append(row)
  if records_out and records_out[-1].get('task_id')==task['task_id'] and records_out[-1].get('demo')==demo and records_out[-1].get('split')==split:
   st={'state':'running','stage':'render_oracle_labels','completed_label_frames':len(records_out),'current':f'{task["task_id"]}/{demo}','resumed_shard':str(shard),'updated_unix':time.time()};atomic_json(OUT/'RUN_STATUS.json',st)
   print(f'[LABELS_RESUME] {split} {task["task_id"]}/{demo} frames={len(indices)} total={len(records_out)}',flush=True);return
 env=None
 try:
  with h5py.File(task['hdf5_path'],'r') as f:
   g=f[f'data/{demo}'];states=np.asarray(g['states'],np.float64);obs_count=len(g['obs/agentview_rgb']);xml=g.attrs['model_file']
   if isinstance(xml,bytes):xml=xml.decode()
  state_indices=[int(ix)+1 for ix in indices]
  if not len(indices) or min(indices)<0 or max(indices)>=obs_count or max(state_indices)>=len(states):raise RuntimeError(f'Observation/state alignment index out of bounds: {task["task_id"]}/{demo}; obs={obs_count} state={len(states)} requested={indices} mapped={state_indices}')
  env,names_internal,replay_mode=prepare_replay_env(helper,task,xml)
  names=canonical_instance_names(env,names_internal,task)
  if states.shape[1]!=env.env.sim.get_state().flatten().shape[0]:raise RuntimeError(f'HDF5 simulator state width mismatch: {task["task_id"]}/{demo}')
  with h5py.File(task['hdf5_path'],'r') as source_file:
   source_rgb={int(ix):np.asarray(source_file[f'data/{demo}/obs/agentview_rgb'][int(ix)]).copy() for ix in indices}
  role_info=helper.parse_bddl_roles(Path(task['bddl_path']));helper.add_instruction_named_fixtures(role_info,task['instruction'])
  geometry={'resize_size':[224,224],'resize_interpolation':3,'crop_size':(224,224),'letterbox':False,'letterbox_fill':None,'resize_strategy':'resize-naive','processor_type':'PrismaticImageProcessor'}
  from robosuite import macros
  from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
  image_convention=IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
  for j,(ix,state_ix) in enumerate(zip(indices,state_indices)):
   env.env.sim.set_state_from_flattened(states[state_ix]);env.env.sim.forward();env.check_success();env.env._post_process();env.env._update_observables(force=True)
   obs=env.env._get_observations();rgb=np.asarray(obs['agentview_image']).copy();seg=np.asarray(obs['agentview_segmentation_instance']).squeeze(-1).astype(np.int32)
   if rgb.shape!=(224,224,3) or seg.shape!=(224,224):raise RuntimeError(f'Unexpected paired render RGB/seg shape: {rgb.shape}/{seg.shape}')
   direct128=env.env.sim.render(camera_name='agentview',width=128,height=128,depth=False)
   if isinstance(direct128,tuple):direct128=direct128[0]
   direct128=np.asarray(direct128)[::image_convention].copy()
   source_mae_128=float(np.abs(direct128.astype(np.float32)-source_rgb[int(ix)].astype(np.float32)).mean())
   if source_mae_128>4.0:
    raise RuntimeError(f'Official observation/state mapping RGB error too high for {task["task_id"]}/{demo}: obs_index={ix}, state_index={state_ix}, 128px MAE={source_mae_128:.3f}/255 (>4.0)')
   if j==0:
    # Verify exact RGB orientation and instance-ID mapping against the direct
    # MuJoCo camera/geom render for this same restored simulator state.
    # Snapshot before another MuJoCo render: some robosuite versions reuse
    # the observable image buffer, so a subsequent raw render can mutate it.
    audit_obs={'agentview_image':rgb,'agentview_segmentation_instance':seg[...,None].copy()}
    mapping_audit=direct_mapping_audit(env,audit_obs,names_internal,224);mapping_audit['replay_mode']=replay_mode
    mapping_audit['canonical_instance_name_order']=names
   oracle_masks,_,joint=helper.grid_masks(seg,names,role_info,geometry)
   specs=query_specs(helper,task['instruction'],role_info,names)
   targets=build_pixel_targets(helper,seg,names,role_info,specs,geometry,joint)
   audit=targets['audit']
   # Validate both independent paths: (1) pixel-level union equals the sum of
   # disjoint role occupancies, and (2) the historical rolewise-max oracle is
   # reproduced exactly.  Their raw difference is expected where multiple
   # roles share a patch; it is recorded, not incorrectly treated as label
   # corruption.
   if (audit['pixel_union_vs_independent_role_sum_patch_mae']>1e-6 or
       audit['legacy_rolewise_oracle_patch_mae']>1e-6):
    raise RuntimeError(f'Pixel-union/role-oracle validation failed {task["task_id"]}/{demo}/{ix}: {audit}')
   if split=='train_new' and j==0:
    # Compact human QA: one same-state RGB/label panel from every added task.
    from PIL import Image,ImageDraw
    qa=OUT/'annotation_qa';qa.mkdir(parents=True,exist_ok=True)
    rgb_img=Image.fromarray(rgb);fg=np.asarray(targets['task_fg_pixels'],np.uint8)*255
    fg_img=Image.fromarray(fg).convert('RGB');overlay=np.asarray(rgb,dtype=np.float32).copy();overlay[fg>0]=.55*overlay[fg>0]+.45*np.array([0,255,0],np.float32);overlay=Image.fromarray(np.uint8(np.clip(overlay,0,255)))
    panel=Image.new('RGB',(672,250),'white');panel.paste(rgb_img,(0,26));panel.paste(fg_img,(224,26));panel.paste(overlay,(448,26));draw=ImageDraw.Draw(panel);draw.text((4,6),f'{task["task_id"]} / {demo} / frame {ix}',fill='black');draw.text((228,6),'pixel union FG',fill='black');draw.text((452,6),'same-state overlay',fill='black')
    panel.save(qa/f'{slug(task["task_id"])}.png')
   uid=f'{split}:{task["task_id"]}:{demo}:{int(ix)}'; imgpath=None
   if old_image_paths is not None:imgpath=old_image_paths.get((task['task_id'],demo,int(ix)))
   if imgpath and Path(imgpath).is_file():
    source=Image.open(imgpath).convert('RGB')
    if source.size!=(128,128):raise RuntimeError(f'Old Stage-1 image is not original 128px observation: {uid} {source.size}')
    image_mae=float(np.abs(np.asarray(source).astype(np.float32)-source_rgb[int(ix)].astype(np.float32)).mean())
    if image_mae>2.0:raise RuntimeError(f'Old Stage-1 feature image differs from its HDF5 observation for {uid}: {image_mae:.3f}/255')
   else:
    imgpath=CACHE/'images'/f'{hashlib.sha256(uid.encode()).hexdigest()[:24]}.jpg';Path(imgpath).parent.mkdir(parents=True,exist_ok=True);Image.fromarray(source_rgb[int(ix)]).save(imgpath,quality=100,subsampling=0)
   source_uid=source_uid_by_frame.get(int(ix)) if source_uid_by_frame else None
   records_out.append({'uid':uid,'source_uid':source_uid,'split':split,'task_id':task['task_id'],'suite':task['suite'],'demo':demo,'frame_index':int(ix),'simulator_state_index':int(state_ix),'state_observation_alignment':'observation_t_to_state_t_plus_1','image_path':str(imgpath),'instruction':task['instruction'],'queries':specs,'instance_annotations':targets['instance_meta'],'pixel_audit':targets['audit'],'replay_mode':replay_mode,'rgb_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),'hdf5_rgb_sha256':hashlib.sha256(source_rgb[int(ix)].tobytes()).hexdigest(),'same_observation_direct_128_rgb_mae':source_mae_128,'hdf5_sha256':task['hdf5_sha256'],'instance_names':names,'environment_instance_names':names_internal,'mapping_audit':mapping_audit if j==0 else None,
    'valid':targets['valid'].astype(np.float16),'task_fg':targets['task_fg'].astype(np.float16),'query_targets':targets['query_targets'],'query_valid':targets['query_valid'],'query_role_ids':targets['query_role_ids'],'roles':targets['roles'],'instance_targets':targets['instance_targets'],'instance_valid':targets['instance_valid'],'instance_roles':targets['instance_roles'],'instance_query_ids':targets['instance_query_ids']})
  newrows=records_out[-len(indices):]
  serial=[{k:v for k,v in r.items() if k not in ('valid','task_fg','query_targets','roles','query_valid','query_role_ids','instance_targets','instance_valid','instance_roles','instance_query_ids')} for r in newrows]
  atomic_npz(shard,valid=np.stack([r['valid'] for r in newrows]),task_fg=np.stack([r['task_fg'] for r in newrows]),query_targets=np.stack([r['query_targets'] for r in newrows]),query_valid=np.stack([r['query_valid'] for r in newrows]),query_role_ids=np.stack([r['query_role_ids'] for r in newrows]),roles=np.stack([r['roles'] for r in newrows]),instance_targets=np.stack([r['instance_targets'] for r in newrows]),instance_valid=np.stack([r['instance_valid'] for r in newrows]),instance_roles=np.stack([r['instance_roles'] for r in newrows]),instance_query_ids=np.stack([r['instance_query_ids'] for r in newrows]),metadata=np.asarray(json.dumps({'annotation_schema_version':3,'state_alignment':'observation_t_to_state_t_plus_1','hdf5_sha256':task['hdf5_sha256'],'frame_indices':[int(x) for x in indices],'state_indices':[int(x)+1 for x in indices],'records':serial},sort_keys=True)))
  st={'state':'running','stage':'render_oracle_labels','completed_label_frames':len(records_out),'current':f'{task["task_id"]}/{demo}','updated_unix':time.time()};atomic_json(OUT/'RUN_STATUS.json',st)
  print(f'[LABELS] {split} {task["task_id"]}/{demo} frames={len(indices)} total={len(records_out)}',flush=True)
 finally:
  if env is not None:
   env.close()
   temp_dir=getattr(env,'_e3_temp_bddl_dir',None)
   if temp_dir is not None:temp_dir.cleanup()
def main():
 import argparse
 from dns_patch import install as install_process_local_doh
 install_process_local_doh()
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--plan-only',action='store_true');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
 helper=helper_load();old=json.loads((S1/'libero_dataset_manifest.json').read_text());old_samples=old['selected_training_samples'];assign={x['task_id']:x for x in old['assignments']}
 old_samples,terminal_replacements=replace_unreplayable_terminal_samples(old_samples,assign)
 # Recreate only annotations for the exact 8k existing Stage-1 training UIDs.
 old_ids={x['task_id'] for x in old_samples};excluded=historical_excluded();historical_ids=set(excluded)
 if a.plan_only:
  train_plan,final_plan,download_meta=select_official_tasks(old_ids,historical_ids,download=False)
  plan={'source_dataset':HF_REPO,'revision':HF_REV,'training_tasks':train_plan,'task_disjoint_final_tasks':final_plan,'download_size_bytes':sum(x['size_bytes'] for x in download_meta),'download_file_count':len(download_meta),'task_disjoint_old_task_count':len(old_ids&historical_ids),'historical_excluded_task_count':len(historical_ids)}
  atomic_json(OUT/'dataset_plan_preflight.json',plan);print(json.dumps({'train_tasks':len(train_plan),'final_tasks':len(final_plan),'files':len(download_meta),'bytes':plan['download_size_bytes'],'train_suite_counts':{s:sum(x[0]==s for x in train_plan) for s in ('libero_10','libero_90')}}),flush=True);return
 train_tasks,final_tasks,downloads=([],[],[]) if a.smoke else select_official_tasks(old_ids,historical_ids)
 assignments=[]
 for task in train_tasks+final_tasks:
  pth=Path(task['hdf5_path'])
  with h5py.File(pth,'r') as f: demos=sorted(k for k in f['data'] if re.fullmatch(r'demo_\d+',k))
  rng=np.random.default_rng(SEED+int(hashlib.sha256(task['task_id'].encode()).hexdigest()[:8],16));perm=list(np.asarray(demos)[rng.permutation(len(demos))])
  if len(perm)<24:raise RuntimeError(f'Insufficient complete demonstrations in {task["task_id"]}: {len(perm)}')
  if task in train_tasks: assignment={'train_demos':perm[:16],'dev_demos':perm[16:20],'demo_holdout_demos':perm[20:24]}
  else: assignment={'final_demos':perm[:4]}
  assignments.append({**task,**assignment})
 # Check historical demonstration exclusions never intersect selected training rows.
 for row in old_samples:
  if row['demo'] in excluded.get(row['task_id'],set()):raise RuntimeError(f'Historical benchmark leakage in old train row {row["uid"]}')
 rows=[];status={'state':'running','stage':'render_oracle_labels','completed_frames':0,'target_old':len(old_samples),'target_new':8000};atomic_json(OUT/'RUN_STATUS.json',status)
 if a.smoke:
  sample=old_samples[:2]
 else:sample=old_samples
 task_info={}
 for tid,entry in assign.items():
  hp=Path(entry['hdf5_path']);ins=task_instruction(hp)
  task_info[tid]={'task_id':tid,'suite':entry['suite'],'file_name':hp.name,'hdf5_path':str(hp),'hdf5_sha256':entry['hdf5_sha256'],'instruction':ins,'bddl_path':str(file_bddl(entry['suite'],hp.name))}
 src_records=json.loads(Path('/opt/openvla/cache/datasets/object_centric_slot_attention_stage1/features/train/records.json').read_text())
 uidmap={x['uid']:x['image_path'] for x in src_records}
 grouped={}
 for rec in sample:grouped.setdefault((rec['task_id'],rec['demo']),[]).append(rec)
 for (tid,demo),group in grouped.items():
  group.sort(key=lambda x:int(x['frame_index']));paths={(x['task_id'],x['demo'],int(x['frame_index'])):str(S1/'libero_train'/f'{hashlib.sha256(x["uid"].encode()).hexdigest()[:24]}.jpg') for x in group}
  # Existing source image naming is UID-derived; fall back to records.json mapping if needed.
  image_paths={(x['task_id'],x['demo'],int(x['frame_index'])):uidmap.get(x['uid']) for x in group}
  begin=len(rows);render_demo(helper,task_info[tid],demo,[int(x['frame_index']) for x in group],'train_old',rows,image_paths)
  for rec,src in zip(rows[begin:],group):rec['source_uid']=src['uid']
  status['completed_frames']=len(rows);atomic_json(OUT/'RUN_STATUS.json',status)
 # Full mode: new training and development on task identities selected above.
 if not a.smoke:
  for task in [x for x in assignments if 'train_demos' in x]:
   for di,demo in enumerate(task['train_demos']):
    with h5py.File(task['hdf5_path'],'r') as f:n=len(f[f'data/{demo}/states'])
    quota=8000//(12*16)+(1 if (assignments.index(task)*16+di)<(8000%(12*16)) else 0)
    with h5py.File(task['hdf5_path'],'r') as f:nobs=len(f[f'data/{demo}/obs/agentview_rgb'])
    valid_obs=min(n,nobs)-1
    if valid_obs<quota:raise RuntimeError(f'Not enough state-aligned observations for {task["task_id"]}/{demo}: {valid_obs} for quota {quota}')
    indices=np.unique(np.rint(np.linspace(0,valid_obs-1,quota)).astype(np.int32)).tolist()
    render_demo(helper,task,demo,indices,'train_new',rows)
   for demo in task['dev_demos']:
    with h5py.File(task['hdf5_path'],'r') as f:n=len(f[f'data/{demo}/states'])
    with h5py.File(task['hdf5_path'],'r') as f:nobs=len(f[f'data/{demo}/obs/agentview_rgb'])
    valid_obs=min(n,nobs)-1;indices=np.unique(np.rint(np.linspace(0,valid_obs-1,min(24,valid_obs))).astype(np.int32)).tolist();render_demo(helper,task,demo,indices,'development',rows)
   for demo in task['demo_holdout_demos']:
    with h5py.File(task['hdf5_path'],'r') as f:n=len(f[f'data/{demo}/states'])
    with h5py.File(task['hdf5_path'],'r') as f:nobs=len(f[f'data/{demo}/obs/agentview_rgb'])
    valid_obs=min(n,nobs)-1;indices=np.unique(np.rint(np.linspace(0,valid_obs-1,min(16,valid_obs))).astype(np.int32)).tolist();render_demo(helper,task,demo,indices,'demo_holdout',rows)
  for task in [x for x in assignments if 'final_demos' in x]:
   for demo in task['final_demos']:
    with h5py.File(task['hdf5_path'],'r') as f:n=len(f[f'data/{demo}/states'])
    with h5py.File(task['hdf5_path'],'r') as f:nobs=len(f[f'data/{demo}/obs/agentview_rgb'])
    valid_obs=min(n,nobs)-1;indices=np.unique(np.rint(np.linspace(0,valid_obs-1,min(24,valid_obs))).astype(np.int32)).tolist();render_demo(helper,task,demo,indices,'task_disjoint_final',rows)
 # Old image labels must retain exact source UID and task joins.
 old_row_lookup={r['source_uid']:r for r in rows if r['split']=='train_old'}
 if not a.smoke and len(old_row_lookup)!=8000:raise RuntimeError(f'Old train annotation coverage mismatch: {len(old_row_lookup)}/8000')
 train_new=sum(r['split']=='train_new' for r in rows)
 if not a.smoke and train_new!=8000:raise RuntimeError(f'New training row count {train_new}, expected 8000')
 # Materialize compact, row-aligned annotation arrays; do not put masks in JSON.
 label_path=CACHE/'labels_state_aligned_v3.npz';atomic_npz(label_path,
  query_targets_fp16=np.stack([r['query_targets'] for r in rows]),
  query_valid=np.stack([r['query_valid'] for r in rows]),
  query_role_ids=np.stack([r['query_role_ids'] for r in rows]),
  task_targets_fp16=np.stack([r['task_fg'] for r in rows]),
  valid_fp16=np.stack([r['valid'] for r in rows]),
  roles_fp16=np.stack([r['roles'] for r in rows]),
  instance_targets_fp16=np.stack([r['instance_targets'] for r in rows]),
  instance_valid=np.stack([r['instance_valid'] for r in rows]),
  instance_roles=np.stack([r['instance_roles'] for r in rows]),
  instance_query_ids=np.stack([r['instance_query_ids'] for r in rows]))
 meta_rows=[]
 for r in rows:
  meta_rows.append({k:v for k,v in r.items() if k not in ('valid','task_fg','query_targets','query_valid','query_role_ids','roles','instance_targets','instance_valid','instance_roles','instance_query_ids')})
 e2manifest=json.loads((ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_adaptation/dataset_manifest.json').read_text())
 e2_train_ids={t['task_id'] for t in e2manifest.get('tasks',[]) if t.get('splits',{}).get('train')}
 final_ids={x['task_id'] for x in assignments[12:]};new_train_ids={x['task_id'] for x in assignments[:12]}
 if final_ids&e2_train_ids or final_ids&old_ids or final_ids&new_train_ids:raise RuntimeError('Frozen final task IDs leak into E2/history or an E3 optimization split')
 frozen_tasks={'schema_version':1,'frozen_before_feature_extraction':True,'seed':SEED,'source_dataset':HF_REPO,'source_revision':HF_REV,'task_disjoint_final_task_ids':sorted(final_ids),'new_train_task_ids':sorted(new_train_ids),'old_stage1_train_task_ids':sorted(old_ids),'e2_warm_start_training_task_ids':sorted(e2_train_ids),'test_vs_e2_training_overlap':sorted(final_ids&e2_train_ids),'test_vs_old_training_overlap':sorted(final_ids&old_ids),'test_vs_new_training_overlap':sorted(final_ids&new_train_ids),'historical_30_dev_60_eval_manifest_sha256':sha(BENCH),'historical_protocol_preserved_separately':True}
 frozen_tasks['sha256']=hashlib.sha256(json.dumps(frozen_tasks,sort_keys=True,separators=(',',':')).encode()).hexdigest();atomic_json(OUT/'test_task_manifest.json',frozen_tasks)
 manifest={'schema_version':3,'status':'smoke' if a.smoke else 'labels_complete','seed':SEED,'state_observation_alignment':'official HDF5 obs[t] is captured after action[t] and pairs with recorded simulator states[t+1]; terminal obs without a stored t+1 state are replaced/excluded','terminal_observation_replacements':terminal_replacements,'old_stage1_manifest_sha256':sha(S1/'libero_dataset_manifest.json'),'e2_training_manifest_sha256':sha(ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_adaptation/dataset_manifest.json'),'test_task_manifest_sha256':frozen_tasks['sha256'],'historical_benchmark_excluded_demos':{k:sorted(v) for k,v in excluded.items()},'old_training_rows':len(old_row_lookup),'new_training_rows':train_new,'training_rows':len(old_row_lookup)+train_new,'training_task_identity_count':len(old_ids)+12,'new_training_task_assignments':assignments[:12],'task_disjoint_final_task_assignments':assignments[12:],'download_provenance':downloads,'labels_archive':str(label_path),'labels_sha256':sha(label_path),'records':meta_rows,'split_counts':{s:sum(r['split']==s for r in rows) for s in sorted(set(r['split'] for r in rows))},'annotation_contract':'pixel-resolution foreground union before fractional 16x16 pooling; canonical BDDL instance IDs and per-query visibility; unknown labels excluded','actions_applied':False}
 canonical=json.dumps(manifest,sort_keys=True,separators=(',',':')).encode();manifest['manifest_sha256']=hashlib.sha256(canonical).hexdigest();atomic_json(OUT/'dataset_manifest.json',manifest);atomic_json(CACHE/'dataset_manifest.json',manifest)
 # Compact integrity audits; no raw masks are copied into these JSON files.
 uids=[r['uid'] for r in meta_rows]
 train_tasks={r['task_id'] for r in rows if r['split'] in ('train_old','train_new')}
 dev_tasks={r['task_id'] for r in rows if r['split']=='development'}
 final_tasks_seen={r['task_id'] for r in rows if r['split']=='task_disjoint_final'}
 if len(uids)!=len(set(uids)): raise RuntimeError('Duplicate image UID in prepared dataset')
 if train_tasks & final_tasks_seen: raise RuntimeError(f'Task identity leakage into final split: {sorted(train_tasks & final_tasks_seen)}')
 if not a.smoke and (sum(r['split']=='train_old' for r in rows)!=8000 or train_new!=8000): raise RuntimeError('Training row count invariant failed')
 roles_arr=np.stack([r['roles'] for r in rows]).astype(np.float32)
 valid_arr=np.stack([r['valid'] for r in rows]).astype(np.float32)
 q_arr=np.stack([r['query_targets'] for r in rows]).astype(np.float32)
 task_arr=np.stack([r['task_fg'] for r in rows]).astype(np.float32)
 role_names=['manipulated_object','destination_object','task_fixture','context_object','robot_arm','robot_gripper','robot_mount']
 object_types_by_split={}
 for split_name in sorted(set(r['split'] for r in rows)):
  object_types_by_split[split_name]=sorted({x.get('canonical_object_type','unknown_type') for r in rows if r['split']==split_name for x in r.get('instance_annotations',[]) if x.get('visibility_status')=='visible' and x.get('canonical_object_type') not in ('unknown_type',None) and x.get('semantic_role') not in ('robot_arm','robot_gripper','robot_mount')})
 train_object_types=set(object_types_by_split.get('train_old',[]))|set(object_types_by_split.get('train_new',[]))
 object_type_audit={'train_visible_object_types':sorted(train_object_types),'development_visible_object_types':object_types_by_split.get('development',[]),'task_disjoint_final_visible_object_types':object_types_by_split.get('task_disjoint_final',[]),'final_types_unseen_during_training':sorted(set(object_types_by_split.get('task_disjoint_final',[]))-train_object_types),'final_unseen_type_count':len(set(object_types_by_split.get('task_disjoint_final',[]))-train_object_types),'interpretation':'Task identity holdout and object-type holdout are reported separately; final tasks may contain object types also seen in training.'}
 atomic_json(OUT/'object_type_split_audit.json',object_type_audit)
 role_valid={}
 for i,name in enumerate(role_names):
  area=(roles_arr[:,i]*valid_arr).sum(axis=1);present=area>0
  role_valid[name]={'present_rows':int(present.sum()),'mean_fractional_area_when_present':float(area[present].mean()) if present.any() else 0.0}
 role_valid_by_split={}
 for split_name in sorted(set(r['split'] for r in rows)):
  inds=np.asarray([r['split']==split_name for r in rows]);role_valid_by_split[split_name]={}
  for i,name in enumerate(role_names):
   area=(roles_arr[inds,i]*valid_arr[inds]).sum(axis=1);present=area>0
   role_valid_by_split[split_name][name]={'present_rows':int(present.sum()),'mean_fractional_area_when_present':float(area[present].mean()) if present.any() else 0.0}
 role_floor_source={'manipulated_objects':'manipulated_object','destination_objects':'destination_object','task_relevant_fixtures':'task_fixture'}
 role_floor_status={k:{'metric_role':v,'measurable':role_valid_by_split.get('development',{}).get(k,{}).get('present_rows',0)>0,
                       'development_visible_rows':role_valid_by_split.get('development',{}).get(k,{}).get('present_rows',0)}
                    for k,v in role_floor_source.items()}
 ann={'schema_version':2,'label_archive_sha256':manifest['labels_sha256'],'rows':len(rows),'valid_fraction_mean':float(valid_arr.mean()),'task_foreground_occupancy_mean_over_valid':float((task_arr*valid_arr).sum()/max(float(valid_arr.sum()),1e-9)),'empty_task_mask_rows':int(np.sum((task_arr*valid_arr).sum(axis=1)==0)),'role_valid_occupancy':role_valid,'role_valid_occupancy_by_split':role_valid_by_split,'development_role_floor_measurability':role_floor_status,'queries':{'max_valid_queries':int(max(len(r['queries']) for r in rows)),'mean_valid_queries':float(np.mean([len(r['queries']) for r in rows])),'empty_query_rows':int(np.sum((q_arr*valid_arr[:,None,:]).sum(axis=(1,2))==0)),'unmatched_or_ambiguous_query_count':int(sum(q.get('visibility_status') in ('ambiguous_role_union','missing_or_unresolved_label','occluded_or_out_of_view','confirmed_absent_in_bddl') for r in rows for q in r['queries']))},'unique_uids':len(set(uids)),'split_task_identity_counts':{'train':len(train_tasks),'development':len(dev_tasks),'task_disjoint_final':len(final_tasks_seen)},'train_final_task_overlap':sorted(train_tasks & final_tasks_seen),'new_train_task_assignments':assignments[:12],'new_final_task_assignments':assignments[12:],'actions_applied':False}
 train_demos={(r['task_id'],r['demo']) for r in rows if r['split']=='train_new'}
 dev_demos={(r['task_id'],r['demo']) for r in rows if r['split']=='development'}
 demo_holdout={(r['task_id'],r['demo']) for r in rows if r['split']=='demo_holdout'}
 audit={'schema_version':1,'seed':SEED,'uid_count':len(uids),'unique_uid_count':len(set(uids)),'train_rows':sum(r['split'] in ('train_old','train_new') for r in rows),'development_rows':sum(r['split']=='development' for r in rows),'demonstration_holdout_rows':sum(r['split']=='demo_holdout' for r in rows),'task_disjoint_final_rows':sum(r['split']=='task_disjoint_final' for r in rows),'train_task_ids':sorted(train_tasks),'development_task_ids':sorted(dev_tasks),'final_task_ids':sorted(final_tasks_seen),'train_final_task_disjoint':not bool(train_tasks & final_tasks_seen),'new_train_dev_demo_overlap':sorted(train_demos & dev_demos),'new_train_demo_holdout_overlap':sorted(train_demos & demo_holdout),'historical_stage1_train_rows_share_task_identities_with_earlier_experiments':True,'historical_benchmarks_excluded_by_demonstration_manifest':True,'old_stage1_data_train_demonstration_count':len({(r['task_id'],r['demo']) for r in rows if r['split']=='train_old'}),'new_train_demonstration_count':sum(len(x.get('train_demos',[])) for x in assignments[:12]),'new_development_demonstration_count':sum(len(x.get('dev_demos',[])) for x in assignments[:12]),'new_demo_holdout_demonstration_count':sum(len(x.get('demo_holdout_demos',[])) for x in assignments[:12]),'task_disjoint_final_demonstration_count':sum(len(x.get('final_demos',[])) for x in assignments[12:])}
 atomic_json(OUT/'annotation_validation.json',ann);atomic_json(OUT/'dataset_split_audit.json',audit)
 status={'state':'complete' if not a.smoke else 'smoke_complete','stage':'oracle_labels_complete','split_counts':manifest['split_counts'],'manifest_sha256':manifest['manifest_sha256']};atomic_json(OUT/'RUN_STATUS.json',status)
 print(json.dumps(status),flush=True)
if __name__=='__main__':main()
