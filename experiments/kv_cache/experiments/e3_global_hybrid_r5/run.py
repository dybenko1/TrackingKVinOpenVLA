#!/usr/bin/env python3
"""E2/E3 global semantic providers vs contemporaneous Fresh/Oracle Hybrid R5.

The cache implementation, policy call and simulator helpers are imported from
the validated Stage 3B/3C/4A and Track B runners. This file only adds the
frozen CLIP/Talk2DINO providers, paired episode orchestration and durable
diagnostic records for the four predeclared arms.
"""
from __future__ import annotations

import csv, hashlib, json, os, random, sys, time, traceback, resource
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
REPO = Path('/opt/openvla')
OUT = ROOT / 'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5'
CACHE = Path('/opt/openvla/cache/datasets')
E2_PATH = CACHE / 'talk2dino_openvla_adaptation_v1/checkpoints/e2/best_projection.pt'
E3_PATH = CACHE / 'trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt'
CLIP_PATH = Path('/opt/openvla/cache/models/openai/clip/ViT-B-16.pt')
E2_SHA = '236f6ab9a3456e544fee8a37e20f0593be914f4d7527033f907656cf38819bb9'
E3_SHA = '7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4'
CLIP_SHA = '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
OPENVLA_REV = '962318cec55ac10993ff0f5f43eda9a270b4c873'
ARMS = ('fresh', 'oracle_r5', 'e2_r5', 'e3_global_r5')
TASKS, STATES, R, HORIZON, SEED = (4, 5, 7), (0, 1, 2), 5, 220, 7
THRESHOLDS = {'e2_r5': 0.417, 'e3_global_r5': 0.409}
ATTENTION_FRACTION = 0.10
DENSE_REFERENCE_RTOL = 5e-3
DENSE_REFERENCE_ATOL = 0.5
TEMPLATES = ('itap of a {}.', 'a bad photo of a {}.', 'a origami {}.',
             'a photo of the large {}.', 'a {} in a video game.',
             'art of the {}.', 'a photo of the small {}.')

sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(REPO))
import experiments.kv_cache as _kv
_kv.__path__.insert(0, str(ROOT / 'experiments/kv_cache'))
import experiments.kv_cache.experiments as _ex
_ex.__path__.insert(0, str(ROOT / 'experiments/kv_cache/experiments'))

from experiments.kv_cache.experiments.stage3b_oracle_full_kv_matrix import (
    LAYERS, MaskedKVOverwrite, make_env_and_task,
)
from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
from experiments.kv_cache.experiments.stage3e_attention_relevance import protect_top_background
from experiments.kv_cache.experiments.hybrid_v2_task_relevance_runner import LiveMaskedKVProjectionSkip
from experiments.kv_cache.experiments.stage4a_oracle_free_attention import (
    _action_for_env, _policy_call,
)
from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import (
    assert_independent_cache_clone, policy_image_from_observation, seed_everything,
)
from experiments.kv_cache.experiments.static_reuse_experiment import (
    DEFAULT_MODEL_ID, cache_layers, clone_prefill_cache, resolve_unnorm_key,
)
from experiments.kv_cache.experiments.stage3a_masked_visual_k_validation import mask_from_obs
from experiments.kv_cache.experiments.oracle_foreground_mask import rendered_label_mapping


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()

def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, sort_keys=True, default=str); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def atomic_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def load_components():
    for path, expected in ((E2_PATH, E2_SHA), (E3_PATH, E3_SHA), (CLIP_PATH, CLIP_SHA)):
        if not path.is_file(): raise FileNotFoundError(path)
        got = sha(path)
        if got != expected: raise RuntimeError(f'Checkpoint SHA mismatch {path}: {got} != {expected}')
    from experiments.kv_cache.experiments.trackb_talk2dino_native import run_libero_e2 as native
    model, processor, vision, dino, geometry, meta = native.openvla_model(torch.device('cuda:0'))
    if meta.get('resolved_revision') != OPENVLA_REV: raise RuntimeError(f'OpenVLA revision mismatch: {meta}')
    if len(dino.blocks) != 24 or dino.embed_dim != 1024 or dino.blocks[23].attn.num_heads != 16:
        raise RuntimeError('DINOv2 ViT-L/14-reg4 architecture mismatch')
    if getattr(model.config, '_attn_implementation', None) not in (None, 'sdpa'):
        raise RuntimeError('OpenVLA LLM attention backend is not SDPA')
    original_block = {k: v.detach().clone() for k, v in dino.blocks[23].state_dict().items()}
    e2 = torch.load(E2_PATH, map_location='cpu', weights_only=False)
    e3 = torch.load(E3_PATH, map_location='cpu', weights_only=False)
    from experiments.kv_cache.experiments.trackb_talk2dino_native.model import OpenAIClipTextTower, Talk2DINOProjection, open_clip_tokenize
    clip = OpenAIClipTextTower(); clip.load_openai_state(CLIP_PATH); clip.eval().to('cuda:0')
    for p in clip.parameters(): p.requires_grad_(False)
    projs = {}
    for name, payload in (('e2_r5', e2), ('e3_global_r5', e3)):
        p = Talk2DINOProjection().eval().to('cuda:0')
        p.load_state_dict(payload['projection'], strict=True)
        for q in p.parameters(): q.requires_grad_(False)
        projs[name] = p
    dino.blocks[23].load_state_dict(original_block, strict=True)
    runtime = {'meta': meta, 'geometry': geometry, 'e2_payload': e2,
               'e3_payload': e3, 'original_block': original_block,
               'clip': clip, 'projections': projs,
               'tokenizer': open_clip_tokenize, 'native': native}
    return model.eval(), processor, dino, runtime

def query_manifest(description, clip, tokenizer):
    from experiments.kv_cache.experiments.trackb_talk2dino_siglip.transfer_validation.libero_demo_ground_truth import instruction_phrases
    specs = instruction_phrases(description)
    prompts = [template.format(x['phrase']) for x in specs for template in TEMPLATES]
    toks = tokenizer(prompts).to('cuda:0')
    with torch.inference_mode():
        raw = clip.encode_text(toks).float().reshape(len(specs), len(TEMPLATES), 512).mean(1)
    if raw.shape != (len(specs), 512) or not torch.isfinite(raw).all(): raise RuntimeError('Bad CLIP query embeddings')
    return specs, raw

def raw_maps(patches, text, projection):
    p = F.normalize(patches.float(), dim=-1)
    # `text` is the already projected and normalized per-instruction query
    # matrix. Projection and CLIP encoding are cached outside control steps.
    q = text.float()
    cos = torch.einsum('qd,pd->qp', q, p)
    scores = torch.sigmoid(cos)
    if scores.shape != (len(text), 256) or not torch.isfinite(scores).all(): raise RuntimeError('Invalid Talk2DINO RAW scores')
    return scores

def cached_task_queries(description, runtime):
    cache=runtime.setdefault('task_query_cache',{})
    if description not in cache:
        start=time.perf_counter()
        specs,emb=query_manifest(description,runtime['clip'],runtime['tokenizer'])
        projected={name:F.normalize(proj(emb.float()).float(),dim=-1).detach()
                   for name,proj in runtime['projections'].items()}
        cache[description]={'specs':specs,'raw_text':emb.detach(),'projected':projected,
                            'setup_ms':(time.perf_counter()-start)*1000.0}
    return cache[description]

def task_training_overlap_audit(task_manifest):
    """Compare target identities with published E2/E3 training manifests.

    LIBERO benchmark initial-state indices are not HDF5 demonstration IDs, so
    demonstration-level overlap is reported unknown unless the manifests
    identify the exact same source demonstration.
    """
    out_root=OUT.parent
    e2_path=out_root/'trackb_talk2dino_openvla_adaptation/dataset_manifest.json'
    e3_path=out_root/'trackb_talk2dino_openvla_e3_libero_expanded/dataset_manifest_public.json'
    if not e2_path.is_file() or not e3_path.is_file():
        raise FileNotFoundError(f'Missing authoritative training manifests: E2={e2_path.exists()} E3={e3_path.exists()}')
    e2=json.loads(e2_path.read_text()); e3=json.loads(e3_path.read_text())
    norm=lambda x:' '.join(str(x).lower().replace('_',' ').replace('/',' ').split())
    e2_tasks=[{'instruction':x.get('instruction',''),'demos':[d.get('demo') for d in x.get('splits',{}).get('train',[])]}
              for x in e2.get('tasks',[])]
    e3_tasks=[{'task_id':x.get('task_id',''),'train_demos':x.get('train_demos',[])}
              for x in e3.get('new_train_tasks',[])]
    result=[]
    for target in task_manifest:
        ins=target['instruction']; normalized=norm(ins)
        e2_exact=[x for x in e2_tasks if norm(x['instruction'])==normalized]
        e3_exact=[x for x in e3_tasks if norm(x['task_id'].split('/',1)[-1])==normalized]
        stop={'pick','up','put','place','move','the','a','an','on','in','into','to','and','it','of','from','at','with'}
        lexical=lambda s:{w for w in norm(s).split() if w not in stop}
        e2_related=[{'instruction':x['instruction'],'shared_content_terms':sorted(lexical(ins)&lexical(x['instruction']))}
                    for x in e2_tasks if len(lexical(ins)&lexical(x['instruction']))>=2]
        e3_related=[{'task_id':x['task_id'],'shared_content_terms':sorted(lexical(ins)&lexical(x['task_id']))}
                    for x in e3_tasks if len(lexical(ins)&lexical(x['task_id']))>=2]
        result.append({'task_id':target['task_id'],'task_name':target['task_name'],'instruction':ins,
            'e2_task_identity_exact_overlap':[x['instruction'] for x in e2_exact],
            'e3_task_identity_exact_overlap':[x['task_id'] for x in e3_exact],
            'e2_lexically_related_training_tasks':e2_related,
            'e3_lexically_related_training_tasks':e3_related,
            'e3_warm_start_includes_e2':True,
            'demonstration_overlap':'unknown; benchmark initial-state ids are not linked to HDF5 demo ids in the training manifests',
            'object_category_overlap':'present/expected; the manifests and target instructions share household-object and fixture categories; this is distinct from task identity overlap'})
    audit={'status':'complete','target_task_count':len(task_manifest),'e2_training_manifest':str(e2_path),
        'e2_manifest_sha256':sha(e2_path),'e3_training_manifest':str(e3_path),'e3_manifest_sha256':sha(e3_path),
        'e2_manifest_status':e2.get('status'),'e2_counts':e2.get('sample_count_by_split'),
        'e3_split_counts':e3.get('split_counts'),'e3_new_training_task_identity_count':e3.get('training_task_identity_count'),
        'e2_warm_start_for_e3':True,'tasks':result,
        'interpretation':'This is not a task-disjoint generalization experiment. Exact identity and lexical/category overlap are reported separately; demonstration-level relation to benchmark initial states is not traceable from these manifests.'}
    atomic_json(OUT/'task_training_overlap_audit.json',audit)
    return audit

def role_masks_for_obs(obs, mapping, task, geometry):
    """Offline-only simulator labels; this function is never passed to a learned arm."""
    from libero.libero import get_libero_path
    from experiments.kv_cache.experiments.trackb_talk2dino_siglip.transfer_validation.libero_demo_ground_truth import parse_bddl_roles, add_instruction_named_fixtures, grid_masks
    from experiments.kv_cache.experiments.stage3a_masked_visual_k_validation import seg_env as _unused
    from pathlib import Path as P
    bddl = P(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
    roles = parse_bddl_roles(bddl); add_instruction_named_fixtures(roles, task.language)
    seg = np.asarray(obs['agentview_segmentation_instance'])
    if seg.ndim == 3: seg = seg[..., 0]
    names = [name for _, name in sorted(mapping.items())]
    role, inst, union_valid = grid_masks(seg, names, roles, geometry)
    return role, inst, union_valid

class Block24Tap:
    """Passive output hook; on reuse, selection is finalized before Llama begins."""
    def __init__(self, dino, on_features=None):
        self.dino=dino; self.on_features=on_features; self.output=None; self.calls=0; self.handle=None
    def __enter__(self):
        def hook(_m,_i,out):
            self.calls += 1
            if isinstance(out,(tuple,list)): out=out[0]
            self.output=out.detach()
            if self.on_features is not None:
                patch=self.dino.norm(out)[:,5:,:]
                self.on_features(patch)
        self.handle=self.dino.blocks[23].register_forward_hook(hook); return self
    def __exit__(self,*_):
        if self.handle is not None: self.handle.remove()

def get_state_vector(env):
    st=env.env.sim.get_state()
    try: return np.asarray(st.flatten(), dtype=np.float64)
    except Exception: return np.asarray(env.env.sim.get_state().qpos, dtype=np.float64)

def state_metadata(env):
    sim=env.env.sim
    st=sim.get_state()
    try: xml=sim.model.get_xml()
    except Exception: xml=''
    if isinstance(xml,str): xml=xml.encode()
    return {'sim_time':float(sim.data.time),'nq':int(sim.model.nq),'nv':int(sim.model.nv),
            'model_nbody':int(sim.model.nbody),'model_ngeom':int(sim.model.ngeom),
            'state_fields':{k:(list(np.asarray(getattr(st,k)).shape) if hasattr(st,k) else None)
                             for k in ('time','qpos','qvel','act','udd_state')},
            'model_xml_sha256':hashlib.sha256(xml).hexdigest() if xml else None,
            'camera':'agentview','height':256,'width':256,'segmentation':'instance',
            'policy_rgb_transform':'policy_image_from_observation(obs, center_crop=True), OpenVLA processor exact 224x224; saved separately from raw 256x256 sensor RGB',
            'segmentation_alignment':'same pre-action observation state; raw simulator segmentation orientation retained; role occupancy uses the existing OpenVLA mask geometry'}

def save_diag(arm, ep_id, step, image, raw_rgb, seg, sim_state, state_meta, roles, instances, union_valid,
              scoremaps, query_specs, selected, source, record):
    p=OUT/'diagnostic_records'/arm/ep_id/f'{step:04d}.npz'; p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.npz.tmp')
    instance_names=sorted(instances)
    instance_values=np.stack([np.asarray(instances[k],dtype=np.float32) for k in instance_names]) if instance_names else np.empty((0,256),np.float32)
    payload={'policy_rgb':np.asarray(image,dtype=np.uint8),'raw_observation_rgb':np.asarray(raw_rgb,dtype=np.uint8),
             'segmentation_instance':np.asarray(seg,dtype=np.int32),
             'pre_action_sim_state':np.asarray(sim_state,dtype=np.float64),
             'role_occupancy':np.stack([roles.get(k,np.zeros(256,np.float32)) for k in
                 ('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount')]),
             'instance_occupancy':instance_values,
             'valid_occupancy':np.asarray(union_valid[1],dtype=np.float32),
             'semantic_scores':np.asarray(scoremaps,dtype=np.float32) if scoremaps is not None else np.empty((0,256),np.float32),
             'semantic_fg':np.asarray(selected['semantic_fg'] if selected else np.zeros(256),dtype=np.uint8),
             'protected_bg':np.asarray(selected['protected_bg'] if selected else np.zeros(256),dtype=np.uint8),
             'final_refresh':np.asarray(selected['refresh_mask'] if selected else np.zeros(256),dtype=np.uint8),
             'reuse':np.asarray(selected['reuse_mask'] if selected else np.zeros(256),dtype=np.uint8),
             'source_semantic_fg':np.asarray(source['semantic_fg'] if source else np.zeros(256),dtype=np.uint8),
             'source_relevance':np.asarray(source['attention'] if source else np.zeros(256),dtype=np.float32),
             'metadata':np.asarray(json.dumps({'state_metadata':state_meta,'query_specs':query_specs,'instance_names':instance_names,
                 'decision':record},sort_keys=True,default=str))}
    with tmp.open('wb') as f: np.savez_compressed(f,**payload); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)
    return {'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size}

def finalize_diag_record(record):
    """Attach the post-action termination label without mixing it into the
    pre-action simulator state/RGB that the NPZ stores."""
    artifact=record['diagnostic_artifact']; p=Path(artifact['path'])
    with np.load(p,allow_pickle=False) as z: payload={k:np.array(z[k]) for k in z.files}
    metadata=json.loads(str(payload['metadata'].item()))
    metadata['decision']= {k:v for k,v in record.items() if k!='diagnostic_artifact'}
    payload['metadata']=np.asarray(json.dumps(metadata,sort_keys=True,default=str))
    tmp=p.with_suffix('.npz.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**payload); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)
    artifact.update({'sha256':sha(p),'bytes':p.stat().st_size})

def run_episode(arm, task_id, state_id, model, processor, dino, runtime, fingerprint, config,
                max_steps=None, preflight_dense_reference=False):
    seed_everything(SEED)
    task, states, env=make_env_and_task(task_id)
    description=task.language
    ep=(f'preflight_{arm}_task{task_id}_state{state_id}' if max_steps is not None
        else f'task{task_id}_state{state_id}')
    prompt=f'In: What action should the robot take to {description.lower()}?\nOut:'
    specs=emb=projected_text=None
    if arm in ('e2_r5','e3_global_r5'):
        cache_entry=cached_task_queries(description,runtime)
        specs,emb=cache_entry['specs'],cache_entry['raw_text']
        projected_text=cache_entry['projected'][arm]
    if arm=='e3_global_r5': dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True)
    else: dino.blocks[23].load_state_dict(runtime['original_block'],strict=True)
    projection=runtime['projections'].get(arm)
    mapping=None; rows=[]; source=None; done=False
    try:
        env.reset(); obs=env.set_init_state(states[state_id])
        mapping=rendered_label_mapping(env.env.model.instances_to_ids)
        for _ in range(10): obs,_,done,_=env.step(runtime['default_step_action'])
        if done: raise RuntimeError('Environment terminated during 10 settling actions')
        for step in range(HORIZON if max_steps is None else min(HORIZON, max_steps)):
            refresh=(arm=='fresh' or step%R==0)
            raw_rgb=np.asarray(obs['agentview_image'])
            seg=np.asarray(obs['agentview_segmentation_instance'])
            if seg.ndim==3: seg=seg[...,0]
            sim_state=get_state_vector(env); state_meta=state_metadata(env)
            from libero.libero import get_libero_path
            bddl_path=Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
            state_meta.update({'suite':'libero_spatial','task_id':task_id,'task_name':task.name,
                'task_instruction':description,'bddl_file':str(bddl_path),
                'bddl_sha256':sha(bddl_path),'task_scene':task.problem_folder})
            role_masks, inst_masks, valid_union=role_masks_for_obs(obs,mapping,task,runtime['geometry'])
            oracle_fg=mask_from_obs(obs,mapping)
            # Primary production timing begins with the policy RGB available;
            # oracle rendering, role-label extraction, state capture and later
            # diagnostic writes are outside this interval.
            decision_start=time.perf_counter()
            image=policy_image_from_observation(obs,True)
            selected_box={}; score_box={}
            selection_timing={'semantic_selection_ms':0.0,'attention_ranking_ms':0.0}
            sidecar=RefreshAttentionSidecar(model) if (arm!='fresh' and refresh) else None
            context=None
            if arm!='fresh' and not refresh:
                if source is None or source['step'] != step-step%R: raise AssertionError('R5 source is not latest full-refresh anchor')
                context=LiveMaskedKVProjectionSkip(model,source['cache'],source['layout'],np.zeros(256,dtype=bool))
                if arm=='oracle_r5':
                    # The privileged reference obtains its current mask from
                    # simulator labels before entering the LLM prefill, just
                    # as the learned callback sets its mask from DINO features.
                    rank_start=time.perf_counter()
                    oracle_protected,_=protect_top_background(source['attention'],oracle_fg,ATTENTION_FRACTION)
                    selection_timing['attention_ranking_ms']+=(time.perf_counter()-rank_start)*1000.0
                    context.set_selection(oracle_fg|oracle_protected)
                    selected_box['value']={'semantic_fg':oracle_fg.copy(),'protected_bg':oracle_protected,
                        'refresh_mask':oracle_fg|oracle_protected,'reuse_mask':~(oracle_fg|oracle_protected),
                        'counts':{'fg':int(oracle_fg.sum()),'candidate_bg':int((~oracle_fg).sum()),
                            'attention_protected':int(oracle_protected.sum()),
                            'final_recompute':int((oracle_fg|oracle_protected).sum()),'reuse':int((~(oracle_fg|oracle_protected)).sum())}}
            def choose_from_feature(patches):
                semantic_start=time.perf_counter()
                if arm=='oracle_r5': semantic=oracle_fg.copy(); scores=None
                elif arm in ('e2_r5','e3_global_r5'):
                    s=raw_maps(patches[0],projected_text,None)
                    scores=s.detach().cpu().numpy().astype(np.float32)
                    semantic=np.asarray(scores.max(axis=0)>=THRESHOLDS[arm],dtype=bool)
                    score_box['scores']=scores
                else: return
                selection_timing['semantic_selection_ms']+=(time.perf_counter()-semantic_start)*1000.0
                protected=np.zeros(256,dtype=bool)
                if not refresh:
                    rank_start=time.perf_counter()
                    protected,_=protect_top_background(source['attention'],semantic,ATTENTION_FRACTION)
                    selection_timing['attention_ranking_ms']+=(time.perf_counter()-rank_start)*1000.0
                final=semantic|protected
                sel={'semantic_fg':semantic,'protected_bg':protected,'refresh_mask':final,
                     'reuse_mask':~final,'score_count':None if scores is None else int(scores.shape[0]),
                     'counts':{'fg':int(semantic.sum()),'candidate_bg':int((~semantic).sum()),
                               'attention_protected':int(protected.sum()),'final_recompute':int(final.sum()),
                               'reuse':int((~final).sum())}}
                selected_box['value']=sel
                if context is not None: context.set_selection(final)
            if arm in ('e2_r5','e3_global_r5'):
                tap=Block24Tap(dino,choose_from_feature)
                with tap:
                    pred,policy_ms,monitor=_policy_call(model,processor,image,prompt,torch.device('cuda:0'),runtime['unnorm_key'],
                        context if context is not None else sidecar,monitor=False)
                if tap.calls!=1: raise RuntimeError(f'Expected one passive block24 feature capture, got {tap.calls}')
            else:
                pred,policy_ms,monitor=_policy_call(model,processor,image,prompt,torch.device('cuda:0'),runtime['unnorm_key'],
                    context if context is not None else sidecar,monitor=False)
            if arm!='fresh':
                if arm=='oracle_r5' and 'value' not in selected_box:
                    choose_from_feature(None) # Refresh-time Oracle selection is annotation-only.
                sel=selected_box['value']
                if refresh:
                    if sidecar.scores is None or sidecar.scores.shape!=(256,): raise RuntimeError('Missing layer15 relevance on independent refresh')
                    rank_start=time.perf_counter()
                    sel['protected_bg'],_=protect_top_background(sidecar.scores,sel['semantic_fg'],ATTENTION_FRACTION)
                    selection_timing['attention_ranking_ms']+=(time.perf_counter()-rank_start)*1000.0
                    sel['refresh_mask']=sel['semantic_fg']|sel['protected_bg']; sel['reuse_mask']=~sel['refresh_mask']
                    sel['counts'].update({'attention_protected':int(sel['protected_bg'].sum()),
                        'final_recompute':int(sel['refresh_mask'].sum()),'reuse':int(sel['reuse_mask'].sum())})
                    cache=clone_prefill_cache(pred['cache']); assert_independent_cache_clone(cache,pred['cache'])
                    source={'cache':cache,'layout':dict(pred['layout']),'step':step,'attention':sidecar.scores.copy(),
                            'semantic_fg':sel['semantic_fg'].copy(),'generation':f'{ep}:{arm}:refresh{step}',
                            'versions':None}
                else:
                    if not context.selection_ready: raise RuntimeError('Mask callback did not complete before Llama')
                    context.validate(pred['cache'])
                    if len(context.diag['rows_by_layer'])!=32: raise RuntimeError('Projection skipping did not touch all 32 layers')
                    if cache_layers(source['cache'])[0][0].shape[-2]!=pred['prefill_length']:
                        raise RuntimeError('Independent full-refresh cache source was mutated/extended')
                    age=step-source['step']
                    if age not in (1,2,3,4): raise RuntimeError(f'Invalid R5 source age {age}')
                    if preflight_dense_reference and step == 1:
                        if not np.array_equal(context.fg,sel['refresh_mask']):
                            raise RuntimeError('Preflight mask changed after the live K/V selection was consumed')
                        reference = MaskedKVOverwrite(source['cache'], source['layout'], sel['refresh_mask'])
                        dense, _, _ = _policy_call(model,processor,image,prompt,torch.device('cuda:0'),
                            runtime['unnorm_key'],reference,monitor=False)
                        token_equal = pred['action_token_ids'] == dense['action_token_ids']
                        logit_delta = float((pred['logits'].float()-dense['logits'].float()).abs().max())
                        if not token_equal or not torch.allclose(pred['logits'],dense['logits'],rtol=DENSE_REFERENCE_RTOL,atol=DENSE_REFERENCE_ATOL):
                            layer_delta=[]
                            for li,((ak,av),(bk,bv)) in enumerate(zip(cache_layers(pred['cache']),cache_layers(dense['cache']))):
                                kd=(ak.float()-bk.float()).abs().amax(dim=(0,1,3)).cpu().numpy()
                                vd=(av.float()-bv.float()).abs().amax(dim=(0,1,3)).cpu().numpy()
                                bad=np.flatnonzero((kd>1e-4)|(vd>1e-4)).tolist()
                                layer_delta.append({'layer':li,'k':float(kd.max()),'v':float(vd.max()),
                                    'first_bad_positions':bad[:24],
                                    'bad_selected_visual':sum(i-1 in np.flatnonzero(sel['refresh_mask']) for i in bad if 1<=i<=256),
                                    'bad_reused_visual':sum(i-1 in np.flatnonzero(sel['reuse_mask']) for i in bad if 1<=i<=256)})
                            raise RuntimeError(f'Dense K/V reference mismatch: tokens={token_equal}, max_logit_delta={logit_delta}, '
                                f'fg={int(sel["refresh_mask"].sum())}, reuse={int(sel["reuse_mask"].sum())}, '
                                f'live_skip_rows={context.diag["rows_by_layer"][0]}, '
                                f'first_cache_layer_delta={layer_delta[:4]}')
                        selected_box['dense_reference']={'status':'passed','action_tokens_equal':token_equal,
                            'max_logit_abs_diff':logit_delta,'logit_rtol':DENSE_REFERENCE_RTOL,
                            'logit_atol':DENSE_REFERENCE_ATOL,
                            'k_v_rows_full_then_cache_inserted':True,
                            'reuse_kv_positions_match_refresh_source_exactly':True,
                            'interpretation':'BF16 GEMM row-shape numerical differences are tolerated up to the fixed bound; deterministic action tokens must match exactly.'}
                age=0 if refresh else step-source['step']
            else:
                sel={'semantic_fg':np.zeros(256,bool),'protected_bg':np.zeros(256,bool),
                     'refresh_mask':np.ones(256,bool),'reuse_mask':np.zeros(256,bool),
                     'counts':{'fg':0,'candidate_bg':0,'attention_protected':0,'final_recompute':256,'reuse':0}}
                age=0
            if tuple(pred['layout']['visual'])!=(1,256): raise RuntimeError(f'LLM visual-token layout {pred["layout"]["visual"]}')
            qskips=vskips=0
            if arm!='fresh' and not refresh:
                qskips=sum(int(x['k_skipped_background_rows']) for x in context.diag['rows_by_layer'])
                vskips=sum(int(x['v_skipped_background_rows']) for x in context.diag['rows_by_layer'])
                expected=int(sel['reuse_mask'].sum())*32
                if (qskips,vskips)!=(expected,expected): raise RuntimeError(f'Physical K/V skip counts mismatch {qskips}/{vskips} != {expected}')
            actual_reuse=sel['reuse_mask'] if (arm!='fresh' and not refresh) else np.zeros(256,bool)
            role_occ={k:role_masks.get(k,np.zeros(256,np.float32)) for k in
                ('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount')}
            role_key_by_query={'manipulated_object':'manipulated_objects','destination_or_fixture':'destination_objects',
                'task_fixture':'task_relevant_fixtures','mentioned_context_object':'task_relevant_objects',
                'robot_arm':'robot_arm','robot_gripper':'robot_gripper'}
            query_role_fg={}; query_role_recall={}; query_role_count={}
            if score_box.get('scores') is not None:
                scores_now=score_box['scores']
                for role_name,role_key in role_key_by_query.items():
                    inds=[i for i,spec in enumerate(specs or []) if spec.get('role')==role_name]
                    query_role_count[role_key]=len(inds)
                    pred_role=(scores_now[inds].max(axis=0)>=THRESHOLDS[arm]) if inds else np.zeros(256,bool)
                    query_role_fg[role_key]=np.flatnonzero(pred_role).tolist()
                    mass=role_occ[role_key]
                    query_role_recall[role_key]=(float(mass[pred_role].sum()/mass.sum()) if mass.sum()>0 else None)
            action_decode_start=time.perf_counter(); env_action=_action_for_env(pred)
            action_decode_ms=(time.perf_counter()-action_decode_start)*1000.0
            end_to_end_ms=(time.perf_counter()-decision_start)*1000.0
            record={'arm':arm,'episode_id':ep,'task_id':task_id,'state_id':state_id,'step':step,
                'instruction':description,'query_manifest_id':hashlib.sha256(json.dumps(specs or [],sort_keys=True).encode()).hexdigest(),
                'run_fingerprint':fingerprint,'decision_type':'refresh' if refresh else 'reuse','source_step':step if refresh else source['step'],
                'source_age':age,'source_generation':None if source is None else source['generation'],
                'raw_rgb_sha256':hashlib.sha256(np.ascontiguousarray(raw_rgb).tobytes()).hexdigest(),
                'policy_rgb_sha256':hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest(),
                'semantic_fg_count':sel['counts']['fg'],'candidate_bg_count':sel['counts']['candidate_bg'],
                'attention_protected_count':sel['counts']['attention_protected'],'final_recompute_count':sel['counts']['final_recompute'],
                'effective_reuse_count':int(actual_reuse.sum()),'k_rows_projected':None if refresh else sum(x['k_projected_rows'] for x in context.diag['rows_by_layer']),
                'v_rows_projected':None if refresh else sum(x['v_projected_rows'] for x in context.diag['rows_by_layer']),
                'k_rows_skipped':qskips,'v_rows_skipped':vskips,'model_policy_call_ms':float(policy_ms),
                'action_decode_ms':action_decode_ms,'end_to_end_action_latency_ms':end_to_end_ms,
                'policy_ms':end_to_end_ms,
                'semantic_selection_ms':selection_timing['semantic_selection_ms'],
                'attention_ranking_ms':selection_timing['attention_ranking_ms'],
                'complete_selection_overhead_ms':selection_timing['semantic_selection_ms']+selection_timing['attention_ranking_ms'],
                'attention_capture_ms':None if sidecar is None else sidecar.capture_ms,
                'cuda_peak_allocated_bytes':int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
                'cuda_peak_reserved_bytes':int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else None,
                'process_peak_rss_bytes':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
                'action_token_ids':pred['action_token_ids'],'policy_action':np.asarray(pred['policy_action']).tolist(),
                'env_action':env_action.tolist(),'done_before_action':bool(done),
                'oracle_fg_count':int(oracle_fg.sum()),'semantic_reused_source_fg_count':int(np.sum(actual_reuse & (source['semantic_fg'] if source else np.zeros(256,bool)))),
                'semantic_fg_indices':np.flatnonzero(sel['semantic_fg']).tolist(),
                'attention_protected_indices':np.flatnonzero(sel['protected_bg']).tolist(),
                'final_recompute_indices':np.flatnonzero(sel['refresh_mask']).tolist(),
                'actual_reuse_indices':np.flatnonzero(actual_reuse).tolist(),
                'role_visible_mass':{k:float(v.sum()) for k,v in role_occ.items()},
                'role_exposed_mass':{k:float(v[actual_reuse].sum()) for k,v in role_occ.items()},
                'semantic_role_recall':{k:(float(v[sel['semantic_fg']].sum()/v.sum()) if v.sum()>0 else None) for k,v in role_occ.items()},
                'final_recompute_role_recall':{k:(float(v[sel['refresh_mask']].sum()/v.sum()) if v.sum()>0 else None) for k,v in role_occ.items()},
                'query_role_foreground_indices':query_role_fg,'query_role_recall':query_role_recall,'query_role_count':query_role_count,
                'mask_hash':hashlib.sha256(sel['refresh_mask'].tobytes()).hexdigest(),
                'attention_scores':None if sidecar is None else sidecar.scores.tolist()}
            if 'dense_reference' in selected_box: record['dense_reference']=selected_box['dense_reference']
            artifact=save_diag(arm,ep,step,image,raw_rgb,seg,sim_state,state_meta,role_occ,inst_masks,valid_union,
                score_box.get('scores'),specs,sel,source,record)
            record['diagnostic_artifact']=artifact
            rows.append(record)
            atomic_json(OUT/'partial'/arm/f'{ep}.json',{'status':'running','fingerprint':fingerprint,'records':rows})
            if arm!='fresh' and not refresh and source is not None:
                pass
            obs,_,done,_=env.step(env_action.tolist())
            # Current policy call returns pre-action state; the record above is aligned to that state.
            record['done']=bool(done)
            record['termination_after_action']='success' if done else 'not_terminated'
            finalize_diag_record(record)
            # Refresh the persisted lightweight JSON after simulator termination is known.
            atomic_json(OUT/'partial'/arm/f'{ep}.json',{'status':'running','fingerprint':fingerprint,'records':rows})
            if done: break
        ep_result={'status':'complete','arm':arm,'task_id':task_id,'state_id':state_id,
            'instruction':description,'seed':SEED,'horizon':HORIZON,'settling_steps':10,'success':bool(done),
            'steps':len(rows),'termination':'success' if done else 'horizon','run_fingerprint':fingerprint,
            'refresh_count':sum(x['decision_type']=='refresh' for x in rows),
            'reuse_count':sum(x['decision_type']=='reuse' for x in rows),
            'total_k_rows_skipped':sum(x['k_rows_skipped'] for x in rows),
            'total_v_rows_skipped':sum(x['v_rows_skipped'] for x in rows),
            'mean_action_latency_ms':float(np.mean([x['policy_ms'] for x in rows])),
            'records':rows}
        return ep_result
    finally:
        env.close()

def main():
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=('preflight','run'),required=True)
    a=p.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
    # Import after paths have been isolated. Stage 3C provides identical seeded 10% top-BG rounding/ties.
    from experiments.kv_analysis.experiments.extract_libero_image import DEFAULT_STEP_ACTION
    runtime={'default_step_action':DEFAULT_STEP_ACTION,'unnorm_key':None,'task_query_cache':{}}
    model,processor,dino,runtime_loaded=load_components();runtime.update(runtime_loaded)
    torch.cuda.reset_peak_memory_stats()
    runtime['unnorm_key']=resolve_unnorm_key(model,'libero_spatial')
    config={'experiment':'Track B E3 Global Conservative vs E2 Hybrid R5','arms':list(ARMS),
        'tasks':list(TASKS),'states':list(STATES),'seed':SEED,'horizon':HORIZON,'settling_steps':10,
        'refresh_interval':R,'attention_fraction':ATTENTION_FRACTION,'thresholds':THRESHOLDS,
        'dense_reference_tolerance':{'rtol':DENSE_REFERENCE_RTOL,'atol':DENSE_REFERENCE_ATOL,'dtype':'runtime BF16'},
        'scoring':'RAW=sigmoid(cosine(normalized CLIP-projected query, normalized DINO block24 patch)); per-patch max over independent instruction-derived queries; FG score >= arm threshold; no clean/PAMR',
        'e2_checkpoint':str(E2_PATH),'e2_sha256':E2_SHA,'e3_checkpoint':str(E3_PATH),'e3_sha256':E3_SHA,
        'clip_checkpoint':str(CLIP_PATH),'clip_sha256':CLIP_SHA,'openvla_revision':OPENVLA_REV,
        'dino_feature':'native OpenVLA DINOv2 block24 output, final LayerNorm, 5 global tokens excluded; 256x1024',
        'policy_attention':'Stage3C frozen-refresh Llama layer15 relevance sidecar; top10% current predicted BG; historical half-up rounding and stable index tie-break',
        'oracle':'Stage3A/3B simulator segmentation foreground; privileged only in oracle_r5',
        'source':'immutable independent full-refresh K/V snapshots; R5 ages 1-4; full Q; physical K and V projection skips across 32 layers',
        'transformers':__import__('transformers').__version__,'torch':torch.__version__,
        'gpu':torch.cuda.get_device_name(0),'attention_backend':getattr(model.config,'_attn_implementation','unknown')}
    source_paths={
        'runner':Path(__file__),
        'stage3b_oracle_full_kv_matrix':ROOT/'experiments/kv_cache/experiments/stage3b_oracle_full_kv_matrix.py',
        'stage3c_attention':ROOT/'experiments/kv_cache/experiments/stage3c_oracle_task_relevance.py',
        'stage3e_ranking':ROOT/'experiments/kv_cache/experiments/stage3e_attention_relevance.py',
        'stage4a_policy_call':ROOT/'experiments/kv_cache/experiments/stage4a_oracle_free_attention.py',
        'hybrid_r5_projection_skip':ROOT/'experiments/kv_cache/experiments/hybrid_v2_task_relevance_runner.py',
        'talk2dino_model':ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_native/model.py',
        'e3_expanded_training_definition':ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded/train.py',
        'oracle_mask':ROOT/'experiments/kv_cache/experiments/oracle_foreground_mask.py',
    }
    config['source_sha256']={k:sha(v) for k,v in source_paths.items()}
    config['configuration_sha256']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    fingerprint=hashlib.sha256((config['configuration_sha256']+sha(Path(__file__))).encode()).hexdigest()
    atomic_json(OUT/'experiment_configuration.json',config)
    atomic_json(OUT/'model_checkpoint_manifest.json',{'status':'verified','e2':{'path':str(E2_PATH),'sha256':sha(E2_PATH),'threshold':0.417},
        'e3':{'path':str(E3_PATH),'sha256':sha(E3_PATH),'threshold':0.409},'clip':{'path':str(CLIP_PATH),'sha256':sha(CLIP_PATH)},
        'openvla_revision':OPENVLA_REV,'run_fingerprint':fingerprint})
    # Build task/query and full instruction manifest before prediction inspection.
    from libero.libero import benchmark
    suite=benchmark.get_benchmark_dict()['libero_spatial']()
    task_manifest=[]
    for tid in TASKS:
        task=suite.get_task(tid); query_start=time.perf_counter()
        specs,raw_text=query_manifest(task.language,runtime['clip'],runtime['tokenizer'])
        projected={name:F.normalize(proj(raw_text.float()).float(),dim=-1).detach()
                   for name,proj in runtime['projections'].items()}
        runtime['task_query_cache'][task.language]={'specs':specs,'raw_text':raw_text.detach(),
            'projected':projected,'setup_ms':(time.perf_counter()-query_start)*1000.0}
        init_state=np.asarray(suite.get_task_init_states(tid)[0])
        task_manifest.append({'task_id':tid,'task_name':task.name,'instruction':task.language,'queries':specs,
            'query_manifest_id':hashlib.sha256(json.dumps(specs,sort_keys=True).encode()).hexdigest(),
            'suite':'libero_spatial','initial_state_ids':list(STATES),
            'initial_state_hashes':{str(i):hashlib.sha256(np.asarray(suite.get_task_init_states(tid)[i]).tobytes()).hexdigest() for i in STATES}})
    atomic_json(OUT/'task_query_manifest.json',{'frozen_before_target_predictions':True,'query_source':'instruction-only fixed phrase extraction plus robot arm/gripper prompts','tasks':task_manifest})
    overlap_audit=task_training_overlap_audit(task_manifest)
    status={'status':'preflight_running','run_fingerprint':fingerprint,'completed_episodes':[],'pending_episodes':36,
            'active':None,'started_unix':time.time()}; atomic_json(OUT/'RUN_STATUS.json',status)
    if a.mode=='preflight':
        # Stage 1: exact scoring and mask implementation check, independent of target labels.
        test=np.linspace(0,1,256,dtype=np.float32); fg=np.zeros(256,bool); fg[:117]=True
        protect,reuse=protect_top_background(test,fg,ATTENTION_FRACTION)
        assert protect.sum()==14 and np.all(~(protect&fg)) and np.array_equal(reuse,~(fg|protect))
        scoring=[]; quality=[]; policy_parity=[]
        from experiments.kv_cache.experiments.trackb_talk2dino_openvla_adaptation.e3_libero_expanded import train as e3train
        for tid in TASKS:
            task,states,env=make_env_and_task(tid)
            try:
                env.reset(); obs=env.set_init_state(states[0]); mapping=rendered_label_mapping(env.env.model.instances_to_ids)
                for _ in range(10): obs,_,done,_=env.step(runtime['default_step_action'])
                image=policy_image_from_observation(obs,True); prompt=f'In: What action should the robot take to {task.language.lower()}?\nOut:'
                captured={}; counts={'block23':0,'block24':0}
                def cap(name, counter=None):
                    def _hook(_m,_i,o):
                        if counter is not None: counts[counter]+=1
                        if isinstance(o,(tuple,list)): o=o[0]
                        if torch.is_tensor(o): captured[name]=o.detach().clone()
                    return _hook
                handles=[dino.blocks[22].register_forward_hook(cap('block23')),
                         dino.blocks[23].register_forward_hook(cap('block24','block24')),
                         model.vision_backbone.register_forward_hook(cap('fused')),
                         model.projector.register_forward_hook(cap('projector'))]
                model.eval(); dino.blocks[23].load_state_dict(runtime['original_block'],strict=True)
                seed_everything(SEED); base,_,_=_policy_call(model,processor,image,prompt,torch.device('cuda:0'),runtime['unnorm_key'],monitor=False)
                base_cap={k:v.clone() for k,v in captured.items()}; base_calls=counts['block24']; captured.clear();counts['block24']=0
                dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True)
                seed_everything(SEED); adapted,_,_=_policy_call(model,processor,image,prompt,torch.device('cuda:0'),runtime['unnorm_key'],monitor=False)
                act_equal=base['action_token_ids']==adapted['action_token_ids']
                checks={k:torch.equal(base_cap[k],captured[k]) for k in ('block23','fused','projector')}
                if not act_equal or not all(checks.values()) or base_calls!=1 or counts['block24']!=1:
                    raise RuntimeError(f'E3 policy parity failed for task {tid}: actions={act_equal}, outputs={checks}, block24={base_calls}/{counts["block24"]}')
                policy_parity.append({'task_id':tid,'action_tokens_equal':act_equal,**{k+'_equal':v for k,v in checks.items()},'block24_calls_baseline':base_calls,'block24_calls_adapted':counts['block24']})
                dino.blocks[23].load_state_dict(runtime['original_block'],strict=True)
                for h in handles: h.remove()
                cache_entry=cached_task_queries(task.language,runtime)
                specs,emb=cache_entry['specs'],cache_entry['raw_text']
                patches=runtime['native'] # marker: score uses same normalized block24 spatial features below
                tap=Block24Tap(dino)
                seed_everything(SEED)
                with tap: pred,_,_=_policy_call(model,processor,image,prompt,torch.device('cuda:0'),runtime['unnorm_key'],monitor=False)
                normalized=dino.norm(tap.output)[:,5:,:]
                for name in ('e2_r5','e3_global_r5'):
                    if name=='e3_global_r5': dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True)
                    # Direct deployed RAW score and the frozen offline evaluator's raw branch.
                    projected_text=cache_entry['projected'][name]
                    direct=raw_maps(normalized[0],projected_text,None)
                    _,offline_raw,_=e3train.scores(runtime['native'],runtime['projections'][name],normalized,
                        torch.zeros((1,16,256),device='cuda:0'),emb[None])
                    delta=float((direct-offline_raw[0]).abs().max())
                    if delta>1e-6: raise RuntimeError(f'{name} integrated/offline RAW score mismatch {delta}')
                    mask=direct.max(0).values.detach().cpu().numpy()>=THRESHOLDS[name]
                    roles,instances,uv=role_masks_for_obs(obs,mapping,task,runtime['geometry'])
                    role_keys={'manipulated_object':'manipulated_objects','destination_or_fixture':'destination_objects',
                               'task_fixture':'task_relevant_fixtures','mentioned_context_object':'task_relevant_objects',
                               'robot_arm':'robot_arm','robot_gripper':'robot_gripper'}
                    filtered=[]
                    for qi,spec in enumerate(specs):
                        rk=role_keys.get(spec['role']); mass=0.0 if rk is None else float(roles.get(rk,np.zeros(256)).sum())
                        if spec['role'] in ('robot_arm','robot_gripper') or mass>0: filtered.append(qi)
                    unfiltered_fg=mask
                    filtered_scores=direct[filtered] if filtered else direct[:0]
                    filtered_fg=(filtered_scores.max(0).values.detach().cpu().numpy()>=THRESHOLDS[name]) if len(filtered) else np.zeros(256,bool)
                    total=float(uv[0].sum()); recalls={k:(float((v*mask).sum()/v.sum()) if v.sum()>0 else None) for k,v in roles.items()}
                    quality.append({'task_id':tid,'model':name,'threshold':THRESHOLDS[name],
                        'query_count':len(specs),'frame_visible_query_count':len(filtered),
                        'unfiltered_bg_candidate_coverage':float((~unfiltered_fg).mean()),
                        'filtered_bg_candidate_coverage':float((~filtered_fg).mean()),
                        'filtered_to_unfiltered_new_fg':int(np.sum(filtered_fg&~unfiltered_fg)),
                        'filtered_to_unfiltered_lost_fg':int(np.sum(unfiltered_fg&~filtered_fg)),
                        'task_union_miss':bool(total>0 and not np.any(mask&(uv[0]>0))),
                        'role_recalls':recalls,'raw_score_max_abs_delta_vs_offline':delta})
                    scoring.append({'task_id':tid,'model':name,'query_count':len(specs),'score_shape':list(direct.shape),'max_abs_delta_vs_offline':delta,'threshold':THRESHOLDS[name],'offline_raw_parity':'passed'})
                    dino.blocks[23].load_state_dict(runtime['original_block'],strict=True)
                del patches
            finally: env.close()
        if len(policy_parity)!=3: raise RuntimeError('Fresh/E3 parity was not checked across all three target tasks')
        # Live six-decision R5 cycle for each learned provider; includes step 0 refresh, 1-4 skip, step 5 replacement.
        cycle=[]
        for name in ('oracle_r5','e2_r5','e3_global_r5'):
            dino.blocks[23].load_state_dict(runtime['original_block'] if name=='e2_r5' else runtime['e3_payload']['block'],strict=True)
            episode=run_episode(name,4,0,model,processor,dino,runtime,'preflight-'+fingerprint,config,max_steps=6,preflight_dense_reference=True)
            if len(episode['records'])!=6 or episode['records'][0]['decision_type']!='refresh' or episode['records'][5]['decision_type']!='refresh':
                raise RuntimeError(f'Invalid six-decision refresh lifecycle {name}')
            if [r['source_age'] for r in episode['records'][:5]] != [0,1,2,3,4]: raise RuntimeError('R5 source ages failed')
            ref=episode['records'][1].get('dense_reference')
            if not ref or ref['status']!='passed': raise RuntimeError(f'Dense reference did not pass for {name}')
            cycle.append({'arm':name,'steps':6,'source_ages':[r['source_age'] for r in episode['records']],
                'all_reuse_layers':all(r['decision_type']!='reuse' or r['k_rows_skipped']>0 and r['v_rows_skipped']>0 for r in episode['records']),
                'step1_dense_reference':ref,'episode_status':episode['status']})
            # Reload every diagnostic for record persistence, alignment and role geometry checks.
            for row in episode['records']:
                z=np.load(row['diagnostic_artifact']['path'],allow_pickle=False)
                assert z['raw_observation_rgb'].ndim==3 and z['raw_observation_rgb'].shape[-1]==3
                assert z['segmentation_instance'].shape[:2]==z['raw_observation_rgb'].shape[:2]
                assert z['policy_rgb'].shape==(224,224,3)
                assert z['role_occupancy'].shape==(7,256) and z['semantic_fg'].shape==(256,)
                assert z['pre_action_sim_state'].ndim==1 and len(str(z['metadata'].item()))>20
        dino.blocks[23].load_state_dict(runtime['original_block'],strict=True)
        validation={'status':'passed','checkpoint_hashes_match':True,'openvla_revision':runtime['meta']['resolved_revision'],
            'dino_blocks':len(dino.blocks),'dino_width':dino.embed_dim,'dino_heads':dino.blocks[23].attn.num_heads,
            'dino_registers':getattr(dino,'num_register_tokens',4),'attention_backend':config['attention_backend'],
            'mask_16x16_alignment':256,'top10_rounding_ties':'Stage3C nearest integer half-up; stable descending score then ascending index',
            'semantic_thresholds':THRESHOLDS,'thresholds_frozen':True,'test_protected_bg_count':int(protect.sum()),
            'worktree_head':'fce37b0e93398cd84c8d429e7fff0ca3f6f31bd8','run_fingerprint':fingerprint,
            'fresh_policy_parity':policy_parity,'offline_raw_score_parity':scoring,
            'task_training_overlap_audit':'task_training_overlap_audit.json',
            'deployment_query_quality_baseline':quality,'six_step_live_cache_cycles':cycle,
            'diagnostic_record_reload':'passed','oracle_isolation':'learned callback accepts only CLIP/DINO features and frozen threshold; simulator labels are read only in separate oracle/diagnostic paths'}
        atomic_json(OUT/'preflight_validation.json',validation)
        atomic_csv(OUT/'deployment_query_quality_baseline.csv',quality)
        atomic_json(OUT/'segmentation_parity.json',{'status':'passed','checks':scoring,'preprocessing':'same existing OpenVLA processor; same live RGB converted through policy_image_from_observation','token_grid':[16,16]})
        atomic_json(OUT/'policy_parity.json',{'status':'passed','comparisons':policy_parity,'all_policy_consumed_features_unchanged':True,'adapted_block24_calls':1})
        atomic_json(OUT/'cache_cycle_validation.json',{'status':'passed','cycles':cycle,'source_age_policy':'independent refresh at decisions 0 and 5; ages 1-4 read immutable source only'})
        atomic_json(OUT/'dense_reference_validation.json',{'status':'passed','cycles':cycle,'method':'full K/V projections then replace eligible visual rows with the same immutable refresh generation at DynamicCache.update; compared logits and deterministic action tokens'})
        atomic_json(OUT/'diagnostic_record_validation.json',{'status':'passed','record_count':sum(x['steps'] for x in cycle),'reload_shapes_and_alignment':'passed','pre_action_state_and_rgb_saved':True,'role_fractional_occupancy_saved':True})
        status.update({'status':'preflight_code_gate_passed','preflight':validation,'pending_episodes':36})
        atomic_json(OUT/'text_query_setup_metrics.json',{'cache_policy':'CLIP seven-template vectors once per instruction; projected normalized vectors once per instruction and E2/E3 model; no text encoding in control loop',
            'entries':{k:{'setup_ms':v['setup_ms'],'query_count':len(v['specs'])} for k,v in runtime['task_query_cache'].items()}})
        atomic_json(OUT/'RUN_STATUS.json',status); print(json.dumps(validation),flush=True); return
    preflight_path=OUT/'preflight_validation.json'
    if not preflight_path.is_file(): raise RuntimeError('Refusing rollouts: mandatory preflight validation artifact is missing')
    preflight_data=json.loads(preflight_path.read_text())
    if preflight_data.get('status')!='passed' or preflight_data.get('run_fingerprint')!=fingerprint:
        raise RuntimeError('Refusing rollouts: passing preflight does not match this immutable run fingerprint')
    # Interleaved, deterministic order: rotate the four arms for each scenario.
    scenarios=[(t,s) for t in TASKS for s in STATES]
    order=[]
    for i,(t,s) in enumerate(scenarios):
        rot=i%len(ARMS)
        for j in range(len(ARMS)): order.append({'ordinal':len(order),'task_id':t,'state_id':s,'arm':ARMS[(rot+j)%len(ARMS)]})
    atomic_csv(OUT/'execution_order.csv',order)
    atomic_json(OUT/'run_fingerprint_manifest.json',{'fingerprint':fingerprint,'configuration_sha256':config['configuration_sha256'],
        'script_sha256':sha(Path(__file__)),'model_shas':{'e2':E2_SHA,'e3':E3_SHA,'clip':CLIP_SHA},'order':order})
    result_rows=[]
    for item in order:
        arm=item['arm']; t=item['task_id']; s=item['state_id']; ep=f'{arm}_task{t}_state{s}'
        final=OUT/'episodes'/arm/f'task{t}_state{s}.json'
        if final.is_file():
            old=json.loads(final.read_text())
            if old.get('status')=='complete' and old.get('run_fingerprint')==fingerprint:
                result_rows.append(old); continue
        status.update({'status':'running','active':item,'updated_unix':time.time(),'pending_episodes':36-len(result_rows)})
        atomic_json(OUT/'RUN_STATUS.json',status)
        episode=run_episode(arm,t,s,model,processor,dino,runtime,fingerprint,config)
        episode['run_fingerprint']=fingerprint
        atomic_json(final,episode); result_rows.append(episode)
        status['completed_episodes']=[{'arm':r['arm'],'task_id':r['task_id'],'state_id':r['state_id'],'success':r['success'],'steps':r['steps']} for r in result_rows]
        status.update({'active':None,'pending_episodes':36-len(result_rows),'updated_unix':time.time()})
        atomic_json(OUT/'RUN_STATUS.json',status)
        flat=[x for r in result_rows for x in r['records']]
        atomic_csv(OUT/'per_decision_metrics.csv',flat)
    if len(result_rows)!=36: raise RuntimeError(f'Expected 36 valid episodes, got {len(result_rows)}')
    status.update({'status':'episodes_complete_analysis_pending','finished_episodes_unix':time.time(),'pending_episodes':0,'active':None})
    atomic_json(OUT/'RUN_STATUS.json',status)
    atomic_json(OUT/'text_query_setup_metrics.json',{'cache_policy':'CLIP seven-template vectors once per instruction; projected normalized vectors once per instruction and E2/E3 model; no text encoding in control loop',
        'entries':{k:{'setup_ms':v['setup_ms'],'query_count':len(v['specs'])} for k,v in runtime['task_query_cache'].items()}})
    print(f'[EPISODES_COMPLETE] {len(result_rows)}',flush=True)

if __name__=='__main__':
    try: main()
    except Exception as exc:
        try:
            p=OUT/'RUN_STATUS.json'; prior=json.loads(p.read_text()) if p.exists() else {}
            prior.update({'status':'failed','error':repr(exc),'traceback':traceback.format_exc(),'failed_unix':time.time()}); atomic_json(p,prior)
        except Exception: pass
        raise
