#!/usr/bin/env python3
"""Offline frozen-model score-map comparison for omitted task query phrases."""
import csv,json,sys,time,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
BASE=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5'
sys.path.insert(0,str(ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5'))
import run as base
from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call

TEMPLATES=base.TEMPLATES
SCENARIOS=((4,0),(4,1),(4,2),(7,2),(7,0),(5,2))

def encode_query_phrases(phrases, runtime, projection):
    toks=runtime['tokenizer']([temp.format(p) for p in phrases for temp in TEMPLATES]).to('cuda:0')
    with torch.inference_mode():
        raw=runtime['clip'].encode_text(toks).float().reshape(len(phrases),len(TEMPLATES),512).mean(1)
        return F.normalize(projection(raw).float(),dim=-1)

def main():
    model,processor,dino,runtime=base.load_components()
    dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True)
    projection=runtime['projections']['e3_global_r5']
    rows=[]
    for tid,sid in SCENARIOS:
        cap=OUT/f'reconstructed/tau_0p475/task{tid}_state{sid}'
        episode=json.loads((BASE/'bg_streak5/threshold_sweep/threshold_0p475'/f'episodes/task{tid}_state{sid}.json').read_text())
        recon=json.loads((cap/'manifest.json').read_text());step=1
        meta=recon['records'][step];rec=episode['records'][step]
        with np.load(meta['path'],allow_pickle=False) as z:
            image=np.asarray(z['policy_rgb']);roles=np.asarray(z['role_occupancy'],np.float32)
        task,_,env=base.make_env_and_task(tid);env.close(); description=task.language
        prompt=f'In: What action should the robot take to {description.lower()}?\nOut:'
        features={}
        def hook(_m,_i,out):
            if isinstance(out,(tuple,list)):out=out[0]
            features['patches']=dino.norm(out)[:,5:,:].detach()
        h=dino.blocks[23].register_forward_hook(hook)
        try:
            _policy_call(model,processor,image,prompt,torch.device('cuda:0'),base.resolve_unnorm_key(model,None),monitor=False)
        finally:h.remove()
        if tuple(features['patches'].shape)!=(1,256,1024):raise RuntimeError('DINO feature geometry mismatch')
        original=base.cached_task_queries(description,runtime)
        specs=original['specs']; phrases=[x['phrase'] for x in specs]
        variants=[]
        if tid==4:
            variants=[('add_wooden_cabinet',phrases+['wooden cabinet']),('add_drawer',phrases+['drawer']),
                ('add_both_omitted',phrases+['wooden cabinet','drawer']),
                ('replace_bowl_with_black_bowl',[('black bowl' if p=='bowl' else p) for p in phrases])]
        elif tid==5:
            variants=[('add_ramekin',phrases+['ramekin']),
                ('replace_bowl_with_black_bowl',[('black bowl' if p=='bowl' else p) for p in phrases])]
        else:
            variants=[('replace_bowl_with_black_bowl',[('black bowl' if p=='bowl' else p) for p in phrases])]
        base_vec=original['projected']['e3_global_r5']
        base_scores=base.raw_maps(features['patches'][0],base_vec,None).detach().cpu().numpy()
        base_fg=base_scores.max(0)>=.475
        reused=np.zeros(256,bool);reused[np.asarray(rec['reused_indices'],dtype=np.int64)]=True
        fg_role=np.clip(roles[:6].sum(0),0,1)
        base_winner=base_scores.argmax(0)
        for name,variant_phrases in variants:
            vec=encode_query_phrases(variant_phrases,runtime,projection)
            scores=base.raw_maps(features['patches'][0],vec,None).detach().cpu().numpy()
            fg=scores.max(0)>=.475;added=fg&~base_fg
            role_added={r:float(roles[i,added].sum()) for i,r in enumerate(('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount'))}
            winner=scores.argmax(0)
            row={'task_id':tid,'state_id':sid,'step':step,'threshold':.475,'variant':name,
                'base_queries':'|'.join(phrases),'variant_queries':'|'.join(variant_phrases),
                'base_fg_count':int(base_fg.sum()),'variant_fg_count':int(fg.sum()),'additional_protected_tokens':int(added.sum()),
                'additional_tokens_that_were_reused':int((added&reused).sum()),'extra_role_occupancy_patch_equiv':json.dumps(role_added,sort_keys=True),
                'added_tokens_with_zero_saved_role_occupancy':int((added&(fg_role==0)).sum()),
                'added_role_occupancy_fraction':float(fg_role[added].sum()/max(float(fg_role.sum()),1e-8)),
                'query_winner_changed_patch_count':int((winner!=base_winner).sum()),
                'max_score_abs_change':float(np.max(np.abs(scores.max(0)-base_scores.max(0)))),
                'rgb_sha256':meta['rgb_sha256'],'sim_state_sha256':meta['sim_state_sha256'],
                'scope':'offline score/mask comparison only; no cache intervention or action attribution'}
            rows.append(row)
    p=OUT/'query_intervention_metrics.csv';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({'status':'complete','frames':len(SCENARIOS),'variants':len(rows),'path':str(p)},indent=2))
if __name__=='__main__':main()
