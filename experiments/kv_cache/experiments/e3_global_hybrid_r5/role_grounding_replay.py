#!/usr/bin/env python3
"""Recompute bounded per-query E3 grounding on the saved diagnostic RGB frames.

This is frozen-model offline inference. It does not step a simulator or alter
the established cache policy. Fractional role labels are used as weights.
"""
import argparse, csv, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
SRC=ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5'
sys.path[:0]=[str(ROOT),'/opt/openvla',str(SRC)]
import run as base
from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call

ROLES=('manipulated_objects','destination_objects','task_relevant_fixtures',
       'task_relevant_objects','robot_arm','robot_gripper','robot_mount')
THRESHOLDS=(.409,.475,.500)

def write_rows(path, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def encode_query(phrase, runtime, projection):
    toks=runtime['tokenizer']([t.format(phrase) for t in base.TEMPLATES]).to('cuda:0')
    with torch.inference_mode():
        emb=runtime['clip'].encode_text(toks).float().mean(0,keepdim=True)
        return F.normalize(projection(emb).float(),dim=-1)

def metric(y, pred):
    y=np.asarray(y,dtype=np.float64); pred=np.asarray(pred,dtype=bool)
    mass=float(y.sum()); tp=float(y[pred].sum()); fp=float((1-y)[pred].sum()); fn=mass-tp
    denom=mass+fp
    return {'oracle_mass_patch_equiv':mass,'true_positive_mass':tp,
            'false_positive_background_mass':fp,'false_negative_mass':fn,
            'recall':tp/mass if mass else None,'precision':tp/(tp+fp) if tp+fp else None,
            'fractional_iou':tp/denom if denom else None,
            'predicted_patch_coverage':float(pred.mean())}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--max-frames',type=int,default=0);args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    model,processor,dino,runtime=base.load_components()
    dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True)
    task_cache={}; rows=[]; frame_count=0
    root=OUT/'reconstructed'
    folders=sorted(root.glob('tau_*/task*_state*'))
    expected_frames=12*len(folders)
    for folder in folders:
        tau_folder=folder.parent.name
        source_tau=float(tau_folder.replace('tau_','').replace('p','.'))
        task_state=folder.name
        tid=int(task_state.split('_')[0].replace('task','')); sid=int(task_state.split('_')[1].replace('state',''))
        step_files=sorted(folder.glob('*.npz'))[:12]
        if len(step_files)<12: raise RuntimeError(f'{folder} has only {len(step_files)} saved frames')
        task,_,env=base.make_env_and_task(tid);env.close(); desc=task.language.lower(); prompt=f'In: What action should the robot take to {desc}?\nOut:'
        if tid not in task_cache:
            q=base.cached_task_queries(desc,runtime)
            specs=q['specs']; projection=runtime['projections']['e3_global_r5']
            vectors=q['projected']['e3_global_r5']
            phrases=[x['phrase'] for x in specs]
            task_cache[tid]={'specs':specs,'phrases':phrases,'vectors':vectors,
                             'extra':{p:encode_query(p,runtime,projection) for p in
                                      ({4:['wooden cabinet','drawer','black bowl'],5:['ramekin','black bowl'],7:['black bowl']}[tid])}}
        q=task_cache[tid]; vectors=q['vectors']; phrase_to_ix={p:i for i,p in enumerate(q['phrases'])}
        for step_file in step_files:
            step=int(step_file.stem)
            with np.load(step_file,allow_pickle=False) as z:
                image=np.asarray(z['policy_rgb']); roles=np.asarray(z['role_occupancy'],np.float32)
                if roles.shape!=(len(ROLES),256):raise RuntimeError(f'role mask shape mismatch {roles.shape} in {step_file}')
            box={}
            def hook(_m,_i,o):
                if isinstance(o,(tuple,list)):o=o[0]
                box['features']=dino.norm(o)[:,5:,:].detach()
            h=dino.blocks[23].register_forward_hook(hook)
            try:
                with torch.inference_mode(): _policy_call(model,processor,image,prompt,torch.device('cuda:0'),None,monitor=False)
            finally:h.remove()
            features=box.get('features')
            if features is None or tuple(features.shape)!=(1,256,1024):raise RuntimeError('native final DINO feature capture invalid')
            score=base.raw_maps(features[0],vectors,None).float().cpu().numpy()
            extra_scores={p:base.raw_maps(features[0],v,None).float().cpu().numpy()[0] for p,v in q['extra'].items()}
            role_union=np.clip(roles[:6].sum(0),0,1)
            for tau_eval in THRESHOLDS:
                pred=score.max(0)>=tau_eval
                expanded=score.copy()
                if tid==4: expanded=np.concatenate([expanded,extra_scores['wooden cabinet'][None],extra_scores['drawer'][None]],axis=0)
                if tid==5: expanded=np.concatenate([expanded,extra_scores['ramekin'][None]],axis=0)
                pred_expanded=expanded.max(0)>=tau_eval
                for ri,role in enumerate(ROLES):
                    y=roles[ri]
                    if y.sum()<=0: continue
                    # The mapped query is the category query in the frozen manifest;
                    # the robot-role prompts are fixed by construction.
                    if role=='manipulated_objects': qi=phrase_to_ix.get('bowl')
                    elif role=='destination_objects': qi=phrase_to_ix.get('plate')
                    elif role=='task_relevant_fixtures': qi=phrase_to_ix.get('stove')
                    elif role=='robot_arm': qi=phrase_to_ix.get('robot arm')
                    elif role=='robot_gripper': qi=phrase_to_ix.get('robot gripper')
                    else: qi=None
                    row={'task_id':tid,'state_id':sid,'observation_source_threshold':source_tau,'step':step,
                         'evaluation_threshold':tau_eval,'metric_scope':'per_saved_fixed-observation frame',
                         'role':role,'query_phrase':q['phrases'][qi] if qi is not None else None,
                         'query_available':qi is not None,'query_has_oracle_role_label':True}
                    if qi is not None: row.update({'own_query_'+k:v for k,v in metric(y,score[qi]>=tau_eval).items()})
                    row.update({'original_union_'+k:v for k,v in metric(y,pred).items()})
                    row.update({'expanded_union_'+k:v for k,v in metric(y,pred_expanded).items()})
                    rows.append(row)
                rows.append({'task_id':tid,'state_id':sid,'observation_source_threshold':source_tau,'step':step,
                    'evaluation_threshold':tau_eval,'metric_scope':'per_saved_fixed-observation frame','role':'task_relevant_union',
                    'query_phrase':'max over original instruction-derived query embeddings','query_available':True,
                    'query_has_oracle_role_label':True,**{'original_union_'+k:v for k,v in metric(role_union,pred).items()},
                    **{'expanded_union_'+k:v for k,v in metric(role_union,pred_expanded).items()}})
            frame_count+=1
            if frame_count%8==0:
                write_rows(OUT/'role_grounding_metrics.csv',rows)
                (OUT/'role_grounding_replay_status.json').write_text(json.dumps({'status':'running','frames_completed':frame_count,'rows':len(rows),'updated_unix':time.time()},indent=2)+'\n')
            if args.max_frames and frame_count>=args.max_frames:break
        if args.max_frames and frame_count>=args.max_frames:break
    write_rows(OUT/'role_grounding_metrics.csv',rows)
    status={'status':'complete' if frame_count==expected_frames else 'bounded_smoke','frames_completed':frame_count,'expected_frames':expected_frames,'metric_rows':len(rows),
            'thresholds':THRESHOLDS,'source_trajectory_thresholds':sorted({float(p.parent.name.replace('tau_','').replace('p','.')) for p in folders}),
            'oracle_roles_without_positive_pixels_excluded_per_frame':True,
            'unlabeled_task_fixtures':{'task4':['wooden cabinet','drawer'],'task5':['ramekin'],'task7':['stove']},
            'actions_applied':False,'trained_weights_modified':False,'updated_unix':time.time()}
    (OUT/'role_grounding_replay_status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status,indent=2))

if __name__=='__main__':main()
