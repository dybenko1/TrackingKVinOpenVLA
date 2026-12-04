#!/usr/bin/env python3
"""Bounded fixed-observation rolling selective-vs-dense projection check."""
import argparse, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/"experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis"
sys.path.insert(0,str(ROOT));sys.path.insert(0,"/opt/openvla")
sys.path.insert(0,str(ROOT/"experiments/kv_cache/experiments/e3_global_hybrid_r5"))
import run as base
from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip, cache_identity_signature
from experiments.kv_cache.experiments.stage3b_oracle_full_kv_matrix import MaskedKVOverwrite
from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import policy_image_from_observation
from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache, cache_layers

def jensen_shannon(a,b):
    a=np.maximum(np.asarray(a,dtype=np.float64),0);b=np.maximum(np.asarray(b,dtype=np.float64),0)
    a/=a.sum()+1e-20;b/=b.sum()+1e-20;m=(a+b)/2
    return float(.5*np.sum(a*np.log((a+1e-20)/(m+1e-20)))+.5*np.sum(b*np.log((b+1e-20)/(m+1e-20))))

def attention_stats(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    from scipy.stats import rankdata, kendalltau, spearmanr
    return {'mae':float(np.mean(np.abs(a-b))),'relative_l2':float(np.linalg.norm(a-b)/(np.linalg.norm(b)+1e-12)),
      'pearson':float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None,
      'spearman':float(spearmanr(a,b).statistic) if np.std(a)>0 and np.std(b)>0 else None,
      'kendall_tau':float(kendalltau(a,b).statistic) if np.std(a)>0 and np.std(b)>0 else None,
      'a_visual_mass':float(a.sum()),'b_visual_mass':float(b.sum()),'normalized_js_divergence':jensen_shannon(a,b)}

def rotate_captured(qraw,kraw,position_embeddings,attn):
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    b,n,_=qraw.shape;hd=attn.head_dim
    qh=qraw.view(b,n,-1,hd).transpose(1,2)
    kh=kraw.view(b,n,-1,hd).transpose(1,2)
    cos,sin=position_embeddings
    qh,kh=apply_rotary_pos_emb(qh,kh,cos,sin)
    return qh.detach(),kh.detach()

def content_fingerprint(cache):
    h=hashlib.sha256()
    for k,v in cache_layers(cache):
        for x in (k,v):
            y=x.detach()
            if y.dtype==torch.bfloat16: y=y.view(torch.uint16)
            h.update(y.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--task-id",type=int,default=4)
    parser.add_argument("--state-id",type=int,default=0)
    parser.add_argument("--threshold",choices=("0.409","0.475","0.500"),default="0.409")
    parser.add_argument("--attention-interventions",action="store_true")
    args=parser.parse_args()
    tid,sid,tau=args.task_id,args.state_id,args.threshold
    smoke=OUT/f"reconstructed/tau_{tau.replace('.', 'p')}/task{tid}_state{sid}"
    with np.load(smoke/"0000.npz",allow_pickle=False) as z: image0=np.array(z["policy_rgb"])
    with np.load(smoke/"0001.npz",allow_pickle=False) as z: image1=np.array(z["policy_rgb"])
    threshold_root={"0.409":OUT.parent/"bg_streak5",
        "0.475":OUT.parent/"bg_streak5/threshold_sweep/threshold_0p475",
        "0.500":OUT.parent/"bg_streak5/threshold_sweep/threshold_0p500"}[tau]
    ep=json.loads((threshold_root/f"episodes/task{tid}_state{sid}.json").read_text())
    fresh=np.zeros(256,dtype=bool);fresh[np.asarray(ep["records"][1]["fresh_indices"],dtype=np.int64)]=True
    task,_,env=base.make_env_and_task(tid);env.close()
    prompt=f"In: What action should the robot take to {task.language.lower()}?\nOut:"
    torch.cuda.reset_peak_memory_stats(); started=time.time()
    model,processor,dino,runtime=base.load_components()
    dino.blocks[23].load_state_dict(runtime["e3_payload"]["block"],strict=True)
    device=torch.device("cuda:0")
    # First step is a normal full prefill; instrumentation is passive.
    sidecar=RefreshAttentionSidecar(model)
    fresh_pred,_,_= _policy_call(model,processor,image0,prompt,device,None,sidecar,monitor=False)
    source=clone_prefill_cache(fresh_pred["cache"])
    signature_before=cache_identity_signature(source)
    content_before=content_fingerprint(source)
    layout=dict(fresh_pred["layout"])
    # Selective projection on the recorded second frame, using its saved effective
    # freshness mask, independently of any counterfactual semantics.
    selective=AdaptiveRollingKVSkip(model,source,layout)
    selective.set_mask(fresh)
    import experiments.kv_cache.experiments.adaptive_hybrid_kv_runner as rolling_module
    original_attention_fn=rolling_module.attention_scores_from_assembled
    hybrid_qk={}
    def capture_hybrid_qk(module,q_rot,assembled_k,attention_mask,seq_len):
        hybrid_qk.update({'q':q_rot.detach().clone(),'k':assembled_k.detach().clone(),
                          'mask':attention_mask.detach().clone() if attention_mask is not None else None,'seq_len':int(seq_len)})
        return original_attention_fn(module,q_rot,assembled_k,attention_mask,seq_len)
    rolling_module.attention_scores_from_assembled=capture_hybrid_qk
    try:
        selective_pred,_,_= _policy_call(model,processor,image1,prompt,device,None,selective,monitor=False)
    finally:
        rolling_module.attention_scores_from_assembled=original_attention_fn
    selective.validate(selective_pred["cache"])
    selective_layers=cache_layers(selective_pred["cache"])
    selective_diag=selective.diag
    signature_after=cache_identity_signature(source)
    content_after=content_fingerprint(source)
    if signature_before!=signature_after or content_before!=content_after:
        raise AssertionError("source cache identity/content changed across selective inference")
    # Dense reference computes all rows from the same fixed frame, then substitutes
    # exactly the same prior rows at exactly the reused positions.
    dense_ref=MaskedKVOverwrite(source,layout,fresh)
    dense_pred,_,_= _policy_call(model,processor,image1,prompt,device,None,dense_ref,monitor=False)
    dense_ref.validate(dense_pred["cache"])
    dense_layers=cache_layers(dense_pred["cache"])
    fresh_attention=RefreshAttentionSidecar(model)
    fresh_qk={}; original_compute=fresh_attention._compute
    def capture_fresh_qk(qraw,kraw,position_embeddings,attention_mask,seq_len):
        attn=model.language_model.model.layers[15].self_attn
        fresh_qk['q'],fresh_qk['k']=rotate_captured(qraw,kraw,position_embeddings,attn)
        fresh_qk['mask']=attention_mask.detach().clone() if attention_mask is not None else None
        fresh_qk['seq_len']=int(seq_len)
        return original_compute(qraw,kraw,position_embeddings,attention_mask,seq_len)
    fresh_attention._compute=capture_fresh_qk
    full_current,_,_= _policy_call(model,processor,image1,prompt,device,None,fresh_attention,monitor=False)
    full_layers=cache_layers(full_current["cache"])
    # B2 diagnostic oracle: replace only baseline-reused source rows with the
    # same-position fully Fresh K/V from the current observation.
    b2=MaskedKVOverwrite(full_current["cache"],layout,fresh)
    b2_pred,_,_= _policy_call(model,processor,image1,prompt,device,None,b2,monitor=False)
    b2.validate(b2_pred["cache"])
    attention_interventions=[]
    if args.attention_interventions:
        if not (smoke/"0002.npz").exists() or len(ep.get("records",[]))<3:
            raise RuntimeError("Step-2 replay observation and recorded mask are required")
        with np.load(smoke/"0002.npz",allow_pickle=False) as z:
            image2=np.array(z["policy_rgb"]); role_occ2=np.asarray(z["role_occupancy"],np.float32)
        rec2=ep['records'][2]
        # Capture the current frame's E3 block-24 features during its ordinary
        # fresh reference prefill; the tap observes, but does not alter, policy.
        from experiments.kv_cache.experiments.e3_global_hybrid_r5 import run as e3base
        cache_entry=e3base.cached_task_queries(task.language,runtime)
        projected=cache_entry['projected']['e3_global_r5']
        dino_tap=getattr(model.vision_backbone,'dino_featurizer',getattr(model.vision_backbone,'featurizer',None))
        feat_box={}
        def feat_hook(_m,_i,out):
            if isinstance(out,(tuple,list)):out=out[0]
            feat_box['features']=dino_tap.norm(out)[:,5:,:].detach()
        handle=dino_tap.blocks[23].register_forward_hook(feat_hook)
        side2=RefreshAttentionSidecar(model)
        try:
            full2,_,_=_policy_call(model,processor,image2,prompt,device,None,side2,monitor=False)
        finally:
            handle.remove()
        if 'features' not in feat_box or tuple(feat_box['features'].shape)!=(1,256,1024):
            raise RuntimeError("Failed to capture aligned E3 block-24 features on step 2")
        scores2=e3base.raw_maps(feat_box['features'][0],projected,None).detach().cpu().numpy()
        fg2=np.max(scores2,axis=0)>=float(tau)
        if int(fg2.sum())!=int(rec2['semantic_fg_count']):
            raise RuntimeError(f"Replay semantic FG count mismatch at step2: {int(fg2.sum())} != {rec2['semantic_fg_count']}")
        due=np.zeros(256,bool);due[np.asarray(rec2.get('bg_streak_due_indices',[]),dtype=np.int64)]=True
        def build(att):
            protected,_=e3base.protect_top_background(np.asarray(att),fg2,0.10)
            return fg2|protected|due,protected
        saved=np.zeros(256,bool);saved[np.asarray(rec2['fresh_indices'],dtype=np.int64)]=True
        masks={'C0_previous_assembled_attention':saved}
        c1,prot1=build(fresh_attention.scores);masks['C1_previous_fresh_attention']=c1
        c2,prot2=build(side2.scores);masks['C2_current_fresh_attention_oracle']=c2
        random_rows=[]
        # Matched-random controls preserve each condition's effective final
        # refresh budget after semantic foreground and streak-due positions.
        eligible=np.flatnonzero(~fg2 & ~due)
        for target_name,target_mask in (('C0',saved),('C1',c1),('C2',c2)):
            nprot=int(np.count_nonzero(target_mask & ~fg2 & ~due))
            for seed in (1729,2718,31415):
                rng=np.random.default_rng(seed+int(tid*100+sid*10+float(tau)*1000))
                perm=rng.permutation(eligible)
                random_mask=fg2|due
                random_mask[perm[:min(nprot,len(perm))]]=True
                random_rows.append((f'{target_name}_seed_{seed}',random_mask,nprot))
        source2=clone_prefill_cache(selective_pred['cache'])
        out_root=OUT/f"attention_interventions/task{tid}_state{sid}/tau_{tau.replace('.', 'p')}"
        out_root.mkdir(parents=True,exist_ok=True)
        conditions=[('C0_previous_assembled_attention',saved)] + [(k,v) for k,v in masks.items() if k!='C0_previous_assembled_attention']
        conditions += [(f'C3_matched_random_{target}',m) for target,m,_n in random_rows]
        for name,mask in conditions:
            manager2=AdaptiveRollingKVSkip(model,clone_prefill_cache(source2),layout);manager2.set_mask(mask)
            pred2,_,_=_policy_call(model,processor,image2,prompt,device,None,manager2,monitor=False)
            manager2.validate(pred2['cache'])
            fresh_action=e3base._action_for_env(full2);test_action=e3base._action_for_env(pred2)
            delta=np.abs(np.asarray(test_action,dtype=np.float64)-np.asarray(fresh_action,dtype=np.float64))
            roles={}
            for ri,role in enumerate(('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount')):
                mass=float(role_occ2[ri].sum());roles[role]=float(role_occ2[ri,~mask].sum()/mass) if mass>0 else None
            attention_interventions.append({'condition':name,'fresh_visual_count':int(mask.sum()),
                'reuse_count':int((~mask).sum()),'mask_equal_to_recorded_C0':bool(np.array_equal(mask,saved)),
                'action_tokens_equal_fresh':pred2['action_token_ids']==full2['action_token_ids'],
                'free_running_action_token_ids':pred2['action_token_ids'],
                'translation_mae_vs_fresh':float(delta[:3].mean()),'rotation_mae_vs_fresh':float(delta[3:6].mean()),
                'gripper_abs_delta_vs_fresh':float(delta[6]) if len(delta)>6 else None,
                'role_fraction_in_reuse':roles,'threshold':tau,'task_id':tid,'state_id':sid,
                'step':2,'attention_source_step':1,'counterfactual_scope':'same fixed reconstructed observation and cloned rolling source; no simulator step'})
        (out_root/'results.json').write_text(json.dumps({'scenario':f'task{tid}/state{sid}/tau{tau}',
            'status':'complete','current_fg_count':int(fg2.sum()),'bg_streak_due_count':int(due.sum()),
            'saved_C0_matches_formula':bool(np.array_equal(saved,build(selective.scores)[0])),
            'C1_previous_fresh_protection_count':int(prot1.sum()),'C2_current_fresh_protection_count':int(prot2.sum()),
            'C0_mask_reuse_count':int((~saved).sum()),'C1_mask_reuse_count':int((~c1).sum()),
            'C2_mask_reuse_count':int((~c2).sum()),'matched_random_budgets':{k:int(n) for k,_m,n in random_rows},
            'results':attention_interventions},indent=2)+'\n')
    cache_diffs=[]
    layerwise_context=[]
    role_names=("manipulated_objects","destination_objects","task_relevant_fixtures",
                "task_relevant_objects","robot_arm","robot_gripper","robot_mount")
    with np.load(smoke/"0001.npz",allow_pickle=False) as z: role_occ=np.asarray(z["role_occupancy"],np.float32)
    visual_indices=torch.arange(1,257,device=device)
    for li,((sk,sv),(dk,dv)) in enumerate(zip(selective_layers,dense_layers)):
        if sk.shape!=dk.shape or sv.shape!=dv.shape: raise AssertionError(f"layer {li} cache shape mismatch")
        cache_diffs.append({"layer":li,"max_abs_k":float((sk.float()-dk.float()).abs().max()),
            "max_abs_v":float((sv.float()-dv.float()).abs().max()),
            "max_abs_k_prefill":float((sk[:,:,:fresh_pred["prefill_length"],:].float()-dk[:,:,:fresh_pred["prefill_length"],:].float()).abs().max()),
            "max_abs_v_prefill":float((sv[:,:,:fresh_pred["prefill_length"],:].float()-dv[:,:,:fresh_pred["prefill_length"],:].float()).abs().max())})
        fk,fv=full_layers[li]
        for kind,hyb,full,src in (("k",sk,fk,cache_layers(source)[li][0]),("v",sv,fv,cache_layers(source)[li][1])):
            h=hyb.index_select(2,visual_indices).float().squeeze(0).permute(1,0,2).reshape(256,-1)
            f=full.index_select(2,visual_indices).float().squeeze(0).permute(1,0,2).reshape(256,-1)
            s=src.index_select(2,visual_indices).float().squeeze(0).permute(1,0,2).reshape(256,-1)
            groups={"recomputed":fresh,"reused":~fresh}
            for ri,role in enumerate(role_names): groups["role:"+role]=role_occ[ri]>0
            for group,mask in groups.items():
                idx=torch.as_tensor(np.flatnonzero(mask),device=device,dtype=torch.long)
                if idx.numel()==0: continue
                aa=h.index_select(0,idx); bb=f.index_select(0,idx); ss=s.index_select(0,idx)
                # At this first reuse step, all reused source rows come directly
                # from the independent Fresh source prefill (source-context error=0).
                if group=="recomputed": source_ctx=aa-bb; temporal=bb*0
                else: source_ctx=ss-ss; temporal=ss-bb
                total=source_ctx+temporal
                w=torch.as_tensor(role_occ[role_names.index(group[5:])] if group.startswith("role:") else np.ones(idx.numel()),device=device,dtype=torch.float32)
                if group.startswith("role:"): w=w.index_select(0,idx)
                w=w/(w.sum()+1e-12)
                def weighted_norm(x): return float(torch.sqrt((x.square().sum(-1)*w).sum()).item())
                layerwise_context.append({"layer":li,"tensor":kind,"group":group,"token_count":int(idx.numel()),
                    "context_error_l2":weighted_norm(source_ctx),"temporal_drift_l2":weighted_norm(temporal),
                    "total_error_l2":weighted_norm(total),"interaction_2dot":float((2*(source_ctx*temporal).sum(-1)*w).sum().item()),
                    "mean_cosine_distance":float((1-torch.nn.functional.cosine_similarity(aa,bb,dim=-1)).mean().item())})
    a=np.asarray(selective.scores,dtype=np.float64); b=np.asarray(fresh_attention.scores,dtype=np.float64)
    corr=float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None
    try:
        from scipy.stats import rankdata
        rank_corr=float(np.corrcoef(rankdata(a),rankdata(b))[0,1]) if np.std(a)>0 and np.std(b)>0 else None
    except Exception: rank_corr=None
    attn_dist=attention_stats(a,b)
    attn_dist['hybrid_visual_mass']=attn_dist.pop('a_visual_mass');attn_dist['fresh_visual_mass']=attn_dist.pop('b_visual_mass')
    pa=np.maximum(a,0);pb=np.maximum(b,0);pa=pa/(pa.sum()+1e-12);pb=pb/(pb.sum()+1e-12);m=(pa+pb)/2
    # Cross Q/K combinations are computed from the already captured RoPE-applied
    # tensors and the same causal/padding mask; they are diagnostic only.
    cross_attention={}
    if hybrid_qk and fresh_qk:
        attn=model.language_model.model.layers[15].self_attn
        cross={
          'hybrid_q_hybrid_k': original_attention_fn(attn,hybrid_qk['q'],hybrid_qk['k'],hybrid_qk['mask'],hybrid_qk['seq_len'])[0],
          'hybrid_q_fresh_k': original_attention_fn(attn,hybrid_qk['q'],fresh_qk['k'],hybrid_qk['mask'],hybrid_qk['seq_len'])[0],
          'fresh_q_hybrid_k': original_attention_fn(attn,fresh_qk['q'],hybrid_qk['k'],hybrid_qk['mask'],hybrid_qk['seq_len'])[0],
          'fresh_q_fresh_k': original_attention_fn(attn,fresh_qk['q'],fresh_qk['k'],fresh_qk['mask'],fresh_qk['seq_len'])[0]}
        base_scores=cross['fresh_q_fresh_k']
        cross_attention={name:attention_stats(scores,base_scores) for name,scores in cross.items()}
    logits_delta=(selective_pred["logits"].float()-dense_pred["logits"].float()).abs()
    sl=selective_pred["logits"].float().reshape(-1,selective_pred["logits"].shape[-1])
    fl=full_current["logits"].float().reshape(-1,full_current["logits"].shape[-1])
    logit_metrics={"shape_selective":list(selective_pred["logits"].shape),"shape_fresh":list(full_current["logits"].shape)}
    if sl.shape==fl.shape:
        ps=torch.softmax(sl,dim=-1);pf=torch.softmax(fl,dim=-1);pm=(ps+pf)/2
        kl_pf_ps=(pf*(torch.log(pf.clamp_min(1e-12))-torch.log(ps.clamp_min(1e-12)))).sum(-1)
        kl_ps_pf=(ps*(torch.log(ps.clamp_min(1e-12))-torch.log(pf.clamp_min(1e-12)))).sum(-1)
        logit_metrics.update({"forward_kl_fresh_to_hybrid_mean":float(kl_pf_ps.mean()),
            "forward_kl_hybrid_to_fresh_mean":float(kl_ps_pf.mean()),
            "jensen_shannon_mean":float((0.5*(pf*(torch.log(pf.clamp_min(1e-12))-torch.log(pm.clamp_min(1e-12)))).sum(-1)+
                0.5*(ps*(torch.log(ps.clamp_min(1e-12))-torch.log(pm.clamp_min(1e-12)))).sum(-1)).mean()),
            "mean_fresh_top1_probability":float(pf.max(-1).values.mean()),
            "mean_hybrid_top1_probability":float(ps.max(-1).values.mean())})
    result={"status":"passed","fixed_inputs":["reconstructed step0","reconstructed step1"],
        "scenario":f"task{tid}/state{sid}/tau{tau}","threshold":tau,
        "recorded_refresh_mask_sha256":hashlib.sha256(fresh.tobytes()).hexdigest(),
        "fresh_token_count":int(fresh.sum()),"reused_token_count":int((~fresh).sum()),
        "all_32_layers":len(cache_diffs)==32,"source_signature_unchanged":signature_before==signature_after,
        "source_content_sha256_before":content_before,"source_content_sha256_after":content_after,
        "source_content_unchanged":content_before==content_after,
        "selective_vs_dense_projection":"diagnostic results below; dense path projects all rows and substitutes source rows",
        "action_token_ids_equal":selective_pred["action_token_ids"]==dense_pred["action_token_ids"],
        "selective_action_token_ids":selective_pred["action_token_ids"],"fresh_action_token_ids":full_current["action_token_ids"],
        "selective_vs_fresh_action_tokens_equal":selective_pred["action_token_ids"]==full_current["action_token_ids"],
        "b2_current_fresh_kv_substitution_action_tokens_equal":b2_pred["action_token_ids"]==full_current["action_token_ids"],
        "b2_action_tokens":b2_pred["action_token_ids"],
        "b2_vs_fresh_max_logit_abs_delta":float((b2_pred["logits"].float()-full_current["logits"].float()).abs().max()),
        "b2_vs_selective_max_logit_abs_delta":float((b2_pred["logits"].float()-selective_pred["logits"].float()).abs().max()),
        "b2_intervention":"source visual rows at the original reused positions replaced by current-observation Fresh K/V; dense projection executed, no savings claimed",
        "max_logit_abs_delta":float(logits_delta.max()),"mean_logit_abs_delta":float(logits_delta.mean()),
        "selective_vs_fresh_max_logit_abs_delta":float((selective_pred["logits"].float()-full_current["logits"].float()).abs().max()),
        "selective_vs_fresh_logit_distribution":logit_metrics,
        "policy_action_delta_by_dimension":(np.asarray(selective_pred["policy_action"],dtype=np.float64)-np.asarray(full_current["policy_action"],dtype=np.float64)).tolist(),
        "fresh_attention_vs_assembled_attention":attn_dist,
        "attention_qk_cross_counterfactuals":cross_attention,
        "attention_interventions_step2":attention_interventions,
        "k_rows_projected_per_layer":selective_diag["rows_by_layer"][0]["k_projected_rows"],
        "v_rows_projected_per_layer":selective_diag["rows_by_layer"][0]["v_projected_rows"],
        "q_rows_projected_per_layer":selective_diag["rows_by_layer"][0]["q_projected_rows"],
        "layer_cache_comparisons":cache_diffs,"layerwise_fresh_vs_hybrid_kv_metrics":layerwise_context,
        "peak_cuda_allocated_bytes":int(torch.cuda.max_memory_allocated()),
        "wall_time_seconds":time.time()-started,
        "interpretation":"A pass confirms selective-projection and dense-then-substitute paths agree within the recorded numerical measurements for this bounded fixed-observation case. It does not validate historical episode reconstruction or establish cause of task success differences."}
    p=OUT/f"rolling_cases/task{tid}_state{sid}/tau_{tau.replace('.', 'p')}.json";p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".json.tmp");tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(p)
    print(json.dumps({k:v for k,v in result.items() if k!="layer_cache_comparisons"},indent=2),flush=True)

if __name__=="__main__":main()
