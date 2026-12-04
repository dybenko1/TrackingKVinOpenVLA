#!/usr/bin/env python3
"""Bounded B2/B4 layer-group K/V counterfactuals on saved observations.

B1 substitutes fully Fresh current-observation K/V only in one layer group.
B3 freshly projects every visual row from hybrid hidden states in one group,
while other layers retain the baseline reused source rows. Neither condition
claims projection savings; no actions are applied to the simulator.
"""
import csv,json,sys,time
from pathlib import Path
import numpy as np, torch
from transformers.cache_utils import DynamicCache

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
SRC=ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5'
sys.path.insert(0,str(ROOT));sys.path.insert(0,'/opt/openvla');sys.path.insert(0,str(SRC))
import run as base
import e3_bg_streak5 as streak
from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip
from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache,cache_layers

CASES=((4,0,'0.475'),(4,1,'0.475'),(7,0,'0.500'),(5,2,'0.475'))
GROUPS={'early_0_7':tuple(range(0,8)),'middle_8_15':tuple(range(8,16)),
        'late_16_23':tuple(range(16,24)),'final_24_31':tuple(range(24,32))}

def action_errors(a,b):
    d=np.abs(np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64))
    return {'translation_mae':float(d[:3].mean()),'rotation_mae':float(d[3:6].mean()),'gripper_abs_error':float(d[6]) if len(d)>6 else None,'per_dim_abs_error':d.tolist()}

class LayerGroupKVOverride:
    def __init__(self,source,fresh_current,layout,reused,group,mode):
        self.source=source;self.fresh=fresh_current;self.layout=layout;self.reused=np.asarray(reused,bool)
        self.group=tuple(group);self.mode=mode;self.original=None;self.calls=[]
    def __enter__(self):
        self.original=DynamicCache.update
        source_layers=cache_layers(self.source);fresh_layers=cache_layers(self.fresh)
        positions=torch.as_tensor(np.flatnonzero(self.reused)+int(self.layout['visual'][0]),dtype=torch.long)
        group=set(self.group);length=int(self.layout['prefill_length']);original=self.original
        def update(cache,key,value,layer_idx,cache_kwargs=None):
            if layer_idx<32 and key.shape[-2]==length:
                idx=positions.to(key.device)
                if layer_idx in group and self.mode=='B2_current_fresh_reference_injection':
                    rk,rv=fresh_layers[layer_idx]
                    key.index_copy_(2,idx,rk.index_select(2,idx.to(rk.device)))
                    value.index_copy_(2,idx,rv.index_select(2,idx.to(rv.device)))
                    source_kind='fully_fresh_current'
                elif layer_idx in group and self.mode=='B4_hybrid_hidden_recompute':
                    source_kind='current_hybrid_hidden_projection'
                else:
                    rk,rv=source_layers[layer_idx]
                    key.index_copy_(2,idx,rk.index_select(2,idx.to(rk.device)))
                    value.index_copy_(2,idx,rv.index_select(2,idx.to(rv.device)))
                    source_kind='original_reuse_source'
                self.calls.append({'layer':int(layer_idx),'source_kind':source_kind,'reused_rows':int(idx.numel())})
            return original(cache,key,value,layer_idx,cache_kwargs)
        DynamicCache.update=update
        return self
    def __exit__(self,*_):DynamicCache.update=self.original

def main():
    model,processor,dino,runtime=base.load_components();dino.blocks[23].load_state_dict(runtime['e3_payload']['block'],strict=True)
    target=OUT/'source_and_layer_intervention_metrics.csv';status=OUT/'layerwise_intervention_status.json'
    rows=[]
    if target.exists():
        with target.open() as f:rows=list(csv.DictReader(f))
    done={(int(r['task_id']),int(r['state_id']),r['threshold']) for r in rows}
    for tid,sid,tau in CASES:
        if (tid,sid,tau) in done:continue
        folder=OUT/'reconstructed'/f'tau_{tau.replace(".","p")}'/f'task{tid}_state{sid}'
        with np.load(folder/'0000.npz',allow_pickle=False) as z:im0=np.asarray(z['policy_rgb'])
        with np.load(folder/'0001.npz',allow_pickle=False) as z:im1=np.asarray(z['policy_rgb'])
        ep_root=(OUT.parent/'bg_streak5') if tau=='0.409' else OUT.parent/'bg_streak5/threshold_sweep'/f'threshold_{tau.replace(".","p")}'
        ep=json.loads((ep_root/f'episodes/task{tid}_state{sid}.json').read_text());rec=ep['records'][1]
        task,_,env=base.make_env_and_task(tid);env.close();prompt=f'In: What action should the robot take to {task.language.lower()}?\nOut:'
        # Step-0 independent full refresh and step-1 fully Fresh cache/reference.
        side0=RefreshAttentionSidecar(model);p0,_,_=_policy_call(model,processor,im0,prompt,torch.device('cuda:0'),None,side0,monitor=False)
        source=clone_prefill_cache(p0['cache']);layout=dict(p0['layout'])
        full_side=RefreshAttentionSidecar(model);feat={}
        def hook(_m,_i,o):
            if isinstance(o,(tuple,list)):o=o[0]
            feat['x']=dino.norm(o)[:,5:,:].detach()
        h=dino.blocks[23].register_forward_hook(hook)
        try:fresh,_,_=_policy_call(model,processor,im1,prompt,torch.device('cuda:0'),None,full_side,monitor=False)
        finally:h.remove()
        q=base.cached_task_queries(task.language,runtime)['projected']['e3_global_r5']
        scores=streak.current_e3_probabilities(feat['x'],q);fg=scores.max(0)>=float(tau)
        protected,_=base.protect_top_background(np.asarray(side0.scores),fg,base.ATTENTION_FRACTION)
        mask=fg|protected
        saved=np.zeros(256,bool);saved[np.asarray(rec['fresh_indices'],np.int64)]=True
        if not np.array_equal(mask,saved):raise RuntimeError(f'baseline mask mismatch for {tid}/{sid}/{tau}')
        # True selective-projection baseline.
        manager=AdaptiveRollingKVSkip(model,source,layout);manager.set_mask(mask)
        baseline,_,_=_policy_call(model,processor,im1,prompt,torch.device('cuda:0'),None,manager,monitor=False);manager.validate(baseline['cache'])
        reused=~mask;baseline_action=np.asarray(baseline['policy_action'])
        for mode in ('B2_current_fresh_reference_injection','B4_hybrid_hidden_recompute'):
            for group_name,layers in GROUPS.items():
                intervention=LayerGroupKVOverride(source,fresh['cache'],layout,reused,layers,mode)
                pred,_,_=_policy_call(model,processor,im1,prompt,torch.device('cuda:0'),None,intervention,monitor=False)
                errs=action_errors(pred['policy_action'],fresh['policy_action'])
                from_base=action_errors(pred['policy_action'],baseline_action)
                layers_out=cache_layers(pred['cache']);src_layers=cache_layers(source);full_layers=cache_layers(fresh['cache'])
                group_stats=[]
                for li in layers:
                    pos=torch.as_tensor(np.flatnonzero(reused)+1,dtype=torch.long,device=layers_out[li][0].device)
                    k=layers_out[li][0].index_select(2,pos).float();v=layers_out[li][1].index_select(2,pos).float()
                    fk=full_layers[li][0].index_select(2,pos).float();fv=full_layers[li][1].index_select(2,pos).float()
                    sk=src_layers[li][0].index_select(2,pos).float();sv=src_layers[li][1].index_select(2,pos).float()
                    group_stats.append({'layer':li,'K_MAE_vs_fresh':float((k-fk).abs().mean()),'V_MAE_vs_fresh':float((v-fv).abs().mean()),
                        'K_MAE_vs_source':float((k-sk).abs().mean()),'V_MAE_vs_source':float((v-sv).abs().mean())})
                rows.append({'task_id':tid,'state_id':sid,'threshold':tau,'mode':mode,'layer_group':group_name,
                    'layers':json.dumps(list(layers)),'baseline_reused_tokens':int(reused.sum()),'fresh_reference_tokens_match':pred['action_token_ids']==fresh['action_token_ids'],
                    'action_tokens':json.dumps(pred['action_token_ids']),'fresh_action_tokens':json.dumps(fresh['action_token_ids']),
                    'translation_mae_vs_fresh':errs['translation_mae'],'rotation_mae_vs_fresh':errs['rotation_mae'],'gripper_abs_error_vs_fresh':errs['gripper_abs_error'],
                    'translation_mae_vs_selective_baseline':from_base['translation_mae'],'rotation_mae_vs_selective_baseline':from_base['rotation_mae'],
                    'layerwise_reused_row_error':json.dumps(group_stats,sort_keys=True),
                    'all_rows_projected':True,'projection_skipping_used':False,
                    'scope':'single fixed step-1 observation; counterfactual cache intervention; no simulator action'})
        with target.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        status.write_text(json.dumps({'status':'running','completed_cells':len({(r['task_id'],r['state_id'],r['threshold']) for r in rows}),'total_cells':len(CASES),'active':{'task':tid,'state':sid,'threshold':tau},'updated_unix':time.time()},indent=2)+'\n')
    status.write_text(json.dumps({'status':'complete','completed_cells':len({(r['task_id'],r['state_id'],r['threshold']) for r in rows}),'total_cells':len(CASES),'rows':len(rows),'updated_unix':time.time()},indent=2)+'\n')
    print(json.dumps({'status':'complete','cells':len(CASES),'rows':len(rows),'path':str(target)},indent=2))
if __name__=='__main__':main()
