"""Measure actual OpenVLA action inference with a passive segmentation consumer."""
import hashlib
import json
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

import completion_metrics as metrics
import train

CONFIGS = ('fresh','e2_raw','e2_clean','e3_raw','e3_clean','e3_global','e3_roles')


def digest(module):
    result=hashlib.sha256()
    for name,value in module.state_dict().items():
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def stats(values):
    a=np.asarray(values)
    return dict(n=len(a),mean_ms=float(a.mean()),median_ms=float(np.median(a)),
                p95_ms=float(np.percentile(a,95)),std_ms=float(a.std()))


def main():
    device=torch.device('cuda')
    native=train.load_native()
    from experiments.kv_cache.experiments.static_reuse_experiment import prepare_inputs, resolve_unnorm_key
    model,processor,vision,dino,_,meta=native.openvla_model(device)
    model.eval()
    checkpoint=train.CACHE/'checkpoints/best_development.pt'
    expected='7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4'
    assert train.sha(checkpoint)==expected
    e3=torch.load(checkpoint,map_location='cpu',weights_only=False)
    e2=torch.load(train.E2,map_location='cpu',weights_only=False)
    original={k:v.detach().clone() for k,v in dino.blocks[23].state_dict().items()}
    projection={}
    for k,ck in [('e2',e2),('e3',e3)]:
        module=native.load_projection(device)[0].float().eval()
        module.load_state_dict(ck['projection'],strict=True)
        projection[k]=module
    arrays=train.load_arrays()
    records=json.loads((train.CACHE/'records.json').read_text())
    pools={}
    used=set()
    for idx,r in enumerate(records):
        if not arrays['query_valid'][idx].any() or r['task_id'] in used:continue
        if r['split']=='train_new':continue
        pools.setdefault(r['suite'],[]).append(idx)
        used.add(r['task_id'])
    selected=[]
    while len(selected)<12 and any(pools.values()):
        for suite,rows in sorted(pools.items()):
            if rows and len(selected)<12:selected.append(rows.pop(0))
    assert len(selected)==12 and len({records[i]['suite'] for i in selected})>=2
    frozen=json.loads((train.OUT/'calibration_frozen.json').read_text())['frozen']
    prior=json.loads((train.OUT/'summary.json').read_text())['combinations']
    thresholds={}
    for label,key in [('e2','original_block__e2_mlp'),('e3','adapted_block__expanded_mlp')]:
        for kind in ('raw','clean'):
            thresholds[f'{label}_{kind}'] = [prior[key]['development_frozen_thresholds'][kind]['threshold']]*2
    thresholds['e3_global']=[frozen['global']['manip_threshold'],frozen['global']['other_threshold']]
    thresholds['e3_roles']=[frozen['role_specific']['manip_threshold'],frozen['role_specific']['other_threshold']]
    key=resolve_unnorm_key(model,'libero_spatial')
    rng=random.Random(123)
    results={name:[] for name in CONFIGS}
    parity=[]
    cold=[]
    text_cost=[]
    original_digest=digest(dino.blocks[23])
    with torch.inference_mode():
        for idx in selected:
            rec=records[idx]
            inputs=prepare_inputs(processor,rec['instruction'],Image.open(rec['image_path']).convert('RGB'),device)
            templates=('itap of a {}.','a bad photo of a {}.','a origami {}.','a photo of the large {}.',
                       'a {} in a video game.','art of the {}.','a photo of the small {}.')
            start=time.perf_counter()
            prompts=[template.format(q['phrase']) for q in rec['queries'] for template in templates]
            native.official_clip_tokens(prompts)
            tokenization_ms=(time.perf_counter()-start)*1000
            start=time.perf_counter()
            text=torch.tensor(np.array(arrays['text_fp16'][idx]),device=device,dtype=torch.float32)
            qv=torch.arange(len(text),device=device)<len(rec['queries'])
            qr=torch.tensor(np.array(arrays['query_role_ids'][idx]),device=device)
            torch.cuda.synchronize()
            setup_ms=(time.perf_counter()-start)*1000
            start=time.perf_counter()
            projected={model_name:F.normalize(proj(text),dim=-1) for model_name,proj in projection.items()}
            torch.cuda.synchronize()
            text_cost.append(dict(uid=rec['uid'],cached_text_transfer_ms=setup_ms,prompt_template_and_tokenization_ms=tokenization_ms,
                                  both_model_query_projections_ms=(time.perf_counter()-start)*1000))
            def run(name,validate=False):
                adapted=name.startswith('e3')
                dino.blocks[23].load_state_dict(e3['block'] if adapted else original,strict=True)
                captures={}
                events={}
                calls=[]
                def event(n):
                    obj=torch.cuda.Event(enable_timing=True)
                    obj.record()
                    events[n]=obj
                def before(*_):event('block_start')
                def after(_, __, out):
                    event('block_end')
                    calls.append(1)
                    if name!='fresh':captures['last']=out
                handles=[dino.blocks[23].register_forward_pre_hook(before),
                         dino.blocks[23].register_forward_hook(after)]
                clean=name.endswith('clean')
                if clean:
                    handles.append(dino.blocks[23].attn.qkv.register_forward_hook(
                        lambda _m,_i,o:captures.update(qkv=o)))
                if validate:
                    for n,module in [('block23',dino.blocks[22]),('fused',vision),('projector',model.projector)]:
                        handles.append(module.register_forward_hook(lambda _m,_i,o,n=n:captures.update({n:o.detach().clone()})))
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                begin=time.perf_counter()
                try:
                    action=np.asarray(model.predict_action(**inputs,unnorm_key=key,do_sample=False))
                    if name!='fresh':
                        event('capture_start')
                        patches=dino.norm(captures['last'])[:,5:].float()
                        t=projected['e3' if adapted else 'e2'][None]
                        event('capture_end')
                        event('raw_start')
                        raw=torch.einsum('bqd,bpd->bqp',t,F.normalize(patches,dim=-1)).sigmoid()
                        event('raw_end')
                        maps=raw
                        if clean:
                            event('clean_start')
                            attn=dino.blocks[23].attn
                            qkv=captures['qkv']
                            b,n,w=qkv.shape
                            q,k=qkv.reshape(b,n,3,attn.num_heads,w//(3*attn.num_heads)).permute(2,0,3,1,4)[:2]
                            q=attn.q_norm(q); k=attn.k_norm(k)
                            a=(q.float()*float(attn.scale))@k.float().transpose(-2,-1)
                            a=a[:,:,0,5:].contiguous()
                            _,check,maps=train.scores(native,torch.nn.Identity(),patches,a,t,qv[None])
                            if validate:torch.testing.assert_close(raw,check,atol=1e-6,rtol=1e-6)
                            event('clean_end')
                        event('mask_start')
                        a,b=thresholds[name]
                        mask=((maps>=torch.where(qr==0,a,b)[None,:,None])&qv[None,:,None]).any(1)
                        event('mask_end')
                    torch.cuda.synchronize()
                    wall=(time.perf_counter()-begin)*1000
                finally:
                    for h in handles:h.remove()
                if len(calls)!=1:raise RuntimeError(f'{name}: block24 called {len(calls)} times')
                timing=dict(uid=rec['uid'],wall_ms=wall,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved())
                for n in ('block','capture','raw','clean','mask'):
                    if n+'_start' in events:
                        timing[n+'_ms']=events[n+'_start'].elapsed_time(events[n+'_end'])
                return action,captures,timing
            reference,ref,_=run('fresh',True)
            order=list(CONFIGS);rng.shuffle(order)
            for name in order:
                action,cap,timing=run(name,True)
                if not np.array_equal(action,reference) or not all(torch.equal(ref[k],cap[k]) for k in ('block23','fused','projector')):
                    raise RuntimeError(f'Integrated policy parity failed: {rec["uid"]} {name}')
                parity.append(dict(uid=rec['uid'],suite=rec['suite'],task=rec['task_id'],mode=name,
                                   block23_equal=True,fused_equal=True,projector_equal=True,action_equal=True,block24_calls=1))
                cold.append(dict(mode=name,**timing))
            for _ in range(3):
                rng.shuffle(order)
                for name in order:
                    _,_,timing=run(name)
                    results[name].append(timing)
            print(f'[RUNTIME] {len(cold)//len(CONFIGS)}/{len(selected)}',flush=True)
    dino.blocks[23].load_state_dict(original,strict=True)
    assert digest(dino.blocks[23])==original_digest
    base={(x['uid'],j):x['wall_ms'] for j,x in enumerate(results['fresh'])}
    aggregate={}
    for name,rows in results.items():
        aggregate[name]={k:stats([r[k] for r in rows]) for k in rows[0] if k.endswith('_ms')}
        aggregate[name]['paired_increment_from_fresh']=stats([r['wall_ms']-base[(r['uid'],j)] for j,r in enumerate(rows)])
        for k in ('peak_allocated_bytes','peak_reserved_bytes'):aggregate[name][k]=max(r[k] for r in rows)
    path=train.OUT/'policy_parity_validation.json'
    previous=json.loads(path.read_text())
    earlier=previous.get('original_three_observation_validation',previous)
    train.atomic_json(path,dict(status='passed',original_three_observation_validation=earlier,
                     integrated=parity,original_block_state_restored=True,checkpoint_sha256=expected))
    train.atomic_json(train.OUT/'integrated_latency_metrics.json',
      dict(status='passed',device=torch.cuda.get_device_name(),checkpoint_sha256=expected,
           thresholds=thresholds,aggregate=aggregate,samples=results,cold_first_observation=cold[:len(CONFIGS)],
           cached_text_cost=text_cost,selection_seed=123,measured_repeats=3,unique_observations=len(selected),
           notes='End-to-end includes one policy call and score/mask generation. Warmup and parity use one separate call per configuration per observation. Weight switching and cached query setup are outside steady-state timing. CLEAN timing includes its reference score recomputation. Runtime uses every real prompt rather than simulator-derived query visibility. CLIP encoding is cached, and tokenization is timed separately.'))


if __name__=='__main__':main()
