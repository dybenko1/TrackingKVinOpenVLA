from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

WORKTREE=Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2")
OUT=WORKTREE/"experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1"
CACHE=Path("/opt/openvla/cache/datasets/object_centric_slot_attention_stage1")


def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str)+"\n");os.replace(tmp,path)


def load_native():
    sys.path.insert(0,str(WORKTREE));sys.path.insert(0,"/opt/openvla")
    import experiments.kv_cache
    experiments.kv_cache.__path__.append(str(WORKTREE/"experiments/kv_cache"))
    import experiments.kv_cache.experiments
    experiments.kv_cache.experiments.__path__.append(str(WORKTREE/"experiments/kv_cache/experiments"))
    p=WORKTREE/"experiments/kv_cache/experiments/trackb_talk2dino_native/run_libero_e2.py"
    spec=importlib.util.spec_from_file_location("slot_stage1_policy_native",p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return m


@torch.inference_mode()
def run():
    if not torch.cuda.is_available():raise RuntimeError("CUDA required for policy-parity check")
    native=load_native();device=torch.device("cuda:0")
    model,processor,vision,dino,geometry,meta=native.openvla_model(device)
    model.eval();dino.eval()
    # OpenVLAForActionPrediction.predict_action consumes prepared keyword inputs
    # (input_ids/pixel_values); the raw PIL image and instruction are not its
    # positional arguments. Keep the same production preprocessing as the
    # established policy runner.
    from experiments.kv_cache.experiments.static_reuse_experiment import prepare_inputs, resolve_unnorm_key
    unnorm_key=resolve_unnorm_key(model,"libero_spatial")
    records=json.loads((CACHE/"features/development/records.json").read_text())
    selected=np.linspace(0,len(records)-1,min(3,len(records)),dtype=int)
    best=torch.load(CACHE/"checkpoints/best_development.pt",map_location="cpu",weights_only=False)
    block_state={k[len("block24."):]:v for k,v in best["model"].items() if k.startswith("block24.")}
    # The training cache uses TIMM 0.9.16 LayerScale (`gamma`), while the
    # Transformers-loaded OpenVLA DINO block exposes the same multiplicative
    # vector as `scale_factor`. Map names only, then enforce a strict schema
    # and exact tensor-value equality before installing the adapted block.
    runtime_state=dino.blocks[-1].state_dict()
    mapped_state={}
    for key,value in block_state.items():
        if key.endswith(".gamma"):
            key=key[:-len("gamma")] + "scale_factor"
        mapped_state[key]=value
    block_state=mapped_state
    expected,found=set(runtime_state),set(block_state)
    if expected!=found:
        raise RuntimeError(f"Adapted block state schema mismatch after LayerScale key mapping: missing={sorted(expected-found)}, unexpected={sorted(found-expected)}")
    comparisons=[]
    for i in selected:
        rec=records[int(i)];image=Image.open(rec["image_path"]).convert("RGB")
        action_inputs=prepare_inputs(processor,rec.get("instruction","perform the task"),image,device)
        captured=[];block23_capture=[];block23_calls=[];block24_calls=[]
        handle=vision.register_forward_hook(lambda _m,_i,o: captured.append(o.detach().float().cpu()))
        h23=dino.blocks[22].register_forward_hook(lambda _m,_i,o:block23_capture.append(o.detach().float().cpu()))
        h24=dino.blocks[23].register_forward_hook(lambda *_:block24_calls.append(1))
        try:
            torch.cuda.synchronize();t0=time.perf_counter()
            a0=model.predict_action(**action_inputs,unnorm_key=unnorm_key,do_sample=False)
            torch.cuda.synchronize();base_ms=(time.perf_counter()-t0)*1000
        finally:
            handle.remove();h23.remove();h24.remove()
        base_features=captured[-1]
        baseline_dino=block23_capture[-1][:,5:,:]
        if not torch.equal(base_features[:,:,:1024],baseline_dino):
            raise RuntimeError("OpenVLA fused DINO slice differs from the raw block-23 patch output")
        baseline_block_counts={"block23":len(block23_capture),"block24":len(block24_calls)}
        original_block=dino.blocks[-1]
        # Load the adapted values into a structurally identical existing block, then restore it after comparison.
        original_state={k:v.detach().clone() for k,v in original_block.state_dict().items()}
        original_block.load_state_dict(block_state,strict=True)
        loaded_state=original_block.state_dict()
        # The OpenVLA inference tower runs in BF16 while the saved student
        # checkpoint is FP32. Strictly compare against the exact representation
        # produced by that required runtime dtype cast (not against FP32 bits).
        mismatched=[key for key,value in block_state.items()
                    if not torch.equal(loaded_state[key].detach().cpu(),
                                       value.detach().to(device="cpu",dtype=loaded_state[key].dtype))]
        if mismatched:
            raise RuntimeError(f"Adapted block values changed while loading after key mapping: {mismatched[:8]}")
        captured=[];block23_capture=[];block24_calls=[]
        handle=vision.register_forward_hook(lambda _m,_i,o: captured.append(o.detach().float().cpu()))
        h23=dino.blocks[22].register_forward_hook(lambda _m,_i,o:block23_capture.append(o.detach().float().cpu()))
        h24=dino.blocks[23].register_forward_hook(lambda *_:block24_calls.append(1))
        try:
            torch.cuda.synchronize();t0=time.perf_counter()
            a1=model.predict_action(**action_inputs,unnorm_key=unnorm_key,do_sample=False)
            torch.cuda.synchronize();adapted_ms=(time.perf_counter()-t0)*1000
        finally:
            handle.remove();h23.remove();h24.remove()
            original_block.load_state_dict(original_state,strict=True)
        adapted_features=captured[-1]
        adapted_dino=block23_capture[-1][:,5:,:]
        if not torch.equal(adapted_features[:,:,:1024],adapted_dino):
            raise RuntimeError("Adapted-run fused DINO slice differs from the raw block-23 patch output")
        adapted_block_counts={"block23":len(block23_capture),"block24":len(block24_calls)}
        if adapted_block_counts["block24"] != 1:
            raise RuntimeError(f"Adapted block24 must execute exactly once per saved-image prefill, got {adapted_block_counts}")
        action_delta=float(np.max(np.abs(np.asarray(a0,dtype=np.float64)-np.asarray(a1,dtype=np.float64))))
        feature_delta=float((base_features-adapted_features).abs().max())
        comparisons.append({"uid":rec["uid"],"task_id":rec.get("task_id"),"baseline_action":np.asarray(a0).tolist(),
            "adapted_block_action":np.asarray(a1).tolist(),"action_max_abs_delta":action_delta,
            "fused_visual_features_shape":list(base_features.shape),"fused_feature_max_abs_delta":feature_delta,
            "block23_patch_feature_shape":list(adapted_dino.shape),"block23_patch_matches_fused_dino_slice":True,
            "baseline_dino_block_call_counts":baseline_block_counts,"adapted_dino_block_call_counts":adapted_block_counts,
            "baseline_inference_ms":base_ms,"adapted_block_inference_ms":adapted_ms,
            "actions_bitwise_equal":bool(np.array_equal(a0,a1)),"fused_features_bitwise_equal":bool(torch.equal(base_features,adapted_features))})
        if action_delta!=0 or feature_delta!=0:
            raise RuntimeError(f"OpenVLA action/feature parity failed for {rec['uid']}: action={action_delta}, fused={feature_delta}")
    atomic_json(OUT/"policy_parity_validation.json",{"status":"passed","checkpoint_revision":meta.get("revision"),
        "frozen_policy_checkpoint":"openvla/openvla-7b-finetuned-libero-spatial",
        "comparison":"same saved RGB and task instruction, deterministic predict_action before/after replacing only DINO block24 values; original block restored after every pair",
        "samples":comparisons,"samples_tested":len(comparisons),"actions_exact":True,"fused_visual_features_exact":True,
        "adapted_block24_executes_once_per_saved_observation":True,
        "policy_weights_saved_or_modified":False,"no_environment_steps_or_policy_rollouts":True,
        "interpretation":"The action path uses the unchanged block-23 DINO feature tensor. Replacing block24 does not alter block23 features, fused policy features, or deterministic action outputs on the sampled saved observations."})
    print(f"[POLICY_PARITY_PASS] samples={len(comparisons)}",flush=True)


if __name__=="__main__":run()
