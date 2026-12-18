#!/usr/bin/env python3
"""Compare exact OpenVLA DINO featurizer tensors across official suite models."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from safetensors import safe_open

SUITES={
 "libero_spatial":("openvla/openvla-7b-finetuned-libero-spatial","962318cec55ac10993ff0f5f43eda9a270b4c873"),
 "libero_object":("openvla/openvla-7b-finetuned-libero-object","287d6cfdf12d07b1449505f66d9bf3550257e9b3"),
 "libero_goal":("openvla/openvla-7b-finetuned-libero-goal","fa5ae1e7509348889295bba8e08621d8b55e9baf"),
 "libero_10":("openvla/openvla-7b-finetuned-libero-10","80970322773f81baa2e22fe495d0487b93a05cfa")}

def digest_tensor(t):
    import torch
    x=t.detach().contiguous().cpu()
    raw=x.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()

def tensor_hashes(snapshot):
    idx=json.loads((snapshot/"model.safetensors.index.json").read_text())
    keys=sorted(k for k in idx["weight_map"] if k.startswith("vision_backbone.featurizer."))
    result={}
    shard_keys={}
    for key in keys:shard_keys.setdefault(idx["weight_map"][key],[]).append(key)
    for shard,names in shard_keys.items():
        with safe_open(str(snapshot/shard),framework="pt",device="cpu") as f:
            for name in names:
                t=f.get_tensor(name)
                result[name]={"shape":list(t.shape),"dtype":str(t.dtype),"sha256":digest_tensor(t)}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--model-cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    models={}
    for suite,(repo,rev) in SUITES.items():
        snap=a.model_cache/("models--"+repo.replace("/","--"))/"snapshots"/rev
        if not snap.is_dir():raise FileNotFoundError(snap)
        cfg=json.loads((snap/"config.json").read_text())
        if not (suite in (cfg.get("norm_stats") or {}) or f"{suite}_no_noops" in (cfg.get("norm_stats") or {})):
            raise ValueError(f"{suite} checkpoint lacks suite action stats")
        models[suite]={"repo_id":repo,"revision":rev,"norm_stats":sorted((cfg.get("norm_stats") or {}).keys()),
                       "config_model_type":cfg.get("model_type"),"dino":tensor_hashes(snap)}
    reference=models["libero_spatial"]["dino"]
    comparisons={}
    for suite,item in models.items():
        d=item["dino"];missing=sorted(set(reference)-set(d));extra=sorted(set(d)-set(reference))
        changed=[k for k in reference.keys()&d.keys() if reference[k]!=d[k]]
        comparisons[suite]={"key_count":len(d),"missing_keys_vs_spatial":missing,"extra_keys_vs_spatial":extra,
                            "changed_keys_vs_spatial":changed,"exact_match":not missing and not extra and not changed}
    out={"reference_suite":"libero_spatial","models":{k:{kk:vv for kk,vv in v.items() if kk!="dino"} for k,v in models.items()},
         "dino_tensor_count":len(reference),"comparison_to_spatial":comparisons,
         "interpretation":"Exact equality covers the serialized DINO featurizer state_dict only. It does not prove identical preprocessing or runtime activation values; those are validated separately."}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
