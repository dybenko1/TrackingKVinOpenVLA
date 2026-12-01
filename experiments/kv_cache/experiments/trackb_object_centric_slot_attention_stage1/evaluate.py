from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.metrics import evaluate_image_masks
from experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.train import make_model, validate, save_eval

WORKTREE=Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2")
OUT=WORKTREE/"experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1"
CACHE=Path("/opt/openvla/cache/datasets/object_centric_slot_attention_stage1")
FEAT=CACHE/"features"
CKPT=CACHE/"checkpoints"


def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str)+"\n");os.replace(tmp,path)


def aggregate_oracle(metrics):
    summary={}
    for key in ("fg_recall_at_least_0.95","fg_recall_at_least_0.98","fg_recall_at_least_0.99"):
        rows=[x["oracle_slot_subset"].get(key) for x in metrics]
        rows=[x for x in rows if x is not None]
        if not rows:summary[key]=None;continue
        macro={k:float(np.mean([r[k] for r in rows])) for k in ("fg_recall","bg_coverage","bg_precision","bg_iou")}
        counts={k:float(sum(r[k] for r in rows)) for k in ("tp","fp","fn","tn")}
        tp,fp,fn,tn=(counts[k] for k in ("tp","fp","fn","tn"))
        pooled={"fg_recall":tp/max(tp+fn,1e-12),"bg_coverage":tn/max(tp+fp+fn+tn,1e-12),
                "bg_precision":tn/max(tn+fn,1e-12),"bg_iou":tn/max(tn+fp+fn,1e-12)}
        summary[key]={"image_macro":macro,"pooled_fractional_patch_confusion":pooled,
                      "pooled_confusion_counts":counts,"images_with_feasible_subset":len(rows)}
    return summary


def write_metrics(split, result):
    metrics=result["metrics"]; records=result["records"]
    path=OUT/f"{split}_object_discovery_metrics.csv"
    fields=["uid","task_id","suite","demo","frame_index","role_best_overlap_mean","fg_ari_roles_proxy",
            "object_discovery_recall_iou_0_5","small_role_best_overlap_mean","small_role_count",
            "undersegmented_role_rate_iou_lt_0_1","oversegmented_slots_per_role_iou_0_2",
            "mean_slot_assignment_entropy","mean_pairwise_soft_mask_iou","oracle95_bg_coverage","oracle98_bg_coverage","oracle99_bg_coverage"]
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for rec,m in zip(records,metrics):
            row={k:rec.get(k) for k in fields[:5]};row.update({k:m.get(k) for k in fields[5:13]})
            row.update({k:m.get(k) for k in fields[13:15]})
            for t,label in ((.95,"oracle95_bg_coverage"),(.98,"oracle98_bg_coverage"),(.99,"oracle99_bg_coverage")):
                item=m["oracle_slot_subset"].get(f"fg_recall_at_least_{t:.2f}");row[label]=item.get("bg_coverage") if item else None
            w.writerow(row)
    role_path=OUT/f"{split}_per_role_metrics.csv"
    with role_path.open("w",newline="") as f:
        fields=["uid","task_id","suite","role_index","role_name","query","best_soft_iou","occupied_fractional_patches","slots_iou_at_least_0_5"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for rec,m in zip(records,metrics):
            try:qmeta=json.loads(rec.get("query_metadata_json","[]"))
            except Exception:qmeta=[]
            for role in m["role_metrics"]:
                qi=int(role["role_index"]);query=qmeta[qi] if qi<len(qmeta) else {}
                w.writerow({"uid":rec.get("uid"),"task_id":rec.get("task_id"),"suite":rec.get("suite"),
                    "role_index":role["role_index"],"role_name":query.get("role", "unknown"),"query":query.get("phrase", "unknown"),
                    "best_soft_iou":role["iou"],"occupied_fractional_patches":role["occupied_fractional_patches"],
                    "slots_iou_at_least_0_5":role["slots_iou_at_least_0_5"]})
    return str(path),str(role_path)


def combine_metric_csvs():
    import csv
    for stem,files in (("object_discovery_metrics.csv",[OUT/"development_object_discovery_metrics.csv",OUT/"heldout_object_discovery_metrics.csv"]),
                       ("per_role_metrics.csv",[OUT/"development_per_role_metrics.csv",OUT/"heldout_per_role_metrics.csv"])):
        if not all(p.exists() for p in files):continue
        rows=[]
        for p in files:
            split=p.name.split("_")[0]
            with p.open(newline="") as f:
                for row in csv.DictReader(f):row["split"]=split;rows.append(row)
        fields=["split"]+[k for k in rows[0] if k!="split"]
        with (OUT/stem).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def make_gallery(split,result,limit=12):
    gallery=OUT/"figures"/split;gallery.mkdir(parents=True,exist_ok=True)
    records=result["records"]; masks=result["masks"]; chosen=np.linspace(0,len(records)-1,min(limit,len(records)),dtype=int)
    rows=[]
    for ri in chosen:
        r=records[int(ri)];rgb=np.asarray(Image.open(r["image_path"]).convert("RGB"));mm=masks[int(ri)].reshape(8,16,16)
        image=Image.new("RGB",(1200,780),(255,255,255));draw=ImageDraw.Draw(image)
        tile=(240,180)
        draw.text((10,5),f"{r.get('suite','')} | {r.get('task_id','')} | {r.get('demo','')} frame {r.get('frame_index','')}",fill=(0,0,0))
        im=Image.fromarray(rgb).resize(tile)
        image.paste(im,(10,30));draw.text((10,212),"RGB",fill=(0,0,0))
        # Display each of the eight decoder masks independently at its native 16x16 ownership grid.
        for si in range(8):
            x=260+(si%4)*230;y=30+(si//4)*210
            heat=np.asarray(Image.fromarray(np.uint8(np.clip(mm[si],0,1)*255)).resize((220,180),Image.Resampling.NEAREST))
            rgb_heat=np.stack((heat,np.zeros_like(heat),255-heat),-1)
            image.paste(Image.fromarray(rgb_heat),(x,y));draw.text((x,y+182),f"slot {si} | max={mm[si].max():.2f}",fill=(0,0,0))
        if "gt_roles" in r:
            gt=np.asarray(r["gt_roles"],np.float32).reshape(-1,16,16)
            union=np.max(gt,axis=0) if len(gt) else np.zeros((16,16))
            g=np.asarray(Image.fromarray(np.uint8(np.clip(union,0,1)*255)).resize(tile,Image.Resampling.NEAREST))
            image.paste(Image.fromarray(np.stack((g,g,g),-1)),(10,450));draw.text((10,632),"task-relevant GT union (role/query masks)",fill=(0,0,0))
            hard=np.argmax(mm,axis=0)
            em=np.zeros((16,16,3),np.uint8)
            for yy in range(16):
                for xx in range(16):
                    if union[yy,xx]>=.5:em[yy,xx]=(40,180,80)
                    else:em[yy,xx]=(50+int(hard[yy,xx]*20),50,80)
            e=np.asarray(Image.fromarray(em).resize(tile,Image.Resampling.NEAREST))
            image.paste(Image.fromarray(e),(260,450));draw.text((260,632),"hard slot ownership (colors identify slots)",fill=(0,0,0))
        out=gallery/f"{split}_{int(ri):04d}.png";image.save(out)
        rows.append({"uid":r["uid"],"path":str(out),"sample_row":int(ri)})
    return rows


@torch.no_grad()
def evaluate_bridge(model,batch_size=8):
    folder=FEAT/"bridge_heldout";seq=np.load(folder/"block23_tokens_fp16.npy",mmap_mode="r")
    target=np.load(folder/"teacher_targets_fp16.npy",mmap_mode="r");records=json.loads((folder/"records.json").read_text())
    device=next(model.parameters()).device;errors=[];usage=[];gallery=OUT/"figures"/"bridge_heldout";gallery.mkdir(parents=True,exist_ok=True)
    sample_masks=[]
    for st in range(0,len(seq),batch_size):
        en=min(len(seq),st+batch_size);x=torch.as_tensor(np.asarray(seq[st:en]),device=device,dtype=torch.float32);y=torch.as_tensor(np.asarray(target[st:en]),device=device,dtype=torch.float32)
        with torch.autocast("cuda",dtype=torch.bfloat16):out=model(x)
        errors.extend(((out["reconstruction"].float()-y).square().mean((1,2))).cpu().numpy().tolist())
        masks=out["masks"].float().cpu().numpy();sample_masks.extend(masks.astype(np.float16))
        usage.extend([np.bincount(np.argmax(m,axis=0),minlength=8).tolist() for m in masks])
    np.savez_compressed(CACHE/"bridge_heldout_slot_masks.npz",masks=np.asarray(sample_masks,np.float16),uids=np.asarray([x["uid"] for x in records]))
    for i in np.linspace(0,len(records)-1,min(12,len(records)),dtype=int):
        r=records[int(i)];rgb=Image.open(r["image_path"]).convert("RGB").resize((256,256));mm=np.asarray(sample_masks[int(i)]).reshape(8,16,16)
        canvas=Image.new("RGB",(768,512),(255,255,255));canvas.paste(rgb,(0,0));d=ImageDraw.Draw(canvas);d.text((4,258),"official BridgeData V2 val / image_1",fill=(0,0,0))
        for s in range(8):
            x=(s%4)*128;y=320+(s//4)*96
            h=np.asarray(Image.fromarray(np.uint8(mm[s]*255)).resize((128,96),Image.Resampling.NEAREST));heat=np.stack((h,np.zeros_like(h),255-h),-1)
            canvas.paste(Image.fromarray(heat),(x,y));d.text((x,y+96),f"slot {s}",fill=(0,0,0))
        canvas.save(gallery/f"bridge_val_{int(i):04d}.png")
    return {"images":len(records),"mean_teacher_feature_reconstruction_mse":float(np.mean(errors)),
            "per_image_reconstruction_mse":errors,"slot_assignment_counts_per_image":usage,
            "ground_truth_instance_masks_available":False,"usage_note":"Held-out BridgeData images are unlabeled; only reconstruction and qualitative slot use are reported."}


@torch.no_grad()
def latency_and_mask_only_check(model):
    device=next(model.parameters()).device;seq=np.load(FEAT/"heldout"/"block23_tokens_fp16.npy",mmap_mode="r")
    x=torch.as_tensor(np.asarray(seq[:1]),device=device,dtype=torch.float32)
    model.eval();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast("cuda",dtype=torch.bfloat16): full=model(x); mask_only=model(x,mask_only=True)
    mask_delta=float((full["masks"].float()-mask_only["masks"].float()).abs().max())
    if mask_delta!=0.0:raise RuntimeError(f"Mask-only inference differs from full training decoder: max_abs={mask_delta}")
    def time_call(fn,n=30,warmup=5):
        for _ in range(warmup):fn()
        torch.cuda.synchronize();start=time.perf_counter()
        for _ in range(n):fn()
        torch.cuda.synchronize();return (time.perf_counter()-start)*1000/n
    def block_only():
        with torch.autocast("cuda",dtype=torch.bfloat16):model.block24(x)
    # Precompute block output for isolated downstream stage timings.
    with torch.autocast("cuda",dtype=torch.bfloat16):
        y=model.block24(x)
    def slot_only():
        with torch.autocast("cuda",dtype=torch.bfloat16):
            p=model.final_norm(y)[:,5:,:].float();model.slots(p)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        p=model.final_norm(y)[:,5:,:].float();slot_vectors,_=model.slots(p)
    def decoder_only():
        with torch.autocast("cuda",dtype=torch.bfloat16):model.decoder(slot_vectors,decode_features=False)
    def complete():
        with torch.autocast("cuda",dtype=torch.bfloat16):model(x,mask_only=True)
    result={"status":"complete","scope":"synchronized CUDA per-image incremental sidecar; excludes OpenVLA policy forward and image preprocessing",
        "mask_only_vs_full_decoder_max_abs":mask_delta,"mask_only_equivalent":True,
        "mean_ms": {"block24_only":time_call(block_only),"final_norm_plus_slot_attention_given_block24_output":time_call(slot_only),
                    "mask_head_decoder_given_slots":time_call(decoder_only),"complete_mask_only_sidecar":time_call(complete)},
        "cuda_peak_allocated_bytes":int(torch.cuda.max_memory_allocated(device)),"repetitions":30,"warmup":5,
        "precision":"FP32 model/parameters with BF16 autocast; synchronized before and after timing"}
    atomic_json(OUT/"latency_metrics.json",result)
    return result


def run():
    device=torch.device("cuda:0")
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    best_path=CKPT/"best_development.pt"
    if not best_path.exists():raise FileNotFoundError(best_path)
    state=torch.load(best_path,map_location="cpu",weights_only=False)
    model=make_model(device);model.load_state_dict(state["model"],strict=True);model.eval()
    best_epoch=int(state["completed_epoch"]);best_mbo=float(state["best_dev_mbo"])
    summary={"selected_checkpoint":str(best_path),"selected_epoch":best_epoch,"development_selection_metric":"mean per-image best soft IoU between each GT role/query union and any one of 8 decoder masks; tolerance 0.001",
        "development_selection_value":best_mbo,"checkpoint_selection_task_ids":"existing demonstration-disjoint LIBERO development split only",
        "heldout_results_inspected_for_selection":False,"checkpoint_sha256":None,"splits":{},"bridge_heldout":None}
    import hashlib
    hh=hashlib.sha256()
    with best_path.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):hh.update(b)
    summary["checkpoint_sha256"]=hh.hexdigest()
    summary["mask_only_latency"]=latency_and_mask_only_check(model)
    for split in ("development","heldout"):
        result=validate(model,split,batch_size=8);npz=save_eval(split,result)
        csv_path,role_path=write_metrics(split,result)
        summary["splits"][split]={"images":len(result["records"]),"role_best_overlap_image_macro":result["role_best_overlap_mean"],
            "fg_ari_roles_proxy_image_macro":result["fg_ari_roles_proxy"],"mean_assignment_entropy":float(np.nanmean([m["mean_slot_assignment_entropy"] for m in result["metrics"]])),
            "object_discovery_recall_iou_0_5_image_macro":result["object_discovery_recall_iou_0_5"],
            "small_role_best_overlap_mean_image_macro":result["small_role_best_overlap_mean"],
            "undersegmented_role_rate_image_macro":result["undersegmented_role_rate_iou_lt_0_1"],
            "oversegmented_slots_per_role_image_macro":result["oversegmented_slots_per_role_iou_0_2"],
            "mean_pairwise_soft_mask_iou":float(np.nanmean([m["mean_pairwise_soft_mask_iou"] for m in result["metrics"]])),
            "oracle_slot_selection":aggregate_oracle(result["metrics"]),"metrics_csv":csv_path,"role_metrics_csv":role_path,
            "predictions_path":str(npz),"visual_examples":make_gallery(split,result)}
    summary["bridge_heldout"]=evaluate_bridge(model)
    combine_metric_csvs()
    atomic_json(OUT/"oracle_slot_selection_metrics.json",{k:v["oracle_slot_selection"] for k,v in summary["splits"].items()})
    atomic_json(OUT/"object_discovery_metrics.json",summary)
    atomic_json(OUT/"RUN_STATUS.json",{"state":"complete","stage":"evaluation","best_epoch":best_epoch,
        "best_checkpoint":str(best_path),"checkpoint_sha256":hh.hexdigest(),"updated_unix":time.time()})
    print("[EVALUATION_COMPLETE]",json.dumps({k:{"role_best_overlap_image_macro":v.get("role_best_overlap_image_macro"),"oracle":v.get("oracle_slot_selection")} for k,v in summary["splits"].items()},default=str),flush=True)


if __name__=="__main__":run()
