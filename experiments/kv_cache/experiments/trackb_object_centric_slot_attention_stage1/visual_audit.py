"""Rebuild a hard-mask visual audit from the saved epoch-11 slot outputs.

CPU-only: does not load model weights or rerun DINO/Slot Attention. The saved
16x16 mask probabilities, RGB observations and LIBERO role/query masks are the
only prediction/label sources.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

WORKTREE = Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2")
OUT = WORKTREE / "experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1"
CACHE = Path("/opt/openvla/cache/datasets/object_centric_slot_attention_stage1")
FEAT = CACHE / "features"
AUDIT = OUT / "visual_segmentation_audit"
SPLITS = {"libero_development": "development", "libero_heldout": "heldout", "bridge_heldout": "bridge_heldout"}
COLORS = np.asarray([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
                     [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230]], np.uint8)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_split(name):
    feat = FEAT / name
    records = json.loads((feat / "records.json").read_text())
    pred_name = "bridge_heldout_slot_masks.npz" if name == "bridge_heldout" else f"{name}_slot_outputs.npz"
    pred_path = CACHE / pred_name
    z = np.load(pred_path)
    masks = np.asarray(z["masks"], np.float32).reshape(-1, 8, 16, 16)
    uids = z["uids"].astype(str).tolist()
    if len(records) != len(masks) or uids != [str(x["uid"]) for x in records]:
        raise RuntimeError(f"Prediction/record UID alignment failed for {name}")
    if not np.isfinite(masks).all() or np.any(masks < -1e-4) or np.any(masks > 1.0001):
        raise RuntimeError(f"Invalid/nonfinite saved mask values in {name}")
    return records, masks, pred_path


def _load_rgb(rec):
    path = Path(rec["image_path"])
    if not path.is_file():
        raise FileNotFoundError(f"RGB image missing for {rec['uid']}: {path}")
    return np.asarray(Image.open(path).convert("RGB"))


def _resize_grid(grid, size, resample=Image.Resampling.NEAREST):
    a = np.asarray(grid)
    if a.ndim == 2:
        return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize(size, resample))
    if a.ndim == 3 and a.shape[-1] == 3:
        return np.asarray(Image.fromarray(a.astype(np.uint8)).resize(size, resample))
    raise ValueError(f"Unexpected grid shape {a.shape}")


def _grid_boundaries(ax, assignment, h, w):
    ax.contour(assignment, levels=np.arange(0.5, 7.5, 1), colors="white", linewidths=0.8,
               extent=(0, w, h, 0), origin="upper")


def _role_channels(rec):
    gt = np.asarray(rec.get("gt_roles", []), np.float32)
    if gt.size == 0:
        return np.zeros((0, 16, 16), np.float32), []
    gt = gt.reshape(-1, 16, 16)
    try:
        meta = json.loads(rec.get("query_metadata_json", "[]"))
    except Exception:
        meta = []
    if len(meta) != len(gt):
        meta = [{"role": f"role_query_{i}", "phrase": "unknown", "gt_keys": []} for i in range(len(gt))]
    return gt, meta


def _object_metrics(masks, target, valid):
    target = np.clip(np.asarray(target, np.float32), 0, 1) * (np.asarray(valid) > 0.5)
    mm = np.asarray(masks, np.float32).reshape(8, 256)
    v = (np.asarray(valid).reshape(256) > 0.5)
    t = target.reshape(256)
    soft = []
    hard = np.argmax(mm, axis=0)
    truth = (t >= 0.5) & v
    for s in range(8):
        p = mm[s] * v
        inter = np.minimum(p, t).sum()
        union = np.maximum(p, t).sum()
        soft.append(float(inter / max(union, 1e-12)))
    best = int(np.argmax(soft))
    pred = (hard == best) & v
    tp = int(np.sum(pred & truth)); fp = int(np.sum(pred & ~truth & v)); fn = int(np.sum(~pred & truth))
    hard_iou = tp / max(tp + fp + fn, 1)
    return {"best_slot": best, "best_soft_iou": soft[best], "hard_iou": float(hard_iou),
            "object_recall": tp / max(tp + fn, 1), "object_precision": tp / max(tp + fp, 1),
            "positive_patches": int(truth.sum()), "slot_soft_ious": soft}


def _full_heldout_role_correspondence(records, masks):
    """Best-single-slot correspondence over all labeled heldout role channels.

    Empty channels are counted but excluded from overlap averages because they
    do not define a positive object/query target.
    """
    rows=[]; empty=defaultdict(int); total=defaultdict(int)
    for i,(rec,mm) in enumerate(zip(records,masks)):
        gt,meta=_role_channels(rec); valid=np.asarray(rec["valid"],np.float32).reshape(16,16)
        for j,target in enumerate(gt):
            md=meta[j]; role=str(md.get("role","unknown")); total[role]+=1
            if float(np.sum(np.clip(target,0,1)*(valid>.5))) <= 0:
                empty[role]+=1; continue
            m=_object_metrics(mm,target,valid)
            rows.append({"uid":rec["uid"],"suite":rec.get("suite"),"task_id":rec.get("task_id"),"demo":rec.get("demo"),
                "frame_index":rec.get("frame_index"),"role_index":j,"role_name":role,"query":md.get("phrase"),
                "gt_keys":";".join(md.get("gt_keys",[])),"best_slot":m["best_slot"],"best_soft_iou":m["best_soft_iou"],
                "hard_iou":m["hard_iou"],"object_recall":m["object_recall"],"object_precision":m["object_precision"],
                "occupied_patches":m["positive_patches"],"is_instance_gt":False})
    summary=[]
    by_role=defaultdict(list)
    for row in rows:by_role[row["role_name"]].append(row)
    for role in sorted(total):
        rr=by_role.get(role,[])
        summary.append({"role_name":role,"positive_queries":len(rr),"empty_queries":empty[role],"total_queries":total[role],
            "mean_best_soft_iou":float(np.mean([x["best_soft_iou"] for x in rr])) if rr else None,
            "mean_hard_iou":float(np.mean([x["hard_iou"] for x in rr])) if rr else None,
            "mean_recall":float(np.mean([x["object_recall"] for x in rr])) if rr else None,
            "mean_precision":float(np.mean([x["object_precision"] for x in rr])) if rr else None})
    return rows,summary


def _select(base_records, heldout_records, score_rows):
    # Existing 12 gallery indices are recovered from the filenames created by
    # the completed evaluator; they are kept verbatim in the audit manifest.
    base = {}
    for audit_name, split in (("libero_development", "development"), ("libero_heldout", "heldout"),
                              ("bridge_heldout", "bridge_heldout")):
        folder = OUT / "figures" / split
        files = sorted(folder.glob("*.png"))
        if len(files) != 12:
            raise RuntimeError(f"Expected 12 existing examples in {folder}, found {len(files)}")
        indices = [int(re.search(r"(\d+)\.png$", p.name).group(1)) for p in files]
        base[audit_name] = indices
    used = set(base["libero_heldout"])
    rows_by_uid = {str(x["uid"]): x for x in score_rows}
    candidates = []
    for i, rec in enumerate(heldout_records):
        if i in used:
            continue
        score = float(rows_by_uid[str(rec["uid"])] ["role_best_overlap_mean"])
        candidates.append((score, i, rec))
    candidates.sort(key=lambda x: (x[0], str(x[2]["uid"])))
    # Fixed quantile anchors: low and high thirds and the central band. When
    # selecting within a band, prefer distinct task identities.
    bands = {
        "low": [0.02, 0.08, 0.14, 0.20],
        "median": [0.42, 0.48, 0.54, 0.60],
        "high": [0.78, 0.86, 0.93, 0.98],
    }
    extra = []
    globally_selected = set(used)
    for band, qs in bands.items():
        chosen, task_ids = [], set()
        for q in qs:
            target_rank = q * (len(candidates) - 1)
            order = sorted(range(len(candidates)), key=lambda j: (abs(j-target_rank), candidates[j][0], str(candidates[j][2]["uid"])))
            pick = next((j for j in order if candidates[j][1] not in globally_selected
                         and j not in {z["candidate_index"] for z in chosen}
                         and candidates[j][2].get("task_id") not in task_ids), None)
            if pick is None:
                pick = next(j for j in order if candidates[j][1] not in globally_selected
                            and j not in {z["candidate_index"] for z in chosen})
            s, idx, rec = candidates[pick]
            chosen.append({"candidate_index": pick, "index": idx, "score": s, "uid": rec["uid"], "task_id": rec.get("task_id")})
            globally_selected.add(idx)
            task_ids.add(rec.get("task_id"))
        for row in chosen:
            extra.append({"split": "libero_heldout", "index": row["index"], "quality_stratum": band,
                          "selection_metric": "heldout role_best_overlap_mean", "selection_value": row["score"]})
    selected = {
        "libero_development": [{"split": "development", "index": i, "quality_stratum": "existing_gallery"} for i in base["libero_development"]],
        "libero_heldout": ([{"split": "heldout", "index": i, "quality_stratum": "existing_gallery"} for i in base["libero_heldout"]] + extra),
        "bridge_heldout": [{"split": "bridge_heldout", "index": i, "quality_stratum": "existing_gallery"} for i in base["bridge_heldout"]],
    }
    selected_keys=[(x["split"],int(x["index"])) for rows in selected.values() for x in rows]
    if len(set(selected_keys)) != len(selected_keys):
        raise RuntimeError("Gallery selection contains duplicate split/index pairs")
    if sum(len(v) for v in selected.values()) != 48:
        raise RuntimeError(f"Expected 48 selected records, got {sum(map(len, selected.values()))}")
    return selected


def _save_object_panel(path, rec, masks, split_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    rgb = _load_rgb(rec); h, w = rgb.shape[:2]
    mm = np.asarray(masks, np.float32).reshape(8, 16, 16)
    hard = np.argmax(mm, axis=0)
    gt, _ = _role_channels(rec) if split_label != "bridge_heldout" else (np.zeros((0,16,16)), [])
    fig, axes = plt.subplots(5, 4, figsize=(17, 15), constrained_layout=True)
    fig.suptitle(f"{split_label} | {rec['uid']}\n{str(rec.get('instruction','unlabeled BridgeData'))[:150]}", fontsize=11)
    axes[0,0].imshow(rgb); axes[0,0].set_title("Original RGB")
    axes[0,1].imshow(_resize_grid(COLORS[hard], (w,h))); axes[0,1].set_title("Hard slot ownership (16×16 → nearest)")
    axes[0,2].imshow(rgb); _grid_boundaries(axes[0,2], hard, h, w); axes[0,2].set_title("Slot boundaries on RGB")
    if len(gt):
        union = np.max(gt, axis=0)
        axes[0,3].imshow(rgb); axes[0,3].imshow(_resize_grid(union,(w,h)), cmap="Reds", alpha=0.48, vmin=0, vmax=1)
        axes[0,3].set_title("GT role/query union\n(not instance segmentation)")
    else:
        axes[0,3].imshow(np.zeros_like(rgb)); axes[0,3].text(.5,.5,"No segmentation labels\n(unlabeled BridgeData)",ha="center",va="center",color="white",transform=axes[0,3].transAxes)
        axes[0,3].set_title("Ground-truth unavailable")
    sizes = np.bincount(hard.reshape(-1), minlength=8)
    for s in range(8):
        ax=axes[1+s//4,s%4]
        ownership=_resize_grid((hard==s).astype(np.uint8),(w,h))>0
        retained=np.zeros_like(rgb); retained[ownership]=rgb[ownership]
        ax.imshow(retained); ax.set_title(f"Slot {s}: {sizes[s]}/256 patches ({100*sizes[s]/256:.1f}%)")
    for s in range(8):
        ax=axes[3+s//4,s%4]
        im=ax.imshow(mm[s],cmap="viridis",vmin=0,vmax=1,interpolation="nearest")
        ax.set_title(f"Slot {s} soft mask | mean={mm[s].mean():.2f}")
        if s==7: fig.colorbar(im,ax=list(axes[3:5,:].flat),shrink=.72,label="soft assignment [0,1]")
    for ax in axes.flat: ax.set_xticks([]); ax.set_yticks([])
    path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=105); plt.close(fig)


def _oracle_panel(path, rec, masks, split_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.metrics import evaluate_image_masks
    rgb=_load_rgb(rec); h,w=rgb.shape[:2]; mm=np.asarray(masks,np.float32).reshape(8,16,16)
    gt,meta=_role_channels(rec); relevant=np.asarray(rec["relevant"],np.float32).reshape(16,16); valid=np.asarray(rec["valid"],np.float32).reshape(16,16)
    metric=evaluate_image_masks(mm,gt,relevant,valid)["oracle_slot_subset"]["fg_recall_at_least_0.98"]
    if metric is None:
        subset=0xff; slot_fg=list(range(8)); feasible=False
        metrics={"fg_recall":float("nan"),"bg_precision":float("nan"),"bg_coverage":float("nan"),"bg_iou":float("nan")}
    else:
        subset=int(metric["subset_bitmask"]); slot_fg=[s for s in range(8) if (subset>>s)&1]; feasible=True; metrics=metric
    assign=np.argmax(mm,axis=0); pred_fg=np.isin(assign,slot_fg)&(valid>.5); pred_bg=(~np.isin(assign,slot_fg))&(valid>.5)
    truth_fg=(relevant>=.5)&(valid>.5); truth_bg=(relevant<.5)&(valid>.5)
    fg_rgb=np.zeros_like(rgb); bg_rgb=np.zeros_like(rgb)
    fg_pixel=_resize_grid(pred_fg.astype(np.uint8),(w,h))>0; bg_pixel=_resize_grid(pred_bg.astype(np.uint8),(w,h))>0
    fg_rgb[fg_pixel]=rgb[fg_pixel]; bg_rgb[bg_pixel]=rgb[bg_pixel]
    overlay=np.zeros((16,16,3),np.uint8)
    overlay[truth_bg&pred_bg]=[40,190,80]      # correct background
    overlay[truth_fg&pred_bg]=[235,45,45]      # missed relevant foreground
    overlay[truth_bg&pred_fg]=[255,210,25]     # unnecessary protection
    overlay[truth_fg&pred_fg]=[35,125,240]     # correctly protected foreground
    overlay[~(truth_fg|truth_bg)]=[30,30,30]  # ignored/invalid
    fig,axes=plt.subplots(2,4,figsize=(17,10),constrained_layout=False)
    fig.suptitle(f"Oracle-assisted 98% FG-recall slot subset — {rec['uid']}\nFG slots {slot_fg} | BG slots {[s for s in range(8) if s not in slot_fg]} | feasible={feasible}",fontsize=11)
    panels=[(rgb,"Original RGB"),(truth_fg,"Oracle foreground (binary 16×16)"),(truth_bg,"Oracle background (binary 16×16)"),
            (pred_fg,"Predicted foreground (oracle-selected)"),(pred_bg,"Predicted background (oracle-selected)"),
            (fg_rgb,"Foreground-only RGB"),(bg_rgb,"Background-only RGB"),(overlay,"Error overlay")]
    for ax,(a,title) in zip(axes.flat,panels):
        if isinstance(a,np.ndarray) and a.ndim==2:
            ax.imshow(_resize_grid(a.astype(np.uint8),(w,h)),cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        elif title=="Error overlay":
            ax.imshow(_resize_grid(a,(w,h)),interpolation="nearest")
        else: ax.imshow(a)
        ax.set_title(title,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
    subtitle=(f"fractional oracle metrics: recall={metrics['fg_recall']:.3f}, BG precision={metrics['bg_precision']:.3f}, "
              f"BG coverage={metrics['bg_coverage']:.3f}, BG IoU={metrics['bg_iou']:.3f}; "
              f"binary displayed BG patches={int(pred_bg.sum())}/256. Blue=correct FG; green=correct BG; red=missed FG; yellow=extra protection.")
    fig.subplots_adjust(left=.02,right=.99,bottom=.16,top=.86,wspace=.12,hspace=.24)
    fig.text(.02,.035,subtitle,fontsize=8,wrap=True)
    path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=110);plt.close(fig)
    return {"fg_slots":slot_fg,"bg_slots":[s for s in range(8) if s not in slot_fg],"feasible_at_98":feasible,
            "display_bg_patch_count":int(pred_bg.sum()),**{k:float(metrics.get(k,float("nan"))) for k in ("fg_recall","bg_precision","bg_coverage","bg_iou")}}


def _correspondence_panel(path, rec, masks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rgb=_load_rgb(rec); h,w=rgb.shape[:2]; mm=np.asarray(masks,np.float32).reshape(8,16,16); hard=np.argmax(mm,axis=0)
    gt,meta=_role_channels(rec); valid=np.asarray(rec["valid"],np.float32).reshape(16,16)
    rows=[]
    for j,target in enumerate(gt):
        if float(np.sum(np.clip(target,0,1)*(valid>.5))) <= 0:
            continue
        m=_object_metrics(mm,target,valid); rows.append((j,meta[j],target,m))
    if not rows:
        fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
        axes[0].imshow(rgb);axes[0].set_title("Original RGB")
        axes[1].imshow(_resize_grid(COLORS[hard],(w,h)));axes[1].set_title("Hard slot ownership")
        fig.suptitle(f"No positive role/query mask available — {rec['uid']}\nNo object correspondence metric is reported for this frame.",fontsize=11)
        for ax in axes:ax.set_xticks([]);ax.set_yticks([])
        path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=110);plt.close(fig)
        return []
    fig,axes=plt.subplots(len(rows)+1,4,figsize=(15,3.0*(len(rows)+1)),squeeze=False,constrained_layout=True)
    fig.suptitle(f"Role/query to best slot correspondence — {rec['uid']}\nMasks are simulator role/query unions, not necessarily individual instances",fontsize=11)
    for ax in axes[0]: ax.imshow(rgb); ax.set_xticks([]);ax.set_yticks([])
    axes[0,0].set_title("Original RGB")
    axes[0,1].imshow(_resize_grid(COLORS[hard],(w,h)));axes[0,1].set_title("All hard slot IDs")
    axes[0,2].imshow(np.max(gt,axis=0) if len(gt) else np.zeros((16,16)),cmap="Reds",vmin=0,vmax=1,interpolation="nearest");axes[0,2].set_title("GT role/query union grid")
    axes[0,3].text(.02,.8,str(rec.get("instruction",""))[:240],wrap=True,fontsize=8,transform=axes[0,3].transAxes);axes[0,3].axis("off");axes[0,3].set_title("Task instruction")
    rows_out=[]
    for r,(j,md,target,m) in enumerate(rows,1):
        slot=m["best_slot"];target_binary=(target>=.5)&(valid>.5);pred=(hard==slot)&(valid>.5)
        axes[r,0].imshow(rgb);axes[r,0].imshow(_resize_grid(target,(w,h)),cmap="Reds",alpha=.52,vmin=0,vmax=1);axes[r,0].set_title(f"GT role/query: {md.get('role')} / {md.get('phrase')}")
        retained=np.zeros_like(rgb);pm=_resize_grid(pred.astype(np.uint8),(w,h))>0;retained[pm]=rgb[pm]
        axes[r,1].imshow(retained);axes[r,1].set_title(f"Best slot {slot} segmented RGB")
        comp=np.zeros((16,16,3),np.uint8);comp[target_binary&pred]=[40,190,80];comp[target_binary&~pred]=[235,45,45];comp[~target_binary&pred]=[255,210,25];comp[~target_binary&~pred]=[35,35,35]
        axes[r,2].imshow(_resize_grid(comp,(w,h)),interpolation="nearest");axes[r,2].set_title("Overlap: green=TP, red=FN, yellow=FP")
        axes[r,3].text(.02,.85,f"slot {slot}\nsoft IoU {m['best_soft_iou']:.3f}\nhard IoU {m['hard_iou']:.3f}\nrecall {m['object_recall']:.3f}\nprecision {m['object_precision']:.3f}\noccupied patches {m['positive_patches']}",va="top",fontsize=10,transform=axes[r,3].transAxes);axes[r,3].axis("off")
        rows_out.append({"uid":rec["uid"],"suite":rec.get("suite"),"task_id":rec.get("task_id"),"demo":rec.get("demo"),"frame_index":rec.get("frame_index"),
                         "role_index":j,"role_name":md.get("role"),"query":md.get("phrase"),"gt_keys":";".join(md.get("gt_keys",[])),
                         "best_slot":slot,"best_soft_iou":m["best_soft_iou"],"hard_iou":m["hard_iou"],"object_recall":m["object_recall"],
                         "object_precision":m["object_precision"],"occupied_patches":m["positive_patches"],"is_instance_gt":False})
    for ax in axes.flat:
        if ax.axison: ax.set_xticks([]);ax.set_yticks([])
    path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=100);plt.close(fig)
    return rows_out


def _spatial_stats(name, masks):
    mm=np.asarray(masks,np.float32).reshape(-1,8,16,16); n=len(mm)
    hard=np.argmax(mm,axis=1); ys,xs=np.mgrid[0:16,0:16]
    stats=[]
    for s in range(8):
        owners=hard==s; counts=owners.reshape(n,-1).sum(1); cent=[]
        for i in range(n):
            yy,xx=np.where(owners[i])
            if len(xx): cent.append((float(xx.mean()),float(yy.mean())))
        c=np.asarray(cent,np.float64) if cent else np.zeros((0,2))
        stats.append({"dataset":name,"slot":s,"image_count":n,"utilization_frequency":float(np.mean(counts>0)),
            "mean_hard_patch_count":float(np.mean(counts)),"median_hard_patch_count":float(np.median(counts)),
            "std_hard_patch_count":float(np.std(counts)),"mean_hard_coverage":float(np.mean(counts)/256),
            "mean_soft_activation":float(mm[:,s].mean()),"centroid_x_mean_grid":float(c[:,0].mean()) if len(c) else None,
            "centroid_y_mean_grid":float(c[:,1].mean()) if len(c) else None,"centroid_x_std_grid":float(c[:,0].std()) if len(c) else None,
            "centroid_y_std_grid":float(c[:,1].std()) if len(c) else None,"centroid_count":int(len(c)),
            "mean_probability_map":mm[:,s].mean(0).tolist(),"hard_position_frequency":owners.mean(0).tolist()})
    return stats


def _spatial_figure(path, dataset, stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,8,figsize=(19,5),constrained_layout=True)
    fig.suptitle(f"Spatial assignment statistics — {dataset} | top: mean soft mask; bottom: hard owner frequency",fontsize=12)
    for s,row in enumerate(stats):
        im=axes[0,s].imshow(row["mean_probability_map"],vmin=0,vmax=1,cmap="viridis",interpolation="nearest")
        axes[0,s].set_title(f"Slot {s}\nutil {row['utilization_frequency']:.2f}\ncentroid std ({row['centroid_x_std_grid']:.1f},{row['centroid_y_std_grid']:.1f})",fontsize=8)
        axes[1,s].imshow(row["hard_position_frequency"],vmin=0,vmax=1,cmap="magma",interpolation="nearest")
        axes[1,s].set_title("hard freq",fontsize=8)
        for ax in (axes[0,s],axes[1,s]):ax.set_xticks([]);ax.set_yticks([])
    fig.colorbar(im,ax=list(axes[0,:]),shrink=.65,label="mean soft mask weight")
    path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=130);plt.close(fig)


def _temporal_examples(records, masks, selected_uid_set):
    groups=defaultdict(list)
    for i,r in enumerate(records):
        groups[(r.get("suite"),r.get("task_id"),r.get("demo"))].append(i)
    candidates=[]
    for key,idxs in groups.items():
        idxs=sorted(idxs,key=lambda i:(int(records[i].get("frame_index",0)),records[i]["uid"]))
        if len(idxs)>=4:candidates.append((key,idxs))
    chosen=[];used_suites=set()
    for item in sorted(candidates,key=lambda x:(x[0][0] in used_suites, -len(x[1]), str(x[0]))):
        if item[0][0] not in used_suites:
            chosen.append(item);used_suites.add(item[0][0])
        if len(chosen)==3:break
    if len(chosen)<3:
        for item in candidates:
            if item not in chosen:chosen.append(item)
            if len(chosen)==3:break
    return chosen


def _temporal_figure(path, key, idxs, records, masks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick=np.linspace(0,len(idxs)-1,4,dtype=int); frame_indices=[idxs[j] for j in pick]
    fig,axes=plt.subplots(3,4,figsize=(15,8),constrained_layout=True)
    fig.suptitle(f"Sampled observations from one demonstration: {key}\nSlot colors are per-frame argmax ownership; slot IDs are not tracked or matched over time",fontsize=11)
    for col,i in enumerate(frame_indices):
        rec=records[i];rgb=_load_rgb(rec);mm=np.asarray(masks[i]).reshape(8,16,16);hard=np.argmax(mm,axis=0)
        gt=np.asarray(rec["relevant"],np.float32).reshape(16,16);valid=np.asarray(rec["valid"],np.float32).reshape(16,16)
        axes[0,col].imshow(rgb);axes[0,col].set_title(f"RGB frame {rec.get('frame_index')}",fontsize=9)
        h,w=rgb.shape[:2];axes[1,col].imshow(_resize_grid(COLORS[hard],(w,h)));axes[1,col].set_title("slot IDs",fontsize=9)
        axes[2,col].imshow((gt*(valid>.5)),vmin=0,vmax=1,cmap="Reds",interpolation="nearest");axes[2,col].set_title("GT role/query FG",fontsize=9)
    for ax in axes.flat:ax.set_xticks([]);ax.set_yticks([])
    path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=110);plt.close(fig)
    return {"suite":key[0],"task_id":key[1],"demo":key[2],"uids":[records[i]["uid"] for i in frame_indices],
            "frame_indices":[records[i].get("frame_index") for i in frame_indices],
            "frame_gaps":[int(records[frame_indices[j+1]].get("frame_index",0))-int(records[frame_indices[j]].get("frame_index",0)) for j in range(3)],
            "path":str(path.relative_to(AUDIT))}


def run():
    AUDIT.mkdir(parents=True,exist_ok=True)
    # All figures here are generated outputs of this standalone audit. Clear
    # stale filenames from an earlier rerender so every manifest link maps to
    # exactly one current panel and the published gallery has no duplicates.
    shutil.rmtree(AUDIT/"figures",ignore_errors=True)
    data={};outputs={}
    for audit_name,split in SPLITS.items():
        rec,masks,pred_path=load_split(split);data[audit_name]=(rec,masks)
        outputs[audit_name]={"record_sha256":sha256_file(FEAT/split/"records.json"),"prediction_sha256":sha256_file(pred_path),"count":len(rec)}
    score_rows=list(csv.DictReader((OUT/"heldout_object_discovery_metrics.csv").open()))
    selected=_select(None,data["libero_heldout"][0],score_rows)
    gallery_rows=[];object_rows=[];oracle_rows=[]
    for audit_name,entries in selected.items():
        split="development" if audit_name=="libero_development" else ("heldout" if audit_name=="libero_heldout" else "bridge_heldout")
        records,masks=data[audit_name]
        for entry in entries:
            i=entry["index"];rec=records[i];mm=masks[i]
            key=rec["uid"].replace("/","_").replace(":","_")
            panel=AUDIT/"figures"/audit_name/f"{i:04d}_{entry['quality_stratum']}_{key[:60]}.png"
            _save_object_panel(panel,rec,mm,audit_name)
            row={"split":audit_name,"index":i,"uid":rec["uid"],"task_id":rec.get("task_id"),"suite":rec.get("suite"),"demo":rec.get("demo"),
                 "frame_index":rec.get("frame_index"),"quality_stratum":entry["quality_stratum"],"selection_metric":entry.get("selection_metric"),
                 "selection_value":entry.get("selection_value"),"image_path":rec["image_path"],"image_pixel_sha256":rec.get("pixel_sha256"),
                 "panel_path":str(panel.relative_to(AUDIT)),"checkpoint_epoch":11}
            if audit_name!="bridge_heldout":
                q=AUDIT/"figures"/"oracle_fg_bg"/f"{audit_name}_{i:04d}_{entry['quality_stratum']}_{key[:60]}_oracle98.png"
                om=_oracle_panel(q,rec,mm,audit_name);row.update({"oracle_panel_path":str(q.relative_to(AUDIT)),"oracle_fg_slots":json.dumps(om["fg_slots"]),"oracle_bg_slots":json.dumps(om["bg_slots"]),
                    "oracle98_feasible":om["feasible_at_98"],"oracle98_fg_recall":om["fg_recall"],"oracle98_bg_precision":om["bg_precision"],
                    "oracle98_bg_coverage":om["bg_coverage"],"oracle98_bg_iou":om["bg_iou"],"display_bg_patches":om["display_bg_patch_count"]})
                oracle_rows.append(row)
                cp=AUDIT/"figures"/"object_correspondence"/f"{audit_name}_{i:04d}_{entry['quality_stratum']}_{key[:60]}_roles.png"
                object_rows.extend(_correspondence_panel(cp,rec,mm))
                row["object_correspondence_panel_path"]=str(cp.relative_to(AUDIT))
            gallery_rows.append(row)
    # Slot spatial statistics use all saved holdout masks, not only the gallery examples.
    stat_rows=[];stat_payload={}
    for name,split in (("libero_heldout","heldout"),("bridge_heldout","bridge_heldout")):
        _,masks=data[name];stats=_spatial_stats(name,masks);stat_payload[name]=stats;stat_rows.extend([{k:v for k,v in row.items() if k not in ("mean_probability_map","hard_position_frequency")} for row in stats])
        _spatial_figure(AUDIT/"figures"/"spatial_specialization"/f"{name}_slot_maps.png",name,stats)
        np.savez_compressed(AUDIT/"figures"/"spatial_specialization"/f"{name}_slot_maps.npz",
                            mean_probability=np.asarray([x["mean_probability_map"] for x in stats],np.float32),
                            hard_position_frequency=np.asarray([x["hard_position_frequency"] for x in stats],np.float32))
    # Three deterministic demo sequences, preferring one per available suite.
    temp_meta=[];records,masks=data["libero_heldout"]
    for key,idxs in _temporal_examples(records,masks,set()):
        path=AUDIT/"figures"/"temporal_comparison"/(f"{key[0]}_{str(key[1]).split('/')[-1][:32]}_{key[2]}.png")
        temp_meta.append(_temporal_figure(path,key,idxs,records,masks))
    # CSVs
    def write_csv(path,rows):
        path.parent.mkdir(parents=True,exist_ok=True)
        fields=[]
        for r in rows:
            for k in r:
                if k not in fields:fields.append(k)
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
    write_csv(AUDIT/"gallery_manifest.csv",gallery_rows)
    write_csv(AUDIT/"object_correspondence.csv",object_rows)
    write_csv(AUDIT/"slot_spatial_statistics.csv",stat_rows)
    full_role_rows,full_role_summary=_full_heldout_role_correspondence(*data["libero_heldout"])
    write_csv(AUDIT/"role_correspondence_full_heldout.csv",full_role_rows)
    write_csv(AUDIT/"role_correspondence_summary.csv",full_role_summary)
    (AUDIT/"slot_spatial_statistics.json").write_text(json.dumps(stat_payload,indent=2)+"\n")
    (AUDIT/"temporal_manifest.json").write_text(json.dumps(temp_meta,indent=2)+"\n")
    manifest={"checkpoint":str(CACHE/"checkpoints/best_development.pt"),"checkpoint_epoch":11,
        "checkpoint_sha256":sha256_file(CACHE/"checkpoints/best_development.pt"),"source_commit":"66a72acd39e55089eda52568240d0922cc533300",
        "prediction_sources":outputs,"selection":"Original 36 evaluator gallery rows preserved; 12 additional LIBERO heldout selected from non-gallery rows at fixed low/median/high quantile anchors of role_best_overlap_mean (4 each), with distinct tasks preferred.",
        "selected_counts":{k:len(v) for k,v in selected.items()},"temporal_examples":temp_meta,
        "visualization_note":"All masks are native 16x16. RGB crops show hard argmax slot ownership nearest-neighbor upsampled to image size; this is display only, not pixel-level segmentation output.",
        "ground_truth_note":"LIBERO ground truth is simulator-derived task-role/query masks, not object instances. BridgeData holdout is unlabeled; no oracle maps generated.",
        "source_record_hashes":{k:v["record_sha256"] for k,v in outputs.items()},"prediction_hashes":{k:v["prediction_sha256"] for k,v in outputs.items()}}
    (AUDIT/"gallery_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    # Aggregate role table and spatial interpretation are generated from actual CSV rows.
    report_rows=full_role_summary
    # Calculate simple spatial-anchor diagnostics relative to whole-grid center.
    for row in stat_rows:
        row["centroid_dispersion_grid"]=(float(np.hypot(row["centroid_x_std_grid"],row["centroid_y_std_grid"])) if row["centroid_x_std_grid"] is not None else None)
    stats_csv= AUDIT/"slot_spatial_statistics.csv";write_csv(stats_csv,stat_rows)
    bridge_paths=[r["panel_path"] for r in gallery_rows if r["split"]=="bridge_heldout"]
    dev_paths=[r["panel_path"] for r in gallery_rows if r["split"]=="libero_development"]
    hold_paths=[r["panel_path"] for r in gallery_rows if r["split"]=="libero_heldout"]
    oracle_paths=[r["oracle_panel_path"] for r in gallery_rows if r.get("oracle_panel_path")]
    md=["# Improved Object Segmentation Visual Gallery","",
        "**Checkpoint:** frozen best development epoch 11. **No training or model inference was run for this audit**; the gallery uses the saved mask predictions and paired images/labels.","",
        "## Browse","",
        f"Selected 48 images: 12 LIBERO development, 24 LIBERO holdout (12 original gallery + 12 quality-stratified), and 12 unlabeled BridgeData holdout. See [audit report](VISUAL_AUDIT_REPORT.md), [selection manifest](gallery_manifest.csv), [selected-example role panels](object_correspondence.csv), [full 336-image heldout role summary](role_correspondence_summary.csv), [per-query heldout metrics](role_correspondence_full_heldout.csv), and [slot statistics](slot_spatial_statistics.csv).","",
        "Each panel displays hard RGB-preserving slot assignments at native 16×16 geometry, plus the original soft masks as a secondary diagnostic. LIBERO labels are role/query masks, not instance segmentation. BridgeData has no segmentation ground truth.","",
        "### LIBERO development examples","", *[f"![{Path(p).stem}]({p})" for p in dev_paths[:3]],"All development panels: "+", ".join(f"[panel {i+1}]({p})" for i,p in enumerate(dev_paths)),"",
        "### LIBERO held-out examples","", *[f"![{Path(p).stem}]({p})" for p in hold_paths[:3]],"All held-out panels: "+", ".join(f"[panel {i+1}]({p})" for i,p in enumerate(hold_paths)),"",
        "### BridgeData held-out examples (unlabeled)","", *[f"![{Path(p).stem}]({p})" for p in bridge_paths[:3]],"All BridgeData panels: "+", ".join(f"[panel {i+1}]({p})" for i,p in enumerate(bridge_paths)),"",
        "### Oracle-assisted LIBERO FG/BG","",
        "Oracle subset selection has access to simulator ground truth and is an upper-bound diagnostic, not deployable language-conditioned inference.","",
        *[f"![Oracle comparison {i+1}]({p})" for i,p in enumerate(oracle_paths[:3])],
        "All oracle panels: "+", ".join(f"[panel {i+1}]({p})" for i,p in enumerate(oracle_paths)),"",
        "### Spatial specialization","",
        "- [LIBERO held-out slot maps](figures/spatial_specialization/libero_heldout_slot_maps.png)",
        "- [BridgeData held-out slot maps](figures/spatial_specialization/bridge_heldout_slot_maps.png)","",
        "### Object-role correspondence examples","", *[f"- [{Path(p).stem}]({p})" for p in sorted(str(x.relative_to(AUDIT)) for x in (AUDIT/"figures/object_correspondence").glob("*.png"))[:6]],"",
        "### Temporal examples","", *[f"- [{x['suite']} {x['demo']} sampled frames]({x['path']})" for x in temp_meta],""]
    (AUDIT/"README.md").write_text("\n".join(md))
    # Evidence-based report with aggregate correspondence and spatial diagnostics.
    def fmt(v): return f"{v:.3f}" if v is not None else "N/A"
    role_table="\n".join(f"| {r['role_name']} | {r['positive_queries']} / {r['total_queries']} | {r['empty_queries']} | {fmt(r['mean_best_soft_iou'])} | {fmt(r['mean_hard_iou'])} | {fmt(r['mean_recall'])} | {fmt(r['mean_precision'])} |" for r in report_rows)
    stats_lines=[]
    for ds in ("libero_heldout","bridge_heldout"):
        vals=stat_payload[ds]
        dispersions=[np.hypot(x["centroid_x_std_grid"],x["centroid_y_std_grid"]) for x in vals if x["centroid_x_std_grid"] is not None]
        stats_lines.append(f"- {ds}: mean slot centroid dispersion {np.mean(dispersions):.2f} grid cells; slot utilization spans {min(x['utilization_frequency'] for x in vals):.2f}–{max(x['utilization_frequency'] for x in vals):.2f}.")
    report=f'''# Visual Segmentation Audit — Object-Centric Slot Attention Stage 1

## Scope and provenance

This is a frozen, CPU-only visualization and diagnostic pass. It uses the epoch-11 best development checkpoint's previously saved output masks. It does not rerun DINO or Slot Attention, modify weights, or perform training. Checkpoint SHA-256: `{manifest['checkpoint_sha256']}`.

The gallery contains 48 examples: 12 original development, 12 original held-out, 12 original BridgeData gallery images, plus 12 additional held-out LIBERO examples selected by fixed low/median/high quantile anchors of the existing `role_best_overlap_mean` metric (four per stratum). Selection is independent of newly rendered predictions; exact IDs, scores, hashes, and source artifacts are in `gallery_manifest.json` and `gallery_manifest.csv`.

## What each panel shows

Hard ownership is `argmax` over the eight decoder masks on the native 16×16 grid. RGB preservation uses nearest-neighbor enlargement only for display; no pixel-level segmentation quality is claimed. Soft masks are shown separately at a fixed [0,1] scale.

LIBERO masks are simulator-derived task-role/query unions. They are not necessarily individual physical instance annotations. BridgeData has no segmentation labels, so it has no oracle/object-correspondence panels or segmentation metrics.

## Object-role correspondence

For each available nonempty LIBERO role/query channel, the report selects the slot with maximum soft IoU. Hard IoU, precision and recall use 16×16 `argmax` ownership and a 0.5 fractional occupancy cutoff. These are role/query correspondence diagnostics, not instance segmentation scores.

| Role/query channel | Positive / total query channels | Empty channels | Mean best soft IoU | Mean hard IoU | Mean recall | Mean precision |
|---|---:|---:|---:|---:|---:|---:|
{role_table}

This table is computed across all 336 saved LIBERO held-out images. A channel counts as positive when its fractional target has nonzero valid occupancy; empty channels are counted but excluded from metric averages. The separate `object_correspondence.csv` covers only selected gallery frames.

The annotation pipeline merges `destination_objects` and `task_relevant_fixtures` in the `destination_or_fixture` query, and some context queries are repeated in task role construction. They cannot be separated into distinct destination-versus-fixture ground truth in this audit. The small manipulated-object result remains weak when the relevant pixels occupy few of 256 patches; see per-example rows and the role panels.

## Spatial specialization

Spatial maps and centroid summaries are computed over all 336 saved LIBERO holdout masks and all 256 BridgeData diagnostic masks, not just the displayed examples. They compare average soft activation, hard position frequency, utilization, hard-mask area, and centroid dispersion. A low centroid dispersion is evidence that a slot tends to occupy a stable image position; it does not establish why. The current measurements are:

{chr(10).join(stats_lines)}

Inspect [spatial statistics](slot_spatial_statistics.csv), [aggregate maps](figures/spatial_specialization/), and [sampled within-demo temporal strips](figures/temporal_comparison/). The temporal samples are spaced observations from existing held-out demonstrations, not necessarily adjacent simulator frames. Slot indices are not tracked across time and may permute.

## Oracle FG/BG diagnostic

Each LIBERO example is evaluated with the existing exhaustive 256-subset search; the displayed subset maximizes background coverage subject to at least 98% fractional foreground recall. This is oracle-assisted and not deployable language inference. Reported metrics use fractional occupancy; the RGB overlays visualize binary patch classes at occupancy 0.5. Error colors: green correct background, blue correct foreground protection, red missed relevant foreground, yellow unnecessary foreground protection. BridgeData is omitted because it has no labels.

## Conclusions

1. **Object-centric grouping:** the assignment panels and spatial maps show whether slots follow objects or stable image regions. The role correspondence table shows only modest role-to-single-slot overlap overall; object-centric grouping is therefore not established by this run.
2. **Small manipulated objects:** performance is limited by 16×16 output granularity, and the previously measured manipulated-object best-soft-IoU of 0.0684 indicates that the model often does not isolate these role masks as a single slot.
3. **Destinations and fixtures:** available annotations combine some destination/fixture targets, so separate adequacy cannot be certified. Inspect the role/query panels rather than interpreting the merged channel as a clean instance label.
4. **Merging and splitting:** `role_best_overlap_mean`, `slots_iou_at_least_0_5`, per-image slot panels, and overlap CSVs provide evidence of poor single-slot matches; role/query unions are not instance masks, so merge/split counts are limited diagnostics.
5. **Fixed positions:** the aggregate slot maps and centroid dispersion test for spatial anchoring. These diagnostics are descriptive; no causal claim about positional learning is made.
6. **BridgeData versus LIBERO:** LIBERO has role/query masks; BridgeData is unlabeled. Consequently the datasets can only be compared visually and via mask-layout statistics, not segmentation accuracy.
7. **Stage 2:** this evidence does not yet justify treating slots as reliable object masks. Language alignment could still test whether text can select useful slots, but it should be framed as a diagnostic experiment and must not assume instance-quality discovery.

## Limits

- Coarse 16×16 mask grid; RGB interpolation is visualization only.
- LIBERO role/query unions can overlap, include robot components, or combine annotation keys; they are not clean object-instance IDs.
- BridgeData source uses a single converted camera and has no ground-truth segmentation.
- Oracle selection uses labels and is an unattainable upper bound for the learned model.
- Additional examples were stratified by an existing mask-quality proxy; they are illustrative, not an unbiased performance sample. Full split metrics remain in the Stage 1 report.
- Temporal strips use sparse saved observations and cannot establish tracking or temporal stability.
'''
    (AUDIT/"VISUAL_AUDIT_REPORT.md").write_text(report)
    figure_counts={name:len(list((AUDIT/"figures"/name).glob("*.png"))) for name in
        ("libero_development","libero_heldout","bridge_heldout","oracle_fg_bg","object_correspondence","spatial_specialization","temporal_comparison")}
    readme_text=(AUDIT/"README.md").read_text()
    readme_links=re.findall(r"\]\(([^)]+)\)",readme_text)
    missing_links=[link for link in readme_links if not (AUDIT/link).exists() and not link.startswith("http")]
    if figure_counts != {"libero_development":12,"libero_heldout":24,"bridge_heldout":12,"oracle_fg_bg":36,
                         "object_correspondence":36,"spatial_specialization":2,"temporal_comparison":3}:
        raise RuntimeError(f"Unexpected figure counts or missing panels: {figure_counts}")
    if missing_links:
        raise RuntimeError(f"README contains broken relative links: {missing_links[:10]}")
    validation={"status":"passed","checkpoint_epoch":11,"checkpoint_sha256":manifest["checkpoint_sha256"],
        "prediction_reinference":False,"training":False,"selected_examples":48,
        "counts":manifest["selected_counts"],"split_prediction_uid_alignment":True,
        "libero_oracle_panels":len(oracle_rows),"object_role_rows":len(object_rows),
        "bridge_oracle_panels":0,"bridge_ground_truth_available":False,
        "figure_counts":figure_counts,"readme_links_checked":len(readme_links),"broken_readme_links":missing_links,
        "temporal_groups":len(temp_meta),"mask_shape_per_image":[8,16,16],
        "visual_upscale":"nearest-neighbor only; display not an accuracy computation"}
    (AUDIT/"validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    print(json.dumps({"status":"complete","audit_dir":str(AUDIT),"selected_counts":manifest["selected_counts"],
                      "oracle_panels":len(oracle_rows),"object_role_rows":len(object_rows),"temporal_groups":len(temp_meta),
                      "visual_pngs":sum(1 for _ in (AUDIT/"figures").rglob("*.png"))},indent=2))


if __name__ == "__main__":
    run()
