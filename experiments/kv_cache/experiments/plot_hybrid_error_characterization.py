#!/usr/bin/env python3
"""Create compact diagnostic figures from matched-replay outputs (CPU only)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
OUT_DEFAULT = REPO / "experiments/kv_cache/outputs/hybrid_error_characterization"
DATA_DEFAULT = REPO / "cache/hybrid_error_characterization/data"


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def bitmask(s):
    return np.unpackbits(np.frombuffer(bytes.fromhex(s), dtype=np.uint8), bitorder="little")[:256].astype(bool).reshape(16, 16)


def records(root: Path):
    rows=[]
    for p in sorted((root / "scenario_results").glob("task*_state*.json")):
        rows.extend(json.loads(p.read_text())["records"])
    return rows


def save_threshold_examples(root: Path, data: Path, rows):
    dest=root/"figures"; dest.mkdir(parents=True,exist_ok=True)
    # Pick task 4/state 0 at the first selective step, then one median-reuse frame
    # from each other available scenario. No selection uses model correctness.
    grouped={}
    for r in rows:
        if r["configuration"] in ("A1_B0","A2","A3"):
            grouped.setdefault((r["task_id"],r["state_id"],r["step"]),{})[r["configuration"]]=r
    selected=[]
    key=(4,0,1)
    if key in grouped:selected.append(key)
    for task,state in sorted({(k[0],k[1]) for k in grouped}):
        if (task,state)==(4,0):continue
        candidates=[k for k in grouped if k[:2]==(task,state) and "A1_B0" in grouped[k] and k[2]>0]
        if candidates:selected.append(candidates[len(candidates)//2])
    for task,state,step in selected:
        bundle=grouped[(task,state,step)]
        meta=json.loads((data/f"task{task}_state{state}"/"trajectory.json").read_text())
        frame=meta["records"][step]
        rgb=np.asarray(Image.open(data/f"task{task}_state{state}"/frame["image"]).convert("RGB"))
        gt=np.load(data/f"task{task}_state{state}"/meta["oracle_mask_file"])["foreground"][step].astype(bool).reshape(16,16)
        a1=bitmask(bundle["A1_B0"]["candidate_fresh_mask_bits"])
        a2=bitmask(bundle["A2"]["candidate_fresh_mask_bits"])
        newly_a1=a1&~a2; newly_a2=a2&~a1
        fig,ax=plt.subplots(2,4,figsize=(16,8),constrained_layout=True)
        ax=ax.ravel(); ax[0].imshow(rgb);ax[0].set_title("Fresh-reference RGB")
        panels=[(gt,"Broad oracle FG", "Blues"),(a1,"A1 final fresh, p≥.20","Greens"),
                (a2,"A2 final fresh, p≥.15","Oranges"),(newly_a1,"A1-only protected","Purples"),
                (newly_a2,"A2-only protected","Reds"),(a1|a2,"A3 union mask","cool")]
        for i,(m,title,cmap) in enumerate(panels,1):
            ax[i].imshow(rgb); ax[i].imshow(m,cmap=cmap,alpha=.68,interpolation="nearest",extent=(0,224,224,0));ax[i].set_title(f"{title}\n{int(m.sum())}/256 tokens")
        for a in ax:a.set_xticks([]);a.set_yticks([])
        fig.suptitle(f"Task {task}/state {state}, matched frame {step}; 16×16 OpenVLA token grid",fontsize=14)
        fig.savefig(dest/f"threshold_masks_task{task}_state{state}_step{step:04d}.png",dpi=150);plt.close(fig)


def plot_all(out: Path, data: Path):
    figdir=out/"figures";figdir.mkdir(parents=True,exist_ok=True)
    rs=records(out)
    if not rs:raise RuntimeError("No completed scenario result files found")
    # 1-2. Threshold mask examples and A1/A2 differences.
    save_threshold_examples(out,data,rs)
    # Broad-oracle reuse safety proxy; role-specific labels are not inferred.
    configs=list(dict.fromkeys(r["configuration"] for r in rs))
    fig,ax=plt.subplots(figsize=(10,5))
    vals=[np.mean([float(r["oracle_fg_tokens_reused"]) for r in rs if r["configuration"]==c]) for c in configs]
    ax.bar(configs,vals,color="#ca5b55");ax.set_ylabel("Broad oracle foreground tokens reused / frame");ax.set_title("Oracle-foreground reuse proxy (not role-specific cache safety)");ax.tick_params(axis="x",rotation=35);fig.tight_layout();fig.savefig(figdir/"oracle_foreground_reuse_by_configuration.png",dpi=160);plt.close(fig)
    # 3. Actual coverage vs continuous action deviation.
    fig,ax=plt.subplots(figsize=(8,6))
    for c in configs:
        x=[float(r["actual_reuse_fraction"]) for r in rs if r["configuration"]==c]
        y=[float(r["action_l2"]) for r in rs if r["configuration"]==c]
        ax.scatter(x,y,s=11,alpha=.45,label=c)
    ax.set(xlabel="Actually reused visual-token fraction",ylabel="Continuous action L2 vs Fresh",title="Matched observations: reuse coverage vs action deviation");ax.legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(figdir/"reuse_vs_action_error.png",dpi=160);plt.close(fig)
    # 4-5. Per-layer K/V and hidden errors.
    layers=read_csv(out/"per_layer_metrics.csv")
    for field,tensors,title,filename in [
        ("visual_relative_l2",("K_post_rope","V"),"Relative cache error by Llama layer","kv_error_by_layer.png"),
        ("visual_relative_l2",("hidden_visual","hidden_all_prefill"),"Hidden-state relative error by Llama layer","hidden_error_by_layer.png")]:
        fig,axs=plt.subplots(1,2,figsize=(13,4.5),sharey=True)
        for ax,tensor in zip(axs,tensors):
            for c in configs:
                sel=[r for r in layers if r["configuration"]==c and r["tensor"]==tensor and r[field] not in ("",None)]
                if not sel:continue
                by={i:[] for i in range(32)}
                for r in sel:by[int(r["layer"])].append(float(r[field]))
                ax.plot(range(32),[np.mean(by[i]) if by[i] else np.nan for i in range(32)],marker=".",label=c)
            ax.set_title(tensor);ax.set_xlabel("Layer");ax.grid(alpha=.25)
        axs[0].set_ylabel("Mean relative L2 error");axs[1].legend(ncol=2,fontsize=7);fig.suptitle(title);fig.tight_layout();fig.savefig(figdir/filename,dpi=160);plt.close(fig)
    # 6. Action token exact agreement by configuration.
    fig,ax=plt.subplots(figsize=(10,5))
    vals=[np.mean([bool(r["action_token_exact"]) for r in rs if r["configuration"]==c]) for c in configs]
    ax.bar(configs,vals,color="#547aa5");ax.set_ylim(0,1.02);ax.set_ylabel("Exact seven-token action agreement");ax.set_title("Free-running action agreement vs Fresh");ax.tick_params(axis="x",rotation=35);fig.tight_layout();fig.savefig(figdir/"action_token_agreement.png",dpi=160);plt.close(fig)
    # 7. Action errors over matched observations.
    fig,axs=plt.subplots(3,3,figsize=(15,10),sharex=False,sharey=True)
    for ax,(task,state) in zip(axs.ravel(),sorted({(r["task_id"],r["state_id"]) for r in rs})):
        for c in configs:
            sel=sorted([r for r in rs if (r["task_id"],r["state_id"])==(task,state) and r["configuration"]==c],key=lambda x:x["step"])
            ax.plot([r["step"] for r in sel],[r["action_l2"] for r in sel],label=c,linewidth=.8)
        ax.set_title(f"Task {task}, state {state}");ax.set_xlabel("Matched frame");ax.grid(alpha=.2)
    axs[0,0].set_ylabel("Action L2 vs Fresh");axs[0,1].legend(ncol=2,fontsize=6);fig.suptitle("Action deviation across each Fresh-reference sequence");fig.tight_layout();fig.savefig(figdir/"action_error_over_time_by_scenario.png",dpi=150);plt.close(fig)
    # 8-9. Source age/generation and confidence/refresh.
    focus=[r for r in rs if r["configuration"] in ("B1","B2","B3","B4","B5","B6")]
    fig,axs=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for c in sorted({r["configuration"] for r in focus}):
        sel=sorted([r for r in focus if r["configuration"]==c and r["task_id"]==4 and r["state_id"]==0],key=lambda x:x["step"])
        axs[0].plot([r["step"] for r in sel],[r["source_age_p95"] for r in sel],label=c)
        axs[1].plot([r["step"] for r in sel],[r["reuse_generation_count"] for r in sel],label=c)
    axs[0].set_ylabel("Reused source age P95");axs[1].set_ylabel("Distinct reused generations");axs[1].set_xlabel("Task 4/state 0 frame");axs[0].legend(ncol=3);axs[0].grid(alpha=.2);axs[1].grid(alpha=.2);fig.suptitle("Cache age and generation mixing (task 4/state 0)");fig.tight_layout();fig.savefig(figdir/"cache_age_generation_task4_state0.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for c in ("B5","B6"):
        sel=sorted([r for r in rs if r["configuration"]==c and r["task_id"]==4 and r["state_id"]==0],key=lambda x:x["step"])
        if not sel:continue
        axs[0].plot([r["step"] for r in sel],[float(r["confidence_current"] or 0) for r in sel],label=f"{c} margin")
        axs[1].scatter([r["step"] for r in sel if r["refresh_reason"]!="selective"],[1]*sum(r["refresh_reason"]!="selective" for r in sel),label=f"{c} refresh",s=20)
    axs[0].axhline(.65,color="red",linestyle="--",label="0.65 trigger");axs[0].set_ylabel("Action margin");axs[1].set_ylabel("Full refresh event");axs[1].set_yticks([1]);axs[1].set_yticklabels(["refresh"]);axs[1].set_xlabel("Task 4/state 0 frame");axs[0].legend();fig.suptitle("Confidence and refresh decisions");fig.tight_layout();fig.savefig(figdir/"confidence_refresh_task4_state0.png",dpi=160);plt.close(fig)
    # 10-12. Ablation and focused task-4 view.
    means={c:np.mean([float(r["action_l2"]) for r in rs if r["configuration"]==c]) for c in configs}
    reuse={c:np.mean([float(r["actual_reuse_fraction"]) for r in rs if r["configuration"]==c]) for c in configs}
    fig,ax=plt.subplots(figsize=(9,6))
    for c in configs:ax.scatter(reuse[c],means[c],s=55);ax.annotate(c,(reuse[c],means[c]),xytext=(4,4),textcoords="offset points")
    ax.set(xlabel="Mean visual reuse fraction",ylabel="Mean action L2 vs Fresh",title="Architecture-ablation trade-off on matched frames");ax.grid(alpha=.25);fig.tight_layout();fig.savefig(figdir/"architecture_ablation_summary.png",dpi=160);plt.close(fig)
    t4=[r for r in rs if r["task_id"]==4 and r["state_id"]==0]
    fig,axs=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for c in configs:
        sel=sorted([r for r in t4 if r["configuration"]==c],key=lambda x:x["step"])
        axs[0].plot([r["step"] for r in sel],[r["action_l2"] for r in sel],label=c)
        axs[1].plot([r["step"] for r in sel],[r["actual_reuse_fraction"] for r in sel],label=c)
    axs[0].set_ylabel("Action L2");axs[1].set_ylabel("Actual reuse fraction");axs[1].set_xlabel("Frame");axs[0].legend(ncol=3,fontsize=8);axs[0].grid(alpha=.25);axs[1].grid(alpha=.25);fig.suptitle("Task 4/state 0 matched replay");fig.tight_layout();fig.savefig(figdir/"task4_state0_characterization.png",dpi=160);plt.close(fig)
    return sorted(p.name for p in figdir.glob("*.png"))


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output-dir",type=Path,default=OUT_DEFAULT);ap.add_argument("--data-dir",type=Path,default=DATA_DEFAULT);args=ap.parse_args()
    generated=plot_all(args.output_dir,args.data_dir)
    print(json.dumps({"figure_count":len(generated),"figures":generated},indent=2))


if __name__=="__main__":main()
