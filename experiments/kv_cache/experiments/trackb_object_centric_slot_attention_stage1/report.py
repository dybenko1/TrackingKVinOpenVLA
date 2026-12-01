from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np

WORKTREE=Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2")
OUT=WORKTREE/"experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1"
CACHE=Path("/opt/openvla/cache/datasets/object_centric_slot_attention_stage1")


def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str)+"\n");os.replace(tmp,path)


def plot_curves():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hist=list(csv.DictReader((OUT/"training_history.csv").open())) if (OUT/"training_history.csv").exists() else []
    dev=list(csv.DictReader((OUT/"development_metrics.csv").open())) if (OUT/"development_metrics.csv").exists() else []
    if not hist:return
    figs=OUT/"figures";figs.mkdir(exist_ok=True)
    epoch=[int(x["epoch"]) for x in hist]
    fig,ax=plt.subplots(figsize=(9,5));ax.plot(epoch,[float(x["train_reconstruction_mse"]) for x in hist],label="train MSE")
    ax.plot(epoch,[float(x["dev_reconstruction_mse"]) for x in hist],label="development MSE")
    ax.set(xlabel="Epoch",ylabel="Feature reconstruction MSE",title="Teacher-feature reconstruction");ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(figs/"reconstruction_loss.png",dpi=160);plt.close(fig)
    if dev:
        de=[int(x["epoch"]) for x in dev]
        fig,ax=plt.subplots(figsize=(9,5));ax.plot(de,[float(x["dev_role_best_overlap_mean"]) for x in dev],label="role/query best-overlap proxy")
        ax.plot(de,[float(x["dev_fg_ari_roles_proxy"]) for x in dev],label="role FG-ARI proxy")
        ax.set(xlabel="Epoch",ylabel="Development metric",title="Object-mask development diagnostics");ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(figs/"development_object_mask_metrics.png",dpi=160);plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,5));
        for t,k in ((.95,"fg_recall_at_least_0.95"),(.98,"fg_recall_at_least_0.98"),(.99,"fg_recall_at_least_0.99")):
            vals=[]
            for x in dev:
                obj=json.loads(x["oracle_slot_selection"]).get(k)
                # Current evaluator serializes the image-macro aggregate fields
                # directly (e.g. `bg_coverage`). Accept the earlier nested
                # schema too, so historical CSVs remain readable.
                coverage = None
                if isinstance(obj, dict):
                    coverage = obj.get("bg_coverage")
                    if coverage is None and isinstance(obj.get("image_macro"), dict):
                        coverage = obj["image_macro"].get("bg_coverage")
                vals.append(float(coverage) if coverage is not None else np.nan)
            ax.plot(de,vals,label=f"oracle BG coverage @ FG recall≥{t:.0%}")
        ax.set(xlabel="Epoch",ylabel="Per-image mean candidate BG coverage",title="Oracle slot-subset potential (diagnostic only)");ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(figs/"oracle_slot_coverage_development.png",dpi=160);plt.close(fig)


def make_report():
    plot_curves()
    summary_path=OUT/"object_discovery_metrics.json"
    summary=json.loads(summary_path.read_text()) if summary_path.exists() else {}
    dataset=json.loads((OUT/"bridge_dataset_manifest.json").read_text()) if (OUT/"bridge_dataset_manifest.json").exists() else {}
    hist=list(csv.DictReader((OUT/"training_history.csv").open())) if (OUT/"training_history.csv").exists() else []
    status=json.loads((OUT/"RUN_STATUS.json").read_text()) if (OUT/"RUN_STATUS.json").exists() else {}
    smoke=json.loads((OUT/"smoke_validation.json").read_text()) if (OUT/"smoke_validation.json").exists() else {}
    feature=json.loads((OUT/"feature_cache_validation.json").read_text()) if (OUT/"feature_cache_validation.json").exists() else {}
    latency=json.loads((OUT/"latency_metrics.json").read_text()) if (OUT/"latency_metrics.json").exists() else {}
    parity=json.loads((OUT/"policy_parity_validation.json").read_text()) if (OUT/"policy_parity_validation.json").exists() else {}
    if status.get("state")=="complete" and parity.get("status")=="passed" and summary:
        displayed_state="experiment complete; publication recorded in RUN_STATUS.json"
    elif parity.get("status")=="passed" and summary:
        displayed_state="evaluation complete; GitHub publication pending"
    else:
        displayed_state=status.get("state","unknown")
    displayed_stage=("report and validation artifacts complete"
                     if parity.get("status")=="passed" and summary else status.get("stage","unknown"))
    def fmt(v):return "not available" if v is None else f"{float(v):.4f}"
    split_rows=[]
    for key,v in summary.get("splits",{}).items():
        split_rows.append(f"| {key} | {v.get('images')} | {fmt(v.get('role_best_overlap_image_macro'))} | {fmt(v.get('fg_ari_roles_proxy_image_macro'))} |")
    last=hist[-1] if hist else {}
    best_epoch=summary.get("selected_epoch",status.get("best_epoch"))
    report=f'''# OpenVLA DINOv2 Object-Centric Slot Attention — Stage 1

## Status

- Pipeline state: **{displayed_state}**; stage: `{displayed_stage}`.
- Completed training epochs: **{len(hist)}**; selected development epoch: **{best_epoch}**.
- Checkpoint SHA-256: `{summary.get('checkpoint_sha256','pending')}`.
- This is object discovery only. No language projection, foreground classifier, end-effector detector, policy change, KV selection, or KV-cache code was trained or modified.

## Method

The student reuses OpenVLA DINOv2's exact raw 261-token sequence after block index 22. A trainable copy of block index 23 produces the student patch features. A frozen copy of the original OpenVLA block index 23 plus the original final LayerNorm produces the teacher target. The student then uses eight learned 256-dimensional slots, three Slot Attention iterations, and a 16×16 spatial-broadcast MLP decoder. Per-patch decoder masks are softmax-normalized across slots; their weighted feature predictions reconstruct the teacher features. The only training loss is feature MSE. The decoder's inference mask-only path skips feature reconstruction and is checked for mask equivalence.

This adapts the DINOSAUR feature-reconstruction bottleneck. It is **not an exact FT-DINOSAUR reproduction**: only DINO features are reconstructed, blocks 1–23 are frozen, only block 24 is specialized, and the input remains 224×224. The original Oat-VLA/FT-DINOSAUR setup also reconstructs fused DINOv2/SigLIP representations and uses a different multi-stage tuning schedule.

## Dataset and split integrity

- Training target: **{dataset.get('bridge_selected_images',0):,} BridgeData V2 images + {dataset.get('libero_training_images',0):,} LIBERO images**.
- Development/evaluation: {dataset.get('development_images',0)} existing LIBERO development frames and {dataset.get('heldout_images',0)} prior demonstration-disjoint held-out frames; the old 90-frame paired benchmark and prior 336-frame holdout demos were excluded from training.
- BridgeData uses the official NVIDIA `BridgeData2_LeRobot_v3` conversion at revision `{dataset.get('sources',{}).get('bridge_revision','unknown')}`, decoded from the single `observation.images.image_0` camera. The deterministic sample contains {dataset.get('bridge_selected_images',0):,} training images from {len(dataset.get('bridge_source_files',[]))} selected video files, spanning {dataset.get('bridge_unique_episodes',0):,} episodes and {dataset.get('bridge_unique_task_strings',0):,} task strings. The {dataset.get('bridge_validation_images',0)}-image Bridge diagnostic is file-disjoint but comes from the upstream training split; it has no segmentation labels and is not an official validation split.
- Local LIBERO coverage is {dataset.get('libero_summary',{}).get('unique_task_identities',0)} task identities across {', '.join(dataset.get('libero_summary',{}).get('suites',[]))} and {dataset.get('libero_summary',{}).get('unique_train_demos',0)} training demonstrations; this is not the complete 90-task LIBERO data collection.
- LIBERO label channels are simulator-derived query/role unions at 16×16, not instance-ID segmentations. Therefore the reported `role/query best overlap` and `FG-ARI proxy` measure correspondence to those available role masks; they are not official instance-level mBO or FG-ARI.
- No ground-truth object masks are available for BridgeData in this run. Bridge results are reconstruction and qualitative slot diagnostics only.

See `bridge_dataset_manifest.json` and `libero_dataset_manifest.json` for trajectory/demo IDs, source hashes and split assignment. Large feature caches and checkpoints remain local and are not included in Git.

## Training

| Completed epochs | Last train MSE | Last dev MSE | Best selected epoch | Best dev role/query overlap | Best dev FG-ARI proxy |
|---:|---:|---:|---:|---:|---:|
| {len(hist)} | {fmt(last.get('train_reconstruction_mse'))} | {fmt(last.get('dev_reconstruction_mse'))} | {best_epoch} | {fmt(summary.get('development_selection_value'))} | {fmt(summary.get('splits',{}).get('development',{}).get('fg_ari_roles_proxy_image_macro'))} |

Effective batch size is 64 with physical batch {smoke.get('physical_batch_size','pending')} and accumulation {smoke.get('gradient_accumulation_steps','pending')}. Optimizer: AdamW, block24 LR 1e-5, Slot Attention/decoder LR 4e-4, weight decay 0.01, 5% warmup, cosine decay, gradient clipping 1.0. Every epoch is expected to consume all 24,000 training images exactly once (16,000 BridgeData, 8,000 LIBERO). Development selection uses mean per-image best soft overlap of any slot against present role/query masks, with 0.001 improvement tolerance; oracle-assisted subset metrics are diagnostic and never feed the training loss.

## Object-mask and oracle-subset results

| Split | Images | Mean per-image best role/query overlap | Mean role FG-ARI proxy |
|---|---:|---:|---:|
{chr(10).join(split_rows) if split_rows else '| Pending | — | — | — |'}

Oracle slot selection enumerates all 256 subsets of eight hard slot-ownership labels independently per image, then reports background coverage under foreground-recall constraints of 95%, 98%, and 99%. This uses ground truth per image and is an upper-bound diagnostic, not a deployable model. See `oracle_slot_selection_metrics.json` for both per-image-macro and pooled fractional-patch confusion metrics. It must not be compared as if it were a learned text-conditioned selector.

Per-role overlap tables and visual panels are linked below. `fg_ari_roles_proxy` uses role/query unions as semantic regions; overlapping patches are excluded. Slot utilization, assignment entropy and pairwise soft-mask overlap provide collapse/redundancy diagnostics.

## Reliability, policy preservation, and runtime

- CUDA smoke test: `{smoke.get('status','pending')}`, physical batch {smoke.get('physical_batch_size','n/a')}, effective batch 64, peak allocated {smoke.get('cuda_peak_allocated_bytes','n/a')} bytes.
- Feature cache: `{feature.get('status','pending')}`; block23 `[B,261,1024]`, teacher `[B,256,1024]`, disk FP16, exact sample continuation parity is recorded in `feature_cache_validation.json`.
- Policy parity: `{parity.get('status','pending')}`. The standard OpenVLA forward files and parameters are unchanged; the policy's block-23 output remains the exact original cached feature sequence. The adapted block is saved separately and is not installed into the action pathway.
- Object-mask sidecar latency: see `latency_metrics.json`; these are incremental timings for the adapted DINO block, Slot Attention, mask decoder, and full mask-only sidecar, not total OpenVLA inference time.
- OpenVLA action output is not part of this object-discovery training objective. Any parity claim is limited to the explicit policy-path validation recorded in `policy_parity_validation.json`.

## Figures

- [Feature reconstruction training curves](figures/reconstruction_loss.png)
- [Development object-mask diagnostics](figures/development_object_mask_metrics.png)
- [Oracle subset development coverage](figures/oracle_slot_coverage_development.png)
- [LIBERO development gallery](figures/development/)
- [LIBERO held-out gallery](figures/heldout/)
- [BridgeData held-out qualitative gallery](figures/bridge_heldout/)

## Interpretation

The result can support a subsequent experiment only if object masks are coherent and development/held-out behavior is stable. Low reconstruction error alone is not evidence of object discovery. Role-union overlap is an imperfect proxy and does not establish instance segmentation or language grounding. The per-image oracle subset is intentionally optimistic and gives access to labels unavailable at deployment. No conclusion about task-relative foreground/background classification, selective KV reuse, action success, or inference acceleration follows from this phase.

## Reproduction

The resumable worker runs from the restart-policy-protected existing Docker container as a detached `docker exec -d` process; this container does not have tmux installed. A host-side supervisor waits for terminal status and performs authenticated Git publication without mounting SSH keys into Docker. Inspect `RUN_STATUS.json`, `logs/pipeline.log`, and `logs/host_publish_supervisor.log`. To resume after failure, use the same `pipeline.sh` command; downloaded official shards, completed data manifests, FP16 feature caches, done flags, and epoch checkpoints are reused or resumed.
'''
    (OUT/"EXPERIMENT_REPORT.md").write_text(report)
    readme='''# Stage 1 object-centric Slot Attention\n\nSee [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) for protocol, results, limitations and visual examples.\n\nThe experiment trains only a DINOv2 block-24 copy, Slot Attention, and feature/mask reconstruction decoder. It does not alter OpenVLA policy inference or train any language or KV-cache component.\n'''
    (OUT/"README.md").write_text(readme)
    atomic_json(OUT/"summary.json",summary)


if __name__=="__main__":make_report()
