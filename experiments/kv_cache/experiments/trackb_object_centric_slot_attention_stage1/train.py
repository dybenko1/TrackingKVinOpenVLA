from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.metrics import evaluate_image_masks
from experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.model import ObjectCentricStudent, reconstruction_loss

WORKTREE = Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2")
OUT = WORKTREE / "experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1"
CACHE = Path("/opt/openvla/cache/datasets/object_centric_slot_attention_stage1")
FEAT = CACHE / "features"
INIT = CACHE / "openvla_block24_initial.pt"
CKPT = CACHE / "checkpoints"


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def atomic_torch(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    with tmp.open("rb") as f: os.fsync(f.fileno())
    os.replace(tmp, path)


def append_csv(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(path.open(newline=""))) if path.exists() else []
    key = str(row.get("epoch"))
    rows = [old for old in rows if str(old.get("epoch")) != key]
    rows.append({k: str(v) for k, v in row.items()})
    rows.sort(key=lambda item: int(item.get("epoch", 0)))
    temp = path.with_suffix(path.suffix + ".tmp")
    fields = list(row)
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
        f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def build_block_and_norm():
    import timm
    base = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=False)
    block = base.blocks[-1]
    norm = base.norm
    return block, norm


def make_model(device):
    state = torch.load(INIT, map_location="cpu", weights_only=False)
    block, norm = build_block_and_norm()
    # OpenVLA's cached block was serialized with the legacy TIMM LayerScale
    # parameter name `scale_factor`; the installed TIMM 0.9.16 class uses
    # `gamma`. They occupy the same LayerScale multiplication sites. Rename
    # keys only; tensor values and dtype payloads remain unchanged.
    block_state = {}
    for key, value in state["block24"].items():
        if key.endswith(".scale_factor"):
            key = key[:-len("scale_factor")] + "gamma"
        block_state[key] = value
    expected, found = set(block.state_dict()), set(block_state)
    if expected != found:
        raise RuntimeError(f"DINO block24 state schema mismatch after LayerScale key mapping: missing={sorted(expected-found)}, unexpected={sorted(found-expected)}")
    block.load_state_dict(block_state, strict=True)
    loaded_state = block.state_dict()
    mismatched = [key for key, value in block_state.items()
                  if not torch.equal(loaded_state[key].detach().cpu().float(), value.detach().cpu().float())]
    if mismatched:
        raise RuntimeError(f"DINO block24 initialization values changed during schema mapping: {mismatched[:8]}")
    norm.load_state_dict(state["final_norm"], strict=True)
    block = block.float()
    norm = norm.float()
    del state
    model = ObjectCentricStudent(block, norm).to(device)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("block24.") or name.startswith("slots.") or name.startswith("decoder."))
    # LayerNorm copied into the module is frozen, and the only optimizer parameters are allowed components.
    if any(p.requires_grad for p in model.final_norm.parameters()):
        raise RuntimeError("Final LayerNorm must remain frozen")
    return model


def optimizer_for(model):
    return torch.optim.AdamW([
        {"params": list(model.block24.parameters()), "lr": 1e-5, "name": "block24"},
        {"params": list(model.slots.parameters()), "lr": 4e-4, "name": "slot_attention"},
        {"params": list(model.decoder.parameters()), "lr": 4e-4, "name": "decoder"},
    ], weight_decay=0.01)


def schedule_lr(optimizer, step, total_steps):
    warmup = max(1, int(total_steps * 0.05))
    if step < warmup: scale = (step + 1) / warmup
    else:
        progress = min(1., (step - warmup) / max(1, total_steps - warmup))
        scale = 0.5 * (1 + math.cos(math.pi * progress))
    bases = {"block24": 1e-5, "slot_attention": 4e-4, "decoder": 4e-4}
    for group in optimizer.param_groups: group["lr"] = bases[group["name"]] * scale


def smoke_test(model, optimizer, seq_mem, tgt_mem, device):
    torch.cuda.reset_peak_memory_stats(device)
    chosen = None
    for b in (16, 8, 4, 2, 1):
        try:
            model.zero_grad(set_to_none=True)
            seq_np=np.asarray(seq_mem[:min(b,len(seq_mem))])
            tgt_np=np.asarray(tgt_mem[:min(b,len(tgt_mem))])
            if len(seq_np)<b:
                seq_np=np.repeat(seq_np[:1],b,axis=0);tgt_np=np.repeat(tgt_np[:1],b,axis=0)
            x = torch.as_tensor(seq_np, device=device, dtype=torch.float32)
            y = torch.as_tensor(tgt_np, device=device, dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16): out = model(x)
            loss = reconstruction_loss(out, y)
            if not torch.isfinite(loss): raise FloatingPointError("smoke loss nonfinite")
            loss.backward()
            allowed = ("block24.", "slots.", "decoder.")
            bad = [n for n,p in model.named_parameters() if p.grad is not None and not n.startswith(allowed)]
            absent = [n for n,p in model.named_parameters() if n.startswith(allowed) and p.grad is None]
            if bad or absent: raise RuntimeError(f"Gradient authorization mismatch: bad={bad}, absent={absent[:8]}")
            grad_norm = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0))
            # Check atomic checkpoint recovery and exact state restoration on the bounded sample.
            tmp = CKPT / "smoke_recovery.pt"
            state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
            atomic_torch(tmp, {"model": state, "epoch": 0, "optimizer": optimizer.state_dict()})
            before = out["masks"].detach().cpu()
            model.load_state_dict(torch.load(tmp, map_location=device, weights_only=False)["model"], strict=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): after = model(x)["masks"].detach().cpu()
            delta = float((before - after).abs().max())
            tmp.unlink(missing_ok=True)
            if delta > 1e-6: raise RuntimeError(f"Checkpoint recovery changed masks by {delta}")
            chosen = {"physical_batch_size": b, "effective_batch_size": 64,
                      "gradient_accumulation_steps": math.ceil(64/b), "smoke_loss": float(loss),
                      "gradient_norm_preclip": grad_norm, "checkpoint_recovery_mask_delta": delta,
                      "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                      "mixed_precision": "BF16 autocast; FP32 trainable parameters/optimizer/loss"}
            model.zero_grad(set_to_none=True); optimizer.zero_grad(set_to_none=True)
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); model.zero_grad(set_to_none=True); optimizer.zero_grad(set_to_none=True)
            print(f"[SMOKE_OOM] physical batch {b}; retry smaller", flush=True)
    if chosen is None: raise RuntimeError("Could not fit a single-image block24+Slot Attention smoke test")
    smoke_path = OUT / "smoke_validation.json"
    previous = json.loads(smoke_path.read_text()) if smoke_path.exists() else {}
    atomic_json(smoke_path, {**previous, "status": "passed", **chosen,
        "input_shape": [chosen["physical_batch_size"], 261, 1024], "student_output": "8 decoder masks on 16x16",
        "trainable": ["DINO block24", "Slot Attention", "spatial broadcast decoder"],
        "frozen": ["final LayerNorm", "DINO blocks1-23", "policy projector/LLM/SigLIP"]})
    return chosen["physical_batch_size"]


def _read_labels(split):
    records = json.loads((FEAT / split / "records.json").read_text())
    gt = [np.asarray(x["gt_roles"], np.float32) for x in records]
    rel = np.stack([np.asarray(x["relevant"], np.float32) for x in records])
    valid = np.stack([np.asarray(x["valid"], np.float32) for x in records])
    return records, gt, rel, valid


@torch.no_grad()
def validate(model, split="development", batch_size=8):
    model.eval(); device = next(model.parameters()).device
    folder = FEAT / split
    seq = np.load(folder / "block23_tokens_fp16.npy", mmap_mode="r")
    target = np.load(folder / "teacher_targets_fp16.npy", mmap_mode="r")
    records, gt, relevant, valid = _read_labels(split)
    metrics, masks_saved = [], []
    mse_sum, n = 0., 0
    for start in range(0, len(seq), batch_size):
        end = min(len(seq), start + batch_size)
        x = torch.as_tensor(np.asarray(seq[start:end]), device=device, dtype=torch.float32)
        y = torch.as_tensor(np.asarray(target[start:end]), device=device, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16): out = model(x)
        mse_sum += float(reconstruction_loss(out, y)) * (end-start); n += end-start
        masks = out["masks"].float().cpu().numpy()
        masks_saved.extend(masks.astype(np.float16))
        for i in range(end-start):
            metrics.append(evaluate_image_masks(masks[i], gt[start+i], relevant[start+i], valid[start+i]))
    model.train()
    return {"reconstruction_mse": mse_sum/max(1,n),
            "role_best_overlap_mean": float(np.nanmean([x["role_best_overlap_mean"] for x in metrics])),
            "fg_ari_roles_proxy": float(np.nanmean([x["fg_ari_roles_proxy"] for x in metrics])),
            "object_discovery_recall_iou_0_5":float(np.nanmean([x["object_discovery_recall_iou_0_5"] for x in metrics])),
            "small_role_best_overlap_mean":float(np.nanmean([x["small_role_best_overlap_mean"] for x in metrics])),
            "undersegmented_role_rate_iou_lt_0_1":float(np.nanmean([x["undersegmented_role_rate_iou_lt_0_1"] for x in metrics])),
            "oversegmented_slots_per_role_iou_0_2":float(np.nanmean([x["oversegmented_slots_per_role_iou_0_2"] for x in metrics])),
            "oracle_slot_selection": aggregate_oracle(metrics),
            "metrics": metrics, "masks": np.asarray(masks_saved, np.float16), "records": records}


def aggregate_oracle(metrics):
    result = {}
    for key in ("fg_recall_at_least_0.95", "fg_recall_at_least_0.98", "fg_recall_at_least_0.99"):
        rows = [m["oracle_slot_subset"].get(key) for m in metrics]
        rows = [x for x in rows if x is not None]
        result[key] = {k: float(np.mean([x[k] for x in rows])) for k in ("fg_recall", "bg_coverage", "bg_precision", "bg_iou")} if rows else None
    return result


def save_eval(split, result):
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{split}_slot_outputs.npz"
    temp = out.with_suffix(".npz.tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, masks=result["masks"], uids=np.asarray([x["uid"] for x in result["records"]]))
        f.flush(); os.fsync(f.fileno())
    os.replace(temp, out)
    return out


def train(resume=True):
    device = torch.device("cuda:0")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; refusing CPU training")
    torch.manual_seed(123); torch.cuda.manual_seed_all(123); np.random.seed(123); random.seed(123)
    torch.backends.cuda.matmul.allow_tf32 = True
    train_dir = FEAT / "train"
    train_records = json.loads((train_dir / "records.json").read_text())
    bridge_count = sum(x["source"].startswith("BridgeData") for x in train_records)
    libero_count = len(train_records) - bridge_count
    if (bridge_count, libero_count) != (16000, 8000):
        raise RuntimeError(f"Training data counts differ from frozen target: bridge={bridge_count}, libero={libero_count}")
    seq = np.load(train_dir / "block23_tokens_fp16.npy", mmap_mode="r")
    tgt = np.load(train_dir / "teacher_targets_fp16.npy", mmap_mode="r")
    if seq.shape != (24000,261,1024) or tgt.shape != (24000,256,1024):
        raise RuntimeError(f"Invalid full feature cache shapes {seq.shape}, {tgt.shape}")
    if int(np.load(train_dir / "done.npy", mmap_mode="r").sum()) != 24000: raise RuntimeError("Feature completion flags do not cover every training image")
    model = make_model(device); optimizer = optimizer_for(model)
    physical = smoke_test(model, optimizer, seq, tgt, device)
    total_steps = 100 * 375
    start_epoch = 0; global_step = 0; best = -float("inf"); best_epoch = None; stale = 0
    latest = CKPT / "latest.pt"; CKPT.mkdir(parents=True, exist_ok=True)
    if resume and latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(state["model"], strict=True); optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["completed_epoch"]); global_step = int(state["global_step"])
        best = float(state["best_dev_mbo"]); best_epoch = state.get("best_epoch"); stale = int(state["stale_epochs"])
        random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"]); torch.set_rng_state(state["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])
        print(f"[RESUME] epoch={start_epoch} step={global_step} best={best:.5f}", flush=True)
    hist = OUT / "training_history.csv"; dev_csv = OUT / "development_metrics.csv"
    if start_epoch == 0:
        # Establish the true epoch-zero baseline on development masks before
        # optimizer updates; this is also eligible for best-checkpoint choice.
        model.eval()
        dev0 = validate(model, "development", batch_size=max(1, physical))
        model.train()
        best = dev0["role_best_overlap_mean"]; best_epoch = 0; stale = 0
        append_csv(dev_csv, {"epoch":0,"dev_role_best_overlap_mean":best,
            "dev_fg_ari_roles_proxy":dev0["fg_ari_roles_proxy"],
            "dev_reconstruction_mse":dev0["reconstruction_mse"],
            "oracle_slot_selection":json.dumps(dev0["oracle_slot_selection"],sort_keys=True),
            "dev_object_discovery_recall_iou_0_5":dev0["object_discovery_recall_iou_0_5"],
            "dev_small_role_best_overlap_mean":dev0["small_role_best_overlap_mean"],
            "dev_undersegmented_role_rate":dev0["undersegmented_role_rate_iou_lt_0_1"],
            "dev_oversegmented_slots_per_role":dev0["oversegmented_slots_per_role_iou_0_2"],
            "checkpoint_selected":True,"best_epoch":0})
        save_eval("development", dev0)
        state0 = {"model":{k:v.detach().cpu() for k,v in model.state_dict().items()},
            "optimizer":optimizer.state_dict(),"completed_epoch":0,"global_step":0,
            "best_dev_mbo":best,"best_epoch":0,"stale_epochs":0,"train_reconstruction_mse":None,
            "dev_metrics":{k:dev0[k] for k in ("reconstruction_mse","role_best_overlap_mean","fg_ari_roles_proxy","object_discovery_recall_iou_0_5","small_role_best_overlap_mean","oracle_slot_selection")},
            "python_rng":random.getstate(),"numpy_rng":np.random.get_state(),"torch_rng":torch.get_rng_state(),
            "cuda_rng":torch.cuda.get_rng_state_all(),"config":json.loads((WORKTREE/"experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1/config.json").read_text()),
            "feature_manifests":{k:json.loads((FEAT/k/"manifest.json").read_text()) for k in ("train","development")}}
        atomic_torch(CKPT/"initial_epoch000.pt",state0)
        atomic_torch(CKPT/"best_development.pt",state0)
        np.savez_compressed(OUT/"best_development_masks.npz",masks=dev0["masks"],uids=np.asarray([x["uid"] for x in dev0["records"]]))
        print(f"[EPOCH 000/100] dev_mBO_role_proxy={dev0['role_best_overlap_mean']:.5f}",flush=True)
    for epoch in range(start_epoch, 100):
        if epoch >= 20 and stale >= 10:
            print(f"[EARLY_STOP] epoch={epoch} best_epoch={best_epoch}", flush=True); break
        model.train(); t0 = time.time(); rng = np.random.default_rng(123 + epoch)
        bridge_perm = rng.permutation(16000); libero_perm = rng.permutation(8000)
        bi = li = 0; epoch_loss = 0.; grad_norms=[]; source_coverage=np.zeros(24000,dtype=np.uint8)
        for step in range(375):
            # 250 steps use 43 Bridge / 21 LIBERO, 125 use 42 / 22: exact epoch ratio and coverage.
            nb = 43 if step < 250 else 42; nl = 64 - nb
            rows = np.concatenate((bridge_perm[bi:bi+nb], 16000 + libero_perm[li:li+nl])).astype(np.int64)
            bi += nb; li += nl
            if len(rows) != 64: raise RuntimeError(f"Bad effective batch {len(rows)}")
            source_coverage[rows] += 1
            schedule_lr(optimizer, global_step, total_steps)
            optimizer.zero_grad(set_to_none=True)
            physical_now = physical
            while True:
                try:
                    batch_loss = 0.
                    micro_count = math.ceil(64 / physical_now)
                    for start in range(0,64,physical_now):
                        idx = rows[start:start+physical_now]
                        x = torch.as_tensor(np.asarray(seq[idx]), device=device, dtype=torch.float32)
                        y = torch.as_tensor(np.asarray(tgt[idx]), device=device, dtype=torch.float32)
                        with torch.autocast("cuda", dtype=torch.bfloat16): out = model(x)
                        loss = reconstruction_loss(out,y)
                        if not torch.isfinite(loss): raise FloatingPointError(f"Nonfinite loss at epoch={epoch+1} step={step+1}")
                        (loss / micro_count).backward()
                        batch_loss += float(loss.detach()) * len(idx) / 64
                    break
                except torch.cuda.OutOfMemoryError:
                    optimizer.zero_grad(set_to_none=True); model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                    if physical_now <= 1: raise
                    physical_now = max(1, physical_now // 2)
                    print(f"[TRAIN_OOM_RETRY] epoch={epoch+1} step={step+1} physical={physical_now}", flush=True)
            parameters = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
            gn = float(clip_grad_norm_(parameters, 1.0)); grad_norms.append(gn)
            optimizer.step(); global_step += 1; epoch_loss += batch_loss
            if step % 25 == 0:
                atomic_json(OUT / "RUN_STATUS.json", {"state":"running", "stage":"training", "epoch":epoch+1,
                    "max_epochs":100,"step_in_epoch":step+1,"steps_per_epoch":375,"global_step":global_step,
                    "latest_checkpoint":str(latest),"best_epoch":best_epoch,"best_dev_mbo":best,
                    "bridge_unique_seen":int(source_coverage[:16000].sum()),
                    "libero_unique_seen":int(source_coverage[16000:].sum()),
                    "elapsed_epoch_seconds":time.time()-t0,"cuda_peak_allocated_bytes":int(torch.cuda.max_memory_allocated(device))})
        if bi != 16000 or li != 8000 or not np.all(source_coverage == 1):
            raise RuntimeError("Epoch failed exact coverage invariant for the 24,000 unique training images")
        dev = validate(model, "development", batch_size=max(1, physical))
        score = dev["role_best_overlap_mean"]
        improved = score > best + 0.001
        if improved: best = score; best_epoch = epoch+1; stale=0
        else: stale += 1
        append_csv(hist, {"epoch":epoch+1,"train_reconstruction_mse":epoch_loss/375,
            "dev_reconstruction_mse":dev["reconstruction_mse"],"dev_role_best_overlap_mean":score,
            "dev_fg_ari_roles_proxy":dev["fg_ari_roles_proxy"],
            "dev_object_discovery_recall_iou_0_5":dev["object_discovery_recall_iou_0_5"],
            "dev_small_role_best_overlap_mean":dev["small_role_best_overlap_mean"],
            "dev_undersegmented_role_rate":dev["undersegmented_role_rate_iou_lt_0_1"],
            "mean_gradient_norm_preclip":float(np.mean(grad_norms)),
            "images_processed":int(source_coverage.sum()),"bridge_images":int(source_coverage[:16000].sum()),
            "libero_images":int(source_coverage[16000:].sum()),"epoch_seconds":time.time()-t0,
            "cuda_peak_allocated_bytes":int(torch.cuda.max_memory_allocated(device)),"learning_rate_block24":optimizer.param_groups[0]["lr"]})
        append_csv(dev_csv, {"epoch":epoch+1,"dev_role_best_overlap_mean":score,"dev_fg_ari_roles_proxy":dev["fg_ari_roles_proxy"],
            "dev_reconstruction_mse":dev["reconstruction_mse"],"oracle_slot_selection":json.dumps(dev["oracle_slot_selection"],sort_keys=True),
            "dev_object_discovery_recall_iou_0_5":dev["object_discovery_recall_iou_0_5"],
            "dev_small_role_best_overlap_mean":dev["small_role_best_overlap_mean"],
            "dev_undersegmented_role_rate":dev["undersegmented_role_rate_iou_lt_0_1"],
            "dev_oversegmented_slots_per_role":dev["oversegmented_slots_per_role_iou_0_2"],
            "checkpoint_selected":improved,"best_epoch":best_epoch})
        save_eval("development", dev)
        state = {"model":{k:v.detach().cpu() for k,v in model.state_dict().items()},"optimizer":optimizer.state_dict(),
            "completed_epoch":epoch+1,"global_step":global_step,"best_dev_mbo":best,"best_epoch":best_epoch,"stale_epochs":stale,
            "train_reconstruction_mse":epoch_loss/375,"dev_metrics":{k:dev[k] for k in ("reconstruction_mse","role_best_overlap_mean","fg_ari_roles_proxy","object_discovery_recall_iou_0_5","small_role_best_overlap_mean","oracle_slot_selection")},
            "sampler_seed":123+epoch,"python_rng":random.getstate(),"numpy_rng":np.random.get_state(),"torch_rng":torch.get_rng_state(),
            "cuda_rng":torch.cuda.get_rng_state_all(),"config":json.loads((WORKTREE/"experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1/config.json").read_text()),
            "feature_manifests":{k:json.loads((FEAT/k/"manifest.json").read_text()) for k in ("train","development")}}
        atomic_torch(latest,state)
        if improved:
            atomic_torch(CKPT/"best_development.pt",state)
            np.savez_compressed(OUT/"best_development_masks.npz", masks=dev["masks"], uids=np.asarray([x["uid"] for x in dev["records"]]))
        if (epoch+1)%10 == 0: atomic_torch(CKPT/f"epoch_{epoch+1:03d}.pt",state)
        atomic_json(OUT/"RUN_STATUS.json",{"state":"running","stage":"training","epoch":epoch+1,"max_epochs":100,
            "global_step":global_step,"latest_checkpoint":str(latest),"best_checkpoint":str(CKPT/"best_development.pt"),
            "best_epoch":best_epoch,"best_dev_role_overlap":best,"stale_epochs":stale,
            "train_mse":epoch_loss/375,"dev_mbo_proxy":score,"cuda_peak_allocated_bytes":int(torch.cuda.max_memory_allocated(device)),
            "epoch_seconds":time.time()-t0,"updated_unix":time.time()})
        print(f"[EPOCH {epoch+1:03d}/100] mse={epoch_loss/375:.6f} dev_mBO_role_proxy={score:.5f} best={best:.5f}@{best_epoch} stale={stale}",flush=True)
    if not (CKPT/"best_development.pt").exists():
        raise RuntimeError("No development-selected checkpoint exists")
    if latest.exists():
        temp = CKPT/"final.pt.tmp"; shutil.copy2(latest,temp); os.replace(temp,CKPT/"final.pt")
    print("[TRAINING_STOPPED]",flush=True)


if __name__ == "__main__":
    train(resume=True)
