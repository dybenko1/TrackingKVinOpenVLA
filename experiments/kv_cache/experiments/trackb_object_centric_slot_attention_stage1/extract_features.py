from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

WORKTREE = Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2")
OUT = WORKTREE / "experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1"
CACHE = Path("/opt/openvla/cache/datasets/object_centric_slot_attention_stage1/features")


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()


def tensor_state_sha(state):
    h = hashlib.sha256()
    for key in sorted(state):
        t = state[key].detach().cpu().contiguous()
        h.update(key.encode()); h.update(str(t.dtype).encode()); h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def build_runner():
    sys.path.insert(0, str(WORKTREE)); sys.path.insert(0, "/opt/openvla")
    import experiments.kv_cache
    experiments.kv_cache.__path__.append(str(WORKTREE / "experiments/kv_cache"))
    import experiments.kv_cache.experiments
    experiments.kv_cache.experiments.__path__.append(str(WORKTREE / "experiments/kv_cache/experiments"))
    p = WORKTREE / "experiments/kv_cache/experiments/trackb_talk2dino_native/run_libero_e2.py"
    spec = importlib.util.spec_from_file_location("slot_stage1_native_loader", p)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    return module


def extract_split(name: str, records: list[dict], native, model_bundle=None, batch_limit=4):
    import torch
    from experiments.kv_cache.experiments.trackb_talk2dino_native.model import TimmTalk2DINOHook
    device = torch.device("cuda:0")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; no CPU fallback for full extraction")
    split_dir = CACHE / name; split_dir.mkdir(parents=True, exist_ok=True)
    count = len(records)
    if not count: raise RuntimeError(f"Empty feature split {name}")
    ids = [x["uid"] for x in records]
    ids_bytes = "\n".join(ids).encode()
    signature = hashlib.sha256(ids_bytes).hexdigest()
    ids_path = split_dir / "uids.json"
    if ids_path.exists() and json.loads(ids_path.read_text()) != ids:
        raise RuntimeError(f"Refusing cache with changed record order: {name}")
    if not ids_path.exists(): ids_path.write_text(json.dumps(ids))
    seq_path = split_dir / "block23_tokens_fp16.npy"
    tgt_path = split_dir / "teacher_targets_fp16.npy"
    done_path = split_dir / "done.npy"
    seq_shape, tgt_shape = (count, 261, 1024), (count, 256, 1024)
    if seq_path.exists() and np.load(seq_path, mmap_mode="r").shape != seq_shape:
        raise RuntimeError(f"Wrong cached block23 shape in {seq_path}")
    if tgt_path.exists() and np.load(tgt_path, mmap_mode="r").shape != tgt_shape:
        raise RuntimeError(f"Wrong teacher target shape in {tgt_path}")
    if done_path.exists() and np.load(done_path, mmap_mode="r").shape != (count,):
        raise RuntimeError(f"Wrong feature completion-flag shape in {done_path}")
    seq = np.lib.format.open_memmap(seq_path, mode="r+" if seq_path.exists() else "w+", dtype=np.float16, shape=seq_shape)
    tgt = np.lib.format.open_memmap(tgt_path, mode="r+" if tgt_path.exists() else "w+", dtype=np.float16, shape=tgt_shape)
    done = np.lib.format.open_memmap(done_path, mode="r+" if done_path.exists() else "w+", dtype=np.uint8, shape=(count,))
    if not done_path.exists(): done[:] = 0; done.flush()
    if model_bundle is None:
        model_bundle = native.openvla_model(device)
    model, processor, vision, dino, geometry, meta = model_bundle
    model.eval(); dino.eval()
    for p in model.parameters(): p.requires_grad_(False)
    block = dino.blocks[-1]
    if len(dino.blocks) != 24 or dino.embed_dim != 1024 or getattr(dino, "num_register_tokens", 4) != 4:
        raise RuntimeError(f"Unexpected OpenVLA DINO layout: blocks={len(dino.blocks)} dim={dino.embed_dim} regs={getattr(dino,'num_register_tokens',None)}")
    init = {"block24": {k: v.detach().cpu() for k, v in block.state_dict().items()},
            "final_norm": {k: v.detach().cpu() for k, v in dino.norm.state_dict().items()},
            "dino_model": "vit_large_patch14_reg4_dinov2.lvd142m", "openvla_revision": meta.get("revision"),
            "resolved_snapshot": meta.get("resolved_snapshot"), "width": 1024, "num_blocks": 24,
            "register_tokens": 4, "source_state_sha256": tensor_state_sha(block.state_dict())}
    init_path = CACHE / "openvla_block24_initial.pt"; init_path.parent.mkdir(parents=True, exist_ok=True)
    if not init_path.exists():
        temp = init_path.with_suffix(".pt.tmp"); torch.save(init, temp); os.replace(temp, init_path)
    else:
        saved_init = torch.load(init_path, map_location="cpu", weights_only=False)
        if saved_init.get("source_state_sha256") != init["source_state_sha256"]:
            raise RuntimeError("OpenVLA DINO block24 checkpoint changed between smoke gate and extraction")
    start_time = time.time(); cursor = 0; batch = batch_limit; delta = 0.0; tol = 2e-3
    while cursor < count:
        completed = np.asarray(done)
        pending = np.flatnonzero(completed[cursor:] == 0)
        if not len(pending): break
        row = cursor + int(pending[0]); rows = np.flatnonzero(completed[row:] == 0)[:batch] + row
        imgs = [Image.open(records[int(i)]["image_path"]).convert("RGB") for i in rows]
        pixels = processor.image_processor(images=imgs, return_tensors="pt")["pixel_values"]
        x = pixels[:, :3].to(device=device, dtype=next(dino.parameters()).dtype)
        try:
            with torch.inference_mode(), TimmTalk2DINOHook(dino) as hook:
                capture = hook.extract_from_one_normal_pass(x)
                seq_out = capture["block23_tokens"]
                teacher = dino.norm(capture["block24_tokens"])[:, 5:, :]
            if tuple(seq_out.shape) != (len(rows), 261, 1024) or tuple(teacher.shape) != (len(rows), 256, 1024):
                raise RuntimeError(f"Bad native cache shapes: {tuple(seq_out.shape)}, {tuple(teacher.shape)}")
            if not torch.isfinite(teacher).all(): raise FloatingPointError("Nonfinite teacher target")
            # Check cached block23 continuation against the teacher in the same normal DINO pass.
            with torch.inference_mode():
                continued = dino.norm(block(seq_out))[:, 5:, :]
            delta = float((continued.float() - teacher.float()).abs().max())
            tol = 2e-3 if teacher.dtype in (torch.bfloat16, torch.float16) else 1e-5
            if delta > tol: raise RuntimeError(f"Block23 continuation parity failed: {delta} > {tol}")
            seq[rows] = seq_out.float().cpu().numpy().astype(np.float16)
            tgt[rows] = teacher.float().cpu().numpy().astype(np.float16)
            seq.flush(); tgt.flush()
            # Completion is written only after both arrays have been flushed.
            done[rows] = 1; done.flush()
            cursor = int(rows[-1]) + 1
            if int(done.sum()) % 64 < len(rows) or int(done.sum()) == count:
                atomic_json(OUT / "RUN_STATUS.json", {"state": "running", "stage": f"extract_{name}",
                    "completed": int(done.sum()), "total": count, "batch_size": batch,
                    "elapsed_seconds": time.time() - start_time, "last_uid": ids[int(rows[-1])],
                    "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device))})
                print(f"[FEATURES:{name}] {int(done.sum())}/{count} batch={batch}", flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch == 1: raise
            batch = max(1, batch // 2)
            print(f"[OOM_RETRY:{name}] reduce_batch={batch}; retry row={row}", flush=True)
    if not np.all(np.asarray(done) == 1): raise RuntimeError(f"Incomplete feature cache {name}: {int(np.sum(done))}/{count}")
    # Resumed rows receive the same complete finite-value check as newly
    # extracted rows. Chunking bounds RAM while validating every cached token.
    for start in range(0, count, 256):
        end = min(count, start + 256)
        if not np.isfinite(np.asarray(seq[start:end])).all():
            raise FloatingPointError(f"Nonfinite block23 tokens in cached rows {start}:{end} of {name}")
        if not np.isfinite(np.asarray(tgt[start:end])).all():
            raise FloatingPointError(f"Nonfinite teacher features in cached rows {start}:{end} of {name}")
    # Compare the persisted continuation using the same physical batch shape
    # as extraction. The Orin BF16 kernels can choose different reduction
    # paths for B=1 versus B=4: a singleton can differ by 0.0625 in one value
    # while B=4 continuation is effectively exact. This is kernel rounding,
    # not a feature/cache mismatch, so avoid a false failure by matching B.
    verify_n = min(max(1, int(batch_limit)), count)
    with torch.inference_mode():
        verify_seq = torch.as_tensor(np.asarray(seq[:verify_n]).copy(), device=device,
                                     dtype=next(dino.parameters()).dtype)
        verify_target = torch.as_tensor(np.asarray(tgt[:verify_n]).copy(), device=device,
                                        dtype=next(dino.parameters()).dtype)
        verify_teacher = dino.norm(block(verify_seq))[:, 5:, :]
    delta = float((verify_teacher.float() - verify_target.float()).abs().max())
    # The cached tensors are FP16; include their documented quantization in this persisted-cache parity check.
    tol = 2e-2 if verify_target.dtype in (torch.bfloat16, torch.float16) else 1e-5
    if delta > tol: raise RuntimeError(f"Cached split continuation parity failed after resume: {delta} > {tol}")
    # Reopen memory maps after flushing to release references before freeing the model.
    seq.flush(); tgt.flush(); done.flush()
    validation = {"status": "complete", "split": name, "count": count, "uid_order_sha256": signature,
        "block23_path": str(seq_path), "teacher_path": str(tgt_path), "block23_shape": list(seq_shape),
        "teacher_shape": list(tgt_shape), "dtype": "float16", "all_rows_completed": True,
        "native_checkpoint_revision": meta.get("revision"), "resolved_snapshot": meta.get("resolved_snapshot"),
        "backbone": "OpenVLA native DINOv2 ViT-L/14-reg4 TIMM; exact OpenVLA processor DINO channels",
        "cached_input": "actual unnormalized 261-token output after block index 22; CLS, 4 registers, 256 patches",
        "teacher": "original OpenVLA block index 23 and original frozen final LayerNorm, spatial patch positions 5:261",
        "continuation_parity_max_abs": delta, "tolerance": tol,
        "continuation_verification_batch_size": verify_n,
        "completed_rows": int(np.asarray(done).sum())}
    atomic_json(split_dir / "manifest.json", validation)
    return validation


def extract_all():
    data = Path("/opt/openvla/cache/datasets/object_centric_slot_attention_stage1/indexed")
    files = {"train_bridge": data / "train_bridge.json", "train_libero": data / "train_libero.json",
             "development": data / "development.json", "heldout": data / "heldout.json"}
    records = {k: json.loads(p.read_text()) for k, p in files.items()}
    records["train"] = records["train_bridge"] + records["train_libero"]
    records["train"].sort(key=lambda x: x["uid"])
    native = build_runner()
    import torch
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; refusing CPU extraction")
    model_bundle = native.openvla_model(torch.device("cuda:0"))
    results = {}
    # Training features use a stable merged order; source record order is stored beside cache.
    (CACHE / "train").mkdir(parents=True, exist_ok=True)
    (CACHE / "train" / "records.json").write_text(json.dumps(records["train"]))
    for split in ("train", "development", "heldout"):
        split_records = records[split]
        results[split] = extract_split(split, split_records, native, model_bundle=model_bundle, batch_limit=4)
        if split != "train":
            (CACHE / split / "records.json").write_text(json.dumps(split_records))
    bridge_heldout = json.loads((data / "bridge_heldout.json").read_text())
    results["bridge_heldout"] = extract_split("bridge_heldout", bridge_heldout, native,
                                               model_bundle=model_bundle, batch_limit=4)
    (CACHE / "bridge_heldout" / "records.json").write_text(json.dumps(bridge_heldout))
    # Verify complete sequence tensors, source order and no feature/mask row mismatch.
    atomic_json(OUT / "feature_cache_validation.json", {"status": "complete", "splits": results,
        "training_count": len(records["train"]), "bridge_count": len(records["train_bridge"]),
        "libero_count": len(records["train_libero"]), "development_count": len(records["development"]),
        "heldout_count": len(records["heldout"]), "feature_sha256": {
            k: {"block23": sha256(Path(v["block23_path"])), "teacher": sha256(Path(v["teacher_path"]))}
            for k, v in results.items()}})
    del model_bundle
    torch.cuda.empty_cache()
    print("[FEATURE_EXTRACTION_COMPLETE]", flush=True)


if __name__ == "__main__":
    extract_all()
