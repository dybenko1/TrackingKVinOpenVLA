"""One-image native OpenVLA/DINO continuation and bounded train smoke gate."""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

WORKTREE = Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2")
OUT = WORKTREE / "experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1"
CACHE = Path("/opt/openvla/cache/datasets/object_centric_slot_attention_stage1")
INIT = CACHE / "openvla_block24_initial.pt"


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temp, path)


def state_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(tensor.dtype).encode()); h.update(tensor.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def native_loader():
    sys.path.insert(0, str(WORKTREE)); sys.path.insert(0, "/opt/openvla")
    import experiments.kv_cache
    experiments.kv_cache.__path__.append(str(WORKTREE / "experiments/kv_cache"))
    import experiments.kv_cache.experiments
    experiments.kv_cache.experiments.__path__.append(str(WORKTREE / "experiments/kv_cache/experiments"))
    path = WORKTREE / "experiments/kv_cache/experiments/trackb_talk2dino_native/run_libero_e2.py"
    spec = importlib.util.spec_from_file_location("slot_stage1_smoke_native", path)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    return module


def run():
    if not torch.cuda.is_available():
        raise RuntimeError("Pre-extraction smoke requires the existing CUDA runtime")
    CACHE.mkdir(parents=True, exist_ok=True); (CACHE / "checkpoints").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    old_manifest = json.loads((OUT.parent / "trackb_talk2dino_openvla_adaptation/dataset_manifest.json").read_text())
    dev_item = next(item for task in old_manifest["tasks"] for item in task["splits"]["development"])
    with np.load(dev_item["cache"], allow_pickle=False) as z:
        rgb = np.asarray(z["rgb"][0], dtype=np.uint8)
    image = Image.fromarray(rgb).convert("RGB")

    native = native_loader()
    device = torch.device("cuda:0")
    model_bundle = native.openvla_model(device)
    model, processor, vision, dino, geometry, metadata = model_bundle
    model.eval(); dino.eval()
    if len(dino.blocks) != 24 or dino.embed_dim != 1024 or getattr(dino, "num_register_tokens", 4) != 4:
        raise RuntimeError("Loaded DINO architecture differs from the specified OpenVLA ViT-L/14-reg4")
    pixels = processor.image_processor(images=[image], return_tensors="pt")["pixel_values"]
    pixels = pixels[:, :3].to(device=device, dtype=next(dino.parameters()).dtype)
    from experiments.kv_cache.experiments.trackb_talk2dino_native.model import TimmTalk2DINOHook
    with torch.inference_mode():
        with TimmTalk2DINOHook(dino) as hook:
            capture = hook.extract_from_one_normal_pass(pixels)
            seq = capture["block23_tokens"]
            target = capture["final_patch_features"]
            normal_pass_calls = list(hook.block_calls)
            normal_module_calls = hook.module_calls
        # The parity check is a separate, explicit block continuation. Keep it
        # outside the passive-hook context so its call is not confused with
        # normal OpenVLA execution.
        continued = dino.norm(dino.blocks[-1](seq))[:, 5:, :]
    delta = float((continued.float() - target.float()).abs().max())
    if tuple(seq.shape) != (1, 261, 1024) or tuple(target.shape) != (1, 256, 1024):
        raise RuntimeError(f"Native one-pass shapes unexpected: sequence={tuple(seq.shape)}, target={tuple(target.shape)}")
    if normal_module_calls != 1 or normal_pass_calls != [1] * 24:
        raise RuntimeError(f"DINO pass count mismatch: module={normal_module_calls}, blocks={normal_pass_calls}")
    tolerance = 2e-3 if target.dtype in (torch.float16, torch.bfloat16) else 1e-5
    if delta > tolerance:
        raise RuntimeError(f"Block23 continuation parity failed: max_abs={delta}, tolerance={tolerance}")

    block_state = {k: v.detach().cpu() for k, v in dino.blocks[-1].state_dict().items()}
    norm_state = {k: v.detach().cpu() for k, v in dino.norm.state_dict().items()}
    digest = state_hash(block_state)
    if INIT.exists():
        saved = torch.load(INIT, map_location="cpu", weights_only=False)
        if saved.get("source_state_sha256") != digest:
            raise RuntimeError("Cached initial DINO block differs from currently resolved OpenVLA checkpoint")
    else:
        payload = {"block24": block_state, "final_norm": norm_state,
                   "dino_model": "vit_large_patch14_reg4_dinov2.lvd142m",
                   "openvla_revision": metadata.get("resolved_revision"),
                   "resolved_snapshot": metadata.get("resolved_snapshot"), "width": 1024,
                   "num_blocks": 24, "register_tokens": 4, "source_state_sha256": digest}
        temp = INIT.with_suffix(".pt.tmp"); torch.save(payload, temp); os.replace(temp, INIT)

    preflight_result = {"status": "native_dino_passed", "checkpoint_revision": metadata.get("resolved_revision"),
        "resolved_snapshot": metadata.get("resolved_snapshot"), "block24_state_sha256": digest,
        "input_shape": list(pixels.shape), "block23_sequence_shape": list(seq.shape),
        "teacher_target_shape": list(target.shape), "sequence_dtype": str(seq.dtype),
        "target_dtype": str(target.dtype), "normal_dino_module_calls": normal_module_calls,
        "calls_per_transformer_block": normal_pass_calls, "block23_to_teacher_max_abs": delta,
        "continuation_tolerance": tolerance, "policy_output_untouched": True}
    # Copy only one bounded sample to host memory; release the full VLA before the trainable smoke.
    seq_np = seq.detach().float().cpu().numpy().astype(np.float16)
    target_np = target.detach().float().cpu().numpy().astype(np.float16)
    del model_bundle, model, processor, vision, dino, pixels, capture, seq, target, continued, hook
    gc.collect(); torch.cuda.empty_cache()

    sys.path.insert(0, str(WORKTREE))
    from experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.train import (
        make_model, optimizer_for, smoke_test,
    )
    student = make_model(torch.device("cuda:0")); optimizer = optimizer_for(student)
    physical = smoke_test(student, optimizer, seq_np, target_np, torch.device("cuda:0"))
    validation_path = OUT / "smoke_validation.json"
    train_result = json.loads(validation_path.read_text())
    result = {**train_result, "native_dino": preflight_result,
        "pre_extraction_gate": "passed", "source_sample": dev_item["cache"],
        "init_checkpoint_path": str(INIT), "init_checkpoint_sha256": hashlib.sha256(INIT.read_bytes()).hexdigest(),
        "train_smoke_physical_batch_size": physical,
        "training_masks_or_language_used": False}
    atomic_json(validation_path, result)
    print("[PREEXTRACTION_SMOKE_PASS] " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    run()
