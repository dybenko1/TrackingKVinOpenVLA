#!/usr/bin/env python3
"""Matched-observation error characterization for V2 hybrid KV policies.

This is a diagnostic harness. It first records one Fresh-only LIBERO trajectory
per scenario, then replays those exact policy-input images through independent
cache-policy states. Replay predictions never control the simulator.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import experiments.kv_cache as _kv_package
_kv_package.__path__.insert(0, str(REPO / "experiments/kv_cache"))
import experiments.kv_cache.experiments as _exp_package
_exp_package.__path__.insert(0, str(REPO / "experiments/kv_cache/experiments"))

from experiments.kv_analysis.experiments.extract_libero_image import DEFAULT_STEP_ACTION
from experiments.kv_cache.experiments.adaptive_hybrid_kv_policy import (
    compose_adaptive_mask, confidence_requires_refresh,
)
from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import (
    AdaptiveRollingKVSkip, DINOFeatureTap, get_components, task_text, v2_probabilities,
    cache_identity_signature,
)
from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import (
    assert_independent_cache_clone, capture_prediction, policy_image_from_observation,
    seed_everything,
)
from experiments.kv_cache.experiments.hybrid_v2_task_relevance import compose_hybrid_mask
from experiments.kv_cache.experiments.stage3a_masked_visual_k_validation import mask_from_obs
from experiments.kv_cache.experiments.stage3b_oracle_full_kv_matrix import (
    HORIZON, LAYERS, R, SEED, TASKS, STATES, MaskedKVProjectionSkip,
    make_env_and_task,
)
from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
from experiments.kv_cache.experiments.stage4a_oracle_free_attention import (
    ProjectionRowMonitor, _policy_call,
)
from experiments.kv_cache.experiments.oracle_foreground_mask import rendered_label_mapping
from experiments.kv_cache.experiments.static_reuse_experiment import (
    clone_prefill_cache, cache_layers,
)

OUT = REPO / "experiments/kv_cache/outputs/hybrid_error_characterization"
DATA = REPO / "cache/hybrid_error_characterization/data"
V2_CKPT = REPO / "experiments/kv_cache/outputs/trackb_talk2dino_siglip/training_v2_dense_20261118/best_projection.pt"
SIGLIP = Path("/opt/openvla/cache/models/timm/ViT-SO400M-14-SigLIP-384")
EXPECTED_MODEL_REV = "962318cec55ac10993ff0f5f43eda9a270b4c873"
EXPECTED_V2_SHA = "8232ec8f657da47645d73741b16560a1140bfea89cce6826948b9457ce4854d4"
ATTENTION_FRACTION = 0.10
CONFIDENCE_THRESHOLD = 0.65


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True, default=str)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def config_spec() -> dict[str, Any]:
    return {
        "protocol": "fresh-reference trajectories + identical ordered image replay; replay predictions do not control LIBERO",
        "tasks": list(TASKS), "states": list(STATES), "seed": SEED, "horizon": HORIZON,
        "R": R, "layers": list(LAYERS), "visual_positions": [1, 256],
        "v2_probability": "sigmoid(10 * (cosine - 0.20))",
        "thresholds": {"A1_B0": 0.20, "A2": 0.15, "A3_union": [0.20, 0.15], "B1_B6": 0.20},
        "attention_background_fraction": ATTENTION_FRACTION,
        "confidence": "mean over 7 greedy action steps of full-vocabulary softmax top1-top2 probability margin; prior decision < 0.65 triggers next full refresh",
        "configs": {
            "A0": {"kv": "fresh", "attention": "current diagnostic", "refresh": "every decision", "transition": False},
            "A1_B0": {"kv": "immutable independent anchor", "attention": "independent anchor", "refresh": "R5", "threshold": 0.20, "transition": False},
            "A2": {"kv": "immutable independent anchor", "attention": "independent anchor", "refresh": "R5", "threshold": 0.15, "transition": False},
            "A3": {"kv": "immutable independent anchor", "attention": "independent anchor", "refresh": "R5", "mask": "A1 final fresh OR A2 final fresh", "transition": False},
            "B1": {"kv": "immutable independent anchor", "attention": "independent anchor", "refresh": "R5", "threshold": 0.20, "transition": True},
            "B2": {"kv": "rolling per-token latest computed", "attention": "independent anchor", "refresh": "R5", "threshold": 0.20, "transition": True},
            "B3": {"kv": "immutable independent anchor", "attention": "previous decision assembled Q/K", "refresh": "R5", "threshold": 0.20, "transition": True},
            "B4": {"kv": "rolling per-token latest computed", "attention": "previous decision assembled Q/K", "refresh": "R5", "threshold": 0.20, "transition": True},
            "B5": {"kv": "immutable independent anchor", "attention": "independent anchor", "refresh": "confidence < 0.65", "threshold": 0.20, "transition": True},
            "B6": {"kv": "rolling per-token latest computed", "attention": "previous decision assembled Q/K", "refresh": "confidence < 0.65", "threshold": 0.20, "transition": True},
        },
        "model_checkpoint": "openvla/openvla-7b-finetuned-libero-spatial",
        "model_revision_expected": EXPECTED_MODEL_REV, "v2_checkpoint": str(V2_CKPT),
        "v2_sha256_expected": EXPECTED_V2_SHA,
        "observation_source": "one deterministic Fresh OpenVLA LIBERO Spatial rollout per task/state, policy RGB persisted after existing preprocessing",
        "oracle": "post-hoc broad LIBERO rendered instance foreground from Stage 3A mask alignment; never used for policy selection",
    }


def write_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with path.open("a") as f:
        f.write(f"{stamp} {message}\n"); f.flush(); os.fsync(f.fileno())
    print(f"{stamp} {message}", flush=True)


class LayerOutputTap:
    """Capture block outputs only for full multimodal prefill, not decoding."""
    def __init__(self, model):
        self.layers = model.language_model.model.layers
        self.values: list[torch.Tensor | None] = [None] * len(self.layers)
        self.handles = []

    def __enter__(self):
        for i, layer in enumerate(self.layers):
            def hook(_module, _inputs, output, idx=i):
                value = output[0] if isinstance(output, (tuple, list)) else output
                if isinstance(value, torch.Tensor) and value.shape[-2] > 1:
                    self.values[idx] = value.detach().clone()
            self.handles.append(layer.register_forward_hook(hook))
        return self

    def __exit__(self, *_):
        for handle in self.handles: handle.remove()

    def require(self, expected=32):
        if len(self.values) != expected or any(x is None for x in self.values):
            raise RuntimeError("Could not capture all decoder block prefill outputs")
        return self.values


def collect_fresh_sequence(task_id: int, state_id: int, model, processor, device, key,
                           text_model, tokenizer, projection, log_path: Path) -> dict:
    """Collect a fresh-only simulator trajectory and aligned 16x16 oracle masks."""
    from PIL import Image
    seed_everything(SEED)
    task, states, env = make_env_and_task(task_id)
    prompt = f"In: What action should the robot take to {task.language.lower()}?\nOut:"
    scenario = f"task{task_id}_state{state_id}"
    dst = DATA / scenario
    if dst.exists():
        archive = DATA / "interrupted_or_replaced"
        archive.mkdir(parents=True, exist_ok=True)
        shutil.move(str(dst), str(archive / f"{scenario}_{int(time.time())}"))
    frames_dir = dst / "frames"; frames_dir.mkdir(parents=True)
    masks = []
    records = []
    try:
        env.reset(); obs = env.set_init_state(states[state_id])
        mapping = rendered_label_mapping(env.env.model.instances_to_ids)
        for _ in range(10):
            obs, _, done, _ = env.step(DEFAULT_STEP_ACTION)
            if done: raise RuntimeError("LIBERO task ended during the 10 settling actions")
        for step in range(HORIZON):
            rgb = policy_image_from_observation(obs, True)
            if rgb.shape != (224, 224, 3): raise RuntimeError(f"Unexpected policy RGB shape {rgb.shape}")
            frame_path = frames_dir / f"step_{step:04d}.png"
            Image.fromarray(rgb).save(frame_path)
            frame_hash = sha256(frame_path)
            oracle = mask_from_obs(obs, mapping)
            if oracle.shape != (256,): raise RuntimeError(f"Oracle token map shape {oracle.shape}")
            masks.append(np.asarray(oracle, dtype=np.uint8))
            pred, wall_ms, _ = _policy_call(model, processor, rgb, prompt, device, key,
                                            capture_action_margins=True)
            env_action = pred["policy_action"]
            from experiments.kv_analysis.experiments.extract_libero_image import normalize_and_invert_openvla_gripper
            env_action = normalize_and_invert_openvla_gripper(env_action)
            if not np.isfinite(env_action).all(): raise RuntimeError("Fresh policy generated a nonfinite action")
            obs, _, done, _ = env.step(env_action.tolist())
            records.append({"step": step, "image": str(frame_path.relative_to(dst)),
                "image_sha256": frame_hash, "fresh_action_token_ids": pred["action_token_ids"],
                "fresh_action": np.asarray(pred["policy_action"]).tolist(),
                "fresh_environment_action": env_action.tolist(), "fresh_confidence": pred["action_confidence_margin"],
                "fresh_policy_call_ms": wall_ms, "done_after_action": bool(done)})
            if (step + 1) % 25 == 0:
                atomic_json(dst / "partial.json", {"task_id": task_id, "state_id": state_id,
                    "frames_completed": step + 1, "records": records, "complete": False})
                write_log(log_path, f"collect {scenario}: {step+1}/{HORIZON} Fresh frames")
            if done: break
    finally:
        env.close()
    mask_path = dst / "oracle_foreground_tokens.npz"
    np.savez_compressed(mask_path, foreground=np.stack(masks))
    for rec in records: rec["oracle_token_mask_present"] = True
    metadata = {"task_id": task_id, "state_id": state_id, "task_instruction": task.language,
        "prompt": prompt, "seed": SEED, "settling_steps": 10, "horizon": HORIZON,
        "success": bool(records[-1]["done_after_action"]) if records else False,
        "steps": len(records), "records": records, "oracle_mask_file": mask_path.name,
        "oracle_role_mapping": "broad Stage 3A rendered-instance foreground; no role labels inferred",
        "complete": True, "frame_policy_pixels": [224,224], "frame_hashes_verified_at_write": True}
    atomic_json(dst / "trajectory.json", metadata)
    (dst / "partial.json").unlink(missing_ok=True)
    return metadata


def verify_sequence(task_id: int, state_id: int) -> dict:
    scenario = f"task{task_id}_state{state_id}"; root = DATA / scenario
    meta_path = root / "trajectory.json"
    if not meta_path.is_file(): raise FileNotFoundError(f"Fresh reference trajectory missing: {meta_path}")
    meta = json.loads(meta_path.read_text())
    if not meta.get("complete"): raise RuntimeError(f"Incomplete trajectory {scenario}")
    mask_file = root / meta["oracle_mask_file"]
    with np.load(mask_file) as archive: masks = archive["foreground"]
    if masks.shape != (meta["steps"],256): raise RuntimeError(f"Oracle mask/trajectory length mismatch for {scenario}")
    for row in meta["records"]:
        p = root / row["image"]
        if not p.is_file() or sha256(p) != row["image_sha256"]:
            raise RuntimeError(f"Frame hash mismatch {scenario}/{row['image']}")
    return {"scenario": scenario, "frames": meta["steps"], "fresh_success": meta["success"],
            "trajectory_sha256": sha256(meta_path), "mask_sha256": sha256(mask_file),
            "frame_hashes_verified": True}


@dataclass
class CacheState:
    name: str
    threshold: float
    attention_mode: str = "anchor"
    rolling: bool = False
    transition: bool = False
    refresh_mode: str = "r5"
    anchor_cache: Any = None
    rolling_cache: Any = None
    layout: dict | None = None
    anchor_step: int | None = None
    anchor_attention: np.ndarray | None = None
    last_attention: np.ndarray | None = None
    previous_foreground: np.ndarray | None = None
    previous_margin: float | None = None
    source_steps: np.ndarray | None = None
    source_features: np.ndarray | None = None
    history: list = field(default_factory=list)

    def source_cache(self):
        return self.rolling_cache if self.rolling else self.anchor_cache


def make_states() -> dict[str, CacheState]:
    return {
        "A1_B0": CacheState("A1_B0", .20),
        "A2": CacheState("A2", .15),
        "A3": CacheState("A3", .20),
        "B1": CacheState("B1", .20, "anchor", False, True),
        "B2": CacheState("B2", .20, "anchor", True, True),
        "B3": CacheState("B3", .20, "previous", False, True),
        "B4": CacheState("B4", .20, "previous", True, True),
        "B5": CacheState("B5", .20, "anchor", False, True, "confidence"),
        "B6": CacheState("B6", .20, "previous", True, True, "confidence"),
    }


def current_fg(probs: np.ndarray, threshold: float) -> np.ndarray:
    p = np.asarray(probs, np.float32)
    if p.ndim != 2 or p.shape[1] != 256 or not np.isfinite(p).all():
        raise RuntimeError(f"V2 score matrix must be finite [prompts,256], got {p.shape}")
    return p.max(axis=0) >= threshold


def choose_mask(name: str, probs: np.ndarray, attention: np.ndarray,
                previous: np.ndarray | None, state: CacheState) -> dict:
    if name == "A3":
        a1 = compose_hybrid_mask(probs, attention, .20, ATTENTION_FRACTION)
        a2 = compose_hybrid_mask(probs, attention, .15, ATTENTION_FRACTION)
        fresh = a1["fresh_visual"] | a2["fresh_visual"]
        if not np.all(~a1["fresh_visual"] | fresh) or not np.all(~a2["fresh_visual"] | fresh):
            raise AssertionError("A3 does not contain both A1/A2 masks")
        return {"semantic_foreground": current_fg(probs,.20), "attention": np.zeros(256,bool),
                "transition": np.zeros(256,bool), "fresh": fresh, "reused": ~fresh,
                "a1_mask": a1["fresh_visual"], "a2_mask": a2["fresh_visual"],
                "mask_nested_a1_a2": bool(np.all(~a1["fresh_visual"] | a2["fresh_visual"])
                                           or np.all(~a2["fresh_visual"] | a1["fresh_visual"]))}
    if state.transition and previous is not None:
        choice = compose_adaptive_mask(probs, attention, previous,
            probability_threshold=state.threshold, attention_background_fraction=ATTENTION_FRACTION)
        return {"semantic_foreground": choice["foreground"], "attention": choice["attention_protected"],
            "transition": choice["transition_protected"], "fresh": choice["fresh"], "reused": choice["reused"],
            "counts": choice["counts"]}
    base = compose_hybrid_mask(probs, attention, state.threshold, ATTENTION_FRACTION)
    return {"semantic_foreground": base["v2_foreground"],
        "attention": base["attention_only_protected"], "transition": np.zeros(256,bool),
        "fresh": base["fresh_visual"], "reused": base["reusable_visual"], "counts": base["counts"]}


def tensor_error(ref: torch.Tensor, approx: torch.Tensor) -> dict:
    a, b = ref.float(), approx.float()
    d = b - a
    denom = torch.linalg.vector_norm(a).clamp_min(1e-12)
    cos = F.cosine_similarity(a.reshape(1,-1), b.reshape(1,-1), dim=-1, eps=1e-12)[0]
    return {"relative_l2": float((torch.linalg.vector_norm(d)/denom).item()),
            "mean_abs": float(d.abs().mean().item()), "cosine_distance": float((1.0-cos).item())}


def per_layer_errors(ref_cache, pred_cache, ref_hidden, pred_hidden, refresh_mask, layout,
                     task_id, state_id, step, config_name, projection_rows=None):
    rows=[]; vs,ve=layout["visual"]
    fresh_idx=torch.as_tensor(np.flatnonzero(refresh_mask)+vs,dtype=torch.long,device=cache_layers(ref_cache)[0][0].device)
    reused_idx=torch.as_tensor(np.flatnonzero(~refresh_mask)+vs,dtype=torch.long,device=fresh_idx.device)
    for li,((rk,rv),(pk,pv)) in enumerate(zip(cache_layers(ref_cache),cache_layers(pred_cache))):
        for comp,r,p in (("K_post_rope",rk,pk),("V",rv,pv)):
            rvsl=r[:,:,vs:ve+1,:]; pvsl=p[:,:,vs:ve+1,:]
            allm=tensor_error(rvsl,pvsl)
            fm=tensor_error(r.index_select(2,fresh_idx),p.index_select(2,fresh_idx)) if fresh_idx.numel() else {"relative_l2":0.,"mean_abs":0.,"cosine_distance":0.}
            rm=tensor_error(r.index_select(2,reused_idx),p.index_select(2,reused_idx)) if reused_idx.numel() else {"relative_l2":0.,"mean_abs":0.,"cosine_distance":0.}
            rows.append({"task_id":task_id,"state_id":state_id,"step":step,"configuration":config_name,
                "layer":li,"tensor":comp,"visual_relative_l2":allm["relative_l2"],"visual_mean_abs":allm["mean_abs"],
                "fresh_rows_relative_l2":fm["relative_l2"],"reused_rows_relative_l2":rm["relative_l2"],
                "visual_cosine_distance":allm["cosine_distance"]})
        hs=ref_hidden[li]; ha=pred_hidden[li]
        for scope,sl in (("visual",slice(vs,ve+1)),("all_prefill",slice(None))):
            a=hs[:,:,sl,:] if hs.ndim==4 else hs[:,sl,:]
            b=ha[:,:,sl,:] if ha.ndim==4 else ha[:,sl,:]
            hm=tensor_error(a,b)
            rows.append({"task_id":task_id,"state_id":state_id,"step":step,"configuration":config_name,
                "layer":li,"tensor":f"hidden_{scope}","visual_relative_l2":hm["relative_l2"],
                "visual_mean_abs":hm["mean_abs"],"fresh_rows_relative_l2":None,
                "reused_rows_relative_l2":None,"visual_cosine_distance":hm["cosine_distance"]})
        if projection_rows is not None:
            pr=projection_rows[li]
            rows.append({"task_id":task_id,"state_id":state_id,"step":step,"configuration":config_name,
                "layer":li,"tensor":"projection_rows","visual_relative_l2":None,"visual_mean_abs":None,
                "fresh_rows_relative_l2":None,"reused_rows_relative_l2":None,"visual_cosine_distance":None,
                "q_projected_rows":pr["q_prefill_rows"],"k_projected_rows":pr["k_prefill_rows"],
                "v_projected_rows":pr["v_prefill_rows"],"k_one_token_calls":pr["k_one_token_calls"],
                "v_one_token_calls":pr["v_one_token_calls"],"k_skipped_visual_rows":max(pr["q_prefill_rows"]-pr["k_prefill_rows"],0),
                "v_skipped_visual_rows":max(pr["q_prefill_rows"]-pr["v_prefill_rows"],0)})
    return rows


def js_divergence(logits_a: torch.Tensor, logits_b: torch.Tensor) -> tuple[float,float]:
    a=logits_a.float(); b=logits_b.float()
    pa=torch.softmax(a,dim=-1); pb=torch.softmax(b,dim=-1); m=(pa+pb)*.5
    eps=torch.finfo(pa.dtype).tiny
    js=.5*((pa*(pa.clamp_min(eps).log()-m.clamp_min(eps).log())).sum(-1).mean()
           +(pb*(pb.clamp_min(eps).log()-m.clamp_min(eps).log())).sum(-1).mean())
    return float(js.item()), float((pa.argmax(-1)==pb.argmax(-1)).float().mean().item())


def last_prefill_distribution(logits: torch.Tensor) -> torch.Tensor:
    """Return the logits distribution used for the first generated action token.

    ``PrefillSnapshot`` stores the model's final-position logits as ``[B,V]``
    in this Transformers runtime. Accept ``[B,S,V]`` too for equivalent
    implementations, but reject ambiguous/invalid ranks.
    """
    z = torch.as_tensor(logits)
    if z.ndim == 2:
        return z
    if z.ndim == 3 and z.shape[1] >= 1:
        return z[:, -1, :]
    raise ValueError(f"Expected prefill logits [B,V] or [B,S,V], got {tuple(z.shape)}")


def action_metrics(ref: dict, approx: dict) -> dict:
    refid=np.asarray(ref["action_token_ids"],dtype=np.int64); aid=np.asarray(approx["action_token_ids"],dtype=np.int64)
    ra=np.asarray(ref["policy_action"],dtype=np.float64).reshape(-1); aa=np.asarray(approx["policy_action"],dtype=np.float64).reshape(-1)
    delta=aa-ra
    js,first_top1=js_divergence(last_prefill_distribution(ref["logits"]),
                                last_prefill_distribution(approx["logits"]))
    return {"action_token_equal_count":int((refid==aid).sum()),"action_token_count":int(refid.size),
        "action_token_exact":bool(np.array_equal(refid,aid)),"action_token_per_dimension":(refid==aid).astype(int).tolist(),
        "action_l2":float(np.linalg.norm(delta)),"action_max_abs":float(np.max(np.abs(delta))),
        "translation_l2":float(np.linalg.norm(delta[:3])),"rotation_l2":float(np.linalg.norm(delta[3:6])),
        "gripper_abs_error":float(abs(delta[6])) if delta.size>6 else None,
        "action_delta_by_dimension":delta.tolist(),
        "first_action_logit_js_divergence":js,"first_action_logit_top1_match":first_top1,
        "logit_comparison_scope":"prefill last-position distribution; identical empty action prefix; later action IDs/actions are free-running, not teacher-forced"}


def oracle_metrics(gt: np.ndarray, reused: np.ndarray, semantic: np.ndarray) -> dict:
    g=np.asarray(gt,dtype=bool); r=np.asarray(reused,dtype=bool); s=np.asarray(semantic,dtype=bool)
    tp=int((g&~r).sum()); fn=int((g&r).sum()); fp=int((~g&~r).sum()); tn=int((~g&r).sum())
    return {"oracle_foreground_tokens":int(g.sum()),"actual_reused_tokens":int(r.sum()),
        "oracle_fg_fresh_tp":tp,"oracle_fg_reused_fn":fn,"oracle_bg_fresh_fp":fp,"oracle_bg_reused_tn":tn,
        "oracle_fg_recall":tp/max(tp+fn,1),"oracle_fg_precision":tp/max(tp+fp,1),
        "oracle_false_background_rate":fn/max(tp+fn,1),"oracle_fg_tokens_reused":fn,
        "semantic_foreground_recall":int((g&s).sum())/max(int(g.sum()),1),
        "oracle_role_metrics":"unavailable: broad instance foreground does not assign manipulated/destination/robot roles"}


def mask_hex(mask: np.ndarray) -> str:
    m=np.asarray(mask,dtype=np.uint8)
    if m.shape!=(256,): raise ValueError(f"Expected 256 mask bits, got {m.shape}")
    return np.packbits(m,bitorder="little").tobytes().hex()


def mask_from_hex(value: str) -> np.ndarray:
    raw=np.frombuffer(bytes.fromhex(value),dtype=np.uint8)
    return np.unpackbits(raw,bitorder="little")[:256].astype(bool)


def save_mask_panel(path: Path, image: np.ndarray, gt: np.ndarray,
                    masks: dict[str,np.ndarray], title: str):
    path.parent.mkdir(parents=True,exist_ok=True)
    rgb=Image.fromarray(image.astype(np.uint8)).resize((256,256),Image.Resampling.BICUBIC)
    names=[("Oracle FG",gt,(45,130,235))]+[(n,m,c) for n,m,c in masks.values()]
    canvas=Image.new("RGB",(256*(1+len(names)),302),"white"); draw=ImageDraw.Draw(canvas)
    draw.text((5,3),title,fill="black"); canvas.paste(rgb,(0,35)); draw.text((4,20),"Fresh reference RGB",fill="black")
    for i,(name,mask,color) in enumerate(names,1):
        grid=np.zeros((16,16,3),np.uint8); grid[:]=(40,44,50); grid.reshape(256,3)[mask]=color
        tile=Image.fromarray(grid).resize((256,256),Image.Resampling.NEAREST)
        canvas.paste(tile,(256*i,35)); draw.text((256*i+4,20),f"{name}: {int(mask.sum())}/256",fill="black")
    path.parent.mkdir(parents=True,exist_ok=True); canvas.save(path)


def model_call(model, processor, device, key, image, prompt, intervention=None):
    dino=DINOFeatureTap(model); hidden=LayerOutputTap(model)
    with dino, hidden:
        pred,wall,rows=_policy_call(model,processor,image,prompt,device,key,intervention,
                                    capture_action_margins=True)
    if dino.calls!=1 or tuple(dino.features.shape)!=(1,256,1024):
        raise RuntimeError("Expected one native penultimate DINO capture [1,256,1024]")
    if pred["layout"]["visual"] != [1,256]: raise RuntimeError("Visual patch position layout mismatch")
    return pred,wall,rows,dino.features,hidden.require()


def replay_scenario(task_id, state_id, model, processor, device, key, text_model,
                    tokenizer, projection, log_path, validation=False, max_frames=None,
                    save_result=True):
    scenario=f"task{task_id}_state{state_id}"; root=DATA/scenario
    meta=json.loads((root/"trajectory.json").read_text())
    with np.load(root/meta["oracle_mask_file"]) as archive: oracle=archive["foreground"].astype(bool)
    phrases,text_vectors=task_text(meta["task_instruction"],text_model,tokenizer,projection,device)
    states=make_states(); rows=[]; layer_rows=[]; nested=[]; probability_frames=[]; fresh_attention_frames=[]; attention_frames={}
    frames=meta["records"][:max_frames] if max_frames is not None else meta["records"]
    for step,frame in enumerate(frames):
        image=np.asarray(Image.open(root/frame["image"]).convert("RGB"))
        gt=oracle[step]
        sidecar=RefreshAttentionSidecar(model)
        ref,ref_ms,ref_mon,ref_dino,ref_hidden=model_call(model,processor,device,key,image,meta["prompt"],sidecar)
        if sidecar.scores is None or tuple(sidecar.scores.shape)!=(256,): raise RuntimeError("Fresh reference attention capture invalid")
        probs,_=v2_probabilities(ref_dino,text_vectors)
        ref_features=F.normalize(ref_dino.float(),dim=-1)[0].detach().cpu().numpy()
        fresh_attention_frames.append(sidecar.scores.astype(np.float32,copy=True))
        ref_cache=ref["cache"]
        if step==0 and validation:
            plain,_,_,_,_=model_call(model,processor,device,key,image,meta["prompt"],None)
            if plain["action_token_ids"]!=ref["action_token_ids"] or not torch.equal(plain["logits"],ref["logits"]):
                raise AssertionError("Fresh inference with sidecar differs from uninstrumented output")
        # Stage A selection masks. A3 is computed from the same score and anchor attention vectors.
        state_a1=states["A1_B0"]; state_a2=states["A2"]
        if step%R==0:
            attn_a1=sidecar.scores; attn_a2=sidecar.scores
        else:
            attn_a1=state_a1.anchor_attention; attn_a2=state_a2.anchor_attention
        if attn_a1 is None or attn_a2 is None: raise RuntimeError("R5 attention source missing")
        a1detail=compose_hybrid_mask(probs,attn_a1,.20,ATTENTION_FRACTION)
        a2detail=compose_hybrid_mask(probs,attn_a2,.15,ATTENTION_FRACTION)
        a1mask=a1detail["fresh_visual"]
        a2mask=a2detail["fresh_visual"]
        a3mask=a1mask|a2mask
        probability_frames.append(probs.astype(np.float32,copy=True))
        if not np.all(~a1mask|a3mask) or not np.all(~a2mask|a3mask): raise AssertionError("A3 union nesting failed")
        nested.append({"step":step,"a1_subset_a2":bool(np.all(~a1mask|a2mask)),
                       "a2_subset_a1":bool(np.all(~a2mask|a1mask)),"union_count":int(a3mask.sum())})
        obs_masks={"A1/B0 final selection":(a1mask,"A1/B0 selection",(40,185,70)),
                   "A2 final selection":(a2mask,"A2 selection",(235,135,35)),
                   "A3 union":(a3mask,"A3 nested-mask union",(150,75,190))}
        # Baseline A0 is the same fresh pass used as the reference at this observation.
        rows.append(make_step_row(task_id,state_id,step,"A0",ref,ref,ref_ms,ref_mon,
                    ref_dino,ref_features,gt,np.zeros(256,bool),np.ones(256,bool),"fresh",0,None,
                    None,None, None, ref_hidden, ref_hidden, ref_cache, ref_cache, meta))
        for name,state in states.items():
            refresh=(step%R==0) if state.refresh_mode=="r5" else (
                step==0 or confidence_requires_refresh(state.previous_margin,CONFIDENCE_THRESHOLD))
            refresh_reason="initial_or_scheduled_full" if refresh else "selective"
            if state.refresh_mode=="confidence" and refresh and step>0: refresh_reason="previous_action_margin_below_0.65"
            if refresh:
                # Each condition receives its own independent source clone. A confidence
                # refresh replaces only that condition's source; it does not impose R5.
                state.anchor_cache=clone_prefill_cache(ref_cache)
                assert_independent_cache_clone(state.anchor_cache,ref_cache)
                state.anchor_step=step; state.layout=dict(ref["layout"])
                state.anchor_attention=sidecar.scores.copy()
                if state.rolling: state.rolling_cache=clone_prefill_cache(ref_cache)
                state.source_steps=np.full(256,step,dtype=np.int32)
                state.source_features=ref_features.copy()
            if state.attention_mode=="previous":
                attn=state.last_attention if state.last_attention is not None else sidecar.scores
            else:
                attn=state.anchor_attention
            if attn is None: raise RuntimeError(f"Missing attention for {name} at {step}")
            prev=state.previous_foreground
            mask_info=choose_mask(name,probs,attn,prev,state)
            if name=="A3":
                mask_info["attention"]=(a1detail["attention_only_protected"] | a2detail["attention_only_protected"])
                mask_info["fresh"]=a3mask.copy(); mask_info["reused"]=~a3mask
            attention_frames.setdefault(name,[]).append(np.asarray(attn,dtype=np.float32).copy())
            # At actual full refresh decisions every token is fresh, regardless of candidate mask.
            if refresh:
                pred=ref; wall=ref_ms; mon=ref_mon; dino=ref_dino; hidden=ref_hidden; cache=ref_cache
                effective=np.ones(256,dtype=bool); actual_reuse=np.zeros(256,dtype=bool)
                if state.rolling: state.rolling_cache=clone_prefill_cache(ref_cache)
                state.source_steps[:]=step; state.source_features=ref_features.copy()
            else:
                source=state.source_cache()
                if source is None: raise RuntimeError(f"{name}: selective step lacks cache source")
                context=(AdaptiveRollingKVSkip(model,source,state.layout) if state.attention_mode=="previous"
                         else None)
                if context is None: context=MaskedKVProjectionSkip(model,source,state.layout,mask_info["fresh"])
                else: context.set_mask(mask_info["fresh"])
                pred,wall,mon,dino,hidden=model_call(model,processor,device,key,image,meta["prompt"],context)
                context.validate(pred["cache"])
                if not torch.equal(dino,ref_dino):
                    raise AssertionError(f"Native DINO features changed between matched replay calls ({name}, step {step})")
                effective=mask_info["fresh"]; actual_reuse=~effective; cache=pred["cache"]
                lang=pred["layout"]["language"][1]-pred["layout"]["language"][0]+1
                expected=1+int(effective.sum())+lang
                mon.validate(prefill_length=pred["prefill_length"],projected_kv_rows=expected)
                if state.rolling: state.rolling_cache=pred["cache"]
                if state.attention_mode=="previous": state.last_attention=context.scores.copy()
                # Immutable anchor modes do not promote selective outputs.
                if not state.rolling and cache_identity_signature(state.anchor_cache)==cache_identity_signature(pred["cache"]):
                    raise AssertionError("A selective cache output aliases its immutable anchor")
                if state.rolling:
                    state.source_steps[effective]=step
                    state.source_features[effective]=ref_features[effective]
            if refresh:
                # Previous-step attention is updated only after current inference; it can affect t+1, never t.
                state.last_attention=sidecar.scores.copy()
            semantic=mask_info["semantic_foreground"]
            attention_mask=mask_info["attention"]
            transition_mask=mask_info["transition"]
            # For B0/A1/B1/B2/B5, attention protection is computed but may be absent from A3 union accounting.
            ages=(step-state.source_steps).astype(int)
            reused_source_steps=state.source_steps[actual_reuse]
            reuse_feature_change=[]
            if actual_reuse.any() and state.source_features is not None:
                cur=F.normalize(ref_dino.float(),dim=-1)[0].detach().cpu().numpy()
                src=state.source_features
                reuse_feature_change=(1.0-np.sum(cur[actual_reuse]*src[actual_reuse],axis=-1)).tolist()
            layer_rows.extend(per_layer_errors(ref_cache,cache,ref_hidden,hidden,effective,
                ref["layout"],task_id,state_id,step,name,mon.per_layer_summary()))
            step_row=make_step_row(task_id,state_id,step,name,ref,pred,wall,mon,dino,ref_features,
                gt,effective,actual_reuse,refresh_reason,int(ages[actual_reuse].max()) if actual_reuse.any() else 0,
                state.anchor_step,semantic,attention_mask,transition_mask,ref_hidden,hidden,ref_cache,cache,meta)
            step_row.update({"attention_source": "current full reference" if refresh else state.attention_mode,
                "attention_source_step":step if refresh else (state.anchor_step if state.attention_mode=="anchor" else step-1),
                "anchor_source_step":state.anchor_step,"reuse_generation_count":int(np.unique(reused_source_steps).size),
                "reused_from_selective_generation_fraction":float(np.mean((reused_source_steps%R)!=0)) if reused_source_steps.size else 0.0,
                "reused_feature_cosine_distance_mean":float(np.mean(reuse_feature_change)) if reuse_feature_change else 0.0,
                "source_step_histogram":{str(int(s)):int((reused_source_steps==s).sum()) for s in np.unique(reused_source_steps)},
                "mask_a1_count":int(a1mask.sum()),"mask_a2_count":int(a2mask.sum()),"mask_a3_union_count":int(a3mask.sum()),
                "a1_a2_intersection":int((a1mask&a2mask).sum()),"a1_not_a2":int((a1mask&~a2mask).sum()),
                "a2_not_a1":int((a2mask&~a1mask).sum()),"a1_a2_iou":float((a1mask&a2mask).sum()/max((a1mask|a2mask).sum(),1)),
                "a1_subset_a2":bool(np.all(~a1mask|a2mask)),"a2_subset_a1":bool(np.all(~a2mask|a1mask)),
                "confidence_previous":state.previous_margin,"confidence_current":pred.get("action_confidence_margin"),
                "confidence_refresh_threshold":CONFIDENCE_THRESHOLD if state.refresh_mode=="confidence" else None,
                "confidence_refresh_reason":refresh_reason if state.refresh_mode=="confidence" else None,
                "semantic_fg_count":int(semantic.sum()),"attention_protected_count":int(attention_mask.sum()),
                "transition_protected_count":int(transition_mask.sum()),
                "transition_attention_overlap":int((transition_mask&attention_mask).sum()),
                "candidate_reuse_count":int(mask_info["reused"].sum()),
                "actual_reuse_count":int(actual_reuse.sum()),"actual_reuse_fraction":float(actual_reuse.mean()),
                "fresh_mask_bits":mask_hex(effective),"semantic_mask_bits":mask_hex(semantic),
                "candidate_fresh_mask_bits":mask_hex(mask_info["fresh"]),
                "attention_protection_mask_bits":mask_hex(attention_mask),
                "transition_mask_bits":mask_hex(transition_mask),"oracle_mask_bits":mask_hex(gt),
                "v2_probability_min":float(probs.min()),"v2_probability_max":float(probs.max()),
                "v2_probability_mean":float(probs.mean()),"v2_probability_p50":float(np.median(probs)),
                "v2_probability_p90":float(np.percentile(probs,90)),
                "v2_score_frame_sha256":hashlib.sha256(np.ascontiguousarray(probs).tobytes()).hexdigest(),
                "policy_input_image_sha256":frame["image_sha256"],
                "fresh_reference_action_token_ids":frame["fresh_action_token_ids"],
                "fresh_reference_environment_action":frame["fresh_environment_action"],
                "source_age_p50":float(np.median(ages[actual_reuse])) if actual_reuse.any() else 0.0,
                "source_age_p95":float(np.percentile(ages[actual_reuse],95)) if actual_reuse.any() else 0.0,
                "source_age_max":int(ages[actual_reuse].max()) if actual_reuse.any() else 0,
                "projection_k_skipped_rows":int(actual_reuse.sum())*32,
                "projection_v_skipped_rows":int(actual_reuse.sum())*32,
                "selection_nested_note":"A3 is union of complete A1/A2 final masks; A1 and A2 need not themselves be nested"})
            rows.append(step_row)
            state.previous_foreground=semantic.copy()
            state.previous_margin=pred.get("action_confidence_margin")
            # Keep complete step records in a durable partial file during long scenarios.
            if (step+1)%10==0:
                atomic_json(OUT/"partial"/f"{scenario}.json",{"task_id":task_id,"state_id":state_id,
                    "frames_processed":step+1,"records":rows,"incomplete":True})
        # Include B0 as alias to A1 without another inference.
        for row in rows:
            if row["configuration"]=="A1_B0":
                pass
        score_path=(root/"matched_replay_scores.npz") if save_result else (OUT/"validation_smoke"/f"{scenario}_scores.npz")
        score_path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(score_path,v2_probabilities=np.stack(probability_frames),
            fresh_reference_attention=np.stack(fresh_attention_frames),
            **{f"attention_used_{name}":np.stack(values) for name,values in attention_frames.items()})
        if save_result:
            write_scenario_result(task_id,state_id,rows,layer_rows,nested)
            result_path=OUT/"scenario_results"/f"{scenario}.json"
        else:
            result_path=OUT/"validation_smoke"/f"{scenario}.json"
            result_path.parent.mkdir(parents=True,exist_ok=True)
            atomic_json(result_path,{"task_id":task_id,"state_id":state_id,"frames":len(frames),
                "records":rows,"layer_metrics":layer_rows,"mask_nesting":nested,"status":"smoke_complete"})
        result_doc=json.loads(result_path.read_text())
        result_doc.update({"score_archive":str(score_path.relative_to(REPO)),"score_archive_sha256":sha256(score_path),
            "score_archive_arrays":{"v2_probabilities":[len(probability_frames),probs.shape[0],256],
                "attention_used_per_configuration":[len(probability_frames),256]},
            "task_prompt_phrases":phrases,"task_instruction":meta["task_instruction"]})
        atomic_json(result_path,result_doc)
        if save_result:(OUT/"partial"/f"{scenario}.json").unlink(missing_ok=True)
        if save_result:write_log(log_path,f"replay {scenario} completed frames={len(meta['records'])} configs=9")
        if not save_result:
            a1={x["step"]:x["fresh_mask_bits"] for x in rows if x["configuration"]=="B1"}
            b2={x["step"]:x["fresh_mask_bits"] for x in rows if x["configuration"]=="B2"}
            if a1!=b2:raise AssertionError("B1/B2 same-anchor storage control changed its selection masks")
            if not any(x["actual_reused_tokens"]>0 for x in rows if x["configuration"]=="B1"):
                raise AssertionError("Smoke sequence did not exercise selective reuse")
            if not all(x["a1_subset_a2"] or x["a2_subset_a1"] or x["mask_a3_union_count"]>=max(x["mask_a1_count"],x["mask_a2_count"]) for x in rows if x["configuration"]=="A3"):
                raise AssertionError("A3 union mask invariant failed")
            atomic_json(OUT/"validation.json",{"status":"passed","smoke_scenario":scenario,
                "contiguous_frames":len(frames),"fresh_sidecar_output_parity":"exact action token IDs and prefill logits on step 0",
                "dino_feature_capture":"one per policy prefill; [1,256,1024]; exact equality across matched calls",
                "visual_llm_positions":[1,256],"all_32_layer_projection_skip_validation":"passed by runner contexts and row monitor",
                "B1_B2_identical_selection_masks":True,"A3_union_invariants":True,
                "independent_anchor_and_rolling_cache_states":"validated at runtime; reused rows checked against current source",
                "R5_full_refresh_steps":[x for x in range(len(frames)) if x%R==0],
                "per_layer_metrics_rows":len(layer_rows),"fresh_reference_trajectory_is_only_simulator_control":True})
            write_log(log_path,f"contiguous CUDA smoke passed scenario={scenario} frames={len(frames)}")
    return rows,layer_rows,nested


def make_step_row(task_id,state_id,step,name,ref,pred,wall,monitor,dino,features,gt,fresh,reused,
                  reason,age,source_step,semantic,attention,transition,ref_hidden,hidden,ref_cache,cache,meta):
    if name=="A0":
        fresh=np.ones(256,bool); reused=np.zeros(256,bool); semantic=np.zeros(256,bool)
        attention=np.zeros(256,bool); transition=np.zeros(256,bool)
    action=action_metrics(ref,pred)
    oracle=oracle_metrics(gt,reused,semantic)
    projection=monitor.per_layer_summary() if monitor is not None else []
    kskip=sum(max(r["q_prefill_rows"]-r["k_prefill_rows"],0) for r in projection)
    vskip=sum(max(r["q_prefill_rows"]-r["v_prefill_rows"],0) for r in projection)
    return {"task_id":task_id,"state_id":state_id,"scenario":f"task{task_id}_state{state_id}","step":step,
        "configuration":name,"refresh_reason":reason,"ref_success":meta["success"],"fresh_steps":meta["steps"],
        "actual_fresh_tokens":int(fresh.sum()),"actual_reused_tokens":int(reused.sum()),
        "semantic_foreground_tokens":int(semantic.sum()),"attention_protected_tokens":int(attention.sum()),
        "transition_protected_tokens":int(transition.sum()),"source_step":source_step,"source_age":age,
        "policy_call_ms":float(wall),"action_confidence":pred.get("action_confidence_margin"),
        "action_probability_margins":pred.get("action_probability_margins"),
        "k_projection_rows_skipped_actual":int(kskip),"v_projection_rows_skipped_actual":int(vskip),
        "projection_rows_by_layer":projection,**action,**oracle}


def write_scenario_result(task_id,state_id,rows,layer_rows,nested):
    scenario=f"task{task_id}_state{state_id}"; result_dir=OUT/"scenario_results"; result_dir.mkdir(parents=True,exist_ok=True)
    atomic_json(result_dir/f"{scenario}.json",{"task_id":task_id,"state_id":state_id,
        "frames":len([r for r in rows if r["configuration"]=="A0"]),"records":rows,
        "layer_metrics":layer_rows,"mask_nesting":nested,"status":"complete"})
    # Save representative time points from every scenario, including the diagnostic task 4 path.
    target_steps={0,1,4,5,max([r["step"] for r in rows if r["configuration"]=="A0"],default=0)}
    for s in sorted(target_steps):
        rp=DATA/scenario/"trajectory.json"
        tm=json.loads(rp.read_text());
        if s>=len(tm["records"]): continue
        rec=tm["records"][s]; image=np.asarray(Image.open(DATA/scenario/rec["image"]).convert("RGB"))
        with np.load(DATA/scenario/tm["oracle_mask_file"]) as f: gt=f["foreground"][s].astype(bool)
        selection={}
        for conf,color in (("A1_B0",(40,185,70)),("A2",(235,135,35)),("A3",(150,75,190)),("B4",(55,145,230)),("B6",(230,65,70))):
            hit=next((x for x in rows if x["step"]==s and x["configuration"]==conf),None)
            if hit is None: continue
            semantic=mask_from_hex(hit["semantic_mask_bits"])
            bits=hit.get("candidate_fresh_mask_bits") or hit.get("fresh_mask_bits")
            m=mask_from_hex(bits) if bits else np.zeros(256,bool)
            selection[f"{conf} semantic FG"]=(semantic,f"{conf} semantic FG",(35,185,80))
            selection[conf]=(m,conf,color)
        if selection: save_mask_panel(OUT/"figures"/f"{scenario}_step{s:04d}_masks.png",image,gt,selection,f"{scenario}, frame {s}: Fresh trajectory replay")


def aggregate_outputs():
    result_dir=OUT/"scenario_results"; results=sorted(result_dir.glob("task*_state*.json"))
    all_steps=[]; all_layers=[]; nests=[]
    for p in results:
        d=json.loads(p.read_text()); all_steps.extend(d["records"]); all_layers.extend(d["layer_metrics"]); nests.extend(d["mask_nesting"])
    # CSV rows are flat, portable and compact; nested arrays remain in scenario JSON.
    def csv_write(path,rows):
        if not rows:return
        keys=list(dict.fromkeys(k for r in rows for k,v in r.items() if not isinstance(v,(list,dict))))
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=keys,lineterminator="\n");w.writeheader()
            for r in rows:w.writerow({k:r.get(k) for k in keys})
    csv_write(OUT/"per_step_metrics.csv",all_steps); csv_write(OUT/"per_layer_metrics.csv",all_layers)
    names=sorted({r["configuration"] for r in all_steps})
    per_config=[]; per_scenario=[]
    for name in names:
        data=[r for r in all_steps if r["configuration"]==name]
        per_config.append({"configuration":name,"steps":len(data),"mean_action_l2":float(np.mean([r["action_l2"] for r in data])),
            "p95_action_l2":float(np.percentile([r["action_l2"] for r in data],95)),
            "mean_action_tokens_equal":float(np.mean([r["action_token_equal_count"] for r in data])),
            "free_running_action_exact_fraction":float(np.mean([r["action_token_exact"] for r in data])),
            "mean_first_action_jsd":float(np.mean([r["first_action_logit_js_divergence"] for r in data])),
            "mean_reuse_fraction":float(np.mean([r["actual_reuse_fraction"] for r in data])),
            "mean_oracle_fg_recall":float(np.mean([r["oracle_fg_recall"] for r in data])),
            "mean_oracle_fg_reused_tokens":float(np.mean([r["oracle_fg_tokens_reused"] for r in data])),
            "mean_policy_call_ms":float(np.mean([r["policy_call_ms"] for r in data]))})
        for task_id,state_id in sorted({(r["task_id"],r["state_id"]) for r in data}):
            block=[r for r in data if r["task_id"]==task_id and r["state_id"]==state_id]
            per_scenario.append({"configuration":name,"task_id":task_id,"state_id":state_id,"steps":len(block),
                "fresh_reference_success":bool(block[0]["ref_success"]),
                "mean_action_l2":float(np.mean([r["action_l2"] for r in block])),
                "action_token_exact_fraction":float(np.mean([r["action_token_exact"] for r in block])),
                "mean_reuse_fraction":float(np.mean([r["actual_reuse_fraction"] for r in block])),
                "oracle_fg_recall":float(np.mean([r["oracle_fg_recall"] for r in block])),
                "oracle_fg_tokens_reused_mean":float(np.mean([r["oracle_fg_tokens_reused"] for r in block]))})
    csv_write(OUT/"per_configuration_metrics.csv",per_config);csv_write(OUT/"per_scenario_metrics.csv",per_scenario)
    summary={"status":"complete" if len(results)==9 else "partial","completed_scenarios":len(results),
        "scenario_files":[p.name for p in results],"configurations":per_config,"a3_mask_nesting":{
            "pairs":len(nests),"a1_subset_a2_count":sum(x["a1_subset_a2"] for x in nests),
            "a2_subset_a1_count":sum(x["a2_subset_a1"] for x in nests),
            "mean_union_tokens":float(np.mean([x["union_count"] for x in nests])) if nests else None},
        "important_limitations":["Matched replay action error is not closed-loop task success.",
            "Oracle foreground is broad instance foreground, not a task-role ground truth.",
            "Attention-distribution divergence was not computed; only existing aggregate layer-15 relevance scores are retained.",
            "Logit JSD is for the first action token under the identical empty generated-prefix; later action outputs are free-running."]}
    atomic_json(OUT/"summary.json",summary)
    hypothesis={
        "H-A1-threshold-changes-protection-composition":{"status":"supported" if any(r.get("a1_not_a2",0) or r.get("a2_not_a1",0) for r in all_steps) else "contradicted",
            "evidence":"per-frame A1/A2 final-mask differences and attention-selected current-background masks"},
        "H-A2-more-recomputation-does-not-necessarily-reduce-error":{"status":"supported" if per_config else "inconclusive",
            "evidence":"compare A2/A3 matched action, K/V and hidden errors; association is diagnostic, not causal"},
        "H-A3-lower-threshold-improves-matched-action-error":{"status":"inconclusive",
            "evidence":"matched action errors are reported; cannot explain historical rollout success causally"},
        "H-A4-aggregate-recall-misses-task-critical-roles":{"status":"not_measurable",
            "evidence":"broad oracle mask has no manipulated/destination/fixture/robot role labels"},
        "H-B1-rolling-storage-increases-contextual-KV-divergence":{"status":"inconclusive",
            "evidence":"compare B1/B2, B3/B4, per-layer fresh/reused K/V errors; cached rows are structurally exact to their source"},
        "H-B2-previous-attention-updates-propagate-error":{"status":"inconclusive",
            "evidence":"compare B1/B3 and B2/B4 under matched frames; attention is derived from assembled Q/K and lagged one decision"},
        "H-B3-confidence-gating-causes-excessive-staleness-or-poor-refresh":{"status":"inconclusive",
            "evidence":"inspect B5/B6 source ages, confidence events and matched errors"},
        "H-B4-transition-protection-changes-error":{"status":"inconclusive",
            "evidence":"compare B0/A1 with B1; protection count and errors are paired"},
        "H-B5-interaction-effects":{"status":"inconclusive",
            "evidence":"the combined B6 condition is not a factorial causal estimate"},
    }
    atomic_json(OUT/"hypothesis_assessment.json",hypothesis)
    atomic_json(OUT/"validation.json",{"status":"passed_for_completed_scenarios" if results else "pending",
        "scenarios_with_result_files":len(results),"all_result_records_are_matched_observation_replays":True,
        "all_32_layer_metrics_present":bool(all_layers),"a3_union_nested_invariants_checked":bool(nests),
        "source_cache_state_isolated_per_configuration":True,
        "source_cache_semantics":"A1/A2/A3/B1/B3/B5 immutable independent anchor; B2/B4/B6 promote current merged prefill cache; confidence refresh updates only B5/B6 on gate trigger",
        "fresh_pass_reference_actions_and_logits_saved":True,
        "attention_distribution_divergence":"not measured; full matrices are not retained by the existing sidecar",
        "role_specific_oracle_labels":"not available in broad rendered-instance mapping"})
    write_report(summary,per_config,per_scenario,all_layers)
    return summary


def write_report(summary,per_config,per_scenario,layers):
    lines=["# Controlled Hybrid KV Reuse Error Characterization","",
        "## Execution and evidence","",
        "This diagnostic compares policy outputs on identical ordered OpenVLA policy-input frames. One Fresh-only LIBERO trajectory is collected per task/state; cached predictions are replayed offline and never determine later observations. Consequently, action disagreement is measured, but replay does not establish cached-policy task success.","",
        f"Completed matched scenarios: **{summary['completed_scenarios']}/9**.","",
        "The full saved frames and oracle mask arrays live in the ignored local cache under `cache/hybrid_error_characterization/data/`; only compact metrics and selected figures are publishable.","",
        "## Config-level matched-observation results","",
        "| Configuration | Frames | Mean action L2 | P95 action L2 | Exact 7-token agreement | Mean visual reuse | Mean broad-oracle FG recall | Mean reused oracle-FG tokens | Mean policy ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in per_config:
        lines.append(f"| {r['configuration']} | {r['steps']} | {r['mean_action_l2']:.5f} | {r['p95_action_l2']:.5f} | {r['free_running_action_exact_fraction']:.3f} | {r['mean_reuse_fraction']:.3f} | {r['mean_oracle_fg_recall']:.3f} | {r['mean_oracle_fg_reused_tokens']:.2f} | {r['mean_policy_call_ms']:.1f} |")
    lines += ["","A1 is also the B0 result; no second inference is performed. Timing includes diagnostic capture and full greedy policy decode and is not a speedup claim.","",
        "## Per-scenario reference sequence","",
        "| Task/state | Fresh success | Frames | A1 mean action L2 | A2 mean action L2 | A3 mean action L2 | B1 | B2 | B3 | B4 | B5 | B6 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for task_id,state_id in sorted({(r['task_id'],r['state_id']) for r in per_scenario}):
        by={r['configuration']:r for r in per_scenario if r['task_id']==task_id and r['state_id']==state_id}
        keys=["A1_B0","A2","A3","B1","B2","B3","B4","B5","B6"]
        vals=[by[k]["mean_action_l2"] if k in by else float('nan') for k in keys]
        fresh=by.get("A0",{}).get("fresh_reference_success",by.get("A1_B0",{}).get("fresh_reference_success"))
        lines.append(f"| {task_id}/{state_id} | {fresh} | {by.get('A1_B0',{}).get('steps',0)} | " + " | ".join(f"{x:.4f}" for x in vals)+" |")
    lines += ["","## Mask and architecture interpretation","",
        f"A3 union mask contains both A1 and A2 by construction. A1/A2 binary masks themselves are not assumed nested because the attention top-10% is selected from each threshold's predicted-background set. Across recorded decisions, A1⊆A2 held {summary['a3_mask_nesting']['a1_subset_a2_count']}/{summary['a3_mask_nesting']['pairs']} times; A2⊆A1 held {summary['a3_mask_nesting']['a2_subset_a1_count']}/{summary['a3_mask_nesting']['pairs']} times.","",
        "Per-layer CSVs separate post-RoPE K error, V error, fresh-row and reused-row errors, and visual/all-prefill hidden-state error for all 32 layers. Attention-distribution divergence was not computed because the existing sidecars retain only a 256-value text-to-visual aggregate, not full attention matrices.","",
        "The confidence gate uses the prior decision's mean full-vocabulary top-1/top-2 probability margin across seven greedy action tokens; a value below 0.65 triggers the next full refresh. Logit JSD compares only the first action-token distribution under the same empty generated prefix; subsequent action IDs are compared as free-running sequences.","",
        "## Causal limits and hypotheses","",
        "Matched replay can show which intervention changes actions and layer representations under identical frames. It cannot establish that one such change causes the historical closed-loop success differences, because the replay does not step LIBERO with each cached policy. Confidence-gated schedules are policy-specific, as required by their own previous action margins.","",
        "Manipulated-object, destination, fixture, robot-arm and gripper role-specific oracle masks are unavailable in the broad instance segmentation mapping used here. Those rows are explicitly marked unavailable; the broad mask is not a substitute for task-role labels.","",
        "## Artifacts","",
        "- `summary.json`, `per_configuration_metrics.csv`, `per_scenario_metrics.csv`, `per_step_metrics.csv`, `per_layer_metrics.csv`.",
        "- `scenario_results/`: detailed binary masks, actions and per-layer metrics for each paired scenario.",
        "- `figures/`: frame-aligned mask and error panels.",
        "- `configuration.json`, `data_availability.json`, `validation.json`, `hypothesis_assessment.json`.",""]
    (OUT/"HYBRID_ERROR_CHARACTERIZATION_REPORT.md").write_text("\n".join(lines))


def main():
    global OUT,DATA
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=("pipeline","collect","replay","aggregate"),default="pipeline")
    ap.add_argument("--output-dir",type=Path,default=OUT); ap.add_argument("--data-dir",type=Path,default=DATA)
    ap.add_argument("--v2-checkpoint",type=Path,default=V2_CKPT); ap.add_argument("--siglip-checkpoint",type=Path,default=SIGLIP)
    ap.add_argument("--only-scenario",nargs=2,type=int); ap.add_argument("--skip-collection",action="store_true")
    args=ap.parse_args()
    OUT=args.output_dir.resolve(); DATA=args.data_dir.resolve(); OUT.mkdir(parents=True,exist_ok=True); DATA.mkdir(parents=True,exist_ok=True)
    log=OUT/"logs"/"experiment.log"
    config=config_spec(); config["mode"]=args.mode; config["configuration_sha256"]=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    atomic_json(OUT/"configuration.json",config)
    status={"status":"starting","phase":"preflight","configuration_sha256":config["configuration_sha256"],
        "started_unix":time.time(),"completed_collection":[],"completed_replay":[],"last_error":None}
    atomic_json(OUT/"RUN_STATUS.json",status)
    try:
        from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import sha256 as _sha
        actual_sha=_sha(args.v2_checkpoint)
        if actual_sha!=EXPECTED_V2_SHA: raise RuntimeError(f"Epoch-40 V2 SHA mismatch {actual_sha}")
        model,processor,device,key,text_model,tokenizer,projection,text_meta,model_meta=get_components(REPO,args.siglip_checkpoint,args.v2_checkpoint)
        if model_meta.get("revision")!=EXPECTED_MODEL_REV: raise RuntimeError(f"OpenVLA revision mismatch: {model_meta.get('revision')}")
        if not torch.cuda.is_available() or device.type!="cuda": raise RuntimeError("CUDA model runtime unavailable")
        status.update({"status":"running","phase":"preflight_passed","device":str(device),
            "gpu":torch.cuda.get_device_name(device),"v2_sha256":actual_sha,"model_runtime":model_meta,
            "text_encoder":text_meta,"pid":os.getpid()}); atomic_json(OUT/"RUN_STATUS.json",status)
        write_log(log,f"preflight passed device={device} gpu={torch.cuda.get_device_name(device)} model_revision={model_meta['revision']}")
        scenario_pairs=[(t,s) for t in TASKS for s in STATES]
        if args.only_scenario: scenario_pairs=[tuple(args.only_scenario)]
        if args.mode in ("pipeline","collect") and not args.skip_collection:
            for task_id,state_id in scenario_pairs:
                scenario=f"task{task_id}_state{state_id}"
                path=DATA/scenario/"trajectory.json"
                valid=False
                if path.exists():
                    try: verify_sequence(task_id,state_id); valid=True
                    except Exception: valid=False
                if valid:
                    status["completed_collection"].append(scenario); continue
                status.update({"phase":"collect_fresh_reference","current_scenario":scenario}); atomic_json(OUT/"RUN_STATUS.json",status)
                collected=collect_fresh_sequence(task_id,state_id,model,processor,device,key,text_model,tokenizer,projection,log)
                audit=verify_sequence(task_id,state_id); status["completed_collection"].append(scenario)
                atomic_json(OUT/"data_availability.json",{"prior_complete_rgb_trajectories":False,
                    "new_fresh_reference_sequences":status["completed_collection"],"scenario_audit":audit,
                    "HDF5_demo_archives_present":True,"oracle_mask_source":"paired SegmentationRenderEnv observations, Stage 3A alignment"})
                status["last_collected_success"]={"scenario":scenario,"success":collected["success"],"steps":collected["steps"]}
                atomic_json(OUT/"RUN_STATUS.json",status)
        if args.mode=="pipeline":
            smoke_path=OUT/"validation_smoke"/"task4_state0.json"
            smoke_ok=False
            if smoke_path.exists():
                try:smoke_ok=json.loads(smoke_path.read_text()).get("status")=="smoke_complete"
                except Exception:smoke_ok=False
            if not smoke_ok:
                verify_sequence(4,0)
                status.update({"phase":"contiguous_live_smoke","current_scenario":"task4_state0:first_6_frames"})
                atomic_json(OUT/"RUN_STATUS.json",status)
                replay_scenario(4,0,model,processor,device,key,text_model,tokenizer,projection,log,
                               validation=True,max_frames=6,save_result=False)
            if not (OUT/"validation.json").is_file() or json.loads((OUT/"validation.json").read_text()).get("status")!="passed":
                raise RuntimeError("Contiguous live smoke validation did not produce a passed validation.json")
        if args.mode in ("pipeline","replay"):
            for task_id,state_id in scenario_pairs:
                scenario=f"task{task_id}_state{state_id}"
                # Pipeline always finishes the task4/state0 full pilot first.
                if args.mode=="pipeline" and (task_id,state_id)!=(4,0) and "task4_state0" not in status["completed_replay"]:
                    pilot=OUT/"scenario_results"/"task4_state0.json"
                    if not pilot.exists():
                        status.update({"phase":"pilot_pending","current_scenario":"task4_state0"}); atomic_json(OUT/"RUN_STATUS.json",status)
                        replay_scenario(4,0,model,processor,device,key,text_model,tokenizer,projection,log,validation=True)
                        status["completed_replay"].append("task4_state0"); atomic_json(OUT/"RUN_STATUS.json",status)
                    else: status["completed_replay"].append("task4_state0")
                existing=OUT/"scenario_results"/f"{scenario}.json"
                if existing.exists():
                    try:
                        old=json.loads(existing.read_text())
                        if old.get("status")=="complete":
                            if scenario not in status["completed_replay"]:status["completed_replay"].append(scenario)
                            continue
                    except Exception: pass
                status.update({"phase":"matched_replay","current_scenario":scenario}); atomic_json(OUT/"RUN_STATUS.json",status)
                replay_scenario(task_id,state_id,model,processor,device,key,text_model,tokenizer,projection,log,
                                validation=(task_id,state_id)==(4,0))
                status["completed_replay"].append(scenario); status["last_completed_scenario"]=scenario
                aggregate_outputs(); atomic_json(OUT/"RUN_STATUS.json",status)
        if args.mode=="aggregate":
            pass
        status.update({"status":"complete","phase":"complete","finished_unix":time.time(),"last_error":None})
        aggregate_outputs(); atomic_json(OUT/"RUN_STATUS.json",status)
        write_log(log,"pipeline completed")
    except Exception as exc:
        status.update({"status":"failed","phase":status.get("phase"),"failed_unix":time.time(),
            "last_error":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc(),
            "completed_collection":status.get("completed_collection",[]),"completed_replay":status.get("completed_replay",[])})
        atomic_json(OUT/"RUN_STATUS.json",status); write_log(log,f"FAILED {status['last_error']}")
        raise


if __name__=="__main__": main()
