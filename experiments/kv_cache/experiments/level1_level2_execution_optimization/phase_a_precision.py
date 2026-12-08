#!/usr/bin/env python3
"""P0-matched numerical/runtime follow-up for selective K/V projections.

The script uses saved P0 RGB/masks, creates one same-observation Fresh source,
then measures independent selective calls. It never changes model weights or
the default OpenVLA path. Modes are deliberately opt-in and restored after each
call.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
import types
from contextlib import AbstractContextManager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve()
REPO = HERE.parents[4]
P0 = REPO / "experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P0_numerical_parity"
OUT = REPO / "experiments/kv_cache/outputs/level1_level2_execution_optimization/A_precision_followup"
RP_CKPT = Path("/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_robotics_prompts/checkpoints/best_development.pt")
BUCKETS = (32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 384)


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True, default=str); f.write("\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_csv(path: Path, rows):
    rows = list(rows)
    if not rows: return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader(); w.writerows(rows); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def js_logits(a, b):
    a = a.float().reshape(-1); b = b.float().reshape(-1)
    la = torch.log_softmax(a, -1); lb = torch.log_softmax(b, -1)
    pa, pb = la.exp(), lb.exp(); lm = ((pa + pb) * 0.5).clamp_min(1e-30).log()
    return float((0.5 * ((pa * (la - lm)).sum() + (pb * (lb - lm)).sum())).item())


def select_balanced_latency_samples(rows, per_task_family=6):
    """Select deterministic, temporally spread P0 records per task/model family."""
    strata = {}
    for row in rows:
        family = "original" if row["arm"].startswith("A_") else "robotics"
        strata.setdefault((int(row["task_id"]), family), []).append(row)
    selected = []
    for group in sorted(strata):
        candidates = sorted(strata[group], key=lambda r: (int(r["step"]), r["sample_id"]))
        if len(candidates) < per_task_family:
            raise ValueError(f"Insufficient P0 observations in stratum {group}: {len(candidates)}")
        indices = np.linspace(0, len(candidates)-1, per_task_family, dtype=int)
        selected.extend(candidates[int(i)] for i in indices)
    ids = [r["sample_id"] for r in selected]
    if len(ids) != len(set(ids)):
        raise ValueError("Balanced P0 sample selection contains duplicate observations")
    return selected


class PrecisionPatch(AbstractContextManager):
    """Opt-in K/V projection mode, scoped only to this prefill/generation call."""
    def __init__(self, model, mode: str, fresh_visual_rows: int):
        self.model = model; self.mode = mode; self.n_visual = int(fresh_visual_rows)
        self.restore = []; self.rows = []

    def __enter__(self):
        if self.mode == "A0_bf16_native": return self
        layers = self.model.language_model.model.layers
        for li, layer in enumerate(layers):
            for kind in ("k", "v"):
                proj = getattr(layer.self_attn, f"{kind}_proj")
                old_forward = proj.forward
                def replacement(module, x, old_forward=old_forward, li=li, kind=kind):
                    # Normal one-token action decoding stays entirely on the
                    # installed policy path; only selective prefill projection
                    # rows are subject to the experimental mode.
                    if x.ndim != 3 or x.shape[1] <= 1 or self.n_visual <= 0:
                        return old_forward(x)
                    if self.mode == "A3_bucketed_padded":
                        physical = next((b for b in BUCKETS if b >= x.shape[1]), None)
                        if physical is None: raise RuntimeError(f"No configured projection bucket for {x.shape[1]} rows")
                        pad = physical - x.shape[1]
                        xp = F.pad(x, (0, 0, 0, pad)) if pad else x
                        out = old_forward(xp)[:, :x.shape[1], :]
                        self.rows.append({"layer": li, "projection": kind, "logical_rows": int(x.shape[1]),
                                          "physical_rows": int(physical), "padding_rows": int(pad)})
                        return out
                    if self.mode == "A2_no_reduced_bf16_reduction":
                        matmul = torch.backends.cuda.matmul
                        if not hasattr(matmul, "allow_bf16_reduced_precision_reduction"):
                            raise RuntimeError("Installed PyTorch backend exposes no BF16 reduced-reduction control")
                        prior = matmul.allow_bf16_reduced_precision_reduction
                        matmul.allow_bf16_reduced_precision_reduction = False
                        try: out = old_forward(x)
                        finally: matmul.allow_bf16_reduced_precision_reduction = prior
                        self.rows.append({"layer": li, "projection": kind, "logical_rows": int(x.shape[1]),
                                          "physical_rows": int(x.shape[1]), "padding_rows": 0,
                                          "backend_flag_supported": True, "prior_flag": prior,
                                          "flag_during_projection": False})
                        return out
                    if self.mode == "A1_fp32_runtime_conversion":
                        # Keep baseline output for nonvisual positions. Replace
                        # only selected visual rows using FP32 weights/inputs,
                        # then cast to the policy cache dtype.
                        baseline = old_forward(x)
                        lo, hi = 1, min(1 + self.n_visual, x.shape[1])
                        vis = x[:, lo:hi, :]
                        w = module.weight.float()
                        bias = module.bias.float() if module.bias is not None else None
                        corrected = F.linear(vis.float(), w, bias).to(dtype=baseline.dtype)
                        out = baseline.clone(); out[:, lo:hi, :] = corrected
                        self.rows.append({"layer": li, "projection": kind, "logical_rows": int(x.shape[1]),
                                          "physical_rows": int(x.shape[1] + (hi-lo)), "fp32_visual_rows": int(hi-lo),
                                          "weight_conversion": "runtime per projection call"})
                        return out
                    raise ValueError(f"Unknown precision mode {self.mode}")
                proj.forward = types.MethodType(replacement, proj)
                self.restore.append((proj, old_forward))
        return self

    def __exit__(self, *_):
        for module, forward in self.restore: module.forward = forward
        self.restore.clear()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="bounded smoke only; omit for all 108 records")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--phase", choices=("preflight", "benchmark", "aged", "repeated"), default="preflight")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((P0 / "observation_manifest.json").read_text())
    samples = manifest["rows"][:args.limit] if args.limit else manifest["rows"]
    if len(samples) < 1: raise RuntimeError("P0 observation manifest is empty")
    for row in samples:
        path = Path(row["artifact_path"])
        if not path.is_file(): raise FileNotFoundError(path)
        if sha256(path) != row["artifact_sha256"]: raise RuntimeError(f"P0 source artifact hash mismatch: {path}")
    if args.phase == "preflight":
        report = {"status": "passed", "p0_manifest_rows": len(manifest["rows"]), "bounded_rows_checked": len(samples),
            "artifact_sha256_verified": True, "precision_modes": ["A0_bf16_native", "A1_fp32_runtime_conversion", "A2_no_reduced_bf16_reduction", "A3_bucketed_padded"],
            "pytorch_bf16_accumulation_control": hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"),
            "bucket_rows": list(BUCKETS), "reference_source_commit": "d11f55ec6bb7d2340f3c8936250ebda66cfa66e7"}
        atomic_json(OUT / "preflight_validation.json", report); print(json.dumps(report, indent=2)); return

    if not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable")
    import sys
    sys.path.insert(0, str(REPO))
    from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
    from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip
    from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
    from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache
    from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import seed_everything

    if args.phase == "aged":
        # Reconstruct the authentic P0 rolling source by replaying every saved
        # policy-input RGB and its historical mask in order. The eight target
        # rows are exactly the previously divergent action-sequence cases.
        p0_csv = P0 / "action_distribution_comparison.csv"
        with p0_csv.open(newline="") as f:
            divergent = [r for r in csv.DictReader(f) if r["action_token_ids_equal"].lower() == "false"]
        if len(divergent) != 8:
            raise RuntimeError(f"Expected the eight published P0 divergent rows, found {len(divergent)}")
        by_sample = {r["sample_id"]: r for r in manifest["rows"]}
        targets = [by_sample[r["sample_id"]] for r in divergent]
        out_csv = OUT / "aged_cache_divergent_cases.csv"
        status_path = OUT / "RUN_STATUS.json"
        rows = []
        if args.resume and out_csv.is_file():
            with out_csv.open(newline="") as f: rows = list(csv.DictReader(f))
        complete_ids = {r["sample_id"] for r in rows if r.get("status") == "complete"}
        model, processor, dino, runtime = core.base.load_components()
        device = torch.device("cuda:0")
        key = core.base.resolve_unnorm_key(model, "libero_spatial")
        rp_payload = torch.load(RP_CKPT, map_location="cpu", weights_only=False)
        prompts = {}
        for tid in (4, 5, 7):
            task, _, env = core.make_env_and_task(tid)
            prompts[tid] = task.language
            env.close()
        if sha256(RP_CKPT) != "631836a645eccc5a6c7bb3b1913f0ba24384f87a83458871ee2cec06ca6b664a":
            raise RuntimeError("E3-RP checkpoint checksum differs from its published manifest")
        mode_order = ("A0_bf16_native", "A1_fp32_runtime_conversion",
                      "A2_no_reduced_bf16_reduction", "A3_bucketed_padded")
        completed_groups = 0
        for target in targets:
            sid = target["sample_id"]
            if sid in complete_ids:
                continue
            arm, task_id, state_id, target_step = target["arm"], int(target["task_id"]), int(target["state_id"]), int(target["step"])
            artifact_dir = Path(target["artifact_path"]).parent
            payload = runtime["e3_payload"] if arm.startswith("A_") else rp_payload
            dino.blocks[23].load_state_dict(payload["block"], strict=True)
            prompt = f"In: What action should the robot take to {prompts[task_id].lower()}?\nOut:"
            rolling = None; layout = None
            source_steps = np.full(256, -1, dtype=np.int32)
            # Recreate the exact rolling source at the target using the saved
            # sequence. Saved selection masks are inputs; no new selection or
            # labels are inferred in this replay.
            for step in range(target_step + 1):
                path = artifact_dir / f"decision_{step:04d}.npz"
                if not path.is_file():
                    raise FileNotFoundError(f"Cannot reconstruct aged source; missing P0 decision {path}")
                with np.load(path, allow_pickle=False) as z:
                    image = np.asarray(z["policy_input_rgb"], dtype=np.uint8)
                    mask = np.asarray(z["fresh_mask"], dtype=bool)
                    recorded_sources = np.asarray(z["source_steps"], dtype=np.int32)
                if image.shape != (224, 224, 3) or mask.shape != (256,) or recorded_sources.shape != (256,):
                    raise RuntimeError(f"Bad P0 replay artifact geometry at {path}")
                seed_everything(7)
                if step == 0:
                    warm, _, _ = _policy_call(model, processor, image, prompt, device,
                                              key, monitor=False)
                    rolling = clone_prefill_cache(warm["cache"])
                    layout = dict(warm["layout"])
                    source_steps[:] = 0
                    if not np.array_equal(source_steps, recorded_sources):
                        raise RuntimeError(f"Initial full-refresh source-step map differs at {path}")
                elif step < target_step:
                    manager = AdaptiveRollingKVSkip(model, rolling, layout, capture_attention=False)
                    manager.set_mask(mask)
                    warm, _, _ = _policy_call(model, processor, image, prompt, device,
                                              key, manager, monitor=False)
                    manager.validate(warm["cache"])
                    rolling = warm["cache"]
                    source_steps[mask] = step
                    if not np.array_equal(source_steps, recorded_sources):
                        raise RuntimeError(f"Reconstructed source-step map diverges before target {sid} at step {step}")
                else:
                    expected_sources = source_steps.copy()
                    expected_sources[mask] = step
                    provenance_match = bool(np.array_equal(expected_sources, recorded_sources))
                    if not provenance_match:
                        raise RuntimeError(f"Reconstructed source-step map differs from P0 record for {sid}")
                    fresh, fresh_ms, _ = _policy_call(model, processor, image, prompt, device,
                                                     key, monitor=False)
                    for mode in mode_order:
                        source = clone_prefill_cache(rolling)
                        manager = AdaptiveRollingKVSkip(model, source, layout, capture_attention=False)
                        manager.set_mask(mask)
                        seed_everything(7); torch.cuda.reset_peak_memory_stats(device)
                        patch = PrecisionPatch(model, mode, int(mask.sum()))
                        with patch:
                            pred, elapsed_ms, _ = _policy_call(model, processor, image, prompt, device,
                                                              key, manager, monitor=False)
                        manager.validate(pred["cache"])
                        logits_delta = (pred["logits"].float() - fresh["logits"].float()).abs()
                        ref_first = fresh["logits"].float().reshape(-1, fresh["logits"].shape[-1])[-1]
                        got_first = pred["logits"].float().reshape(-1, pred["logits"].shape[-1])[-1]
                        rows.append({"status": "complete", "sample_id": sid, "arm": arm,
                            "task_id": task_id, "state_id": state_id, "step": target_step,
                            "mode": mode, "aged_source_reconstruction": True,
                            "reconstructed_source_step_map_matches_saved_artifact": provenance_match,
                            "source_age_mean_before_target": float((target_step - source_steps).mean()),
                            "source_age_max_before_target": int((target_step - source_steps).max()),
                            "fresh_source_latency_ms": fresh_ms, "selective_policy_call_latency_ms": elapsed_ms,
                            "selected_visual_rows": int(mask.sum()),
                            "exact_actions_vs_fresh": pred["action_token_ids"] == fresh["action_token_ids"],
                            "action_tokens": json.dumps(pred["action_token_ids"]),
                            "policy_action_max_abs_vs_fresh": float(np.max(np.abs(pred["policy_action"] - fresh["policy_action"]))),
                            "prefill_logit_mae_vs_fresh": float(logits_delta.mean()),
                            "prefill_logit_max_abs_vs_fresh": float(logits_delta.max()),
                            "first_action_js_vs_fresh": js_logits(ref_first, got_first),
                            "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                            "projection_patch_rows": json.dumps(patch.rows)})
                        atomic_csv(out_csv, rows)
                        atomic_json(status_path, {"status": "running", "phase": "A_precision_followup",
                            "stage": "aged_cache_divergent_replay", "completed_target_samples": len(complete_ids),
                            "target_samples": len(targets), "completed_mode_rows": len(rows),
                            "target_mode_rows": len(targets) * len(mode_order), "active_sample": sid,
                            "resume_command": f"python {HERE} --phase aged --resume", "updated_unix": time.time()})
                        del pred, manager
                    # A target row is complete only after all four modes were
                    # atomically appended.
                    complete_ids.add(sid); completed_groups += 1
                    break
            print(f"A aged reconstruction {len(complete_ids)}/{len(targets)} targets; last={sid}", flush=True)
        atomic_json(status_path, {"status": "aged_replay_complete", "phase": "A_precision_followup",
            "stage": "aged_cache_divergent_replay", "completed_target_samples": len(complete_ids),
            "completed_mode_rows": len(rows), "target_mode_rows": len(targets) * len(mode_order),
            "updated_unix": time.time()})
        print(json.dumps({"status": "aged_replay_complete", "targets": len(complete_ids), "rows": len(rows)}))
        return

    model, processor, dino, runtime = core.base.load_components()
    device = torch.device("cuda:0")
    key = core.base.resolve_unnorm_key(model, "libero_spatial")
    original_payload = runtime["e3_payload"]
    rp_payload = torch.load(RP_CKPT, map_location="cpu", weights_only=False) if RP_CKPT.is_file() else None
    if rp_payload is None and any(r["arm"].startswith("B_") for r in samples):
        raise FileNotFoundError(f"P0 E3-RP checkpoint missing: {RP_CKPT}")
    prompts = {}
    for tid in (4, 5, 7):
        task, _, env = core.make_env_and_task(tid); prompts[tid] = task.language; env.close()
    if args.phase == "repeated":
        # Paired latency recheck: six deterministic observations per task ×
        # checkpoint family, three randomized mode orders, and one excluded
        # warmup per mode. A single same-image Fresh prefill supplies every
        # mode's source cache, so only the precision mode varies.
        selected = select_balanced_latency_samples(manifest["rows"], 6)
        if len(selected) != 36 or len({r["sample_id"] for r in selected}) != 36:
            raise RuntimeError(f"Expected 36 balanced paired observations, got {len(selected)}")
        modes = ("A0_bf16_native", "A1_fp32_runtime_conversion",
                 "A2_no_reduced_bf16_reduction", "A3_bucketed_padded")
        by_id = {r["sample_id"]: r for r in manifest["rows"]}
        mode_payloads = {"original": runtime["e3_payload"], "robotics": rp_payload}
        out_csv = OUT / "repeated_latency_recheck.csv"
        status_path = OUT / "RUN_STATUS.json"
        rows = []
        if args.resume and out_csv.is_file():
            with out_csv.open(newline="") as f: rows = list(csv.DictReader(f))
        complete = {(r["sample_id"], int(r["repeat"]), r["mode"])
                    for r in rows if r.get("status") == "complete"}
        rng = random.Random(20261207)
        try:
            # One warmup call for each mode on one representative original-E3
            # image; warmup rows are never included in the timing table.
            warm = next(r for r in selected if r["arm"].startswith("A_"))
            with np.load(warm["artifact_path"], allow_pickle=False) as z:
                warm_image = np.asarray(z["policy_input_rgb"], dtype=np.uint8)
                warm_mask = np.asarray(z["fresh_mask"], dtype=bool)
            dino.blocks[23].load_state_dict(runtime["e3_payload"]["block"], strict=True)
            warm_prompt = f"In: What action should the robot take to {prompts[int(warm['task_id'])].lower()}?\\nOut:"
            seed_everything(7)
            warm_fresh, _, _ = _policy_call(model, processor, warm_image, warm_prompt, device, key, monitor=False)
            for mode in modes:
                warm_manager = AdaptiveRollingKVSkip(model, clone_prefill_cache(warm_fresh["cache"]),
                    dict(warm_fresh["layout"]), capture_attention=False)
                warm_manager.set_mask(warm_mask)
                seed_everything(7)
                with PrecisionPatch(model, mode, int(warm_mask.sum())):
                    _policy_call(model, processor, warm_image, warm_prompt, device, key,
                                 warm_manager, monitor=False)
                torch.cuda.synchronize(device)
                del warm_manager
            for obs_index, sample in enumerate(selected):
                sid = sample["sample_id"]
                with np.load(sample["artifact_path"], allow_pickle=False) as z:
                    image = np.asarray(z["policy_input_rgb"], dtype=np.uint8)
                    mask = np.asarray(z["fresh_mask"], dtype=bool)
                if image.shape != (224, 224, 3) or mask.shape != (256,):
                    raise RuntimeError(f"Bad paired-recheck geometry for {sid}")
                family = "original" if sample["arm"].startswith("A_") else "robotics"
                dino.blocks[23].load_state_dict(mode_payloads[family]["block"], strict=True)
                prompt = f"In: What action should the robot take to {prompts[int(sample['task_id'])].lower()}?\\nOut:"
                seed_everything(7)
                fresh, fresh_ms, _ = _policy_call(model, processor, image, prompt, device, key, monitor=False)
                for repeat in range(3):
                    order = list(modes); rng.shuffle(order)
                    for order_index, mode in enumerate(order):
                        row_key = (sid, repeat, mode)
                        if row_key in complete:
                            continue
                        manager = AdaptiveRollingKVSkip(model,
                            clone_prefill_cache(fresh["cache"]), dict(fresh["layout"]), capture_attention=False)
                        manager.set_mask(mask)
                        seed_everything(7); torch.cuda.reset_peak_memory_stats(device)
                        with PrecisionPatch(model, mode, int(mask.sum())):
                            pred, elapsed_ms, _ = _policy_call(model, processor, image, prompt,
                                device, key, manager, monitor=False)
                        manager.validate(pred["cache"])
                        logit_delta = (pred["logits"].float() - fresh["logits"].float()).abs()
                        ref_first = fresh["logits"].float().reshape(-1, fresh["logits"].shape[-1])[-1]
                        got_first = pred["logits"].float().reshape(-1, pred["logits"].shape[-1])[-1]
                        row = {"status":"complete","sample_id":sid,"arm":sample["arm"],
                            "task_id":int(sample["task_id"]),"state_id":int(sample["state_id"]),
                            "step":int(sample["step"]),"repeat":repeat,"randomized_order_index":order_index,
                            "mode":mode,"warmup_excluded":True,"selected_visual_rows":int(mask.sum()),
                            "fresh_source_latency_ms":float(fresh_ms),"selective_latency_ms":float(elapsed_ms),
                            "exact_actions_vs_fresh":pred["action_token_ids"]==fresh["action_token_ids"],
                            "policy_action_max_abs_vs_fresh":float(np.max(np.abs(pred["policy_action"]-fresh["policy_action"]))),
                            "prefill_logit_mae_vs_fresh":float(logit_delta.mean()),
                            "first_action_js_vs_fresh":js_logits(ref_first,got_first),
                            "peak_gpu_allocated_bytes":int(torch.cuda.max_memory_allocated(device))}
                        rows.append(row); complete.add(row_key); atomic_csv(out_csv, rows)
                        atomic_json(status_path,{"status":"running","phase":"A_precision_followup",
                            "stage":"randomized_latency_recheck","completed_rows":len(rows),
                            "target_rows":36*3*4,"active_sample":sid,"active_repeat":repeat,
                            "updated_unix":time.time(),"resume_command":f"python {HERE} --phase repeated --resume"})
                        del pred, manager
                if obs_index % 6 == 5:
                    print(f"A repeated latency: {len(complete)}/{36*3*4} mode rows; observations {obs_index+1}/36",flush=True)
            atomic_json(status_path,{"status":"repeated_latency_complete","phase":"A_precision_followup",
                "stage":"randomized_latency_recheck","completed_rows":len(rows),"target_rows":36*3*4,
                "selected_observations":len(selected),"warmup_calls_per_mode":1,"updated_unix":time.time()})
            print(json.dumps({"status":"repeated_latency_complete","observations":len(selected),"rows":len(rows)}))
        except BaseException as exc:
            atomic_json(status_path,{"status":"failed_resumable","phase":"A_precision_followup",
                "stage":"randomized_latency_recheck","error":repr(exc),"completed_rows":len(rows),
                "target_rows":36*3*4,"updated_unix":time.time(),
                "resume_command":f"python {HERE} --phase repeated --resume"})
            raise
        return
    out_csv = OUT / "precision_latency_comparison.csv"
    status_path = OUT / "RUN_STATUS.json"
    rows = []
    if args.resume and out_csv.is_file():
        with out_csv.open(newline="") as f: rows = list(csv.DictReader(f))
    completed = {r["sample_id"] for r in rows if r["mode"] == "A3_bucketed_padded"}
    modes = ("A0_bf16_native", "A1_fp32_runtime_conversion", "A2_no_reduced_bf16_reduction", "A3_bucketed_padded")
    try:
        for si, sample in enumerate(samples):
            sid = sample["sample_id"]
            if sid in completed: continue
            with np.load(sample["artifact_path"], allow_pickle=False) as z:
                image = np.asarray(z["policy_input_rgb"], dtype=np.uint8)
                mask = np.asarray(z["fresh_mask"], dtype=bool)
            if image.shape != (224, 224, 3) or mask.shape != (256,): raise RuntimeError(f"Bad P0 image/mask: {sid}")
            payload = original_payload if sample["arm"].startswith("A_") else rp_payload
            dino.blocks[23].load_state_dict(payload["block"], strict=True)
            prompt = f"In: What action should the robot take to {prompts[int(sample['task_id'])].lower()}?\nOut:"
            seed_everything(7)
            fresh, fresh_ms, _ = _policy_call(model, processor, image, prompt, device, key, monitor=False)
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=device)
            for mode in modes:
                # Each arm receives its own cache clone and identical RNG state.
                manager = AdaptiveRollingKVSkip(model, clone_prefill_cache(fresh["cache"]), dict(fresh["layout"]),
                                                capture_attention=False)
                manager.set_mask(mask)
                seed_everything(7); torch.cuda.reset_peak_memory_stats(device)
                patch = PrecisionPatch(model, mode, int(mask.sum()))
                with patch:
                    pred, elapsed_ms, _ = _policy_call(model, processor, image, prompt, device, key, manager, monitor=False)
                manager.validate(pred["cache"])
                if pred["action_token_ids"] != fresh["action_token_ids"] and mode == "A0_bf16_native":
                    pass
                logits_ref = fresh["logits"].float(); logits = pred["logits"].float()
                logit_delta = (logits - logits_ref).abs()
                ref_first = logits_ref.reshape(-1, logits_ref.shape[-1])[-1]
                got_first = logits.reshape(-1, logits.shape[-1])[-1]
                rows.append({"sample_id": sid, "arm": sample["arm"], "task_id": sample["task_id"],
                    "state_id": sample["state_id"], "step": sample["step"], "mode": mode,
                    "policy_prefill_length": pred["prefill_length"], "selected_visual_rows": int(mask.sum()),
                    "projected_k_rows_per_layer": manager.diag["rows_by_layer"][0]["k_projected_rows"],
                    "physical_projection_rows_per_layer_mean": float(np.mean([r["physical_rows"] for r in patch.rows])) if patch.rows else None,
                    "padding_rows_per_layer_mean": float(np.mean([r.get("padding_rows", 0) for r in patch.rows])) if patch.rows else 0,
                    "fresh_source_latency_ms": fresh_ms, "selective_policy_call_latency_ms": elapsed_ms,
                    "exact_actions_vs_fresh": pred["action_token_ids"] == fresh["action_token_ids"],
                    "action_tokens": json.dumps(pred["action_token_ids"]),
                    "policy_action_max_abs_vs_fresh": float(np.max(np.abs(pred["policy_action"] - fresh["policy_action"]))),
                    "prefill_logit_mae_vs_fresh": float(logit_delta.mean()), "prefill_logit_max_abs_vs_fresh": float(logit_delta.max()),
                    "first_action_js_vs_fresh": js_logits(ref_first, got_first),
                    "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                    "projection_patch_rows": json.dumps(patch.rows)})
                atomic_csv(out_csv, rows)
                atomic_json(status_path, {"status": "running", "phase": "A_precision_followup", "stage": "same_observation_replay",
                    "completed_mode_rows": len(rows), "target_mode_rows": len(samples) * len(modes), "active_sample": sid,
                    "updated_unix": time.time(), "resume_command": f"python {HERE} --phase benchmark --resume"})
                del pred, manager; torch.cuda.empty_cache()
            completed.add(sid)
            print(f"A progress {len(completed)}/{len(samples)} samples; last={sid}", flush=True)
    except BaseException as exc:
        atomic_json(status_path, {"status": "failed_resumable", "phase": "A_precision_followup", "active_error": repr(exc),
            "completed_mode_rows": len(rows), "target_mode_rows": len(samples) * len(modes),
            "resume_command": f"python {HERE} --phase benchmark --resume", "updated_unix": time.time()})
        raise
    atomic_json(status_path, {"status": "benchmark_complete_pending_analysis", "phase": "A_precision_followup",
        "completed_samples": len(completed), "completed_mode_rows": len(rows), "target_mode_rows": len(samples) * len(modes),
        "updated_unix": time.time(), "next": "analyze A metrics, then reconstruct aged caches for eight divergent P0 cases"})
    print(json.dumps({"status": "benchmark_complete_pending_analysis", "samples": len(completed), "rows": len(rows)}))


if __name__ == "__main__": main()
