#!/usr/bin/env python3
"""Diagnostic-only PyTorch CPU/CUDA profiler for matched Fresh/B3/C2 prefills.

The script reuses the saved matched-input observations and the same per-image
full-refresh anchor setup as matched_prefill_profile.py. It writes one Chrome
trace and one shape-aggregated operator CSV per sample/mode. It is intentionally
opt-in because profiler traces perturb execution time.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

torch = None

HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[6]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def read_samples(path: Path):
    data = json.loads(path.read_text())
    samples = data.get("samples", data) if isinstance(data, dict) else data
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"No samples in {path}")
    return samples


def container_path(value: str) -> Path:
    path = Path(value)
    if path.is_file():
        return path
    marker = "/cache/worktrees/trackb-dense-grounding-v2/"
    raw = str(path)
    if marker in raw:
        candidate = Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2") / raw.split(marker, 1)[1]
        if candidate.is_file():
            return candidate
    return path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Instrumentation:
    """Scoped module/function ranges, with automatic restoration."""
    def __init__(self, model, hidden_module, capture_module):
        self.model = model
        self.hidden_module = hidden_module
        self.capture_module = capture_module
        self.handles = []
        self.originals = []
        self.active_contexts = {}

    def _hooks(self, module, label):
        key = id(module)
        def pre(_module, _args, _kwargs):
            ctx = torch.profiler.record_function(label)
            ctx.__enter__()
            torch.cuda.nvtx.range_push(label)
            self.active_contexts.setdefault(key, []).append(ctx)
        def post(_module, _args, _kwargs, _output):
            torch.cuda.nvtx.range_pop()
            self.active_contexts[key].pop().__exit__(None, None, None)
        self.handles.extend([
            module.register_forward_pre_hook(pre, with_kwargs=True),
            module.register_forward_hook(post, with_kwargs=True),
        ])

    def _wrap(self, obj, name, label):
        original = getattr(obj, name)
        def wrapped(*args, **kwargs):
            with torch.profiler.record_function(label):
                torch.cuda.nvtx.range_push(label)
                try:
                    return original(*args, **kwargs)
                finally:
                    torch.cuda.nvtx.range_pop()
        self.originals.append((obj, name, original))
        setattr(obj, name, wrapped)

    def __enter__(self):
        layers = self.model.language_model.model.layers
        for i, layer in enumerate(layers):
            self._hooks(layer, f"decoder.layer_{i:02d}")
            for name in ("input_layernorm", "post_attention_layernorm"):
                self._hooks(getattr(layer, name), f"decoder.layer_{i:02d}.{name}")
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                self._hooks(getattr(layer.self_attn, name), f"decoder.layer_{i:02d}.attn.{name}")
            for name in ("gate_proj", "up_proj", "down_proj"):
                self._hooks(getattr(layer.mlp, name), f"decoder.layer_{i:02d}.mlp.{name}")

        self._wrap(self.hidden_module, "make_rectangular_causal_mask", "hidden.mask_rectangular")
        self._wrap(self.hidden_module.NestedHiddenStateSchedule, "prune_after_layer", "hidden.c2_prune_after_layer")
        self._wrap(self.hidden_module, "active_attention_relevance", "attention.layer15_relevance")
        self._wrap(self.capture_module.InPlaceRollingKVCache, "update", "cache.inplace_index_copy_update")
        return self

    def __exit__(self, *_):
        for h in reversed(self.handles):
            h.remove()
        for obj, name, original in reversed(self.originals):
            setattr(obj, name, original)
        self.handles.clear()
        self.originals.clear()
        self.active_contexts.clear()


def write_operator_rows(prof, path: Path, sample, mode, capture_attention):
    events = prof.key_averages(group_by_input_shape=True)
    fields = ["sample_index", "task_id", "state_id", "step", "mode", "capture_attention",
              "operator", "input_shapes", "calls", "cpu_self_us", "cpu_total_us",
              "cuda_self_us", "cuda_total_us", "self_cpu_memory_bytes", "self_cuda_memory_bytes"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for event in events:
            writer.writerow({
                "sample_index": sample["sample_index"], "task_id": sample["task_id"],
                "state_id": sample["state_id"], "step": sample["step"], "mode": mode,
                "capture_attention": capture_attention, "operator": event.key,
                "input_shapes": json.dumps(event.input_shapes, separators=(",", ":")),
                "calls": event.count, "cpu_self_us": event.self_cpu_time_total,
                "cpu_total_us": event.cpu_time_total, "cuda_self_us": event.self_device_time_total,
                "cuda_total_us": event.device_time_total,
                "self_cpu_memory_bytes": event.self_cpu_memory_usage,
                "self_cuda_memory_bytes": event.self_device_memory_usage,
            })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-indices", default="0,17,35")
    parser.add_argument("--modes", default="Fresh,B3,C2")
    parser.add_argument("--capture-attention", choices=("enabled", "disabled"), default="enabled")
    parser.add_argument("--execute", action="store_true", help="required to run intrusive GPU profiling")
    args = parser.parse_args()
    samples = read_samples(args.manifest)
    selected_indices = {int(x) for x in args.sample_indices.split(",") if x.strip()}
    selected = [s for s in samples if int(s["sample_index"]) in selected_indices]
    if len(selected) != len(selected_indices):
        raise ValueError(f"Requested sample indices missing. Found {[s['sample_index'] for s in selected]}")
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    if any(mode not in {"Fresh", "B3", "C2"} for mode in modes):
        raise ValueError("Modes must be selected from Fresh,B3,C2")
    if not args.execute:
        print(json.dumps({"status": "preflight_only", "selected_samples": len(selected),
                          "modes": modes, "trace_count": len(selected) * len(modes),
                          "manifest_sha256": digest(args.manifest), "execute_required": True}, indent=2))
        return
    global torch
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
    from experiments.kv_cache.experiments.level1_level2_execution_optimization import run_level1_live as l1
    from experiments.kv_cache.experiments.level1_level2_execution_optimization import run_level2_hidden_state as l2
    from experiments.kv_cache.experiments.level1_level2_execution_optimization import hidden_state_skip as hidden
    from experiments.kv_cache.experiments.level1_level2_execution_optimization import inplace_kv_cache as storage_module
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.fast_inference import fast_policy_call_with_ids, shallow_prefill_cache
    from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import GripperKeypointHead
    from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
    from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache
    from experiments.kv_cache.experiments.stage3b_oracle_full_kv_matrix import make_env_and_task

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    model, processor, dino, runtime, head, det_conf, _, _ = l1.load_models(core, GripperKeypointHead)
    original_block = {k: v.detach().clone() for k, v in dino.blocks[23].state_dict().items()}
    e3_block = runtime["e3_payload"]["block"]
    action_key = runtime["unnorm_key"]
    capture_attention = args.capture_attention == "enabled"

    def prompt_for(task_id):
        task, _states, env = make_env_and_task(int(task_id))
        try:
            return f"In: What action should the robot take to {task.language.lower()}?\nOut:"
        finally:
            env.close()

    def call(image, prompt, intervention=None):
        return fast_policy_call_with_ids(model, processor, image, prompt, device, action_key,
            intervention=intervention, clone_prefill=False, monitor=False)

    completed = []
    for sample in selected:
        npz = container_path(sample["diagnostic_npz"])
        with np.load(npz, allow_pickle=False) as z:
            image = np.asarray(z["policy_input_rgb"], dtype=np.uint8)
            mask = np.asarray(z["fresh_mask"], dtype=bool)
        if image.shape != (224, 224, 3) or mask.shape != (256,):
            raise ValueError(f"Unexpected sample shape in {npz}")
        prompt = prompt_for(sample["task_id"])
        dino.blocks[23].load_state_dict(e3_block, strict=True)
        previous_npz = npz.parent / f"decision_{int(sample['step']) - 1:04d}.npz"
        if int(sample["step"]) > 0 and previous_npz.is_file():
            with np.load(previous_npz, allow_pickle=False) as z:
                prior_rgb = np.asarray(z["policy_input_rgb"], dtype=np.uint8)
        else:
            prior_rgb = image
        sidecar = RefreshAttentionSidecar(model)
        call(prior_rgb, prompt, sidecar)
        relevance = np.asarray(sidecar.scores, dtype=np.float32).copy()
        anchor, _, _ = call(image, prompt)
        anchor_cache = clone_prefill_cache(anchor["cache"])
        layout = dict(anchor["layout"])
        for mode in modes:
            dino.blocks[23].load_state_dict(original_block if mode == "Fresh" else e3_block, strict=True)
            context = None
            patch = None
            source = None
            if mode != "Fresh":
                source = clone_prefill_cache(anchor_cache)
                store = storage_module.InPlaceRollingKVCache(32)
                store.initialize_from_full_refresh(source)
                if mode == "B3":
                    l1.ACTIVE.clear(); l1.ACTIVE.update({"arm":"B3_matched", "arm_config":l1.ARMS["B3_S1_true_inplace"],
                        "inplace_store":store, "buffer_pool":None, "call_extras":[], "outside_cache_clone_ms":[],
                        "latest_attention":relevance, "head":head, "detector_threshold":det_conf})
                    from experiments.kv_cache.experiments.e3_global_hybrid_r5.p4_execution_optimization import PersistentRollingBufferPool
                    patch = l1.install_runtime(core, type("DetectorOps", (), {}), head, det_conf,
                        PersistentRollingBufferPool, storage_module.InPlaceRollingKVCache,
                        fast_policy_call_with_ids, shallow_prefill_cache, smoke=False)
                    context = core.AdaptiveRollingKVSkip(model, source, layout, capture_attention=capture_attention)
                    context.set_mask(mask)
                else:
                    l1.ACTIVE.clear(); l1.ACTIVE.update({"arm":"C2_matched", "arm_config":{"manager":"inplace"},
                        "inplace_store":store, "buffer_pool":None, "call_extras":[], "outside_cache_clone_ms":[],
                        "latest_attention":relevance, "head":head, "detector_threshold":det_conf})
                    patch, _ = l2.prep_runtime(core, l1, hidden, "c2", model, processor, dino,
                        runtime, head, det_conf, storage_module.InPlaceRollingKVCache,
                        fast_policy_call_with_ids, shallow_prefill_cache, smoke=False,
                        diagnostic_snapshot=False, out_dir=output)
                    l1.ACTIVE["latest_attention"] = relevance
                    schedule = hidden.NestedHiddenStateSchedule(int(layout["prefill_length"]), ~mask,
                        relevance, visual_start=int(layout["visual"][0]),
                        schedule=((2,.25),(6,.50),(9,.75),(11,1.0)))
                    context = hidden.HiddenStateSkipContext(model, source, layout, mask, schedule, store,
                        capture_attention=capture_attention,
                        expected_decode_calls=max(0, int(model.get_action_dim(action_key))-1))
                    context.set_mask(mask)
            stem = f"sample_{int(sample['sample_index']):03d}_{mode.lower()}"
            profile = None
            try:
                with Instrumentation(model, hidden, storage_module) as instrumentation:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA], record_shapes=True,
                            profile_memory=True, with_stack=False) as profile:
                        with torch.inference_mode():
                            call(image, prompt, context)
                    trace_path = output / f"{stem}.json"
                    profile.export_chrome_trace(str(trace_path))
                    write_operator_rows(profile, output / f"{stem}_operators.csv", sample, mode, capture_attention)
                completed.append({"sample_index":sample["sample_index"],"mode":mode,
                    "trace":trace_path.name,"operators":f"{stem}_operators.csv","status":"complete"})
            finally:
                if patch is not None:
                    if mode == "B3": patch["restore"]()
                    else: patch["patch"]["restore"]()
        (output / "RUN_STATUS.json").write_text(json.dumps({"status":"in_progress", "completed":completed,
            "selected_samples":[s["sample_index"] for s in selected], "modes":modes,
            "capture_attention":capture_attention,"manifest_sha256":digest(args.manifest)},indent=2)+"\n")
    (output / "RUN_STATUS.json").write_text(json.dumps({"status":"complete", "completed":completed,
        "selected_samples":[s["sample_index"] for s in selected], "modes":modes,
        "capture_attention":capture_attention,"manifest_sha256":digest(args.manifest),
        "trace_note":"intrusive PyTorch profiler traces; do not use their elapsed time as production latency"},indent=2)+"\n")
    print(json.dumps({"status":"complete","trace_count":len(completed),"output":str(output)},indent=2))


if __name__ == "__main__":
    main()
