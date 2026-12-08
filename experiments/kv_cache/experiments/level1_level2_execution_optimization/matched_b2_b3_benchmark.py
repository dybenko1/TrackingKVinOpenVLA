#!/usr/bin/env python3
"""Bounded, matched RGB/mask B2-vs-B3 execution timing audit.

This diagnostic reuses saved B2/B3 decisions, requires exact paired RGB and
mask agreement, builds one full-prefill anchor per RGB outside the timer, and
restores an identical anchor before every measured repeat. It does not alter
policy defaults or run the LIBERO simulator. Execute only in the validated
Jetson container with exclusive GPU access.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import inspect
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = Path(os.environ.get("B2B3_MATCHED_OUT", "/opt/openvla/cache/diagnostics/b2_b3_matched"))
SOURCE = ROOT / "experiments/kv_cache/outputs/level1_level2_execution_optimization/B_level1_true_inplace/episodes"
CONTAINER_PREFIX = "/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/"
ARMS = ("B2_S1_P4_O1O2O3", "B3_S1_true_inplace")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def artifact_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute() and str(p).startswith(CONTAINER_PREFIX):
        p = ROOT / str(p)[len(CONTAINER_PREFIX):]
    elif not p.is_absolute():
        p = ROOT / p
    if not p.is_file():
        raise FileNotFoundError(f"Saved decision artifact missing: {raw} -> {p}")
    return p


def records_by_key(arm: str) -> dict:
    out = {}
    for path in SOURCE.joinpath(arm).glob("task*_state*.json"):
        episode = json.loads(path.read_text())
        for row in episode.get("records", []):
            if row.get("diagnostic_artifact"):
                key = (int(row["task_id"]), int(row["state_id"]), int(row["step"]))
                out[key] = row
    return out


def select_pairs(per_scenario: int) -> list[dict]:
    b2, b3 = (records_by_key(a) for a in ARMS)
    candidates = []
    for key in sorted(set(b2) & set(b3)):
        r2, r3 = b2[key], b3[key]
        if r2.get("policy_rgb_sha256") != r3.get("policy_rgb_sha256"):
            continue
        p2, p3 = artifact_path(r2["diagnostic_artifact"]), artifact_path(r3["diagnostic_artifact"])
        with np.load(p2, allow_pickle=False) as z2, np.load(p3, allow_pickle=False) as z3:
            if not np.array_equal(z2["policy_input_rgb"], z3["policy_input_rgb"]):
                continue
            if not np.array_equal(z2["fresh_mask"], z3["fresh_mask"]):
                continue
            if z2["fresh_mask"].shape != (256,) or z2["policy_input_rgb"].shape != (224, 224, 3):
                continue
        candidates.append((key, r2, r3, p2, p3))
    selected = []
    for task in (4, 5, 7):
        for state in (0, 1, 2):
            rows = [x for x in candidates if x[0][:2] == (task, state)]
            if len(rows) < per_scenario:
                raise RuntimeError(f"Need {per_scenario} exact RGB/mask pairs; found {len(rows)} for {task}/{state}")
            ix = np.linspace(0, len(rows) - 1, per_scenario, dtype=int)
            selected.extend(rows[int(i)] for i in ix)
    return [{"key": x[0], "b2": x[1], "b3": x[2], "p2": x[3], "p3": x[4]} for x in selected]


def atomic_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--per-scenario", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--ceo-v2-run-id", default=None,
        help="Opt-in CEO-V2 provenance capture; requires CEO_V2_SOURCE_COMMIT and writes an in-process manifest after model load.")
    ap.add_argument("--arms", default="Fresh,B2,B3",
        help="Comma-separated subset of Fresh,B2,B3. Results use an arm-specific CSV.")
    args = ap.parse_args()
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    if not arms or any(x not in {"Fresh", "B2", "B3"} for x in arms) or len(set(arms)) != len(arms):
        ap.error("--arms must be a nonempty unique subset of Fresh,B2,B3")
    if args.ceo_v2_run_id:
        if not os.environ.get("B2B3_MATCHED_OUT"):
            raise RuntimeError("CEO-V2 runs must provide a new immutable B2B3_MATCHED_OUT directory")
        if OUT.name != args.ceo_v2_run_id:
            raise RuntimeError("For CEO-V2, output directory basename must equal --ceo-v2-run-id")
        if "CEO_V2" not in OUT.parts:
            raise RuntimeError("CEO-V2 provenance runs require a dedicated CEO_V2 output directory")
        source_commit = os.environ.get("CEO_V2_SOURCE_COMMIT", "")
        source_branch = os.environ.get("CEO_V2_SOURCE_BRANCH", "")
        container_name = os.environ.get("CEO_V2_CONTAINER_NAME", "")
        container_image_id = os.environ.get("CEO_V2_CONTAINER_IMAGE_ID", "")
        source_dirty = os.environ.get("CEO_V2_SOURCE_DIRTY")
        source_diff_sha = os.environ.get("CEO_V2_SOURCE_DIFF_SHA256", "")
        if not re.fullmatch(r"[0-9a-fA-F]{40}", source_commit):
            raise RuntimeError("CEO_V2_SOURCE_COMMIT must be a full host-supplied Git SHA")
        if not source_branch or source_branch.startswith("-"):
            raise RuntimeError("CEO_V2_SOURCE_BRANCH must be supplied by the host")
        if not container_name or not container_image_id:
            raise RuntimeError("CEO_V2_CONTAINER_NAME and CEO_V2_CONTAINER_IMAGE_ID must be host-supplied")
        if source_dirty not in {"true", "false"}:
            raise RuntimeError("CEO_V2_SOURCE_DIRTY must be explicitly true or false")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", source_diff_sha):
            raise RuntimeError("CEO_V2_SOURCE_DIFF_SHA256 must be a host-supplied SHA-256")
        if source_dirty == "false" and source_diff_sha.lower() != hashlib.sha256(b"").hexdigest():
            raise RuntimeError("Clean CEO-V2 source state requires SHA-256 of the empty diff")
        existing = [name for name in ("sample_manifest.json", "RUNTIME_MANIFEST.json",
            "matched_latency_" + "_".join(arms) + ".csv") if (OUT / name).exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite immutable CEO-V2 run artifacts in {OUT}: {existing}")
    latency_csv = OUT / ("matched_latency_" + "_".join(arms) + ".csv")
    pairs = select_pairs(args.per_scenario)
    manifest = []
    for i, item in enumerate(pairs):
        with np.load(item["p3"], allow_pickle=False) as z:
            rgb = z["policy_input_rgb"].copy(); mask = z["fresh_mask"].copy()
            source_steps = z["source_steps"].copy()
        with np.load(item["p2"], allow_pickle=False) as z2:
            b2_source_steps = z2["source_steps"].copy()
        manifest.append({"sample_index": i, "task_id": item["key"][0], "state_id": item["key"][1],
            "step": item["key"][2], "rgb_sha256": item["b3"]["policy_rgb_sha256"],
            "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
            "b2_artifact_sha256": sha256(item["p2"]), "b3_artifact_sha256": sha256(item["p3"]),
            "diagnostic_npz": str(item["p3"]), "paired_b2_diagnostic_npz": str(item["p2"]),
            "selected_rows": int(mask.sum()), "source_steps_equal": bool(np.array_equal(source_steps,
                b2_source_steps))})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample_manifest.json").write_text(json.dumps({"samples": manifest, "per_scenario": args.per_scenario,
        "repeats": args.repeats, "seed": args.seed, "anchor": "full fresh prefill of each saved RGB outside timing",
        "caveat": "does not reproduce aged rolling-cache K/V; it isolates cache manager/update cost from a common fresh anchor"}, indent=2)+"\n")
    print(json.dumps({"status": "preflight_passed", "pairs": len(pairs), "per_scenario": args.per_scenario,
        "same_rgb_and_mask": True, "source_step_maps_equal": sum(r["source_steps_equal"] for r in manifest),
        "output": str(OUT)}), flush=True)
    if args.preflight_only:
        return

    # GPU execution is deliberately opt-in. The validated container runtime
    # should provide the dependencies already used by run_level1_live.py.
    import torch
    from PIL import Image
    from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.run_level1_live import load_models, E3_SHA
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.fast_inference import fast_policy_call_with_ids
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.inplace_kv_cache import InPlaceRollingKVCache
    from experiments.kv_cache.experiments.e3_global_hybrid_r5.p4_execution_optimization import PersistentRollingBufferPool
    from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import GripperKeypointHead
    from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip

    if not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable")
    device = torch.device("cuda:0")
    model, processor, dino, runtime, head, conf, det_manifest, alignment = load_models(core, GripperKeypointHead)
    pending_runtime_manifest = None
    manifest_path = None
    if args.ceo_v2_run_id:
        from experiments.kv_cache.experiments.level1_level2_execution_optimization.runtime_provenance import (
            build_runtime_manifest, write_runtime_manifest,
        )
        required_modules = [
            "__main__",
            "experiments.kv_cache.experiments.adaptive_hybrid_kv_runner",
            "experiments.kv_cache.experiments.e3_global_hybrid_r5.e3_bg_streak5",
            "run",
            "experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation",
            "experiments.kv_cache.experiments.e3_global_hybrid_r5.p4_execution_optimization",
            "experiments.kv_cache.experiments.level1_level2_execution_optimization.run_level1_live",
            "experiments.kv_cache.experiments.level1_level2_execution_optimization.fast_inference",
            "experiments.kv_cache.experiments.level1_level2_execution_optimization.inplace_kv_cache",
        ]
        missing = [name for name in required_modules if name not in sys.modules]
        if missing:
            raise RuntimeError(f"CEO-V2 runtime provenance missing loaded modules: {missing}")
        optional_modules = [
            "experiments.kv_cache.experiments.adaptive_hybrid_kv_policy",
            "experiments.kv_cache.experiments.stage3b_oracle_full_kv_matrix",
            "experiments.kv_cache.experiments.stage3c_oracle_task_relevance",
            "experiments.kv_cache.experiments.stage4a_oracle_free_attention",
            "experiments.kv_cache.experiments.static_reuse_experiment",
        ]
        # Hash optional comparison modules only when this process actually
        # imported them; never import them solely to make the manifest look full.
        module_names = required_modules + [name for name in optional_modules if name in sys.modules]
        # Values were validated before model loading above; hash the exact same
        # host-injected source identity into the in-process manifest.
        dirty_text = source_dirty
        diff_sha = source_diff_sha
        snapshot = Path(runtime["meta"]["resolved_snapshot"])
        snapshot_revision = str(runtime["meta"]["resolved_revision"])
        if snapshot_revision != core.base.OPENVLA_REV or not snapshot.is_dir():
            raise RuntimeError(f"Unexpected OpenVLA checkpoint snapshot/revision: {snapshot} / {snapshot_revision}")
        snapshot_files = []
        for path in sorted(snapshot.iterdir()):
            if path.is_file() and (path.name in {"config.json", "model.safetensors.index.json",
                "preprocessor_config.json", "processor_config.json", "tokenizer.json",
                "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"}
                or (path.name.startswith("model-") and path.suffix == ".safetensors")
                or path.suffix == ".py"):
                snapshot_files.append({"name": path.name, "path": str(path.resolve()),
                    "size_bytes": path.stat().st_size, "sha256": sha256(path)})
        weight_shards = [item for item in snapshot_files if item["name"].startswith("model-")
                         and item["name"].endswith(".safetensors")]
        if len(weight_shards) != 4 or not any(item["name"] == "model.safetensors.index.json" for item in snapshot_files):
            raise RuntimeError(f"Incomplete or unexpected OpenVLA checkpoint shard set at {snapshot}")
        tokenizer = getattr(processor, "tokenizer", None)
        image_processor = getattr(processor, "image_processor", None)
        processor_identity = {
            "class": f"{type(processor).__module__}.{type(processor).__qualname__}",
            "snapshot": str(snapshot),
            "tokenizer_class": (f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}" if tokenizer is not None else None),
            "tokenizer_name_or_path": getattr(tokenizer, "name_or_path", None),
            "tokenizer_vocab_size": getattr(tokenizer, "vocab_size", None),
            "tokenizer_model_max_length": getattr(tokenizer, "model_max_length", None),
            "tokenizer_special_tokens_map": getattr(tokenizer, "special_tokens_map", None),
            "image_processor_class": (f"{type(image_processor).__module__}.{type(image_processor).__qualname__}" if image_processor is not None else None),
            "image_processor_config": (image_processor.to_dict() if image_processor is not None and hasattr(image_processor, "to_dict") else None),
        }
        sample_manifest_path = OUT / "sample_manifest.json"
        sample_manifest = json.loads(sample_manifest_path.read_text())
        runtime_classes = {
            "openvla_model": f"{type(model).__module__}.{type(model).__qualname__}",
            "dino_backbone": f"{type(dino).__module__}.{type(dino).__qualname__}",
            "adaptive_selector": f"{AdaptiveRollingKVSkip.__module__}.{AdaptiveRollingKVSkip.__qualname__}",
            "inplace_cache_manager": f"{InPlaceRollingKVCache.__module__}.{InPlaceRollingKVCache.__qualname__}",
            "policy_call_signature": str(inspect.signature(fast_policy_call_with_ids)),
            "attention_backend": str(getattr(model.config, "_attn_implementation", "unknown")),
        }
        props = torch.cuda.get_device_properties(device)
        manifest = build_runtime_manifest(
            run_id=args.ceo_v2_run_id,
            source_commit=source_commit,
            source_branch=source_branch,
            module_names=module_names,
            checkpoint_paths={
                "e3_projection": core.base.E3_PATH,
                "clip_text_encoder": core.base.CLIP_PATH,
                "gripper_detector": det_manifest["checkpoint_path"],
            },
            config={"arms": arms, "per_scenario": args.per_scenario, "repeats": args.repeats,
                    "seed": args.seed, "model_id": str(getattr(model.config, "_name_or_path", "unknown")),
                    "sample_manifest_sha256": sha256(sample_manifest_path),
                    "sample_ids": [{k: row[k] for k in ("task_id", "state_id", "step", "rgb_sha256", "mask_sha256")} for row in sample_manifest["samples"]],
                    "runtime_classes_and_dispatch": runtime_classes,
                    "openvla_checkpoint": {"snapshot": str(snapshot), "revision": snapshot_revision,
                                            "files": snapshot_files},
                    "processor_identity": processor_identity,
                    "model_dtype": str(next(model.parameters()).dtype),
                    "e3_sha256_expected": E3_SHA,
                    "detector_sha256": det_manifest.get("sha256"),
                    "detector_confidence_threshold": conf,
                    "spatial_alignment_status": alignment.get("status")},
            container={"name": container_name,
                       "image_id": container_image_id,
                       "mounted_source": str(ROOT)},
            device_metadata={"torch_cuda_device": torch.cuda.get_device_name(device),
                             "total_memory_bytes": int(props.total_memory),
                             "allocated_bytes_at_capture": int(torch.cuda.memory_allocated(device)),
                             "reserved_bytes_at_capture": int(torch.cuda.memory_reserved(device))},
            source_dirty=dirty_text.lower() == "true",
            source_diff_sha256=diff_sha,
            model_loaded=True,
        )
        # Capture the final manifest only after the first full-prefill anchor
        # reveals the actual Transformers cache class/layout. This anchor is
        # outside every timed interval; the manifest is complete before timing.
        pending_runtime_manifest = manifest
        manifest_path = OUT / "RUNTIME_MANIFEST.json"
    # Use the same verified E3/model loader as the closed-loop Level-1 runner.
    rows = []
    rng = random.Random(args.seed)

    class PrefillEvents:
        """CUDA-event interval for the first language-model prefill call only."""
        def __init__(self, module):
            self.module = module; self.start = None; self.end = None; self.handles = []; self.done = False
        def __enter__(self):
            self.handles.append(self.module.register_forward_pre_hook(self.before, with_kwargs=True))
            self.handles.append(self.module.register_forward_hook(self.after, with_kwargs=True))
            return self
        def before(self, module, args, kwargs):
            if self.start is not None: return
            past = kwargs.get("past_key_values")
            inp = kwargs.get("inputs_embeds")
            if inp is None: inp = kwargs.get("input_ids")
            if inp is None and args and hasattr(args[0], "shape"): inp = args[0]
            seq_len = (inp.shape[-2] if inp is not None and inp.ndim == 3 else
                       inp.shape[-1] if inp is not None else 0)
            if past is None and inp is not None and seq_len > 1:
                self.start = torch.cuda.Event(enable_timing=True); self.end = torch.cuda.Event(enable_timing=True)
                self.start.record()
        def after(self, module, args, kwargs, output):
            if self.start is not None and self.end is not None and not self.done:
                # Mark only the first completed prefill call; later decode calls are ignored.
                self.end.record()
                self.done = True
                for h in self.handles: h.remove()
                self.handles.clear()
        def __exit__(self, *_):
            for h in self.handles: h.remove()
        def elapsed_ms(self):
            if self.start is None or self.end is None: return None
            return float(self.start.elapsed_time(self.end))

    for i, item in enumerate(pairs):
        with np.load(item["p3"], allow_pickle=False) as z:
            image = z["policy_input_rgb"].copy(); mask = z["fresh_mask"].copy()
        from libero.libero import benchmark
        suite = benchmark.get_benchmark_dict()["libero_spatial"]()
        task = suite.get_task(item["key"][0])
        prompt = f"In: What action should the robot take to {task.language.lower()}?\nOut:"
        # Build a full-prefill anchor outside timing and use the same anchor source
        # for all strategies. This is an execution-manager comparison, not aged-cache replay.
        anchor_call, _, _ = fast_policy_call_with_ids(model, processor, image, prompt, device,
            runtime["unnorm_key"], intervention=None, clone_prefill=True, monitor=False)
        anchor, layout = anchor_call["cache"], dict(anchor_call["layout"])
        if pending_runtime_manifest is not None:
            first_key, first_value = anchor.key_cache[0], anchor.value_cache[0]
            dispatch = pending_runtime_manifest["configuration"]["runtime_classes_and_dispatch"]
            dispatch.update({
                "actual_prefill_cache_class": f"{type(anchor).__module__}.{type(anchor).__qualname__}",
                "actual_cache_layer_count": len(anchor.key_cache),
                "first_key_shape": list(first_key.shape),
                "first_value_shape": list(first_value.shape),
                "cache_dtype": str(first_key.dtype),
                "cache_device": str(first_key.device),
                "actual_prefill_layout": layout,
                "manifest_written_after_untimed_fresh_anchor": True,
            })
            write_runtime_manifest(manifest_path, pending_runtime_manifest)
            print(json.dumps({"stage": "runtime_provenance_captured", "run_id": args.ceo_v2_run_id,
                "manifest": str(manifest_path),
                "modules": len(pending_runtime_manifest["modules_loaded_in_this_process"]),
                "cache_class": dispatch["actual_prefill_cache_class"],
                "source_commit": source_commit}), flush=True)
            pending_runtime_manifest = None
        del anchor_call
        pool = PersistentRollingBufferPool()

        def run_one(arm, timed):
            if arm == "Fresh":
                base = None; manager = None
            else:
                base = core.clone_prefill_cache(anchor)
                if arm == "B2":
                    manager = AdaptiveRollingKVSkip(model, base, layout, capture_attention=False,
                        optimized_indices=True, strict_row_checks=False, fast_merge=True, buffer_pool=pool)
                else:
                    store = InPlaceRollingKVCache(32); store.initialize_from_full_refresh(base)
                    manager = AdaptiveRollingKVSkip(model, base, layout, capture_attention=False,
                        optimized_indices=True, strict_row_checks=True, fast_merge=True, inplace_storage=store)
                manager.set_mask(mask)
            events = PrefillEvents(model.language_model)
            if timed:
                torch.cuda.synchronize(device); t0 = time.perf_counter()
            with events:
                pred, _, _ = fast_policy_call_with_ids(model, processor, image, prompt, device,
                    runtime["unnorm_key"], intervention=manager, clone_prefill=False, monitor=False)
            torch.cuda.synchronize(device)
            latency = (time.perf_counter() - t0) * 1000 if timed else None
            prefill = events.elapsed_ms()
            if timed:
                rows.append({"sample_index": i, "task_id": item["key"][0], "state_id": item["key"][1],
                    "step": item["key"][2], "arm": arm, "repeat": current_repeat, "latency_ms": latency,
                    "llama_prefill_cuda_event_ms": prefill,
                    "selected_visual_rows": 256 if arm == "Fresh" else int(mask.sum()),
                    "reused_visual_rows": 0 if arm == "Fresh" else int((~mask).sum()),
                    "k_rows_projected_per_layer": (None if arm == "Fresh" else int(manager.diag["rows_by_layer"][0]["k_projected_rows"])),
                    "v_rows_projected_per_layer": (None if arm == "Fresh" else int(manager.diag["rows_by_layer"][0]["v_projected_rows"])),
                    "cache_update_mode": {"Fresh":"full_refresh","B2":"pingpong_buffers_and_cached_indices",
                        "B3":"inplace_index_copy"}[arm]})
                atomic_csv(latency_csv, rows)
            del pred, manager, base

        # Excluded warmups use same sample/prompt; manager state is discarded.
        for warm_arm in arms:
            current_repeat = -1
            run_one(warm_arm, False)
        for current_repeat in range(args.repeats):
            arm_order = list(arms); rng.shuffle(arm_order)
            for arm in arm_order: run_one(arm, True)
        del anchor

    print(json.dumps({"status": "complete", "rows": len(rows), "output": str(OUT)}), flush=True)


if __name__ == "__main__": main()
