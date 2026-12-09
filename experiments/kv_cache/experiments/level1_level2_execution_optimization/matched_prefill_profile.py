#!/usr/bin/env python3
"""Matched-input Fresh/B3/C2 policy and Llama-prefill timing diagnostic.

This is an execution microbenchmark, not an aged-cache trajectory replay. For
each saved B3 RGB/mask it makes one unmeasured E3 full-prefill anchor, then
restores that same anchor outside each B3/C2 timed call. The saved S1 mask is
frozen; live semantic selection is intentionally outside this benchmark.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))


class LlamaPrefillEvents:
    """CUDA-event timing around the first multi-token language-model forward."""
    def __init__(self, module):
        self.module = module
        self.start = self.end = None
        self.end_recorded = False
        self.handles = []

    @staticmethod
    def _sequence_length(args, kwargs):
        value = kwargs.get("inputs_embeds")
        if value is None:
            value = kwargs.get("input_ids")
        if value is None and args:
            value = args[0]
        return int(value.shape[-2]) if isinstance(value, torch.Tensor) and value.ndim >= 2 else None

    def __enter__(self):
        def pre(_module, args, kwargs):
            if self.start is None and (self._sequence_length(args, kwargs) or 0) > 1:
                self.start = torch.cuda.Event(enable_timing=True)
                self.end = torch.cuda.Event(enable_timing=True)
                self.end_recorded = False
                self.start.record()
        def post(_module, _args, _kwargs, _output):
            if self.start is not None and self.end is not None and not self.end_recorded:
                self.end.record()
                self.end_recorded = True
        self.handles = [self.module.register_forward_pre_hook(pre, with_kwargs=True),
                        self.module.register_forward_hook(post, with_kwargs=True)]
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def elapsed_ms(self):
        if self.start is None or self.end is None:
            raise RuntimeError("No multi-token Llama prefill call was captured")
        torch.cuda.synchronize()
        return float(self.start.elapsed_time(self.end))


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _module_record(name, module):
    path = getattr(module, "__file__", None)
    resolved = str(Path(path).resolve()) if path else None
    return {"name": name, "file": resolved,
            "sha256": _sha(Path(resolved)) if resolved and Path(resolved).is_file() else None}


def _runtime_manifest(args, samples, modules, model, processor, runtime, detector_manifest):
    records = [_module_record(name, module) for name, module in modules.items()]
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
        text=True, capture_output=True, check=False).stdout.strip() or None
    return {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_type": "CEO-V2 matched C2 screening; manifest captured after actual imports/model load and before any timed call",
        "run_id": os.environ.get("CEO_V2_RUN_ID"),
        "host_injected_source": {
            "commit": os.environ.get("CEO_V2_SOURCE_COMMIT"),
            "branch": os.environ.get("CEO_V2_SOURCE_BRANCH"),
            "dirty": os.environ.get("CEO_V2_SOURCE_DIRTY"),
            "diff_sha256": os.environ.get("CEO_V2_SOURCE_DIFF_SHA256"),
            "container_name": os.environ.get("CEO_V2_CONTAINER_NAME"),
            "container_image_id": os.environ.get("CEO_V2_CONTAINER_IMAGE_ID"),
            "mounted_root": str(ROOT),
            "container_id": os.environ.get("HOSTNAME"),
        },
        "process": {"executable": sys.executable, "argv": list(sys.argv),
                    "python": sys.version, "git_head_visible_in_container": git_head},
        "runtime": {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                    "cuda_available": torch.cuda.is_available(),
                    "gpu": torch.cuda.get_device_name(0),
                    "transformers": runtime["meta"].get("transformers_version"),
                    "tokenizers": __import__("tokenizers").__version__,
                    "attention_backend": getattr(model.language_model.config, "_attn_implementation", None),
                    "resolved_openvla_revision": runtime["meta"].get("resolved_revision"),
                    "model_runtime_meta": runtime["meta"],
                    "processor_class": type(processor).__qualname__,
                    "processor_config": getattr(processor, "image_processor", None).to_dict()
                        if getattr(processor, "image_processor", None) is not None and
                           hasattr(processor.image_processor, "to_dict") else None},
        "checkpoints": {"e3_block_sha256": __import__(
                "experiments.kv_cache.experiments.level1_level2_execution_optimization.run_level1_live",
                fromlist=["E3_SHA"]).E3_SHA,
            "gripper_detector_sha256": detector_manifest.get("sha256"),
            "e3_checkpoint_path": str(runtime.get("e3_checkpoint_path", "")),
            "runtime_e3_payload_keys": sorted(runtime.get("e3_payload", {}).keys())},
        "candidate": {"index_plan": os.environ.get("CEO_V2_L2_INDEX_PLAN", "0") == "1",
                      "rope_position_cache": os.environ.get("CEO_V2_L2_ROPE_INDEX_CACHE", "0") == "1",
                      "threshold": 0.475, "attention_fraction": 0.20,
                      "hidden_state_schedule": "C2 progressive at blocks 2,6,9,11",
                      "diagnostic_snapshot": False},
        "inputs": {"manifest": str(args.manifest), "manifest_sha256": _sha(args.manifest),
                   "selected_samples": [{k: sample.get(k) for k in
                       ("sample_index", "task_id", "state_id", "step", "rgb_sha256", "mask_sha256",
                        "diagnostic_npz", "b2_artifact_sha256", "b3_artifact_sha256")}
                       for sample in samples],
                   "warmups_per_mode_sample": args.warmups, "timed_repeats_per_mode_sample": args.repeats,
                   "timing_modes": ["Fresh", "B3", "C2"]},
        "loaded_modules": records,
    }


def _read_samples(manifest: Path, limit: int | None):
    data = json.loads(manifest.read_text())
    rows = data.get("samples", data) if isinstance(data, dict) else data
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Manifest must contain a nonempty list: {manifest}")
    if limit is not None:
        rows = rows[:limit]
    return rows


def _container_artifact_path(value: str) -> Path:
    """Translate the host worktree prefix stored in the manifest to container mount."""
    path = Path(value)
    if path.is_file():
        return path
    marker = "/cache/worktrees/trackb-dense-grounding-v2/"
    raw = str(path)
    if marker in raw:
        suffix = raw.split(marker, 1)[1]
        candidate = Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2") / suffix
        if candidate.is_file():
            return candidate
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="bounded validation subset")
    ap.add_argument("--execute", action="store_true", help="explicitly enable GPU measurements")
    args = ap.parse_args()
    samples = _read_samples(args.manifest, args.limit)
    if not args.execute:
        print(json.dumps({"status": "preflight_only", "samples": len(samples),
                          "manifest": str(args.manifest), "execute_command_required": True}, indent=2))
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to run matched GPU timing")
    from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
    from experiments.kv_cache.experiments.level1_level2_execution_optimization import run_level1_live as l1
    from experiments.kv_cache.experiments.level1_level2_execution_optimization import run_level2_hidden_state as l2
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.fast_inference import fast_policy_call_with_ids
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.inplace_kv_cache import InPlaceRollingKVCache
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.hidden_state_skip import (
        HiddenStateSkipContext, NestedHiddenStateSchedule,
    )
    from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import GripperKeypointHead
    from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
    from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache
    from experiments.kv_cache.experiments.stage3b_oracle_full_kv_matrix import make_env_and_task
    from experiments.kv_analysis.experiments.extract_libero_image import DEFAULT_STEP_ACTION

    device = torch.device("cuda:0")
    model, processor, dino, runtime, head, det_conf, detector_manifest, alignment = l1.load_models(core, GripperKeypointHead)
    if alignment.get("status") != "passed":
        raise RuntimeError(f"S1 spatial alignment preflight failed: {alignment}")
    original_block = {k: v.detach().clone() for k, v in dino.blocks[23].state_dict().items()}
    e3_block = runtime["e3_payload"]["block"]
    action_key = runtime["unnorm_key"]
    rows = []
    args.output.mkdir(parents=True, exist_ok=False)
    loaded = {
        "matched_prefill_profile": sys.modules[__name__],
        "e3_bg_streak5": core,
        "e3_base_runner": core.base,
        "adaptive_hybrid_kv_runner": sys.modules["adaptive_hybrid_kv_runner"],
        "level1_runner": l1,
        "level2_runner": l2,
        "hidden_state_skip": sys.modules["experiments.kv_cache.experiments.level1_level2_execution_optimization.hidden_state_skip"],
        "level2_execution_helpers": sys.modules["experiments.kv_cache.experiments.level1_level2_execution_optimization.ceo_v2_level2_execution"],
        "inplace_kv_cache": sys.modules["experiments.kv_cache.experiments.level1_level2_execution_optimization.inplace_kv_cache"],
        "fast_inference": sys.modules["experiments.kv_cache.experiments.level1_level2_execution_optimization.fast_inference"],
    }
    runtime_manifest = _runtime_manifest(args, samples, loaded, model, processor, runtime, detector_manifest)
    (args.output / "RUNTIME_MANIFEST.json").write_text(json.dumps(runtime_manifest, indent=2, default=str)+"\n")
    (args.output / "configuration.json").write_text(json.dumps({
        "experiment": "CEO-V2 matched C2 execution screening",
        "runtime_manifest_sha256": _sha(args.output / "RUNTIME_MANIFEST.json"),
        "sample_manifest_sha256": _sha(args.manifest),
        "candidate_flags": runtime_manifest["candidate"],
        "warmups": args.warmups, "repeats": args.repeats,
        "source_anchor": "per-sample E3 full prefill outside measured region; restored identically per repeat",
        "cache_age_scope": "matched anchor; not genuine aged-cache replay",
        "selector_cost_included": False,
        "attention_capture_included": True,
        "alignment_status": alignment.get("status"),
    }, indent=2)+"\n")

    def prompt_for(task_id):
        task, _states, env = make_env_and_task(int(task_id))
        try:
            return f"In: What action should the robot take to {task.language.lower()}?\nOut:"
        finally:
            env.close()

    def call(image, prompt, intervention=None):
        with LlamaPrefillEvents(model.language_model) as event_timer:
            pred, wall_ms, _monitor = fast_policy_call_with_ids(
                model, processor, image, prompt, device, action_key,
                intervention=intervention, clone_prefill=False, monitor=False,
            )
        return pred, float(wall_ms), event_timer.elapsed_ms()

    def capture_previous_relevance(image, prompt):
        # Selection/relevance preparation is intentionally outside timed calls.
        sidecar = RefreshAttentionSidecar(model)
        # fast_policy_call_with_ids enters its intervention context internally;
        # entering `sidecar` here as well would recursively wrap layer-15 forward.
        fast_policy_call_with_ids(model, processor, image, prompt, device, action_key,
            intervention=sidecar, clone_prefill=False, monitor=False)
        if sidecar.scores is None or np.asarray(sidecar.scores).shape != (256,):
            raise RuntimeError("Layer-15 sidecar failed to produce the 256-patch prior relevance vector")
        return np.asarray(sidecar.scores, dtype=np.float32).copy()

    for sample in samples:
        npz_path = _container_artifact_path(sample["diagnostic_npz"])
        if not npz_path.is_file():
            raise FileNotFoundError(npz_path)
        with np.load(npz_path, allow_pickle=False) as z:
            image = np.asarray(z["policy_input_rgb"], dtype=np.uint8)
            mask = np.asarray(z["fresh_mask"], dtype=bool)
        if image.shape != (224, 224, 3) or mask.shape != (256,):
            raise ValueError(f"Bad image/mask alignment in {npz_path}")
        prompt = prompt_for(sample["task_id"])

        # Build one full-refresh E3 source anchor outside measured intervals.
        dino.blocks[23].load_state_dict(e3_block, strict=True)
        previous_npz = npz_path.parent / f"decision_{int(sample['step'])-1:04d}.npz"
        if int(sample["step"]) > 0 and previous_npz.is_file():
            with np.load(previous_npz, allow_pickle=False) as z:
                previous_image = np.asarray(z["policy_input_rgb"], dtype=np.uint8)
            relevance = capture_previous_relevance(previous_image, prompt)
            relevance_source = "layer-15 sidecar on preceding saved observation; outside timing"
        else:
            relevance = capture_previous_relevance(image, prompt)
            relevance_source = "layer-15 sidecar on current observation for first-step anchor; outside timing"
        anchor, _wall, _prefill = call(image, prompt)
        anchor_cache = clone_prefill_cache(anchor["cache"])
        layout = dict(anchor["layout"])

        # Fresh control uses the standard OpenVLA block-24 weights.
        dino.blocks[23].load_state_dict(original_block, strict=True)
        for rep in range(args.warmups + args.repeats):
            _pred, wall, prefill = call(image, prompt)
            if rep >= args.warmups:
                rows.append({"sample_index": sample["sample_index"], "task_id": sample["task_id"],
                    "state_id": sample["state_id"], "step": sample["step"], "mode": "Fresh",
                    "repeat": rep-args.warmups, "wall_ms": wall, "llama_prefill_cuda_ms": prefill,
                    "rgb_sha256": sample.get("rgb_sha256", ""), "mask_sha256": sample.get("mask_sha256", ""),
                    "prefill_source": "Fresh native policy path"})

        # Selective arms run with the E3 block and identical frozen mask/cache source.
        dino.blocks[23].load_state_dict(e3_block, strict=True)
        for mode in ("B3", "C2"):
            for rep in range(args.warmups + args.repeats):
                source = clone_prefill_cache(anchor_cache)
                store = InPlaceRollingKVCache(32)
                store.initialize_from_full_refresh(source)
                if mode == "B3":
                    l1.ACTIVE.clear(); l1.ACTIVE.update({"arm": "B3_matched", "arm_config": l1.ARMS["B3_S1_true_inplace"],
                        "inplace_store": store, "buffer_pool": None, "call_extras": [], "outside_cache_clone_ms": [],
                        "latest_attention": relevance, "head": head, "detector_threshold": det_conf})
                    patched = l1.install_runtime(core, type("DetectorOps", (), {}), head, det_conf,
                        __import__("experiments.kv_cache.experiments.e3_global_hybrid_r5.p4_execution_optimization", fromlist=["PersistentRollingBufferPool"]).PersistentRollingBufferPool,
                        InPlaceRollingKVCache, fast_policy_call_with_ids,
                        __import__("experiments.kv_cache.experiments.level1_level2_execution_optimization.fast_inference", fromlist=["shallow_prefill_cache"]).shallow_prefill_cache,
                        smoke=False)
                    manager = core.AdaptiveRollingKVSkip(model, source, layout, capture_attention=True)
                    manager.set_mask(mask)
                    context = manager
                else:
                    l1.ACTIVE.clear(); l1.ACTIVE.update({"arm": "C2_matched", "arm_config": {"manager": "inplace"},
                        "inplace_store": store, "buffer_pool": None, "call_extras": [], "outside_cache_clone_ms": [],
                        "latest_attention": relevance, "head": head, "detector_threshold": det_conf})
                    patched, _ = l2.prep_runtime(core, l1, __import__("experiments.kv_cache.experiments.level1_level2_execution_optimization.hidden_state_skip", fromlist=["HiddenStateSkipContext"]),
                        "c2", model, processor, dino, runtime, head, det_conf, InPlaceRollingKVCache,
                        fast_policy_call_with_ids,
                        __import__("experiments.kv_cache.experiments.level1_level2_execution_optimization.fast_inference", fromlist=["shallow_prefill_cache"]).shallow_prefill_cache,
                        smoke=False, diagnostic_snapshot=False, out_dir=args.output)
                    # prep_runtime initializes shared selector state; restore the
                    # measured prior-step score vector before set_mask rebuilds C2 ordering.
                    l1.ACTIVE["latest_attention"] = relevance
                    sched = NestedHiddenStateSchedule(int(layout["prefill_length"]), ~mask, relevance,
                        visual_start=int(layout["visual"][0]), schedule=((2,.25),(6,.50),(9,.75),(11,1.0)))
                    manager = HiddenStateSkipContext(model, source, layout, mask, sched, store,
                        capture_attention=True, expected_decode_calls=max(0, int(model.get_action_dim(action_key))-1),
                        use_index_plan=os.environ.get("CEO_V2_L2_INDEX_PLAN", "0") == "1",
                        use_rope_index_cache=os.environ.get("CEO_V2_L2_ROPE_INDEX_CACHE", "0") == "1")
                    manager.set_mask(mask)
                    context = manager
                try:
                    _pred, wall, prefill = call(image, prompt, context)
                    if rep >= args.warmups:
                        rows.append({"sample_index": sample["sample_index"], "task_id": sample["task_id"],
                            "state_id": sample["state_id"], "step": sample["step"], "mode": mode,
                            "repeat": rep-args.warmups, "wall_ms": wall, "llama_prefill_cuda_ms": prefill,
                            "rgb_sha256": sample.get("rgb_sha256", ""), "mask_sha256": sample.get("mask_sha256", ""),
                            "prefill_source": "common E3 full-refresh anchor; fixed saved S1 mask; prior relevance precomputed outside timing",
                            "relevance_source": relevance_source})
                finally:
                    if mode == "B3":
                        patched["restore"]()
                    else:
                        patched["patch"]["restore"]()

    with (args.output / "matched_prefill_calls.csv").open("w", newline="") as f:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    status = {"status":"complete", "samples":len(samples), "repeats":args.repeats, "warmups":args.warmups,
        "modes":["Fresh","B3","C2"], "source_anchor":"per-image E3 full-prefill generated outside timed region",
        "selector":"fixed saved B3 mask; selector/relevance cost excluded", "c2_relevance_order":"layer-15 sidecar score from preceding saved RGB; sidecar cost excluded",
        "manifest_sha256":_sha(args.manifest), "runtime_manifest_sha256":_sha(args.output/"RUNTIME_MANIFEST.json"),
        "candidate_flags":runtime_manifest["candidate"], "rows":len(rows)}
    (args.output / "RUN_STATUS.json").write_text(json.dumps(status, indent=2)+"\n")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
