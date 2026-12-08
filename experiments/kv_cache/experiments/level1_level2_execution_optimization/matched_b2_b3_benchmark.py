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
import json
import os
import random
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
    ap.add_argument("--arms", default="Fresh,B2,B3",
        help="Comma-separated subset of Fresh,B2,B3. Results use an arm-specific CSV.")
    args = ap.parse_args()
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    if not arms or any(x not in {"Fresh", "B2", "B3"} for x in arms) or len(set(arms)) != len(arms):
        ap.error("--arms must be a nonempty unique subset of Fresh,B2,B3")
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
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.run_level1_live import load_models
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.fast_inference import fast_policy_call_with_ids
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.inplace_kv_cache import InPlaceRollingKVCache
    from experiments.kv_cache.experiments.e3_global_hybrid_r5.p4_execution_optimization import PersistentRollingBufferPool
    from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import GripperKeypointHead
    from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip

    if not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable")
    device = torch.device("cuda:0")
    model, processor, dino, runtime, head, conf, det_manifest, alignment = load_models(core, GripperKeypointHead)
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
