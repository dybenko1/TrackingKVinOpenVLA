"""Trace one live V2 decision using cloned incoming cache snapshots."""
import copy
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
import time

import numpy as np
import torch

OUT = Path(os.environ["VLA_CACHE_RUN_DIR"])
RUNNER = Path("experiments/robot/libero/run_libero_eval.py").resolve()
spec = importlib.util.spec_from_file_location("profile_libero", RUNNER)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)
policy = runner.get_action
extract_image = runner.get_libero_image
index = 0
obs_start = 0.0
image_ms = 0.0


class Finished(BaseException):
    pass


def extract(*args, **kwargs):
    global obs_start, image_ms
    obs_start = time.perf_counter()
    image = extract_image(*args, **kwargs)
    image_ms = (time.perf_counter() - obs_start) * 1000
    return image


def signature(cfg, model, action, state):
    trace = cfg.e3_last_trace
    schedule = getattr(model.language_model.config, "proportion_attn_var", None)
    cache = state["past_key_values"]
    digests = []
    for keys, values in cache:
        for tensor in (keys, values):
            h = hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy())
            digests.append(h.hexdigest())
    return {
        "action": np.asarray(action).tolist(),
        "foreground": np.flatnonzero(trace.foreground).tolist(),
        "gripper": np.flatnonzero(trace.gripper_mask).tolist(),
        "background": trace.background_candidates,
        "reusable": trace.reusable_lm_positions,
        "schedule": schedule.tolist() if schedule is not None else None,
        "cache_sha256": digests,
        "gripper_valid": trace.gripper_valid,
    }


def profiled_policy(cfg, model, observation, task, **kwargs):
    global index
    index += 1
    if index < 5:
        return policy(cfg, model, observation, task, **kwargs)
    prep_ms = (time.perf_counter() - obs_start) * 1000
    incoming = kwargs["last_caches"]
    if incoming is None:
        raise RuntimeError("Selected decision lacks incoming cache")
    snapshot = copy.deepcopy(incoming)
    torch.cuda.synchronize()
    started = time.perf_counter()
    action, state, overlay = policy(cfg, model, observation, task, **kwargs)
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - started) * 1000
    reference = signature(cfg, model, action, state)
    if not reference["gripper_valid"] or not reference["reusable"] or reference["schedule"] is None:
        raise RuntimeError("Selected decision did not use valid selective reuse")
    timing = {"decision": index, "task_id": 4, "initial_state_id": 0, "task": task,
              "policy_ms": wall_ms, "observation_preparation_ms": prep_ms, "image_extraction_ms": image_ms,
              "reference": reference, "image_sha256": hashlib.sha256(np.ascontiguousarray(observation["full_image"])).hexdigest()}
    trace = cfg.e3_last_trace
    timing["selector_ms"] = {k: getattr(trace, k) for k in ("scoring_ms", "gripper_detection_ms", "task_relevance_ms")}
    (OUT / "reference.json").write_text(json.dumps(timing, indent=2))
    stack = {}
    handles = []
    phase = [0]

    def begin(name):
        def hook(module, args, kwargs):
            if name == "llama":
                phase[0] += 1
            label = f"v2/{phase[0]}/{name}"
            ctx = torch.profiler.record_function(label)
            ctx.__enter__()
            stack.setdefault(name, []).append(ctx)
            if args and isinstance(args[0], torch.Tensor):
                shapes.append((label, list(args[0].shape)))
            elif isinstance(kwargs.get("hidden_states"), torch.Tensor):
                shapes.append((label, list(kwargs["hidden_states"].shape)))
        return hook

    def end(name):
        def hook(module, args, result):
            stack[name].pop().__exit__(None, None, None)
        return hook

    shapes = []
    named = dict(model.named_modules())
    for name, module in named.items():
        if (name == "language_model.model" or name.startswith("language_model.model.layers.")
                and len(name.split(".")) <= 7 or name in ("language_model.lm_head",
                "language_model.model.norm", "vision_backbone", "projector")
                or name.startswith("vision_backbone.") and len(name.split(".")) == 2
                or name.endswith(".blocks.23") and name.startswith("vision_backbone.")):
            label = "llama" if name == "language_model.model" else name
            handles.extend((module.register_forward_pre_hook(begin(label), with_kwargs=True),
                            module.register_forward_hook(end(label), always_call=True)))
    # The policy resets reuse controls on every call. Restore the incoming cache
    # and previous attention, which are the cross-decision inputs to selection.
    kwargs["last_caches"] = snapshot
    torch.cuda.synchronize()
    started = time.perf_counter()
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
        ) as prof:
            replay_action, replay_state, _ = policy(cfg, model, observation, task, **kwargs)
            torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    timing["profile_context_wall_ms"] = (time.perf_counter() - started) * 1000
    replay = signature(cfg, model, replay_action, replay_state)
    timing["parity"] = {k: reference[k] == replay[k] for k in reference}
    timing["llama_forwards"] = phase[0]
    (OUT / "timing.json").write_text(json.dumps(timing, indent=2))
    (OUT / "shapes.json").write_text(json.dumps(shapes))
    prof.export_chrome_trace(str(OUT / "trace.json"))
    if not all(timing["parity"].values()):
        raise RuntimeError("Profile replay failed parity")
    raise Finished


runner.get_libero_image = extract
runner.get_action = profiled_policy
try:
    runner.eval_libero()
except Finished:
    print("Selected live decision and profile replay complete", flush=True)
