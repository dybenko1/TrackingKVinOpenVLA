"""Single-generate policy capture with shallow prefill-cache ownership.

Used only by the Level-1 implementation. Existing OpenVLA policy and all
historical capture helpers retain their original behavior.
"""
from __future__ import annotations

from typing import Any

import torch


def shallow_prefill_cache(cache: Any):
    """Snapshot the DynamicCache list while retaining K/V tensor storage.

    Transformers' DynamicCache grows by replacing each list entry with a
    concatenated tensor during autoregressive decoding. A separate list keeps
    these prefill tensor references stable without cloning the K/V payload.
    This assumption is checked at runtime and covered by the live smoke test.
    """
    from transformers.cache_utils import DynamicCache

    keys = getattr(cache, "key_cache", None)
    values = getattr(cache, "value_cache", None)
    if not isinstance(keys, list) or not isinstance(values, list) or len(keys) != len(values):
        raise TypeError("Expected a Transformers DynamicCache with parallel K/V lists")
    result = DynamicCache()
    result.key_cache = list(keys)
    result.value_cache = list(values)
    try:
        result._seen_tokens = int(cache.get_seq_length())
    except (AttributeError, TypeError):
        pass
    for layer, (key, value) in enumerate(zip(result.key_cache, result.value_cache)):
        if key.data_ptr() != keys[layer].data_ptr() or value.data_ptr() != values[layer].data_ptr():
            raise RuntimeError("Shallow cache snapshot unexpectedly copied K/V storage")
    return result


class ShallowPrefillSnapshot:
    """Capture prefill K/V references before generation appends action tokens."""

    def __init__(self, model, *, clone_cache=False):
        self.model = model
        self.clone_cache = bool(clone_cache)
        self.handle = None
        self.cache = None
        self.logits = None
        self.input_ids = None
        self.prefill_length = None

    def _hook(self, _module, _args, kwargs, output):
        if self.cache is not None or kwargs.get("pixel_values") is None or kwargs.get("past_key_values") is not None:
            return
        ids = kwargs.get("input_ids")
        cache = getattr(output, "past_key_values", None)
        if ids is None or cache is None:
            raise RuntimeError("Top-level multimodal prefill did not return input IDs and a cache")
        if self.clone_cache:
            from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache
            self.cache = clone_prefill_cache(cache)
        else:
            self.cache = shallow_prefill_cache(cache)
        self.logits = output.logits[:, -1, :].detach().clone()
        self.input_ids = ids.detach().cpu().clone()
        self.prefill_length = int(self.cache.get_seq_length())

    def __enter__(self):
        self.handle = self.model.register_forward_hook(self._hook, with_kwargs=True)
        return self

    def __exit__(self, *_):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def require(self):
        if self.cache is None or self.logits is None or self.input_ids is None:
            raise RuntimeError("No shallow prefill cache was captured")
        return self.cache, self.logits, self.input_ids


def _cache_layer_lengths(cache):
    return [(int(k.shape[-2]), int(v.shape[-2])) for k, v in zip(cache.key_cache, cache.value_cache)]


def _call_predict_action_once(model, inputs, unnorm_key):
    """Call the installed predict_action once and capture its generated IDs."""
    generated = {}
    # OpenVLAForActionPrediction.predict_action calls self.generate once. Wrap
    # that bound method temporarily, preserving its exact generation kwargs.
    had_instance_value = "generate" in model.__dict__
    prior_instance_value = model.__dict__.get("generate")
    original_generate = model.generate

    def capture_generate(*args, **kwargs):
        ids = original_generate(*args, **kwargs)
        generated["ids"] = ids
        return ids

    model.generate = capture_generate
    try:
        policy_action = model.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False)
    finally:
        if had_instance_value:
            model.generate = prior_instance_value
        else:
            delattr(model, "generate")
    if "ids" not in generated:
        raise RuntimeError("Installed predict_action bypassed the wrapped model.generate method")
    return policy_action, generated["ids"]


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None


class LightweightProjectionRowCheck:
    """Production-path projection accounting without intrusive module hooks."""
    def __init__(self, manager, prefill_length):
        self.manager = manager
        self.prefill_length = int(prefill_length)

    def validate(self, *, prefill_length, projected_kv_rows, layers=tuple(range(32))):
        if int(prefill_length) != self.prefill_length:
            raise AssertionError("Policy prefill length changed after the forward")
        if self.manager is not None and getattr(self.manager, "hidden_state_skip", False):
            rows = self.manager.diag.get("rows_by_layer", [])
            active = self.manager.diag.get("active_rows_by_layer", [])
            if sorted(self.manager.diag.get("layers", [])) != list(layers) or len(rows) != len(layers) or len(active) != len(layers):
                raise AssertionError("Hidden-state execution did not visit each decoder layer exactly once")
            for i, (projection, state) in enumerate(zip(rows, active)):
                if projection["q_projected_rows"] != state["query_rows"] or \
                        projection["q_projected_rows"] != state["output_rows"] or \
                        projection["k_projected_rows"] != projection["v_projected_rows"] or \
                        projection["full_kv_context_rows"] != self.prefill_length:
                    raise AssertionError(f"Layer {i} hidden-state/projection row accounting mismatch")
            return
        if self.manager is None:
            if int(projected_kv_rows) != self.prefill_length:
                raise AssertionError("Fresh policy path did not request all prefill K/V rows")
            return
        rows = self.manager.diag.get("rows_by_layer", [])
        if sorted(self.manager.diag.get("layers", [])) != list(layers) or len(rows) != len(layers):
            raise AssertionError("Selective execution did not visit every decoder layer exactly once")
        if any(r["q_projected_rows"] != self.prefill_length or
               r["k_projected_rows"] != int(projected_kv_rows) or
               r["v_projected_rows"] != int(projected_kv_rows) for r in rows):
            raise AssertionError("Selective Q/K/V projection rows differ from the measured plan")


def fast_policy_call_with_ids(model, processor, image, prompt, device, unnorm_key, intervention=None,
                              *, clone_prefill=False, monitor=True):
    """Single-generation policy call with action IDs, outputs, and safe cache.

    No full-cache clone occurs. On an in-place selective call, return the
    persistent source cache that the manager updated. The generation cache has
    a separate list and appends action tokens by replacing entries.
    """
    import time
    from PIL import Image

    from experiments.kv_cache.experiments.static_reuse_experiment import prepare_inputs, layout_from_prefill
    from experiments.kv_cache.experiments.prefill_reuse_propagation_experiment import decode_action_token_ids
    from experiments.kv_cache.experiments.stage4a_oracle_free_attention import ProjectionRowMonitor

    torch.cuda.synchronize(device)
    start = time.perf_counter()
    inputs = prepare_inputs(processor, prompt, Image.fromarray(image).convert("RGB"), device)
    context = intervention if intervention is not None else _NullContext()
    inplace_storage = getattr(intervention, "inplace_storage", None)
    try:
        if monitor:
            with context, ShallowPrefillSnapshot(model, clone_cache=clone_prefill) as snapshot, \
                    ProjectionRowMonitor(model) as row_monitor, torch.inference_mode():
                policy_action, generated_ids = _call_predict_action_once(model, inputs, unnorm_key)
        else:
            with context, ShallowPrefillSnapshot(model, clone_cache=clone_prefill) as snapshot, torch.inference_mode():
                policy_action, generated_ids = _call_predict_action_once(model, inputs, unnorm_key)
            row_monitor = None
        cache, logits, input_ids = snapshot.require()
        action_dim = int(model.get_action_dim(unnorm_key))
        action_ids = generated_ids[:, -action_dim:]
        decoded = decode_action_token_ids(model, action_ids, unnorm_key)
        import numpy as np
        if not np.array_equal(np.asarray(policy_action), decoded):
            raise AssertionError("Single-generation action-token decoding differs from predict_action output")
        if int(cache.get_seq_length()) != snapshot.prefill_length:
            raise AssertionError("Shallow prefill cache was extended by autoregressive decoding")
        lengths = _cache_layer_lengths(cache)
        if any(k_len != snapshot.prefill_length or v_len != snapshot.prefill_length for k_len, v_len in lengths):
            raise AssertionError("Action-token decode mutated the captured prefill K/V tensors")
        returned_cache = cache
        manager = intervention
        if inplace_storage is not None:
            manager.finish_inplace_forward(True)
            manager.validate(cache)
            inplace_storage.commit()
            returned_cache = inplace_storage.cache
            if returned_cache is not cache and any(
                a.data_ptr() != b.data_ptr()
                for (a, b) in zip(returned_cache.key_cache, cache.key_cache)
            ):
                raise AssertionError("In-place manager output no longer aliases its persistent K/V tensors")
        torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        pred = {
            "cache": returned_cache,
            "logits": logits,
            "input_ids": input_ids,
            "layout": layout_from_prefill(snapshot.prefill_length, input_ids.shape[1]),
            "policy_action": np.asarray(policy_action),
            "action_token_ids": action_ids[0].detach().cpu().tolist(),
            "prefill_length": snapshot.prefill_length,
            "generated_sequence_length": int(generated_ids.shape[-1]),
            "cache_capture": "shallow_tensor_reference_snapshot",
        }
        pred["cache_snapshot_bytes"] = (sum(t.numel() * t.element_size() for t in cache.key_cache + cache.value_cache)
                                        if clone_prefill else 0)
        if row_monitor is None:
            selective_manager = intervention if hasattr(intervention, "diag") and hasattr(intervention, "set_mask") else None
            row_monitor = LightweightProjectionRowCheck(selective_manager, snapshot.prefill_length)
        return pred, elapsed_ms, row_monitor
    except BaseException as exc:
        if inplace_storage is not None:
            inplace_storage.invalidate(f"single-generation call failed: {exc!r}")
        raise
