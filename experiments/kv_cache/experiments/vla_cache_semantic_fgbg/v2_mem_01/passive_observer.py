"""Passive V2-MEM-01 observer; never changes selector, cache, or model outputs."""
from __future__ import annotations

import numpy as np
import torch


class PassiveObserver:
    def __init__(self, model):
        self.model = model
        from ..integration import find_dino_featurizer
        self.dino = find_dino_featurizer(model)
        self.decoder = model.language_model.model
        self.handles = []
        self.active = False
        self.features = None
        self.layer_positions = [None] * len(self.decoder.layers)
        self.layer_row_counts = [None] * len(self.decoder.layers)
        self.source_step = np.full((len(self.decoder.layers), 256), -1, dtype=np.int32)
        self.source_feature = np.zeros((len(self.decoder.layers), 256, 1024), dtype=np.float16)
        self.last_features = None

    def install(self):
        def dino_hook(_m, _i, out):
            if self.active:
                seq = out[0] if isinstance(out, (tuple, list)) else out
                self.features = self.dino.norm(seq)[:, 5:261, :][0].detach().to(torch.float16).cpu().numpy().copy()
        self.handles.append(self.dino.blocks[23].register_forward_hook(dino_hook))
        for li, layer in enumerate(self.decoder.layers):
            def pre(_m, args, kwargs, idx=li):
                if not self.active:
                    return
                hidden = args[0] if args else kwargs.get("hidden_states")
                if hidden is None or hidden.shape[-2] == 1:  # ignore autoregressive action-token forwards
                    return
                pos = kwargs.get("position_ids")
                if pos is None and len(args) > 2:
                    pos = args[2]
                if pos is None:
                    raise RuntimeError(f"Layer {idx}: cannot observe absolute position_ids")
                self.layer_positions[idx] = pos.detach().reshape(-1).to("cpu", dtype=torch.int64).numpy().copy()
                self.layer_row_counts[idx] = int(hidden.shape[-2])
            self.handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))

    def begin(self):
        self.features = None
        self.layer_positions = [None] * len(self.decoder.layers)
        self.layer_row_counts = [None] * len(self.decoder.layers)
        self.active = True

    def finish(self, decision, trace):
        self.active = False
        if self.features is None or self.features.shape != (256, 1024):
            raise RuntimeError("Missing native DINO [256,1024] feature capture")
        processed = np.zeros((32, 256), dtype=bool)
        ages_before = np.full((32, 256), -1, dtype=np.int32)
        ages_after = np.full((32, 256), -1, dtype=np.int32)
        drift_from_source = np.full((32,256), np.nan, dtype=np.float32)
        for li, positions in enumerate(self.layer_positions):
            if positions is None:
                raise RuntimeError(f"Missing layer-position capture for layer {li}")
            # V2-LATENCY-01 validation establishes BOS=0, patches=1..256.
            ids = positions[(positions >= 1) & (positions <= 256)] - 1
            processed[li, ids] = True
            known = self.source_step[li] >= 0
            ages_before[li, known] = int(decision) - self.source_step[li, known]
            if known.any():
                cur = self.features.astype(np.float32)
                src = self.source_feature[li].astype(np.float32)
                drift_from_source[li, known] = 1.0 - np.sum(cur[known] * src[known], axis=-1) / (
                    np.linalg.norm(cur[known],axis=-1)*np.linalg.norm(src[known],axis=-1)+1e-12)
            self.source_step[li, ids] = int(decision)
            self.source_feature[li, ids] = self.features[ids]
            ages_after[li, self.source_step[li] >= 0] = int(decision) - self.source_step[li, self.source_step[li] >= 0]
        if processed.shape != (32,256) or any(x is None for x in self.layer_row_counts):
            raise RuntimeError("Observed patch positions/row counts are incomplete")
        scores = np.asarray(trace.scores, dtype=np.float32)
        fg = np.asarray(trace.foreground, dtype=bool)
        grip = np.asarray(trace.gripper_mask, dtype=bool) if trace.gripper_mask is not None else np.zeros(256, bool)
        bgc = np.zeros(256, bool); bgc[np.asarray(trace.background_candidates, dtype=np.int64)] = True
        reusable = np.zeros(256, bool)
        if trace.reusable_lm_positions:
            ids = np.asarray(trace.reusable_lm_positions, dtype=np.int64) - 1
            reusable[ids] = True
        task_rel = bgc & ~reusable
        categories = np.full(256, 3, dtype=np.uint8)  # remaining background
        categories[fg] = 1
        categories[task_rel] = 2
        categories[grip] = 0
        if int(decision) == 0 or bool(getattr(trace, "full_refresh_fallback", False)):
            categories[(~fg) & (~grip)] = 255  # relevance category unavailable at bootstrap/fallback
        delta = np.zeros((256,), dtype=np.float32) if self.last_features is None else 1.0 - np.sum(
            self.features.astype(np.float32) * self.last_features.astype(np.float32), axis=-1
        ) / (np.linalg.norm(self.features.astype(np.float32),axis=-1)*np.linalg.norm(self.last_features.astype(np.float32),axis=-1)+1e-12)
        self.last_features = self.features.copy()
        return {
            "features": self.features, "scores": scores, "categories": categories,
            "foreground": fg, "gripper": grip, "background_candidates": bgc,
            "task_relevant_background": task_rel, "selector_reusable": reusable,
            "processed_by_layer": processed, "age_before": ages_before, "age_after": ages_after,
            "consecutive_cosine_distance": delta, "source_relative_cosine_distance": drift_from_source,
            "layer_hidden_rows": np.asarray(self.layer_row_counts, dtype=np.int32),
        }

    def close(self):
        self.active = False
        for h in self.handles: h.remove()
        self.handles.clear()
