"""Standalone selector for the frozen E3 Expanded Global RAW model.

This module intentionally contains no OpenVLA policy, VLA-Cache, environment,
or KV-cache imports. Its inputs are E3-native final-block patch features and
already projected/normalized instruction-query embeddings.

Provenance recorded in the published E3 Expanded artifacts:
* Best development checkpoint, epoch 26:
  /opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt
  SHA-256: 7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4
* OpenVLA revision: 962318cec55ac10993ff0f5f43eda9a270b4c873
* CLIP: OpenAI ViT-B/16, SHA-256:
  5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f
* Query phrases use unchanged ``instruction_phrases`` extraction and the
  original seven Talk2DINO templates. The seven raw 512-D CLIP embeddings are
  mean-averaged per phrase, passed through the E3 projection MLP, then L2
  normalized.
* Visual input is the E3-adapted DINOv2 block 24 output followed by the
  original final DINO LayerNorm, positions 5:261 (CLS and four registers
  excluded): 256 row-major 16x16 patch vectors of width 1024.
* RAW score is sigmoid(cosine_similarity); there is no scale or cosine offset.
* Global semantic foreground is max over independent query probabilities >=
  0.475. Patch positions are returned unchanged in OpenVLA token order.

The checkpoint path and digest are sourced from the published manifest/report;
this module does not read the checkpoint at import time. The caller should use
the existing integrity-checking E3 model loader.
"""
from __future__ import annotations

from typing import Any

import numpy as np

E3_THRESHOLD = 0.475
NUM_PATCHES = 256
PATCH_WIDTH = 1024
E3_CHECKPOINT_SHA256 = "7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4"
OPENVLA_REVISION = "962318cec55ac10993ff0f5f43eda9a270b4c873"
CLIP_CHECKPOINT_SHA256 = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"


def _is_torch_tensor(value: Any) -> bool:
    # Keep torch optional so CPU-only validation can run in a lightweight env.
    return value.__class__.__module__.split(".", 1)[0] == "torch"


def _validate_shapes(patch_features: Any, projected_queries: Any) -> None:
    if len(patch_features.shape) != 2 or tuple(patch_features.shape) != (NUM_PATCHES, PATCH_WIDTH):
        raise ValueError(
            f"Expected E3 patch features [{NUM_PATCHES},{PATCH_WIDTH}] in row-major token order; "
            f"got {tuple(patch_features.shape)}"
        )
    if len(projected_queries.shape) != 2 or projected_queries.shape[1] != PATCH_WIDTH:
        raise ValueError(
            f"Expected nonempty projected query matrix [Q,{PATCH_WIDTH}], got {tuple(projected_queries.shape)}"
        )
    if projected_queries.shape[0] < 1:
        raise ValueError("At least one valid independent semantic query is required")


def raw_query_scores(patch_features: Any, projected_queries: Any) -> Any:
    """Return E3 per-query RAW probabilities with shape ``[Q,256]``.

    ``projected_queries`` must already be E3 MLP outputs normalized along the
    last dimension. Torch inputs stay on their input device; NumPy inputs use
    float32 CPU arithmetic for lightweight validation.
    """
    _validate_shapes(patch_features, projected_queries)

    if _is_torch_tensor(patch_features) or _is_torch_tensor(projected_queries):
        import torch
        import torch.nn.functional as F

        if not (_is_torch_tensor(patch_features) and _is_torch_tensor(projected_queries)):
            raise TypeError("Features and queries must both be Torch tensors or both be NumPy arrays")
        patches = F.normalize(patch_features.float(), dim=-1)
        queries = projected_queries.float()
        if not torch.isfinite(patches).all() or not torch.isfinite(queries).all():
            raise ValueError("Non-finite E3 features or projected queries")
        scores = torch.sigmoid(queries @ patches.transpose(0, 1))
        if tuple(scores.shape) != (projected_queries.shape[0], NUM_PATCHES):
            raise RuntimeError(f"Internal E3 score shape mismatch: {tuple(scores.shape)}")
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite E3 RAW scores")
        return scores

    patches = np.asarray(patch_features, dtype=np.float32)
    queries = np.asarray(projected_queries, dtype=np.float32)
    if not np.isfinite(patches).all() or not np.isfinite(queries).all():
        raise ValueError("Non-finite E3 features or projected queries")
    norms = np.linalg.norm(patches, axis=-1, keepdims=True)
    patches = patches / np.maximum(norms, np.float32(1e-12))
    cosine = queries @ patches.T
    scores = np.empty_like(cosine, dtype=np.float32)
    positive = cosine >= 0
    scores[positive] = 1.0 / (1.0 + np.exp(-cosine[positive]))
    exp_x = np.exp(cosine[~positive])
    scores[~positive] = exp_x / (1.0 + exp_x)
    if scores.shape != (queries.shape[0], NUM_PATCHES) or not np.isfinite(scores).all():
        raise ValueError("Invalid E3 RAW score matrix")
    return scores


def select_foreground(scores: Any) -> Any:
    """Apply max-over-independent-queries and the fixed 0.475 threshold."""
    if len(scores.shape) != 2 or scores.shape[1] != NUM_PATCHES or scores.shape[0] < 1:
        raise ValueError(f"Expected RAW score matrix [Q,{NUM_PATCHES}], got {tuple(scores.shape)}")
    if _is_torch_tensor(scores):
        import torch
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite E3 RAW scores")
        return scores.max(dim=0).values >= E3_THRESHOLD
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite E3 RAW scores")
    return np.max(scores, axis=0) >= E3_THRESHOLD


def predict(patch_features: Any, projected_queries: Any) -> tuple[Any, Any]:
    """Return ``(per_query_raw_probabilities, global_foreground_mask)``."""
    scores = raw_query_scores(patch_features, projected_queries)
    return scores, select_foreground(scores)
