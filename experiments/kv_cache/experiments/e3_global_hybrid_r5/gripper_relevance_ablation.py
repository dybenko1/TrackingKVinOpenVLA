"""Frozen E3 BG-streak-5 plus optional RGB-derived gripper protection.

The helper deliberately contains no policy or cache code.  It makes the token
selection rule explicit and testable; the live runner remains a thin adapter
over the already validated E3 rolling-cache runner.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch import nn


@dataclass
class Selection:
    semantic_fg: np.ndarray
    gripper: np.ndarray
    mandatory_fg: np.ndarray
    attention: np.ndarray
    streak_due: np.ndarray
    fresh: np.ndarray
    reused: np.ndarray
    streak_now: np.ndarray
    streak_after: np.ndarray
    fallback: bool


def gripper_protection_mask(x: float, y: float, image_size: int = 224,
                            grid_size: int = 16, radius: int = 1) -> np.ndarray:
    """Row-major patch mask centered at a policy-input pixel coordinate."""
    if not np.isfinite([x, y]).all() or image_size <= 0 or grid_size <= 0 or radius < 0:
        raise ValueError("Invalid gripper coordinate or grid geometry")
    col = int(np.clip(float(x) / (image_size / grid_size), 0, grid_size - 1))
    row = int(np.clip(float(y) / (image_size / grid_size), 0, grid_size - 1))
    mask = np.zeros((grid_size, grid_size), dtype=bool)
    mask[max(0, row-radius):min(grid_size, row+radius+1),
         max(0, col-radius):min(grid_size, col+radius+1)] = True
    return mask.reshape(-1)


def select_tokens(scores: np.ndarray, threshold: float, prior_streak: np.ndarray,
                  attention_scores: Optional[np.ndarray], attention_fraction: float,
                  gripper_mask: Optional[np.ndarray], *, detection_valid: bool,
                  streak_limit: int = 5, top_background_fn=None) -> Selection:
    """Construct the specified semantic | gripper | attention | streak union.

    ``top_background_fn`` must be the existing E3 ranking helper. It receives
    (attention_scores, mandatory_fg, fraction) so ranking/ties/rounding remain
    owned by the established implementation.
    """
    s = np.asarray(scores, dtype=np.float32)
    streak = np.asarray(prior_streak, dtype=np.int16)
    if s.ndim != 2 or s.shape[1] != 256 or not np.isfinite(s).all():
        raise ValueError("scores must be finite [categories,256]")
    if streak.shape != (256,) or (streak < 0).any():
        raise ValueError("prior_streak must be nonnegative [256]")
    if not 0.0 < float(threshold) < 1.0 or not 0.0 <= float(attention_fraction) <= 1.0:
        raise ValueError("invalid threshold or attention fraction")
    semantic = s.max(axis=0) >= float(threshold)
    grip = np.zeros(256, dtype=bool) if gripper_mask is None else np.asarray(gripper_mask, dtype=bool)
    if grip.shape != (256,):
        raise ValueError("gripper mask must have 256 row-major token positions")
    mandatory = semantic | grip
    bg = ~mandatory
    if detection_valid:
        now = np.where(bg, streak + 1, 0).astype(np.int16)
        due = now >= int(streak_limit)
        if attention_fraction:
            if attention_scores is None or top_background_fn is None:
                raise ValueError("attention ranking requested without prior scores/helper")
            attention, _ = top_background_fn(attention_scores, mandatory, float(attention_fraction))
            attention = np.asarray(attention, dtype=bool)
            if attention.shape != (256,) or np.any(attention & mandatory):
                raise ValueError("attention helper returned invalid/non-background positions")
        else:
            attention = np.zeros(256, dtype=bool)
        fresh = mandatory | attention | due
        after = now.copy(); after[fresh] = 0
        fallback = False
    else:
        now = np.zeros(256, dtype=np.int16)
        due = np.zeros(256, dtype=bool)
        attention = np.zeros(256, dtype=bool)
        fresh = np.ones(256, dtype=bool)
        after = now.copy()
        fallback = True
    return Selection(semantic, grip, mandatory, attention, due, fresh, ~fresh,
                     now, after, fallback)


class GripperKeypointHead(nn.Module):
    """Compact patch-keypoint head on frozen RGB-derived DINO features."""
    def __init__(self, input_dim: int = 1024, hidden_dim: int = 256, grid_size: int = 16):
        super().__init__()
        self.grid_size = int(grid_size)
        self.proj = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim),
                                  nn.GELU(), nn.Linear(hidden_dim, 1))

    def forward(self, patch_features: torch.Tensor) -> torch.Tensor:
        if patch_features.ndim != 3 or patch_features.shape[1:] != (256, 1024):
            raise ValueError(f"expected [B,256,1024], got {tuple(patch_features.shape)}")
        return self.proj(patch_features.float()).squeeze(-1)

    @staticmethod
    def decode(logits: torch.Tensor):
        """Return soft-argmax (x,y) in 224px policy geometry and peak confidence."""
        if logits.ndim != 2 or logits.shape[1] != 256:
            raise ValueError("logits must be [B,256]")
        probs = torch.softmax(logits.float(), dim=-1).reshape(-1, 16, 16)
        coords = torch.arange(16, device=logits.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        x = ((probs * (xx + 0.5)).sum((1, 2)) * 14.0)
        y = ((probs * (yy + 0.5)).sum((1, 2)) * 14.0)
        return torch.stack((x, y), dim=-1), probs.flatten(1).max(-1).values


def transform_raw_point_to_policy(x: float, y: float, raw_size: int = 256,
                                  output_size: int = 224, crop_fraction: float = 0.9):
    """Map an unrotated camera pixel center through 180° + resize + center crop."""
    if not (0 <= x < raw_size and 0 <= y < raw_size):
        raise ValueError("raw point lies outside image")
    if not 0 < crop_fraction <= 1:
        raise ValueError("crop_fraction must be in (0,1]")
    # Pixel-center normalized coordinates, followed by OpenVLA's 180-degree
    # orientation and the existing centered area crop.
    nx, ny = 1.0 - (x + 0.5) / raw_size, 1.0 - (y + 0.5) / raw_size
    extent = float(crop_fraction) ** 0.5
    start = (1.0 - extent) / 2.0
    px = ((nx - start) / extent) * output_size - 0.5
    py = ((ny - start) / extent) * output_size - 0.5
    return float(np.clip(px, 0, output_size - 1)), float(np.clip(py, 0, output_size - 1))


def project_world_to_camera_pixel(world_xyz, camera_xyz, camera_xmat, fovy_deg,
                                  width: int, height: int):
    """Project into LIBERO observation pixels (top-origin camera convention).

    MuJoCo projection's vertical axis is bottom-origin. LIBERO's configured
    IMAGE_CONVENTION flips the rendered observation vertically, so convert
    that coordinate here before the additional OpenVLA 180-degree rotation.
    """
    p = np.asarray(world_xyz, np.float64)
    c = np.asarray(camera_xyz, np.float64)
    R = np.asarray(camera_xmat, np.float64).reshape(3, 3)
    local = R.T @ (p - c)
    depth = -float(local[2])
    if not np.isfinite(local).all() or depth <= 0:
        raise ValueError("point is not in front of camera")
    half = np.tan(np.deg2rad(float(fovy_deg)) / 2.0)
    aspect = float(width) / float(height)
    u = (float(local[0]) / depth / (2 * half * aspect) + 0.5) * width - 0.5
    v_bottom_origin = (0.5 - float(local[1]) / depth / (2 * half)) * height - 0.5
    v = height - 1.0 - v_bottom_origin
    return float(u), float(v), depth
