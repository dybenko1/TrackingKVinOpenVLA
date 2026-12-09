"""Load the frozen E3 Expanded Global RAW selector for VLA-Cache integration."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .e3_selector import CLIP_CHECKPOINT_SHA256, E3_CHECKPOINT_SHA256
from .integration import find_dino_featurizer

E3_CHECKPOINT = Path(
    "/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt"
)
CLIP_CHECKPOINT = Path("/opt/openvla/cache/models/openai/clip/ViT-B-16.pt")
TEMPLATES = (
    "itap of a {}.", "a bad photo of a {}.", "a origami {}.",
    "a photo of the large {}.", "a {} in a video game.", "art of the {}.",
    "a photo of the small {}.",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify(path: Path, expected: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    got = sha256_file(path)
    if got != expected:
        raise RuntimeError(f"SHA-256 mismatch for {path}: {got} != {expected}")


def load_e3_runtime(vla: Any, device: torch.device | str = "cuda:0") -> dict[str, Any]:
    """Load only frozen E3 block-24 and projection/text components.

    The existing OpenVLA model is the policy. E3's final DINO block replaces
    its block 24 in memory, matching the previously validated E3 Global
    inference path; no second visual backbone or policy is constructed.
    """
    from experiments.kv_cache.experiments.trackb_talk2dino_native.model import (
        OpenAIClipTextTower,
        Talk2DINOProjection,
        open_clip_tokenize,
    )

    _verify(E3_CHECKPOINT, E3_CHECKPOINT_SHA256)
    _verify(CLIP_CHECKPOINT, CLIP_CHECKPOINT_SHA256)
    payload = torch.load(E3_CHECKPOINT, map_location="cpu", weights_only=False)
    if int(payload.get("epoch", -1)) != 26:
        raise RuntimeError(f"Expected E3 Expanded epoch 26, got {payload.get('epoch')}")
    dino = find_dino_featurizer(vla)
    if len(dino.blocks) != 24 or int(dino.embed_dim) != 1024:
        raise RuntimeError("E3 requires the OpenVLA DINOv2 ViT-L/14-register backbone")
    dino.blocks[23].load_state_dict(payload["block"], strict=True)
    projection_payload = payload["projection"]
    del payload

    projection = Talk2DINOProjection().eval().to(device)
    projection.load_state_dict(projection_payload, strict=True)
    for parameter in projection.parameters():
        parameter.requires_grad_(False)

    clip = OpenAIClipTextTower().eval().to(device)
    clip.load_openai_state(CLIP_CHECKPOINT)
    for parameter in clip.parameters():
        parameter.requires_grad_(False)

    return {
        "dino": dino,
        "clip": clip,
        "projection": projection,
        "tokenizer": open_clip_tokenize,
        "query_cache": {},
        "checkpoint_sha256": E3_CHECKPOINT_SHA256,
        "clip_sha256": CLIP_CHECKPOINT_SHA256,
    }


def projected_queries_for_task(task_instruction: str, runtime: dict[str, Any], device="cuda:0") -> torch.Tensor:
    """Create the original E3 independent phrase/template ensemble once/task."""
    cache = runtime["query_cache"]
    if task_instruction not in cache:
        from experiments.kv_cache.experiments.trackb_talk2dino_siglip.transfer_validation.libero_demo_ground_truth import (
            instruction_phrases,
        )

        specs = instruction_phrases(task_instruction)
        if not specs:
            raise RuntimeError(f"E3 prompt extraction returned no valid queries for: {task_instruction}")
        prompts = [template.format(spec["phrase"]) for spec in specs for template in TEMPLATES]
        tokens = runtime["tokenizer"](prompts).to(device)
        with torch.inference_mode():
            raw = runtime["clip"].encode_text(tokens).float().reshape(len(specs), len(TEMPLATES), 512).mean(dim=1)
            projected = F.normalize(runtime["projection"](raw).float(), dim=-1)
        if tuple(projected.shape) != (len(specs), 1024) or not torch.isfinite(projected).all():
            raise RuntimeError(f"Invalid cached E3 projected queries: {tuple(projected.shape)}")
        cache[task_instruction] = projected.detach()
    return cache[task_instruction]
