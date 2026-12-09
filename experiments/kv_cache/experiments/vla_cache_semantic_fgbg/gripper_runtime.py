"""Load the frozen S1 gripper keypoint head used by V2-E3-Gripper."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch

from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import GripperKeypointHead

MANIFEST = Path(os.environ.get(
    "VLA_CACHE_GRIPPER_MANIFEST",
    "/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/detector_manifest.json",
))
EXPECTED_SHA256 = "89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_gripper_detector(device: str | torch.device = "cuda:0"):
    manifest = json.loads(MANIFEST.read_text())
    checkpoint = Path(manifest["checkpoint_path"])
    expected = manifest["sha256"]
    if expected != EXPECTED_SHA256 or sha256_file(checkpoint) != EXPECTED_SHA256:
        raise RuntimeError("Frozen S1 gripper detector checkpoint SHA-256 mismatch")
    detector = GripperKeypointHead().eval().to(device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    detector.load_state_dict(payload["state_dict"], strict=True)
    for parameter in detector.parameters():
        parameter.requires_grad_(False)
    return detector, {
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": EXPECTED_SHA256,
        "confidence_threshold": float(manifest["confidence_threshold"]),
        "parameters": sum(parameter.numel() for parameter in detector.parameters()),
    }
