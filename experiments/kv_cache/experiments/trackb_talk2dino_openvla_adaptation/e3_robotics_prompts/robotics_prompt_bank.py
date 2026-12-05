"""Frozen role-routed CLIP prompt bank for the robotics-template E3 ablation."""
from __future__ import annotations
import hashlib, json

GENERAL_TEMPLATES = (
    "a photo of the {}.",
    "the {} in a robotic workspace.",
    "the visible part of the {}.",
)
GRIPPER_PROMPTS = (
    "the robotic gripper.",
    "the robotic end effector.",
    "the parallel-jaw robotic gripper.",
)
ARM_PROMPTS = (
    "the robot arm.",
    "the articulated robotic arm.",
    "the robotic manipulator.",
)
MOUNT_PROMPTS = (
    "the robot mount.",
    "the mounting base of the robotic arm.",
    "the robot arm base in a robotic workspace.",
)
ROLE_BANKS = {
    "robot_gripper": GRIPPER_PROMPTS,
    "robot_arm": ARM_PROMPTS,
    "robot_mount": MOUNT_PROMPTS,
}
ROLE_IDS = {"robot_gripper": 5, "robot_arm": 4, "robot_mount": 6}

def build_text_prompts(phrase: str, role: str) -> tuple[str, str, str]:
    if role in ROLE_BANKS:
        return ROLE_BANKS[role]
    return tuple(t.format(phrase) for t in GENERAL_TEMPLATES)

def bank_payload():
    return {
        "schema": "trackb-e3-robotics-prompts-v1",
        "general_templates": list(GENERAL_TEMPLATES),
        "role_templates": {k: list(v) for k, v in sorted(ROLE_BANKS.items())},
        "role_routing": {"robot_gripper": 5, "robot_arm": 4, "robot_mount": 6, "all_other_roles": "general"},
        "aggregation": "encode three prompts independently with frozen OpenAI CLIP ViT-B/16; arithmetic mean of raw 512-D embeddings; one embedding per query",
        "normalization": "same as original E3 after projection; no pre-mean normalization",
    }

def fingerprint(dataset_manifest_sha256: str, clip_sha256: str) -> str:
    payload = {**bank_payload(), "dataset_manifest_sha256": dataset_manifest_sha256, "clip_sha256": clip_sha256}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()
