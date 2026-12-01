from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from . import prepare_data as base

WORKTREE = base.WORKTREE
OUT = base.OUT
CACHE = base.CACHE
NVIDIA_REVISION = "b96f7216e3cff58007884656a81584c857c185ae"
HOST_WORKTREE = "/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-dense-grounding-v2"
CONTAINER_WORKTREE = "/opt/openvla/cache/worktrees/trackb-dense-grounding-v2"


def _container_path(value: str | Path) -> str:
    p = str(value)
    if p.startswith(HOST_WORKTREE + "/"):
        return CONTAINER_WORKTREE + p[len(HOST_WORKTREE):]
    return p


def _load_bridge_sample(mode: str, expected_count: int) -> tuple[list[dict], dict]:
    records_path = OUT / f"bridge_nvidia_{'train_bridge' if mode == 'train' else 'heldout_bridge'}_image0.json"
    manifest_path = OUT / f"bridge_nvidia_image0_{mode}_sample_manifest.json"
    if not records_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"NVIDIA {mode} sample artifacts are incomplete: {records_path}, {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("state") != "complete" or manifest.get("revision") != NVIDIA_REVISION
            or manifest.get("selected_images") != expected_count or manifest.get("camera_key") != "observation.images.image_0"):
        raise RuntimeError(f"NVIDIA {mode} sample manifest failed its identity/count gate: {manifest}")
    rows = json.loads(records_path.read_text())
    if len(rows) != expected_count or len({x["uid"] for x in rows}) != expected_count:
        raise RuntimeError(f"NVIDIA {mode} sample has wrong row/UID count: {len(rows)}")
    for row in rows:
        row["image_path"] = _container_path(row["image_path"])
        if not Path(row["image_path"]).is_file():
            raise FileNotFoundError(row["image_path"])
        if row.get("split") != ("train" if mode == "train" else "bridge_heldout"):
            raise RuntimeError(f"Incorrect source split for {row['uid']}: {row.get('split')}")
    pixels = [x.get("pixel_sha256") for x in rows]
    if None in pixels or len(set(pixels)) != expected_count:
        raise RuntimeError(f"NVIDIA {mode} sample contains missing or duplicate decoded-RGB hashes")
    return rows, manifest


def prepare() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    indexed = CACHE / "indexed"
    indexed.mkdir(parents=True, exist_ok=True)
    train_bridge, train_bridge_manifest = _load_bridge_sample("train", 16000)
    bridge_heldout, bridge_heldout_manifest = _load_bridge_sample("heldout", 256)
    train_files = {x["video_file_index"] for x in train_bridge}
    heldout_files = {x["video_file_index"] for x in bridge_heldout}
    if train_files & heldout_files:
        raise RuntimeError(f"BridgeData trajectory leakage across video file splits: {train_files & heldout_files}")
    if {x["episode_index"] for x in train_bridge} & {x["episode_index"] for x in bridge_heldout}:
        raise RuntimeError("BridgeData episode leakage between training and reconstruction holdout")

    assignments, benchmark_path, old_splits_path = base.libero_demo_assignments()
    dev_images = CACHE / "libero_development"
    heldout_images = CACHE / "libero_heldout"
    dev_images.mkdir(parents=True, exist_ok=True)
    heldout_images.mkdir(parents=True, exist_ok=True)
    dev_rows = base.cached_eval_rows("development", dev_images)
    heldout_rows = base.cached_eval_rows("new_heldout", heldout_images)
    if not dev_rows or not heldout_rows:
        raise RuntimeError("Existing LIBERO development/new-heldout oracle caches are missing")
    dev_uids = {x["uid"] for x in dev_rows}
    heldout_uids = {x["uid"] for x in heldout_rows}
    if dev_uids & heldout_uids:
        raise RuntimeError("LIBERO development and heldout frame UIDs overlap")
    dev_pixels = {x["pixel_sha256"] for x in dev_rows}
    heldout_pixels = {x["pixel_sha256"] for x in heldout_rows}
    if dev_pixels & heldout_pixels:
        raise RuntimeError("LIBERO development and heldout RGB observations overlap")

    reserved = dev_pixels | heldout_pixels | {x["pixel_sha256"] for x in train_bridge + bridge_heldout}
    train_libero, libero_summary = base.write_libero_training_images(
        assignments, CACHE / "libero_train", target=8000, reserved_pixel_hashes=reserved)
    if len(train_libero) != 8000:
        raise RuntimeError(f"LIBERO target not met: {len(train_libero)}/8000")
    libero_pixels = [x.get("pixel_sha256") for x in train_libero]
    if len(set(libero_pixels)) != len(train_libero):
        raise RuntimeError("Duplicate decoded LIBERO RGB images in training selection")
    if set(libero_pixels) & reserved:
        raise RuntimeError("LIBERO training contains pixels reserved for Bridge/dev/heldout splits")

    all_records = {"train_bridge": train_bridge, "train_libero": train_libero,
                   "bridge_heldout": bridge_heldout, "development": dev_rows, "heldout": heldout_rows}
    for split, rows in all_records.items():
        ids = [x["uid"] for x in rows]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"Duplicate UIDs in {split}")
        # The two training sources contain RGB/provenance only; they carry no
        # segmentation targets, masks, or role labels into the optimizer.
        if split in {"train_bridge", "train_libero"}:
            forbidden = {"gt_roles", "relevant", "valid", "oracle_mask", "masks"}
            if any(forbidden.intersection(x) for x in rows):
                raise RuntimeError(f"Oracle labels leaked into {split}")
        base.atomic_json(indexed / f"{split}.json", rows)

    source = WORKTREE / "experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1"
    __import__("shutil").copy2(source / "config.json", OUT / "configuration.json")
    __import__("shutil").copy2(source / "architecture.md", OUT / "architecture.md")
    manifest = {
        "status": "complete", "created_unix": time.time(), "seed": 123,
        "source_commit": os.environ.get("SLOT_STAGE1_SOURCE_COMMIT"),
        "sources": {
            "bridge": "nvidia/BridgeData2_LeRobot_v3 pinned revision; AV1 RGB from a single image_0 camera view; only selected video shards downloaded",
            "bridge_revision": NVIDIA_REVISION,
            "libero": "Existing official LIBERO HDF5 agentview_rgb observations; no policy action generation",
        },
        "bridge_selected_images": len(train_bridge), "bridge_unique_episodes": len({x["episode_index"] for x in train_bridge}),
        "bridge_unique_task_strings": train_bridge_manifest["unique_task_strings"],
        "bridge_camera_key": train_bridge_manifest["camera_key"],
        "bridge_sample_manifest": str(OUT / "bridge_nvidia_image0_train_sample_manifest.json"),
        "bridge_source_files": train_bridge_manifest["source_videos"],
        "bridge_trajectory_holdout": {
            "images": len(bridge_heldout), "sample_manifest": str(OUT / "bridge_nvidia_image0_heldout_sample_manifest.json"),
            "source_files": bridge_heldout_manifest["source_videos"],
            "use": "unlabeled reconstruction/generalization diagnostic only; no optimizer updates or checkpoint-selection labels"},
        "bridge_validation_images": len(bridge_heldout),
        "libero_task_assignments": assignments, "libero_summary": libero_summary,
        "libero_training_images": len(train_libero), "development_images": len(dev_rows), "heldout_images": len(heldout_rows),
        "libero_task_identities": sorted({x["task_id"] for x in assignments}),
        "libero_suites": sorted({x["suite"] for x in assignments}),
        "libero_mask_ground_truth": "Existing simulator-derived task-relevant role union; used only for development/evaluation, not training loss",
        "excluded_benchmark_manifest": str(benchmark_path), "prior_split_manifest": str(old_splits_path),
        "prior_90_frame_demos_excluded_from_training": True,
        "prior_336_frame_holdout_excluded_from_training_and_checkpoint_selection": True,
        "split_unit": "whole BridgeData video shard/file (and its complete episodes) / whole LIBERO demonstration",
        "targets": {"bridge_train": 16000, "libero_train": 8000, "combined_train": 24000},
        "training_masks_used": False, "training_language_used": False,
        "bridge_task_metadata_used_in_loss": False,
        "camera_and_data_limitations": [
            "NVIDIA conversion uses lossy AV1; selected frames are decoded converted RGB, not original TFDS JPEG bytes.",
            "The conversion metadata has no environment identity; task-string coverage is a diversity proxy, not environment coverage.",
            "LIBERO HDF5 availability is limited to the 12 audited task identities locally; no new simulator rollouts were run.",
            "Bridge reconstruction holdout is file-disjoint but comes from the repository train split; no segmentation ground truth is available for those images."
        ],
        "indexed_splits": {k: {"count": len(v), "path": str(indexed / f"{k}.json")} for k, v in all_records.items()},
    }
    base.atomic_json(OUT / "bridge_dataset_manifest.json", manifest)
    base.atomic_json(OUT / "libero_dataset_manifest.json", {
        "assignments": assignments, "training_count": len(train_libero),
        "development_count": len(dev_rows), "heldout_count": len(heldout_rows),
        "selected_training_samples": [{k: x.get(k) for k in ("uid", "task_id", "suite", "demo", "frame_index", "hdf5_sha256", "image_sha256")}
                                       for x in train_libero],
        "development_uids": sorted(dev_uids), "heldout_uids": sorted(heldout_uids),
        "manifest_sha256": base.sha256(OUT / "bridge_dataset_manifest.json"),
        "split_unit": manifest["split_unit"]})
    base.atomic_json(OUT / "RUN_STATUS.json", {
        "state": "complete", "stage": "nvidia_libero_dataset_preparation", "updated_unix": time.time(),
        "bridge_train": len(train_bridge), "libero_train": len(train_libero),
        "combined_train": len(train_bridge) + len(train_libero), "bridge_heldout": len(bridge_heldout),
        "libero_development": len(dev_rows), "libero_heldout": len(heldout_rows),
        "berkeley_tfds": "paused and not used", "indexed_directory": str(indexed)})
    print(f"[NVIDIA_LIBERO_DATA_COMPLETE] bridge={len(train_bridge)} libero={len(train_libero)} dev={len(dev_rows)} heldout={len(heldout_rows)}", flush=True)


if __name__ == "__main__":
    prepare()
