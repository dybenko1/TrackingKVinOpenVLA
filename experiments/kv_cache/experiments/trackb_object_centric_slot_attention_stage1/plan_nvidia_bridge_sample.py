#!/usr/bin/env python3
"""Plan a deterministic, task-diverse RGB sample from selected NVIDIA shards.

Run inside the validated experiment container after the selected video files
are SHA-verified. Only episode/task metadata is read; no labels enter training.
"""
from __future__ import annotations

import bisect
import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

REVISION = "b96f7216e3cff58007884656a81584c857c185ae"
CAMERA = "observation.images.image_0"
FPS = 5
STRIDE = 10  # candidates every 2 seconds; select at most 2 per demonstration
TRAIN_FILE_INDICES = [87,77,67,86,68,63,76,85,31,89,29,69,47,46,35,48,78,32,92,88,99,75,49,91,30,90,70]
ROOT = Path("/opt/openvla/cache/datasets/object_centric_slot_attention_stage1")
META = ROOT / "hf_nvidia_probe/meta/episodes/chunk-000/file-000.parquet"
DOWNLOAD_MANIFEST = ROOT / "nvidia_image_0_selected/manifest.json"
OUT = Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1")
def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["train","heldout"],default="train")
    ap.add_argument("--file-indices",default=None)
    ap.add_argument("--target",type=int,default=None)
    args=ap.parse_args()
    file_indices=TRAIN_FILE_INDICES if args.mode=="train" else sorted({int(x) for x in (args.file_indices or "").split(",") if x.strip()})
    if not file_indices: raise ValueError("heldout mode requires --file-indices")
    target=args.target or (16000 if args.mode=="train" else 256)
    plan_path=OUT/f"bridge_nvidia_candidate_plan_image0_{args.mode}.json"
    if not META.is_file() or not DOWNLOAD_MANIFEST.is_file():
        raise FileNotFoundError(f"Need cached episode metadata and completed selected-video manifest: {META}, {DOWNLOAD_MANIFEST}")
    dl = json.loads(DOWNLOAD_MANIFEST.read_text())
    if dl.get("revision") != REVISION or dl.get("camera") != CAMERA.removeprefix("observation.images."):
        raise RuntimeError("Selected video manifest does not match the pinned NVIDIA revision/camera")
    files = {int(Path(x["path"]).stem.split("-")[-1]): x for x in dl.get("files", [])}
    if not set(file_indices).issubset(files):
        raise RuntimeError(f"Missing selected SHA-verified files: {sorted(set(file_indices)-set(files))}")

    file_col = f"videos/{CAMERA}/file_index"
    chunk_col = f"videos/{CAMERA}/chunk_index"
    from_col = f"videos/{CAMERA}/from_timestamp"
    to_col = f"videos/{CAMERA}/to_timestamp"
    table = pq.read_table(META, columns=["episode_index", "tasks", chunk_col, file_col, from_col, to_col])
    episodes_by_file = defaultdict(list)
    for row in table.to_pylist():
        index = row[file_col]
        if index not in file_indices or row[chunk_col] != 0:
            continue
        task_values = row.get("tasks") or []
        task = " | ".join(str(x) for x in task_values if x)
        start, end = row[from_col], row[to_col]
        if start is None or end is None or not math.isfinite(start) or not math.isfinite(end) or end <= start:
            continue
        episodes_by_file[int(index)].append({"episode_index": int(row["episode_index"]), "task": task,
                                             "from_timestamp": float(start), "to_timestamp": float(end)})

    candidates = []
    all_episodes = set()
    all_tasks = set()
    per_file = {}
    for file_index in file_indices:
        episodes = sorted(episodes_by_file[file_index], key=lambda x: (x["from_timestamp"], x["episode_index"]))
        if not episodes:
            raise RuntimeError(f"No metadata episodes for camera0 file {file_index}")
        starts = [x["from_timestamp"] for x in episodes]
        frame_count = int(round(max(x["to_timestamp"] for x in episodes) * FPS))
        start_candidate = len(candidates)
        for frame_index in range(0, frame_count, STRIDE):
            ts = frame_index / FPS
            i = bisect.bisect_right(starts, ts) - 1
            if i < 0 or not (episodes[i]["from_timestamp"] <= ts < episodes[i]["to_timestamp"]):
                continue
            ep = episodes[i]
            candidates.append({"candidate_index": len(candidates), "file_index": file_index,
                               "frame_index": frame_index, "timestamp_s": ts,
                               "episode_index": ep["episode_index"], "task": ep["task"],
                               "episode_from_s": ep["from_timestamp"], "episode_to_s": ep["to_timestamp"]})
        all_episodes.update(x["episode_index"] for x in episodes)
        all_tasks.update(x["task"] for x in episodes)
        per_file[str(file_index)] = {"episode_count": len(episodes),
                                     "task_string_count": len({x["task"] for x in episodes}),
                                     "frame_count": frame_count, "candidate_count": len(candidates)-start_candidate,
                                     "sha256": files[file_index]["sha256"], "bytes": files[file_index]["bytes"]}

    # The training pool has a 9k-episode diversity gate. Heldout mode needs a
    # smaller trajectory-disjoint visual reconstruction set.
    if args.mode == "train" and (len(all_episodes) < 9000 or len(candidates) < 24000 or len(all_tasks) < 6500):
        raise RuntimeError(f"Diversity/candidate gates failed: episodes={len(all_episodes)}, candidates={len(candidates)}, tasks={len(all_tasks)}")
    if len(candidates) < target:
        raise RuntimeError(f"Candidate pool too small for target {target}: candidates={len(candidates)}")
    plan = {"status": "planned", "mode":args.mode, "repo_id": "nvidia/BridgeData2_LeRobot_v3", "revision": REVISION,
            "camera_key": CAMERA, "camera_choice": "single consistent image_0 view; robot and tabletop both visible in manual integrity check",
            "fps": FPS, "candidate_stride_frames": STRIDE, "candidate_stride_seconds": STRIDE/FPS,
            "candidate_count": len(candidates), "episode_count": len(all_episodes),
            "task_string_count": len(all_tasks), "selection_target": target,
            "file_indices": file_indices, "per_file": per_file,
            "sampling_policy": "Greedy metadata coverage across complete demos; extract two-second candidate frames, filter exact black frames, select one midpoint frame per demo then at most one temporally separated second frame per demo using task-balanced round-robin; deduplicate decoded RGB hashes.",
            "training_use": "Self-supervised image feature reconstruction only; task strings are provenance/diversity metadata and are not passed to the training loss.",
            "environment_identity": "Not recorded in the converted episode metadata; task-string coverage is the available diversity proxy.",
            "episodes": [{"file_index": i, **ep} for i in file_indices for ep in episodes_by_file[i]],
            "candidates": candidates}
    OUT.mkdir(parents=True, exist_ok=True)
    tmp=plan_path.with_suffix(".json.tmp");tmp.write_text(json.dumps(plan,separators=(",",":"))+"\n");os.replace(tmp,plan_path)
    summary={k:v for k,v in plan.items() if k not in ("episodes","candidates")}
    (OUT/"bridge_nvidia_candidate_plan_image0_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    main()
