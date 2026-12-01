#!/usr/bin/env python3
"""Extract exactly 16,000 diverse RGB frames from a pinned BridgeData LeRobot shard.

Run on the Ubuntu host (not inside the training container), because host FFmpeg
has the AV1 decoder. The plan is generated inside the training container with
PyArrow by plan_nvidia_bridge_sample.py. No policy, labels, actions, or masks
are used to choose or train on these images.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
import shutil
import subprocess
import sys
import time
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
# Layout: <repo>/cache/worktrees/<worktree>/experiments/kv_cache/experiments/<package>
# Path.parents is zero-indexed (parents[0] is the immediate parent).
WORKTREE = HERE.parents[3]
REPO = HERE.parents[6]
OUT = WORKTREE / "experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1"
VIDEO_ROOT = REPO / "cache/datasets/object_centric_slot_attention_stage1/nvidia_image_0_selected/videos/observation.images.image_0/chunk-000"
MODE = os.environ.get("SLOT_STAGE1_SAMPLE_MODE", "train")
if MODE not in {"train", "heldout"}:
    raise ValueError(f"Unknown sample mode {MODE!r}")
PLAN_PATH = OUT / f"bridge_nvidia_candidate_plan_image0_{MODE}.json"
STATUS_PATH = OUT / f"bridge_nvidia_image0_{MODE}_extraction_status.json"
CANDIDATE_DIR = OUT / f"bridge_nvidia_candidates_image0_{MODE}"
FINAL_DIR = OUT / f"bridge_nvidia_rgb_image0_{MODE}"
BUILD_DIR = OUT / f"bridge_nvidia_rgb_image0_{MODE}.building"
SAMPLE_JSON = OUT / f"bridge_nvidia_{'train_bridge' if MODE == 'train' else 'heldout_bridge'}_image0.json"
MANIFEST_JSON = OUT / f"bridge_nvidia_image0_{MODE}_sample_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def status(stage: str, state: str = "running", **fields) -> None:
    payload = {"state": state, "stage": stage, "updated_utc": datetime.now(timezone.utc).isoformat(), **fields}
    atomic_json(STATUS_PATH, payload)
    # Keep the top-level experiment status useful during host-side decoding as
    # well as during the later container stages. Preserve unrelated provenance,
    # but replace stale stage/progress fields atomically.
    run_path = OUT / "RUN_STATUS.json"
    try:
        run_status = json.loads(run_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        run_status = {}
    for stale in ("current_shard", "bytes_current_shard", "bytes_total_current_shard"):
        run_status.pop(stale, None)
    run_status.update({"state": state, "stage": stage, "updated_utc": payload["updated_utc"],
                       "progress": {key: fields.get(key) for key in
                                    ("current_video", "candidate_completed", "candidate_total", "percent",
                                     "selected_written", "selected_total") if key in fields},
                       "persistent_session": "stage1-nvidia-full-pipeline",
                       "berkeley_tfds": "paused; not used"})
    atomic_json(run_path, run_status)


def run_ffprobe(video: Path) -> dict:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=codec_name,width,height,r_frame_rate,duration,nb_frames", "-of", "json", str(video)]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    # This host's ffprobe build emits an NVIDIA nvbufsurftransform warning on
    # stdout before its JSON even when software decoding is selected.
    payload_start = result.stdout.find("{")
    if payload_start < 0:
        raise RuntimeError(f"ffprobe produced no JSON; stdout={result.stdout!r}; stderr={result.stderr!r}")
    stream = json.loads(result.stdout[payload_start:])["streams"][0]
    return stream


def extract_candidates(plan: dict) -> None:
    expected_total = int(plan["candidate_count"])
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    stride = int(plan["candidate_stride_frames"])
    done = 0
    for index in plan["file_indices"]:
        index = int(index)
        per = plan["per_file"][str(index)]
        expected = int(per["candidate_count"])
        video = VIDEO_ROOT / f"file-{index:03d}.mp4"
        if not video.is_file() or sha256(video) != per["sha256"]:
            raise RuntimeError(f"Missing or hash-mismatched source video: {video}")
        stream = run_ffprobe(video)
        if (stream.get("codec_name"), int(stream.get("width", 0)), int(stream.get("height", 0)), stream.get("r_frame_rate")) != ("av1", 640, 480, "5/1"):
            raise RuntimeError(f"Unexpected video format for file {index}: {stream}")
        frame_count = int(stream.get("nb_frames", 0))
        if frame_count != int(per["frame_count"]):
            raise RuntimeError(f"File {index} frame count mismatch: ffprobe={frame_count} metadata={per['frame_count']}")
        outdir = CANDIDATE_DIR / f"file-{index:03d}"
        pattern = outdir / "candidate_%06d.jpg"
        found = len(list(outdir.glob("candidate_*.jpg"))) if outdir.exists() else 0
        if found != expected:
            if outdir.exists():
                shutil.rmtree(outdir)
            outdir.mkdir(parents=True, exist_ok=True)
            command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-stats_period", "2",
                       "-progress", "pipe:1", "-threads", "4", "-c:v", "libdav1d", "-i", str(video),
                       "-vf", f"select='not(mod(n,{stride}))'", "-vsync", "0", "-q:v", "2",
                       "-start_number", "0", str(pattern)]
            status("decode_av1_candidates", current_video=index, candidate_completed=done,
                   candidate_total=expected_total, percent=round(100*done/expected_total, 2),
                   decoder="FFmpeg/libdav1d", video_sha256=per["sha256"])
            print("[FFMPEG_START] " + " ".join(command), flush=True)
            stderr_path = OUT / "logs" / f"bridge_nvidia_ffmpeg_{index:03d}.stderr.log"
            with stderr_path.open("w") as err:
                proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
                last_status = time.monotonic(); reported = 0
                assert proc.stdout is not None
                for line in proc.stdout:
                    if "=" not in line:
                        continue
                    key, value = line.rstrip().split("=", 1)
                    if key == "frame":
                        try: reported = int(value)
                        except ValueError: pass
                    if key == "progress" and time.monotonic() - last_status >= 4:
                        status("decode_av1_candidates", current_video=index,
                               candidate_completed=done+reported, candidate_total=expected_total,
                               percent=round(100*min(done+reported, expected_total)/expected_total, 2),
                               decoder="FFmpeg/libdav1d")
                        print(f"[FFMPEG_PROGRESS] file={index} {reported}/{expected} candidates; total {done+reported}/{expected_total}", flush=True)
                        last_status = time.monotonic()
                rc = proc.wait()
            found = len(list(outdir.glob("candidate_*.jpg")))
            if rc != 0 or found != expected:
                raise RuntimeError(f"FFmpeg file {index} exited {rc}, candidates={found}/{expected}; see {stderr_path}")
        done += expected
        print(f"[FFMPEG_COMPLETE] file={index} {expected}/{expected} total={done}/{expected_total}", flush=True)
    if done != expected_total:
        raise RuntimeError(f"Plan candidate count inconsistency: {done}/{expected_total}")


def candidate_records(plan: dict) -> list[dict]:
    records = []
    black_frames = 0
    candidate_counts = Counter()
    for c in plan["candidates"]:
        index = int(c["file_index"])
        local_index = int(c["frame_index"]) // int(plan["candidate_stride_frames"])
        path = CANDIDATE_DIR / f"file-{index:03d}" / f"candidate_{local_index:06d}.jpg"
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as im:
            if im.size != (640, 480) or im.mode not in ("RGB", "L"):
                raise RuntimeError(f"Invalid decoded RGB frame {path}: mode={im.mode}, size={im.size}")
            im.verify()
        with Image.open(path) as im:
            if all(lo == 0 and hi == 0 for lo, hi in im.convert("RGB").getextrema()):
                black_frames += 1
                continue
        digest = sha256(path)
        with Image.open(path) as im:
            pixel_digest = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
        candidate_counts[index] += 1
        records.append({**c, "path": path, "jpeg_sha256": digest,
                        "pixel_sha256": pixel_digest, "dedup_hash": pixel_digest})
    status("candidate_integrity", nonblack_candidates=len(records), black_candidates=black_frames,
           nonblack_by_file=dict(candidate_counts), candidate_total=len(plan["candidates"]))
    print(f"[CANDIDATE_QUALITY] nonblack={len(records)} black={black_frames} total={len(plan['candidates'])}", flush=True)
    return records


def stable_key(value: str) -> str:
    return hashlib.sha256(("123:" + value).encode()).hexdigest()


def choose_unique(records: list[dict], target: int) -> list[dict]:
    # Group by trajectory, while keeping all image-content hashes unique.
    per_episode: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        per_episode[int(r["episode_index"])].append(r)
    episode_meta = {}
    for ep, rows in per_episode.items():
        first = rows[0]
        episode_meta[ep] = {"task": first["task"], "start": float(first["episode_from_s"]),
                            "end": float(first["episode_to_s"])}
        mid = (episode_meta[ep]["start"] + episode_meta[ep]["end"]) / 2
        rows.sort(key=lambda x: (abs(float(x["timestamp_s"]) - mid), int(x["frame_index"])))

    selected: list[dict] = []
    used_hashes: set[str] = set()
    selected_per_episode: dict[int, list[dict]] = defaultdict(list)
    selected_per_task: Counter = Counter()

    # First pass: one centered, nonduplicate frame from every available episode.
    for ep in sorted(per_episode, key=lambda x: stable_key(f"ep:{x}")):
        # A small heldout target may be smaller than the number of source
        # episodes. Stop at the exact target instead of overfilling the split.
        # The deterministic hash order avoids selecting by model performance.
        if len(selected) >= target:
            break
        task = episode_meta[ep]["task"]
        for r in per_episode[ep]:
            if r["dedup_hash"] in used_hashes:
                continue
            selected.append(r); used_hashes.add(r["dedup_hash"])
            selected_per_episode[ep].append(r); selected_per_task[task] += 1
            break

    # Second pass: balance the additional observations across tasks, selecting
    # no more than two frames from one episode and maximizing temporal distance.
    alternatives: dict[str, list[int]] = defaultdict(list)
    for ep, rows in per_episode.items():
        if not selected_per_episode[ep]:
            # The episode had only byte-identical duplicate images; it may still
            # contribute once later if a different frame survives deduplication.
            continue
        task = episode_meta[ep]["task"]
        alternatives[task].append(ep)
    for task, eps in alternatives.items():
        eps.sort(key=lambda ep: stable_key(f"{task}:{ep}"))
    positions = Counter()
    heap = []
    for task, eps in alternatives.items():
        available = any(any(r["dedup_hash"] not in used_hashes for r in per_episode[ep]) for ep in eps)
        if available:
            heapq.heappush(heap, (selected_per_task[task], stable_key(f"task:{task}"), task))

    while len(selected) < target and heap:
        _, _, task = heapq.heappop(heap)
        eps = alternatives[task]
        chosen_ep = None; chosen_row = None
        while positions[task] < len(eps):
            ep = eps[positions[task]]; positions[task] += 1
            if len(selected_per_episode[ep]) >= 2:
                continue
            base = selected_per_episode[ep][0] if selected_per_episode[ep] else None
            rows = per_episode[ep]
            if base is not None:
                rows = sorted(rows, key=lambda x: (-abs(float(x["timestamp_s"]) - float(base["timestamp_s"])), int(x["frame_index"])))
            for r in rows:
                if r["dedup_hash"] not in used_hashes:
                    chosen_ep, chosen_row = ep, r
                    break
            if chosen_row is not None:
                break
        if chosen_row is None:
            continue
        selected.append(chosen_row); used_hashes.add(chosen_row["dedup_hash"])
        selected_per_episode[chosen_ep].append(chosen_row); selected_per_task[task] += 1
        # Requeue the task if any other episode can supply a second image.
        more = False
        for ep in eps[positions[task]:]:
            if len(selected_per_episode[ep]) < 2 and any(r["dedup_hash"] not in used_hashes for r in per_episode[ep]):
                more = True; break
        if more:
            heapq.heappush(heap, (selected_per_task[task], stable_key(f"task:{task}"), task))

    if len(selected) != target:
        raise RuntimeError(f"Unique, trajectory-diverse selection yielded {len(selected)}/{target}; will not silently shrink dataset")
    if len({r["pixel_sha256"] for r in selected}) != target:
        raise RuntimeError("Exact duplicate decoded RGB content remains in the selected sample")
    if max(Counter(int(r["episode_index"]) for r in selected).values()) > 2:
        raise RuntimeError("Selection exceeded two temporally spaced images per episode")
    return selected


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "logs").mkdir(parents=True, exist_ok=True)
    if not PLAN_PATH.is_file():
        raise FileNotFoundError(f"Run plan_nvidia_bridge_sample.py inside the container first: {PLAN_PATH}")
    plan = json.loads(PLAN_PATH.read_text())
    if plan.get("revision") != "b96f7216e3cff58007884656a81584c857c185ae":
        raise RuntimeError(f"Unexpected NVIDIA dataset revision: {plan.get('revision')}")
    if plan.get("mode") != MODE:
        raise RuntimeError(f"Planner mode {plan.get('mode')} differs from extractor mode {MODE}")
    target = int(plan["selection_target"])
    if plan.get("camera_key") != "observation.images.image_0":
        raise RuntimeError(f"Unexpected camera selection: {plan.get('camera_key')}")
    for index in plan["file_indices"]:
        source = VIDEO_ROOT / f"file-{int(index):03d}.mp4"
        if not source.is_file() or sha256(source) != plan["per_file"][str(index)]["sha256"]:
            raise RuntimeError(f"Source video missing or SHA-256 mismatch: {source}")
    if MANIFEST_JSON.exists():
        old = json.loads(MANIFEST_JSON.read_text())
        if old.get("state") == "complete" and old.get("selected_images") == target and FINAL_DIR.is_dir():
            print(f"[RESUME] Verified completed sample at {FINAL_DIR}", flush=True)
            return

    status("preflight", source_videos=len(plan["file_indices"]), file_indices=plan["file_indices"],
           planned_images=target, candidate_count=plan["candidate_count"], camera_key=plan["camera_key"])
    print(f"[PREFLIGHT_PASS] verified {len(plan['file_indices'])} SHA-pinned image_0 videos", flush=True)
    extract_candidates(plan)
    status("hash_and_select", candidate_completed=int(plan["candidate_count"]),
           candidate_total=int(plan["candidate_count"]))
    rows = candidate_records(plan)
    chosen = choose_unique(rows, target)
    chosen_episodes = len({x["episode_index"] for x in chosen})
    chosen_tasks = len({x["task"] for x in chosen if x["task"]})
    if MODE == "train" and (chosen_episodes < 8000 or chosen_tasks < 6000):
        raise RuntimeError(f"Selected RGB diversity gate failed: images={len(chosen)}, episodes={chosen_episodes}, nonempty_tasks={chosen_tasks}")
    print(f"[SELECTION_COMPLETE] images={len(chosen)} episodes={chosen_episodes} tasks={chosen_tasks}", flush=True)

    if BUILD_DIR.exists(): shutil.rmtree(BUILD_DIR)
    BUILD_DIR.mkdir(parents=True)
    records = []
    selected_by_episode = Counter(int(x["episode_index"]) for x in chosen)
    task_counts = Counter(x["task"] for x in chosen)
    for i, r in enumerate(sorted(chosen, key=lambda x: (int(x["episode_index"]), int(x["frame_index"]))), 1):
        filename = f"episode-{int(r['episode_index']):05d}_frame-{int(r['frame_index']):06d}.jpg"
        shutil.copyfile(r["path"], BUILD_DIR / filename)
        rec = {"uid": f"bridge:nvidia:{plan['revision']}:episode-{int(r['episode_index'])}:frame-{int(r['frame_index'])}",
               "source": "BridgeDataV2-NVIDIA-LeRobot-v3",
               "trajectory_id": f"nvidia-episode-{int(r['episode_index'])}",
               "episode_index": int(r["episode_index"]), "task_metadata_only": r["task"],
               "frame_index": int(r["frame_index"]), "timestamp_s": float(r["timestamp_s"]),
               "camera_key": plan["camera_key"], "video_file_index": int(r["file_index"]),
               "image_path": str(FINAL_DIR / filename), "encoded_image_sha256": r["jpeg_sha256"],
               "pixel_sha256": r["pixel_sha256"],
               "dataset_revision": plan["revision"], "source_video_sha256": plan["per_file"][str(r["file_index"])]["sha256"],
               "split": "train" if MODE == "train" else "bridge_heldout"}
        records.append(rec)
        if i % 1000 == 0:
            status("write_selected_rgb", selected_written=i, selected_total=target,
                   episodes=len(selected_by_episode), tasks=len(task_counts))

    if FINAL_DIR.exists():
        # Only remove our prior incomplete output; a completed manifest returned above.
        shutil.rmtree(FINAL_DIR)
    os.replace(BUILD_DIR, FINAL_DIR)
    for r in records:
        if not Path(r["image_path"]).is_file(): raise RuntimeError(f"Missing finalized RGB image: {r['image_path']}")
    atomic_json(SAMPLE_JSON, records)
    manifest = {
        "state": "complete", "dataset": "nvidia/BridgeData2_LeRobot_v3", "revision": plan["revision"],
        "license": "OpenMDW1.1 per dataset card", "source_videos": [
            {"file_index": int(i), "path": str(VIDEO_ROOT / f"file-{int(i):03d}.mp4"),
             "bytes": int(plan["per_file"][str(i)]["bytes"]), "sha256": plan["per_file"][str(i)]["sha256"]}
            for i in plan["file_indices"]],
        "camera_key": plan["camera_key"], "camera_selection": "single consistent observation.images.image_0 view; tabletop and robot visible",
        "source_codec": "AV1", "source_resolution": [640, 480], "source_fps": 5,
        "host_decoder": "FFmpeg libdav1d", "candidate_stride_frames": plan["candidate_stride_frames"],
        "candidate_stride_seconds": plan["candidate_stride_seconds"], "candidate_count": len(rows),
        "selected_images": len(records), "unique_image_hashes": len({r["pixel_sha256"] for r in records}),
        "unique_episodes": len(selected_by_episode), "unique_task_strings": len({x for x in task_counts if x}),
        "available_episodes_in_selected_files": plan["episode_count"],
        "available_task_strings_in_selected_files": plan["task_string_count"],
        "black_candidate_frames_removed": len(plan["candidates"]) - len(rows),
        "selection_policy": "At least one centered frame per available episode; at most two per episode; second frames are maximally separated in time and allocated round-robin across task strings; exact JPEG duplicates removed before selection.",
        "sampling_seed": 123, "training_use": "RGB reconstruction only; task strings are provenance/diversity metadata and are not passed to the training loss.",
        "environment_identity": "Not recorded in this LeRobot episode metadata; task-string coverage is reported as the available diversity proxy.",
        "lossy_conversion_note": "The NVIDIA conversion stores AV1 video; extracted RGB pixels are the decoded converted video, not original TFDS JPEG bytes.",
        "selected_task_counts": dict(sorted(task_counts.items())),
        "frames_per_episode_distribution": dict(sorted(Counter(selected_by_episode.values()).items())),
        "sample_manifest": str(SAMPLE_JSON), "rgb_directory": str(FINAL_DIR),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(MANIFEST_JSON, manifest)
    status("complete", state="complete", selected_images=len(records),
           unique_episodes=len(selected_by_episode), unique_tasks=len(task_counts),
           rgb_directory=str(FINAL_DIR), manifest=str(MANIFEST_JSON))
    print("[NVIDIA_BRIDGE_SAMPLE_COMPLETE]", json.dumps({k: manifest[k] for k in ["selected_images", "unique_episodes", "unique_task_strings", "frames_per_episode_distribution", "rgb_directory", "sample_manifest"]}), flush=True)
    # The verified sample and its manifest are sufficient for safe resume; drop
    # only regenerable intermediate JPEG candidates to conserve persistent disk.
    shutil.rmtree(CANDIDATE_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
