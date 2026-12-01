from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np

WORKTREE = Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2")
OUT = WORKTREE / "experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1"
CACHE = Path("/opt/openvla/cache/datasets/object_centric_slot_attention_stage1")
LIBERO_H5 = Path("/opt/openvla/cache/datasets/libero_ground_truth_v2_official")
LIBERO_FEATURES = Path("/opt/openvla/cache/datasets/talk2dino_openvla_adaptation_v1")
BRIDGE = CACHE / "bridge_tfds"
BRIDGE_BASE = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def download_shard(index: int, split: str = "train", total_shards: int = 1024) -> Path:
    import requests
    BRIDGE.mkdir(parents=True, exist_ok=True)
    filename = f"bridge_dataset-{split}.tfrecord-{index:05d}-of-{total_shards:05d}"
    target = BRIDGE / filename
    if target.exists() and target.stat().st_size > 1024:
        return target
    partial = target.with_suffix(target.suffix + ".partial")
    url = f"{BRIDGE_BASE}/{filename}"
    last_error = None; total_bytes = None; chunk_size = 8 << 20
    while total_bytes is None or (partial.stat().st_size if partial.exists() else 0) < total_bytes:
        offset = partial.stat().st_size if partial.exists() else 0
        if total_bytes is not None and offset > total_bytes:
            partial.unlink(missing_ok=True); offset = 0
        last_error = None
        for attempt in range(5):
            offset = partial.stat().st_size if partial.exists() else 0
            end = offset + chunk_size - 1
            headers = {"Range": f"bytes={offset}-{end}"}
            try:
                with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as response:
                    if response.status_code not in (200, 206):
                        raise RuntimeError(f"BridgeData official shard HTTP {response.status_code}: {url}")
                    if response.status_code == 206:
                        content_range = response.headers.get("Content-Range", "")
                        match = re.match(r"bytes (\d+)-(\d+)/(\d+|\*)", content_range)
                        if not match or int(match.group(1)) != offset:
                            raise RuntimeError(f"Invalid BridgeData range {content_range!r} at offset {offset}")
                        total_bytes = None if match.group(3) == "*" else int(match.group(3))
                        advertised_end = int(match.group(2))
                        expected_chunk = advertised_end - offset + 1
                        mode = "ab" if offset else "wb"
                        written = 0
                        with partial.open(mode) as f:
                            for chunk in response.iter_content(1 << 20):
                                if chunk:
                                    f.write(chunk); written += len(chunk)
                            f.flush(); os.fsync(f.fileno())
                        if written != expected_chunk:
                            raise IOError(f"Incomplete range transfer at {offset}: {written}/{expected_chunk} bytes")
                    else:
                        # Range-ignorant servers return the complete file with
                        # 200. Restart safely from byte zero and stream it.
                        total_bytes = int(response.headers["Content-Length"]) if response.headers.get("Content-Length") else None
                        mode = "wb"; written = 0
                        with partial.open(mode) as f:
                            for chunk in response.iter_content(1 << 20):
                                if chunk:
                                    f.write(chunk); written += len(chunk)
                                    if written % (32 << 20) < (1 << 20):
                                        f.flush(); os.fsync(f.fileno())
                        if total_bytes is not None and written != total_bytes:
                            raise IOError(f"Incomplete full shard transfer: {written}/{total_bytes} bytes")
                current = partial.stat().st_size
                atomic_json(OUT / "RUN_STATUS.json", {"state":"running","stage":"download_bridge_tfds_train",
                    "current_shard":filename,"bytes_current_shard":current,"bytes_total_current_shard":total_bytes,
                    "updated_unix":time.time()})
                if total_bytes is not None and current >= total_bytes:
                    if current != total_bytes: raise IOError(f"Shard size mismatch: {current}/{total_bytes}")
                    os.replace(partial, target)
                    return target
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                if attempt == 4: break
                time.sleep(min(60, 2 ** attempt))
        if last_error is not None:
            raise RuntimeError(f"Failed official BridgeData shard transfer after five attempts: {url}: {last_error}")
    raise RuntimeError(f"BridgeData shard ended without a verified total size: {url}")


def _feature_bytes(feature):
    values = feature.bytes_list.value
    return bytes(values[0]) if values else None


def _feature_text(feature):
    raw = _feature_bytes(feature)
    if raw is not None:
        return raw.decode("utf-8", errors="replace")
    values = feature.int64_list.value
    return str(values[0]) if values else ""


def bridge_candidates(shard_paths: list[Path], image_dir: Path, max_per_episode: int = 24):
    import tensorflow as tf
    from PIL import Image
    import io

    image_dir.mkdir(parents=True, exist_ok=True)
    candidates, episodes = [], []
    seen_jpeg = set()
    for shard_i, path in enumerate(shard_paths):
        shard_records = 0
        for record_i, serialized in enumerate(tf.data.TFRecordDataset([str(path)])):
            example = tf.train.SequenceExample.FromString(bytes(serialized.numpy()))
            lists = example.feature_lists.feature_list
            image_keys = [k for k in lists if k.endswith("observation/image_1") or k.endswith("/image_1")]
            if not image_keys:
                # Fail closed rather than silently switching camera views.
                raise RuntimeError(f"No official Bridge main-camera image_1 field in {path.name}; fields={list(lists)[:20]}")
            image_key = sorted(image_keys)[0]
            encoded = [_feature_bytes(x) for x in lists[image_key].feature]
            encoded = [x for x in encoded if x]
            if not encoded:
                continue
            lang_keys = [k for k in lists if "language_instruction" in k]
            instruction = _feature_text(lists[sorted(lang_keys)[0]].feature[0]) if lang_keys else ""
            episode_key = f"train-shard-{shard_i:02d}:{record_i:05d}"
            positions = np.unique(np.linspace(0, len(encoded) - 1, min(max_per_episode, len(encoded)), dtype=np.int64))
            local = []
            for frame in positions:
                raw = encoded[int(frame)]
                digest = hashlib.sha256(raw).hexdigest()
                if digest in seen_jpeg:
                    continue
                seen_jpeg.add(digest)
                name = f"{digest[:24]}.jpg"
                out = image_dir / name
                if not out.exists():
                    try:
                        Image.open(io.BytesIO(raw)).verify()
                        # Keep the official encoded JPEG bytes unchanged.
                        out.write_bytes(raw)
                    except Exception as e:
                        raise RuntimeError(f"Could not decode BridgeData image {episode_key}:{frame}: {e}")
                rec = {"uid": f"bridge:{episode_key}:{int(frame)}", "source": "BridgeData-V2-TFDS-train",
                       "trajectory_id": episode_key, "shard": path.name, "frame_index": int(frame),
                       "language_instruction_metadata_only": instruction, "image_path": str(out),
                       "encoded_image_sha256": digest,
                       "pixel_sha256":hashlib.sha256(np.asarray(Image.open(out).convert("RGB"),dtype=np.uint8).tobytes()).hexdigest()}
                candidates.append(rec); local.append(rec["uid"])
            episodes.append({"trajectory_id": episode_key, "shard": path.name,
                             "source_image_field": image_key, "source_frames": len(encoded),
                             "candidate_frames": len(local), "language_instruction_metadata_only": instruction})
            shard_records += 1
        print(f"[BRIDGE_PARSE] {path.name}: trajectories={shard_records}", flush=True)
    return candidates, episodes


def _task_id_from_path(path: Path):
    suite = path.parent.name
    slug = re.sub(r"_demo$", "", path.stem)
    return f"{suite}/{slug}"


def _benchmark_demos():
    path = OUT.parent / "trackb_talk2dino_openvla_multicategory" / "frame_manifest.json"
    manifest = json.loads(path.read_text())
    records = manifest.get("frame_records", [])
    result = {}
    for r in records:
        result.setdefault(r.get("task_id", f"{r.get('suite')}/{r.get('task')}"), set()).add(r["demo"])
    return result, path


def _old_splits():
    p = OUT.parent / "trackb_talk2dino_openvla_adaptation" / "dataset_manifest.json"
    m = json.loads(p.read_text())
    out = {t["task_id"]: t["splits"] for t in m["tasks"]}
    return out, p


def libero_demo_assignments():
    benchmark, bench_path = _benchmark_demos()
    old, old_path = _old_splits()
    rng = np.random.default_rng(123)
    files = sorted(LIBERO_H5.glob("*/*.hdf5"))
    if len(files) != 12:
        raise RuntimeError(f"Expected the audited 12 local LIBERO task files, found {len(files)}")
    result = []
    for f in files:
        task = _task_id_from_path(f)
        excluded = benchmark.get(task, set())
        if task in old:
            d = old[task]
            train = [x["demo"] for x in d["train"]]
            dev = [x["demo"] for x in d["development"]]
            test = [x["demo"] for x in d["new_heldout"]]
            # The prior 90-frame benchmark demos are not included in those lists.
            if set(train) & (set(dev) | set(test) | excluded):
                raise RuntimeError(f"Prior demo partitions overlap for {task}")
        else:
            with __import__("h5py").File(f, "r") as h:
                demos = sorted(k for k in h["data"].keys() if k.startswith("demo_"))
            available = [d for d in demos if d not in excluded]
            perm = rng.permutation(len(available))
            shuffled = [available[int(i)] for i in perm]
            n = len(shuffled)
            ntrain = int(n * .70); ndev = int(n * .15)
            train, dev, test = shuffled[:ntrain], shuffled[ntrain:ntrain+ndev], shuffled[ntrain+ndev:]
        result.append({"task_id": task, "suite": f.parent.name, "hdf5_path": str(f), "hdf5_sha256": sha256(f),
                       "excluded_90frame_benchmark_demos": sorted(excluded), "train_demos": train,
                       "development_demos": dev, "heldout_demos": test})
    return result, bench_path, old_path


def _even_indices(length: int, count: int):
    return np.unique(np.linspace(0, length - 1, min(length, count), dtype=np.int64))


def write_libero_training_images(assignments, image_dir: Path, target: int = 8000, reserved_pixel_hashes=None):
    import h5py
    from PIL import Image
    image_dir.mkdir(parents=True, exist_ok=True)
    demos = []; reserved_pixel_hashes=set(reserved_pixel_hashes or ())
    for task in assignments:
        for demo in task["train_demos"]:
            with h5py.File(task["hdf5_path"], "r") as h:
                group = h["data"][demo]
                n = len(group["actions"])
            demos.append((task, demo, n))
    # Round-robin temporal coverage gives every selected demonstration a comparable footprint.
    rows = []; candidate_per_demo=max(24,int(np.ceil(target/len(demos)*1.25)))
    for di, (task, demo, n) in enumerate(demos):
        count = candidate_per_demo
        for frame_i in _even_indices(n, count):
            rows.append({"uid": f"libero:{task['task_id']}:{demo}:{int(frame_i)}", "source": "LIBERO-recorded-agentview",
                         "trajectory_id": f"{task['task_id']}:{demo}", "suite": task["suite"], "task_id": task["task_id"],
                         "demo": demo, "frame_index": int(frame_i), "hdf5_path": task["hdf5_path"],
                         "hdf5_sha256": task["hdf5_sha256"]})
    if len(rows)<target:
        raise RuntimeError(f"LIBERO sampler candidate pool returned {len(rows)} rows, expected at least {target}")
    by_file_demo = {}
    for rec in rows:
        by_file_demo.setdefault((rec["hdf5_path"], rec["demo"]), []).append(rec)
    seen= set(reserved_pixel_hashes); unique=[]; candidate_paths=[]
    for (path, demo), recs in by_file_demo.items():
        with h5py.File(path, "r") as h:
            imgs = h["data"][demo]["obs"]["agentview_rgb"]
            for rec in recs:
                rgb = np.asarray(imgs[rec["frame_index"]], dtype=np.uint8)
                rgb_sha=hashlib.sha256(rgb.tobytes()).hexdigest()
                if rgb_sha in seen:continue
                seen.add(rgb_sha)
                out = image_dir / (hashlib.sha256(rec["uid"].encode()).hexdigest()[:24] + ".jpg")
                Image.fromarray(rgb).save(out, "JPEG", quality=95, subsampling=0)
                rec["image_path"] = str(out)
                rec["image_sha256"] = sha256(out)
                rec["pixel_sha256"]=rgb_sha
                unique.append(rec);candidate_paths.append(out)
    if len(unique)<target:raise RuntimeError(f"After removing duplicate RGB observations across splits, LIBERO has {len(unique)} unique candidates < {target}")
    chosen_idx=np.unique(np.linspace(0,len(unique)-1,target,dtype=np.int64));selected=[unique[int(i)] for i in chosen_idx]
    selected_paths={x["image_path"] for x in selected}
    for p in candidate_paths:
        if str(p) not in selected_paths:p.unlink(missing_ok=True)
    return selected, {"unique_train_demos": len(demos), "unique_task_identities": len(assignments),
                  "suites": sorted({x["suite"] for x in assignments}), "images": len(selected),
                  "candidate_frames_after_hash_dedup":len(unique),"reserved_dev_eval_pixel_hashes":len(reserved_pixel_hashes)}


def cached_eval_rows(split: str, image_dir: Path):
    from PIL import Image
    old, old_path = _old_splits()
    rows, seen = [], set()
    for task_id, splits in old.items():
        for item in splits[split]:
            p = Path(item["cache"])
            with np.load(p, allow_pickle=False) as z:
                rgb = np.asarray(z["rgb"], dtype=np.uint8)
                gt = np.asarray(z["gt"], dtype=np.float16)
                relevant = np.asarray(z["relevant"], dtype=np.float16)
                valid = np.asarray(z["valid"], dtype=np.float16)
                frame_indices = np.asarray(z["frame_indices"], dtype=np.int32)
                qjson = str(z["queries_json"].item())
            task = next(t for t in json.loads(old_path.read_text())["tasks"] if t["task_id"] == task_id)
            for j in range(len(rgb)):
                uid = f"{task_id}:{item['demo']}:{int(frame_indices[j])}"
                if uid in seen: raise RuntimeError(f"Duplicate evaluation frame {uid}")
                seen.add(uid)
                out = image_dir / (hashlib.sha256(uid.encode()).hexdigest()[:24] + ".jpg")
                if not out.exists(): Image.fromarray(rgb[j]).save(out, "JPEG", quality=96, subsampling=0)
                rows.append({"uid": uid, "source": "existing_LIBERO_simulator_cache", "task_id": task_id,
                             "suite": task["suite"], "instruction": task["instruction"], "demo": item["demo"],
                             "frame_index": int(frame_indices[j]), "image_path": str(out),
                             "pixel_sha256":hashlib.sha256(np.asarray(rgb[j],dtype=np.uint8).tobytes()).hexdigest(),
                             "query_metadata_json": qjson, "gt_roles": gt[j].tolist(),
                             "relevant": relevant[j].tolist(), "valid": valid[j].tolist(),
                             "source_cache": str(p), "source_cache_sha256": sha256(p),
                             "source_hdf5_sha256": task["hdf5_sha256"]})
    return rows


def _select_bridge_shards():
    # Uniformly span the official 1,024-shard train split to avoid a contiguous shard slice.
    return np.unique(np.linspace(0, 1023, 20, dtype=np.int64)).tolist()


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    source=WORKTREE/"experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1"
    shutil.copy2(source/"config.json",OUT/"configuration.json")
    shutil.copy2(source/"architecture.md",OUT/"architecture.md")
    existing_manifest=OUT/"bridge_dataset_manifest.json"
    indexed=CACHE/"indexed"
    required_indexed=[indexed/f"{name}.json" for name in
                      ("train_bridge","train_libero","development","heldout","bridge_heldout")]
    if existing_manifest.exists() and all(p.exists() for p in required_indexed):
        prior=json.loads(existing_manifest.read_text())
        if prior.get("status")=="complete" and prior.get("bridge_selected_images")==16000 and prior.get("libero_training_images")==8000:
            print("[DATA_PREP_RESUME] validated completed manifests found; reusing selected samples",flush=True)
            return
    disk = shutil.disk_usage(CACHE)
    estimate_bytes = 30 * (1 << 30)
    if disk.free < estimate_bytes:
        raise RuntimeError(f"Insufficient persistent storage: {disk.free} free, need at least {estimate_bytes}")
    status_path = OUT / "RUN_STATUS.json"
    atomic_json(status_path, {"state": "running", "stage": "prepare_data", "started_unix": time.time(),
                              "disk_free_bytes": disk.free, "estimated_cache_bytes": estimate_bytes})
    # BridgeData official TFDS shards, selected evenly across train split.
    shard_indices = _select_bridge_shards()
    shard_paths = []
    for i, idx in enumerate(shard_indices, 1):
        p = download_shard(idx); shard_paths.append(p)
        atomic_json(status_path, {"state": "running", "stage": "download_bridge_tfds_train",
                                  "completed_shards": i, "total_shards": len(shard_indices),
                                  "current_shard": p.name, "bytes_downloaded": sum(x.stat().st_size for x in shard_paths),
                                  "updated_unix": time.time()})
        print(f"[BRIDGE_DOWNLOAD] {i}/{len(shard_indices)} {p.name} bytes={p.stat().st_size}", flush=True)
    candidate_dir = CACHE / "bridge_candidates"
    bridge_all, bridge_episodes = bridge_candidates(shard_paths, candidate_dir)
    if len(bridge_all) < 16000:
        raise RuntimeError(f"Official sampled Bridge shards yielded only {len(bridge_all)} unique images; need 16000")
    # Deterministically trim the temporally-spaced candidate list to exactly 16k rows.
    chosen_indices = np.unique(np.linspace(0, len(bridge_all) - 1, 16000, dtype=np.int64))
    if len(chosen_indices) != 16000:
        raise RuntimeError("Could not select 16,000 unique BridgeData frames")
    bridge_rows = [bridge_all[int(i)] for i in chosen_indices]
    # A small independent TFDS validation sample supports held-out visual and
    # reconstruction diagnostics only; it never enters optimizer updates.
    val_idx = 64
    val_shard = download_shard(val_idx, split="val", total_shards=128)
    bridge_val_all, bridge_val_episodes = bridge_candidates([val_shard], CACHE / "bridge_validation_candidates", max_per_episode=12)
    if len(bridge_val_all) < 256:
        raise RuntimeError(f"Official BridgeData validation shard yielded only {len(bridge_val_all)} frames")
    bridge_train_pixels={r["pixel_sha256"] for r in bridge_rows}
    bridge_val_unique=[r for r in bridge_val_all if r["pixel_sha256"] not in bridge_train_pixels]
    if len(bridge_val_unique)<256:raise RuntimeError("BridgeData train/validation pixel deduplication left fewer than 256 validation images")
    val_rows = [bridge_val_unique[int(i)] for i in np.unique(np.linspace(0, len(bridge_val_unique)-1, 256, dtype=np.int64))]

    assignments, benchmark_manifest, old_manifest = libero_demo_assignments()
    dev_rows = cached_eval_rows("development", CACHE / "libero_development")
    eval_rows = cached_eval_rows("new_heldout", CACHE / "libero_heldout")
    if not dev_rows or not eval_rows:
        raise RuntimeError("Existing development/heldout role-mask caches are missing")
    dev_hashes={r["pixel_sha256"] for r in dev_rows};eval_hashes={r["pixel_sha256"] for r in eval_rows}
    if dev_hashes & eval_hashes:raise RuntimeError(f"Duplicate RGB observations cross development/heldout splits: {len(dev_hashes & eval_hashes)}")
    reserved_hashes={r["pixel_sha256"] for r in dev_rows+eval_rows}
    libero_rows, libero_summary = write_libero_training_images(assignments, CACHE / "libero_train", 8000,reserved_hashes)
    # Retain historical paired benchmark demonstrations as evaluation-only audit data.
    # They are not used to train or select checkpoints.
    outdata = CACHE / "indexed"
    outdata.mkdir(parents=True, exist_ok=True)
    all_records = {"train_bridge": bridge_rows, "train_libero": libero_rows,
                   "bridge_heldout": val_rows, "development": dev_rows, "heldout": eval_rows}
    for name, rows in all_records.items():
        atomic_json(outdata / f"{name}.json", rows)
    shard_meta = [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p),
                   "official_url": f"{BRIDGE_BASE}/{p.name}"} for p in shard_paths]
    manifest = {
        "status": "complete", "created_unix": time.time(), "seed": 123,
        "source_commit": os.environ.get("SLOT_STAGE1_SOURCE_COMMIT"),
        "sources": {"bridge": "Official Berkeley BridgeData V2 TFDS 1.0.0 train split; image_1 main camera only",
                    "bridge_release_url": "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/",
                    "libero": "Existing official LIBERO HDF5 demos; recorded agentview_rgb frames; no actions applied"},
        "bridge_shards": shard_meta, "bridge_trajectory_candidates": len(bridge_episodes),
        "bridge_selected_samples": [{k:r.get(k) for k in ("uid","trajectory_id","shard","frame_index","encoded_image_sha256","source")} for r in bridge_rows],
        "bridge_validation_shard": {"path":str(val_shard),"bytes":val_shard.stat().st_size,"sha256":sha256(val_shard),
            "official_url":f"{BRIDGE_BASE}/{val_shard.name}","trajectory_candidates":len(bridge_val_episodes),
            "selected_validation_images":len(val_rows),"validation_trajectory_manifest":bridge_val_episodes},
        "bridge_candidate_image_count": len(bridge_all), "bridge_selected_images": len(bridge_rows),
        "bridge_trajectory_manifest": bridge_episodes,
        "libero_task_assignments": assignments, "libero_summary": libero_summary,
        "libero_selected_samples": [{k:r.get(k) for k in ("uid","task_id","suite","demo","frame_index","hdf5_sha256","image_sha256","source")} for r in libero_rows],
        "libero_training_images": len(libero_rows), "development_images": len(dev_rows),
        "heldout_images": len(eval_rows), "bridge_heldout_images":len(val_rows),
        "libero_mask_ground_truth": "Existing simulator-derived query/role union patch masks; not per-object instance IDs",
        "excluded_benchmark_manifest": str(benchmark_manifest), "prior_split_manifest": str(old_manifest),
        "prior_90_frame_demos_excluded_from_training": True,
        "prior_336_frame_holdout_excluded_from_training_and_checkpoint_selection": True,
        "split_unit": "whole LIBERO demonstration / whole BridgeData TFRecord trajectory",
        "targets": {"bridge_train": 16000, "libero_train": 8000, "combined_train": 24000},
        "image_geometry": "source RGB is retained; OpenVLA processor supplies 224x224 DINO input during feature extraction",
        "training_masks_used": False, "language_used_for_training": False,
        "notes": ["Local LIBERO HDF5 coverage is 12 task identities across Spatial/Object/Goal, not all 90 LIBERO tasks.",
                  "BridgeData TFDS shards are a deterministic, evenly spaced subset of the official train split; no validation split is trained on.",
                  "BridgeData heldout is a 256-image sample from one official TFDS val shard and has no instance labels in this experiment.",
                  "Development and heldout labels are existing E2 role unions. They support role-mask diagnostics but do not provide independent per-instance GT identities."]}
    manifest_path = OUT / "bridge_dataset_manifest.json"
    atomic_json(manifest_path, manifest)
    atomic_json(OUT / "libero_dataset_manifest.json", {"assignments": assignments,
                "training_count": len(libero_rows), "development_count": len(dev_rows), "heldout_count": len(eval_rows),
                "selected_training_samples":[{k:r.get(k) for k in ("uid","task_id","suite","demo","frame_index","hdf5_sha256","image_sha256")} for r in libero_rows],
                "development_uids":[r["uid"] for r in dev_rows],"heldout_uids":[r["uid"] for r in eval_rows],
                "manifest_sha256": sha256(manifest_path), "split_unit": manifest["split_unit"]})
    atomic_json(status_path, {"state": "complete", "stage": "prepare_data", "training_images": 24000,
                              "bridge": len(bridge_rows), "libero": len(libero_rows),
                              "development": len(dev_rows), "heldout": len(eval_rows), "bridge_heldout":len(val_rows), "updated_unix": time.time()})
    print(f"[DATA_COMPLETE] bridge={len(bridge_rows)} libero={len(libero_rows)} dev={len(dev_rows)} heldout={len(eval_rows)}", flush=True)


if __name__ == "__main__":
    prepare()
