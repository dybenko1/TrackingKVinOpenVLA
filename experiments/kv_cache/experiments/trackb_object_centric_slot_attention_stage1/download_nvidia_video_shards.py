#!/usr/bin/env python3
"""Resumably fetch a small, explicitly selected NVIDIA BridgeData video subset.

Run inside the existing experiment container. This downloads only the camera
key/file indices requested on the CLI; it does not snapshot the 90 GB dataset.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

REVISION = "b96f7216e3cff58007884656a81584c857c185ae"
REPO_ID = "nvidia/BridgeData2_LeRobot_v3"
BASE = f"https://hf-mirror.com/datasets/{REPO_ID}/resolve/{REVISION}"
API = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/{REVISION}"
ROOT = Path("/opt/openvla/cache/datasets/object_centric_slot_attention_stage1")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True, choices=["image_0", "image_1", "image_2", "image_3"])
    ap.add_argument("--file-indices", required=True, help="Comma-separated video file indices")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    indices = sorted({int(x) for x in args.file_indices.split(",") if x.strip()})
    if not indices or any(x < 0 or x > 99 for x in indices):
        raise ValueError("Supply valid NVIDIA video indices in [0,99]")
    root = ROOT / f"nvidia_{args.camera}_selected"
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "download.lock").open("a+")
    import fcntl
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Download worker already owns this cache lock")
    status_path = root / "status.json"
    manifest_path = root / "manifest.json"
    mutex = threading.Lock()
    state = {"repo_id": REPO_ID, "revision": REVISION, "camera": args.camera,
             "file_indices": indices, "state": "running", "stage": "download",
             "items": {}, "updated_utc": datetime.now(timezone.utc).isoformat()}
    # The mirror ETag is an Xet object hash, not the LFS file SHA-256. Use the
    # pinned repository tree's official LFS OID and size for integrity checks.
    api_url = f"{API}/videos/observation.images.{args.camera}/chunk-000?recursive=false&expand=true&limit=100"
    api_response = requests.get(api_url, timeout=(20, 90))
    api_response.raise_for_status()
    official = {}
    for row in api_response.json():
        name = row.get("path", "").rsplit("/", 1)[-1]
        if name.startswith("file-") and name.endswith(".mp4"):
            official[name] = {"bytes": int(row["size"]), "sha256": row.get("lfs", {}).get("oid"),
                              "xet_hash": row.get("xetHash"), "git_oid": row.get("oid")}

    def update(path: str, **fields) -> None:
        with mutex:
            item = state["items"].setdefault(path, {})
            item.update(fields)
            state["updated_utc"] = datetime.now(timezone.utc).isoformat()
            state["files_completed"] = sum(x.get("state") == "complete" for x in state["items"].values())
            state["files_total"] = len(indices)
            atomic_json(status_path, state)

    def fetch(index: int) -> dict:
        rel = f"videos/observation.images.{args.camera}/chunk-000/file-{index:03d}.mp4"
        url = f"{BASE}/{rel}"
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_suffix(dest.suffix + ".partial")
        expected_info = official.get(rel.rsplit("/", 1)[-1])
        if not expected_info or len(expected_info.get("sha256") or "") != 64:
            raise RuntimeError(f"Official pinned-revision LFS SHA-256 missing for {rel}")
        expected_size = expected_info["bytes"]
        expected_sha = expected_info["sha256"]
        last_error = None
        for attempt in range(1, 7):
            try:
                head = requests.head(url, allow_redirects=True, timeout=(20, 60))
                head.raise_for_status()
                total = int(head.headers.get("Content-Length") or 0)
                etag = head.headers.get("ETag", "").strip('"')
                if total != expected_size:
                    raise RuntimeError(f"Mirror size {total} differs from official size {expected_size}")
                if dest.exists() and dest.stat().st_size == expected_size and digest(dest) == expected_sha:
                    item = {"path": rel, "bytes": expected_size, "sha256": expected_sha,
                            "source": url, "official_lfs_sha256_verified": True, "xet_hash": expected_info["xet_hash"]}
                    update(rel, state="complete", **{k: v for k, v in item.items() if k != "path"})
                    return item
                if partial.exists() and partial.stat().st_size == expected_size and digest(partial) == expected_sha:
                    os.replace(partial, dest)
                    item = {"path": rel, "bytes": expected_size, "sha256": expected_sha,
                            "source": url, "official_lfs_sha256_verified": True,
                            "resumed_complete_partial": True, "xet_hash": expected_info["xet_hash"]}
                    update(rel, state="complete", **{k: v for k, v in item.items() if k != "path"})
                    return item
                offset = partial.stat().st_size if partial.exists() else 0
                if offset >= expected_size:
                    partial.unlink(missing_ok=True)
                    offset = 0
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                response = requests.get(url, headers=headers, stream=True, allow_redirects=True,
                                        timeout=(30, 180))
                response.raise_for_status()
                content_range = response.headers.get("Content-Range", "")
                if offset and (response.status_code != 206 or not content_range.startswith(f"bytes {offset}-")):
                    response.close()
                    partial.unlink(missing_ok=True)
                    raise RuntimeError("Mirror did not honor the requested byte range")
                mode = "ab" if offset and response.status_code == 206 else "wb"
                received = offset if mode == "ab" else 0
                update(rel, state="downloading", bytes=received, total_bytes=total,
                       attempt=attempt, etag=etag)
                with partial.open(mode) as f:
                    for block in response.iter_content(1 << 20):
                        if not block:
                            continue
                        f.write(block)
                        received += len(block)
                        if received % (16 << 20) < len(block):
                            f.flush()
                            os.fsync(f.fileno())
                            update(rel, state="downloading", bytes=received, total_bytes=total,
                                   attempt=attempt, etag=etag)
                    f.flush()
                    os.fsync(f.fileno())
                response.close()
                actual_sha = digest(partial)
                if received != expected_size or actual_sha != expected_sha:
                    partial.unlink(missing_ok=True)
                    raise RuntimeError(f"Integrity gate failed: bytes={received}/{expected_size}, sha={actual_sha} expected official LFS sha {expected_sha}; mirror ETag={etag} is Xet metadata")
                os.replace(partial, dest)
                item = {"path": rel, "bytes": expected_size, "sha256": expected_sha,
                        "source": url, "official_lfs_sha256_verified": True, "xet_hash": expected_info["xet_hash"]}
                update(rel, state="complete", **{k: v for k, v in item.items() if k != "path"})
                return item
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                update(rel, state="retrying", attempt=attempt, error=last_error)
                time.sleep(min(4 * 2 ** (attempt - 1), 40))
        raise RuntimeError(f"Failed {rel}: {last_error}")

    results = []
    errors = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.workers, 4))) as pool:
            futures = {pool.submit(fetch, index): index for index in indices}
            for future in concurrent.futures.as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as exc:
                    errors.append(f"index {futures[future]}: {type(exc).__name__}: {exc}")
        if errors:
            state.update(state="failed", stage="download", errors=errors,
                         resume="Rerun this command; verified files are retained and .partial files resume by HTTP Range.")
        else:
            state.update(state="complete", stage="download_complete")
            prior_files = {}
            if manifest_path.exists():
                try:
                    prior = json.loads(manifest_path.read_text())
                    if prior.get("revision") == REVISION and prior.get("camera") == args.camera:
                        prior_files = {x["path"]: x for x in prior.get("files", [])}
                except Exception:
                    prior_files = {}
            prior_files.update({x["path"]: x for x in results})
            atomic_json(manifest_path, {"repo_id": REPO_ID, "revision": REVISION,
                                        "camera": args.camera, "files": sorted(prior_files.values(), key=lambda x: x["path"])})
        atomic_json(status_path, state)
    finally:
        lock.close()
    if errors:
        raise RuntimeError("; ".join(errors))
    print(json.dumps({"state": "complete", "manifest": str(manifest_path), "files": results}, indent=2))


if __name__ == "__main__":
    main()
