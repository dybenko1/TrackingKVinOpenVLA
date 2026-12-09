"""Make a lightweight local OpenVLA snapshot overlay for VLA-Cache's code sync.

Upstream ``get_vla`` synchronizes Python/config files inside its checkpoint
folder. This script protects the shared cached checkpoint by copying only
small metadata/code files and symlinking the large immutable weight shards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

SOURCE = Path(
    "/opt/openvla/cache/huggingface/transformers/models--openvla--openvla-7b-finetuned-libero-spatial/"
    "snapshots/962318cec55ac10993ff0f5f43eda9a270b4c873"
)
DEFAULT_DEST = Path("/opt/openvla/cache/datasets/vla_cache_semantic_fgbg/openvla_checkpoint_overlay")
REVISION = "962318cec55ac10993ff0f5f43eda9a270b4c873"


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prepare(source: Path = SOURCE, destination: Path = DEFAULT_DEST) -> Path:
    if not source.is_dir():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    marker = destination / ".vla_cache_overlay.json"
    if destination.exists():
        if not marker.is_file():
            raise RuntimeError(f"Refusing to reuse unmarked overlay: {destination}")
        record = json.loads(marker.read_text())
        if record.get("revision") != REVISION or record.get("source") != str(source):
            raise RuntimeError(f"Existing checkpoint overlay provenance mismatch: {record}")
        return destination

    destination.mkdir(parents=True)
    records = []
    for path in sorted(source.rglob("*")):
        if path.is_dir():
            continue
        rel = path.relative_to(source)
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved = path.resolve(strict=True)
        # Upstream rewrites config.json and copies modeling files during
        # auto-map synchronization. Copy all small code/config metadata;
        # large weight tensors remain shared read-only through symlinks.
        if path.suffix in {".json", ".py", ".txt"} or path.name == "tokenizer.model":
            shutil.copy2(resolved, target)
            records.append({"path": rel.as_posix(), "kind": "copy", "sha256": hash_bytes(target.read_bytes())})
        else:
            target.symlink_to(resolved)
            records.append({"path": rel.as_posix(), "kind": "symlink", "target": str(resolved)})
    if not any(x["path"].endswith("model-00004-of-00004.safetensors") for x in records):
        raise RuntimeError("Expected local OpenVLA checkpoint shards were not copied/linked")
    marker.write_text(json.dumps({
        "revision": REVISION, "source": str(source), "files": records,
        "policy_weights": "symlinked read-only source shards; not copied or changed",
    }, indent=2) + "\n")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args()
    print(prepare(args.source, args.destination))


if __name__ == "__main__":
    main()
