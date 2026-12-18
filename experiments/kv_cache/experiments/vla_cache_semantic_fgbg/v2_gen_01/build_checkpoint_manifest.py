#!/usr/bin/env python3
"""Hash and validate pinned official OpenVLA LIBERO suite checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPOS = {
    "libero_spatial": ("openvla/openvla-7b-finetuned-libero-spatial", "962318cec55ac10993ff0f5f43eda9a270b4c873"),
    "libero_object": ("openvla/openvla-7b-finetuned-libero-object", "287d6cfdf12d07b1449505f66d9bf3550257e9b3"),
    "libero_goal": ("openvla/openvla-7b-finetuned-libero-goal", "fa5ae1e7509348889295bba8e08621d8b55e9baf"),
    "libero_10": ("openvla/openvla-7b-finetuned-libero-10", "80970322773f81baa2e22fe495d0487b93a05cfa"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = {"models": {}, "schema": 1}
    for suite, (repo, revision) in REPOS.items():
        repo_cache = args.model_cache / ("models--" + repo.replace("/", "--"))
        snapshot = repo_cache / "snapshots" / revision
        if not snapshot.is_dir():
            raise FileNotFoundError(f"missing pinned snapshot: {snapshot}")
        cfg_path = snapshot / "config.json"
        index_path = snapshot / "model.safetensors.index.json"
        cfg = json.loads(cfg_path.read_text())
        stats = cfg.get("norm_stats") or {}
        if suite not in stats and f"{suite}_no_noops" not in stats:
            raise ValueError(f"{repo}@{revision} lacks action norm stats for {suite}: {sorted(stats)}")
        index = json.loads(index_path.read_text())
        shards = sorted(set(index.get("weight_map", {}).values()))
        missing = [name for name in shards if not (snapshot / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{repo}@{revision} missing shards: {missing}")
        result["models"][suite] = {
            "repo_id": repo,
            "revision": revision,
            "snapshot_path": str(snapshot),
            "norm_stats_keys": sorted(stats),
            "selected_norm_key": suite if suite in stats else f"{suite}_no_noops",
            "config_sha256": sha256(cfg_path),
            "index_sha256": sha256(index_path),
            "shards": [{"path": name, "size_bytes": (snapshot / name).stat().st_size,
                        "sha256": sha256(snapshot / name)} for name in shards],
            "processor_files": {
                name: sha256(snapshot / name)
                for name in ("preprocessor_config.json", "processor_config.json", "tokenizer_config.json")
                if (snapshot / name).is_file()
            },
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
