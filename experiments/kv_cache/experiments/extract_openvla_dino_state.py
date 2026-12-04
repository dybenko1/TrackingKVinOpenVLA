#!/usr/bin/env python3
"""Extract only the frozen DINO tower from the locally cached OpenVLA base.

The LIBERO-Spatial fine-tune keeps both vision towers frozen and its HF
checkpoint omits those tensors. The base OpenVLA checkpoint carries the exact
frozen DINO state. This script copies only ``vision_backbone.featurizer.*``
Safetensors to ignored cache storage; it does not load or save the LLM/SigLIP.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


BASE_MODEL = Path("/data/models/huggingface/models--openvla--openvla-7b/snapshots/47a0ec7fc4ec123775a391911046cf33cf9ed83f")
OUTPUT = Path("/opt/openvla/cache/models/dinov2/openvla_vitl14_reg4_state.safetensors")
PREFIX = "vision_backbone.featurizer."


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    index_path = BASE_MODEL / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weights = index["weight_map"]
    selected = {key: shard for key, shard in weights.items() if key.startswith(PREFIX)}
    if len(selected) != 343:
        raise RuntimeError(f"Expected the known 343 DINO tensors, found {len(selected)}")
    tensors = {}
    for shard_name in sorted(set(selected.values())):
        shard_path = BASE_MODEL / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            for key, shard in selected.items():
                if shard == shard_name:
                    tensors[key[len(PREFIX):]] = handle.get_tensor(key).contiguous()
    if set(tensors) != {k[len(PREFIX):] for k in selected}:
        raise RuntimeError("DINO extraction did not copy every indexed tensor")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp), metadata={
        "source_repository": "openvla/openvla-7b",
        "source_revision": "47a0ec7fc4ec123775a391911046cf33cf9ed83f",
        "tensor_prefix": PREFIX,
        "architecture": "vit_large_patch14_reg4_dinov2.lvd142m",
        "source_finetune": "openvla/openvla-7b-finetuned-libero-spatial; vision towers frozen",
    })
    tmp.replace(OUTPUT)
    print(json.dumps({
        "source_index": str(index_path), "source_revision": "47a0ec7fc4ec123775a391911046cf33cf9ed83f",
        "source_weight_shards": sorted(set(selected.values())), "tensor_prefix": PREFIX,
        "tensor_count": len(tensors), "path": str(OUTPUT), "bytes": OUTPUT.stat().st_size,
        "sha256": digest(OUTPUT), "dtypes": sorted({str(t.dtype) for t in tensors.values()}),
    }, indent=2))


if __name__ == "__main__":
    main()
