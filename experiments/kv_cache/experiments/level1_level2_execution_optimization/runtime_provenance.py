"""In-process provenance for CEO-V2 benchmark workers.

Call only after importing the modules under test and loading the model. This
module deliberately avoids initializing or synchronizing CUDA; device telemetry
is supplied by the execution wrapper that owns the measurement process.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_DISTRIBUTIONS = (
    "torch", "transformers", "tokenizers", "numpy", "scipy", "timm",
    "accelerate", "mujoco", "robosuite", "gym", "pytest",
)


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _loaded_module_record(name: str) -> dict[str, Any]:
    module = sys.modules.get(name)
    if module is None:
        raise RuntimeError(f"Required benchmark module is not loaded in this process: {name}")
    module_file = getattr(module, "__file__", None)
    spec = getattr(module, "__spec__", None)
    origin = getattr(spec, "origin", None)
    path = Path(module_file or origin).resolve() if (module_file or origin) else None
    if path is None or not path.is_file():
        raise RuntimeError(f"Loaded module has no hashable source file: {name} ({origin})")
    return {
        "module": name,
        "origin": str(origin) if origin else None,
        "loaded_file": str(path),
        "sha256": sha256_file(path),
    }


def _package_versions(distributions: Sequence[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in distributions:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_runtime_manifest(
    *,
    run_id: str,
    source_commit: str,
    source_branch: str,
    module_names: Sequence[str],
    checkpoint_paths: Mapping[str, str | os.PathLike[str]] | None = None,
    config: Mapping[str, Any] | None = None,
    container: Mapping[str, Any] | None = None,
    device_metadata: Mapping[str, Any] | None = None,
    source_dirty: bool | None = None,
    source_diff_sha256: str | None = None,
    distributions: Sequence[str] = DEFAULT_DISTRIBUTIONS,
    model_loaded: bool,
) -> dict[str, Any]:
    """Capture actual loaded module paths/hashes and caller-supplied run identity.

    `source_commit` must be injected by the host when the container does not
    mount the worktree's Git metadata. `module_names` must refer to modules
    already in `sys.modules`, so the recorded hash describes the code actually
    imported by this process rather than a guessed repository path.
    """
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id or ""):
        raise ValueError("run_id must be a nonempty filesystem-safe identifier")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", source_commit or ""):
        raise ValueError("host-supplied source_commit must be a full 40-character Git SHA")
    if not source_branch or source_branch.startswith("-"):
        raise ValueError("host-supplied source_branch is required")
    if source_dirty is None or not isinstance(source_dirty, bool):
        raise ValueError("host-supplied source_dirty must be an explicit boolean")
    if not source_diff_sha256 or not re.fullmatch(r"[0-9a-fA-F]{64}", source_diff_sha256):
        raise ValueError("host-supplied source_diff_sha256 must be a 64-character SHA-256")
    if not source_dirty and source_diff_sha256.lower() != hashlib.sha256(b"").hexdigest():
        raise ValueError("clean source state must carry the SHA-256 of an empty diff")
    if not module_names:
        raise ValueError("At least one actually loaded module must be recorded")
    modules = [_loaded_module_record(name) for name in module_names]
    checkpoints = {}
    for name, raw_path in (checkpoint_paths or {}).items():
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {name}={path}")
        checkpoints[name] = {"path": str(path), "size_bytes": path.stat().st_size,
                             "sha256": sha256_file(path)}
    return {
        "schema_version": 1,
        "run_id": str(run_id),
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "process": {"pid": os.getpid(), "hostname": platform.node(),
                    "cwd": os.getcwd(), "executable": sys.executable,
                    "argv": list(sys.argv),
                    "python": platform.python_version(),
                    "platform": platform.platform(), "sys_path": list(sys.path)},
        "source": {"host_supplied_commit": str(source_commit),
                   "host_supplied_branch": str(source_branch),
                   "dirty": source_dirty,
                   "diff_sha256": source_diff_sha256},
        "container": dict(container or {}),
        "device": dict(device_metadata or {}),
        "environment": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "TRANSFORMERS_CACHE": os.environ.get("TRANSFORMERS_CACHE"),
                        "HF_HOME": os.environ.get("HF_HOME")},
        "packages": _package_versions(distributions),
        "model_loaded_before_capture": bool(model_loaded),
        "modules_loaded_in_this_process": modules,
        "checkpoints": checkpoints,
        "configuration": dict(config or {}),
    }


def write_runtime_manifest(path: str | os.PathLike[str], manifest: Mapping[str, Any]) -> None:
    """Atomically persist a manifest without exposing partial JSON on failure."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n"
    fd, temp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, target)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
