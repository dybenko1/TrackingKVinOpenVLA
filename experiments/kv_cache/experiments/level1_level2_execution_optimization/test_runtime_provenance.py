"""CPU-only tests for CEO-V2 in-process provenance capture."""
from __future__ import annotations

import importlib.util
import hashlib
import json
import sys
import types

import pytest

from experiments.kv_cache.experiments.level1_level2_execution_optimization.runtime_provenance import (
    build_runtime_manifest,
    sha256_file,
    write_runtime_manifest,
)

CLEAN_DIFF_SHA = hashlib.sha256(b"").hexdigest()
TEST_COMMIT = "a" * 40


def _install_loaded_module(monkeypatch, name, source_file):
    module = types.ModuleType(name)
    module.__file__ = str(source_file)
    module.__spec__ = importlib.util.spec_from_file_location(name, source_file)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def test_manifest_hashes_loaded_module_not_expected_path(tmp_path, monkeypatch):
    source = tmp_path / "actually_imported.py"
    source.write_text("ACTUAL = 7\n")
    name = "ceo_test_loaded_module"
    _install_loaded_module(monkeypatch, name, source)
    manifest = build_runtime_manifest(
        run_id="cpu-test-1", source_commit=TEST_COMMIT, source_branch="test-branch", module_names=[name],
        distributions=[], source_dirty=False, source_diff_sha256=CLEAN_DIFF_SHA,
        model_loaded=True,
    )
    record = manifest["modules_loaded_in_this_process"][0]
    assert record["loaded_file"] == str(source.resolve())
    assert record["sha256"] == sha256_file(source)
    assert manifest["source"]["host_supplied_commit"] == TEST_COMMIT
    assert manifest["source"]["host_supplied_branch"] == "test-branch"
    assert manifest["model_loaded_before_capture"] is True


def test_missing_loaded_module_fails_closed():
    with pytest.raises(RuntimeError, match="not loaded"):
        build_runtime_manifest(
            run_id="cpu-test-2", source_commit=TEST_COMMIT, source_branch="test-branch",
            module_names=["ceo_module_that_is_not_loaded"], distributions=[],
            source_dirty=False, source_diff_sha256=CLEAN_DIFF_SHA, model_loaded=False,
        )


def test_missing_host_commit_fails_closed(monkeypatch, tmp_path):
    source = tmp_path / "module.py"
    source.write_text("VALUE = 1\n")
    _install_loaded_module(monkeypatch, "ceo_test_no_commit", source)
    with pytest.raises(ValueError, match="source_commit"):
        build_runtime_manifest(
            run_id="cpu-test-3", source_commit="", source_branch="test-branch", module_names=["ceo_test_no_commit"],
            distributions=[], model_loaded=False,
        )


def test_missing_host_branch_fails_closed(monkeypatch, tmp_path):
    source = tmp_path / "module.py"
    source.write_text("VALUE = 5\n")
    _install_loaded_module(monkeypatch, "ceo_test_no_branch", source)
    with pytest.raises(ValueError, match="source_branch"):
        build_runtime_manifest(
            run_id="cpu-test-branch", source_commit=TEST_COMMIT, source_branch="",
            module_names=["ceo_test_no_branch"], distributions=[], source_dirty=False,
            source_diff_sha256=CLEAN_DIFF_SHA, model_loaded=False,
        )


def test_checkpoint_identity_and_atomic_manifest_write(tmp_path, monkeypatch):
    source = tmp_path / "module.py"
    source.write_text("VALUE = 2\n")
    _install_loaded_module(monkeypatch, "ceo_test_checkpoint", source)
    checkpoint = tmp_path / "frozen.pt"
    checkpoint.write_bytes(b"frozen checkpoint")
    manifest = build_runtime_manifest(
        run_id="cpu-test-4", source_commit=TEST_COMMIT, source_branch="test-branch", module_names=["ceo_test_checkpoint"],
        checkpoint_paths={"policy": checkpoint}, distributions=[], source_dirty=False,
        source_diff_sha256=CLEAN_DIFF_SHA, model_loaded=True,
    )
    destination = tmp_path / "nested" / "RUNTIME_MANIFEST.json"
    write_runtime_manifest(destination, manifest)
    loaded = json.loads(destination.read_text())
    assert loaded["checkpoints"]["policy"]["sha256"] == sha256_file(checkpoint)
    assert loaded["checkpoints"]["policy"]["size_bytes"] == checkpoint.stat().st_size
    assert not list(destination.parent.glob("*.tmp"))


def test_dirty_source_requires_diff_hash(monkeypatch, tmp_path):
    source = tmp_path / "module.py"
    source.write_text("VALUE = 3\n")
    _install_loaded_module(monkeypatch, "ceo_test_dirty_source", source)
    with pytest.raises(ValueError, match="source_diff_sha256"):
        build_runtime_manifest(
            run_id="cpu-test-5", source_commit=TEST_COMMIT, source_branch="test-branch", module_names=["ceo_test_dirty_source"],
            distributions=[], source_dirty=True, source_diff_sha256=None, model_loaded=False,
        )


def test_clean_source_requires_empty_diff_hash(monkeypatch, tmp_path):
    source = tmp_path / "module.py"
    source.write_text("VALUE = 4\n")
    _install_loaded_module(monkeypatch, "ceo_test_clean_source", source)
    with pytest.raises(ValueError, match="empty diff"):
        build_runtime_manifest(
            run_id="cpu-test-6", source_commit=TEST_COMMIT, source_branch="test-branch", module_names=["ceo_test_clean_source"],
            distributions=[], source_dirty=False, source_diff_sha256="0" * 64, model_loaded=False,
        )
