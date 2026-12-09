import csv

import pytest

from experiments.kv_cache.experiments.level1_level2_execution_optimization.summarize_matched_prefill import (
    CONFIGS,
    MODES,
    load_rows,
    summarize,
)


def _write_fixture(root, *, omit_repeat=None, bad_hash=None):
    tasks = (4, 4, 5, 5, 7, 7)
    for config in CONFIGS:
        out = root / config
        out.mkdir(parents=True)
        path = out / "matched_prefill_calls.csv"
        fields = ["sample_index", "task_id", "state_id", "mode", "repeat",
                  "wall_ms", "llama_prefill_cuda_ms", "rgb_sha256", "mask_sha256"]
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for sample in range(6):
                for mode in MODES:
                    for rep in range(5):
                        if omit_repeat == (config, sample, mode, rep):
                            continue
                        writer.writerow({
                            "sample_index": sample, "task_id": tasks[sample],
                            "state_id": sample // 3, "mode": mode, "repeat": rep,
                            "wall_ms": 100 + sample + rep,
                            "llama_prefill_cuda_ms": 50 + sample + rep,
                            "rgb_sha256": ("a" if bad_hash == (config, sample) else "b") * 64,
                            "mask_sha256": "c" * 64,
                        })


def test_summarize_requires_complete_paired_four_arm_screen(tmp_path):
    _write_fixture(tmp_path)
    summary = summarize(tmp_path, bootstrap_reps=100, seed=7)
    assert summary["status"] == "screen_summary_complete"
    assert summary["timed_rows"] == 360
    assert summary["same_rgb_and_mask_hashes_across_all_arms"] is True
    assert (tmp_path / "paired_sample_metrics.csv").is_file()
    assert (tmp_path / "paired_effects.csv").is_file()
    assert (tmp_path / "summary.json").is_file()


def test_rejects_incomplete_repeats(tmp_path):
    _write_fixture(tmp_path, omit_repeat=("control_flags_off", 0, "Fresh", 0))
    with pytest.raises(ValueError, match="expected 90 timed rows"):
        load_rows(tmp_path)


def test_rejects_changed_input_hashes_between_configurations(tmp_path):
    _write_fixture(tmp_path, bad_hash=("index_plan_only", 0))
    with pytest.raises(ValueError, match="not identical"):
        load_rows(tmp_path)
