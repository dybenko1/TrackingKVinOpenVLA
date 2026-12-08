import csv
import json

import pytest

from experiments.kv_cache.experiments.level1_level2_execution_optimization import (
    phase_d_candidate_continuation as phase_d,
)


def _csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_d1_selects_only_a_predeclared_matched_budget_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(phase_d, "DOUT", tmp_path)
    rows = []
    for task in (4, 5):
        for state in (0, 1, 2):
            for step in (1, 2):
                for alpha, error in ((1.0, .10), (.75, .08), (.50, .095), (.25, .096), (0.0, .097)):
                    rows.append({
                        "task_id": task, "state_id": state, "step": step, "alpha": alpha,
                        "matched_optional_refresh_budget": 4,
                        "measured_temporal_kv_error_mean_after_proxy": error,
                        "role_foreground_coverage": json.dumps([.98] * 7),
                    })
    _csv(tmp_path / "refresh_priority_ablation.csv", rows)
    result = phase_d.d1_evidence()
    assert result["selected_alpha"] == .75
    assert result["decision"] == "run_one_D1_candidate"
    assert result["regression_check_scope"].startswith("task 7")


def test_d1_rejects_candidate_if_budget_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(phase_d, "DOUT", tmp_path)
    rows = []
    for task in (4, 5):
        for state in (0, 1, 2):
            for alpha, budget, error in ((1.0, 4, .10), (.75, 5, .05)):
                rows.append({"task_id":task,"state_id":state,"step":1,"alpha":alpha,
                    "matched_optional_refresh_budget":budget,
                    "measured_temporal_kv_error_mean_after_proxy":error,
                    "role_foreground_coverage":json.dumps([.98] * 7)})
    _csv(tmp_path / "refresh_priority_ablation.csv", rows)
    with pytest.raises(RuntimeError, match="changed refresh budget"):
        phase_d.d1_evidence()


def test_d2_selects_only_if_early_removed_tokens_are_lower_error(tmp_path, monkeypatch):
    monkeypatch.setattr(phase_d, "DOUT", tmp_path)
    rows = []
    for task in (4, 5):
        for state in (0, 1, 2):
            for ordering, error, recall in (("attention_only", .10, .25),
                                             ("drift_only", .08, .20),
                                             ("combined", .095, .24)):
                rows.append({"task_id":task,"state_id":state,"step":1,"ordering":ordering,
                    "boundary_layer_index":2,"removed_candidate_count":5,
                    "removed_mean_temporal_kv_error":error,"top_decile_error_recall":recall})
    _csv(tmp_path / "layer_ordering_ablation.csv", rows)
    result = phase_d.d2_evidence()
    assert result["selected_ordering"] == "drift_only"
    assert result["decision"] == "run_one_D2_candidate"


def test_d2_rejects_worse_early_removal(tmp_path, monkeypatch):
    monkeypatch.setattr(phase_d, "DOUT", tmp_path)
    rows = []
    for task in (4, 5):
        for state in (0, 1, 2):
            for ordering, error, recall in (("attention_only", .10, .25),
                                             ("drift_only", .11, .30),
                                             ("combined", .12, .35)):
                rows.append({"task_id":task,"state_id":state,"step":1,"ordering":ordering,
                    "boundary_layer_index":2,"removed_candidate_count":5,
                    "removed_mean_temporal_kv_error":error,"top_decile_error_recall":recall})
    _csv(tmp_path / "layer_ordering_ablation.csv", rows)
    result = phase_d.d2_evidence()
    assert result["selected_ordering"] is None
    assert result["decision"] == "no_D2_candidate_met_predeclared_evidence_gate"
