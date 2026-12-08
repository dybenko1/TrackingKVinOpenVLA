from experiments.kv_cache.experiments.level1_level2_execution_optimization.phase_a_precision import (
    select_balanced_latency_samples,
)


def test_latency_sample_selection_is_balanced_spread_and_deterministic():
    rows = []
    for task in (4, 5, 7):
        for arm in ("A_original_e3_gripper_tr0", "B_robotics_prompts_gripper_tr0"):
            for step in range(18):
                rows.append({"task_id": task, "arm": arm, "step": step * 7,
                             "sample_id": f"{task}-{arm[0]}-{step:02d}"})
    selected = select_balanced_latency_samples(rows, 6)
    assert len(selected) == len({r["sample_id"] for r in selected}) == 36
    assert selected == select_balanced_latency_samples(rows, 6)
    for task in (4, 5, 7):
        for arm in ("A_original_e3_gripper_tr0", "B_robotics_prompts_gripper_tr0"):
            group = [r for r in selected if r["task_id"] == task and r["arm"] == arm]
            assert len(group) == 6
            assert [r["step"] for r in group] == [0, 21, 42, 70, 91, 119]


def test_latency_sample_selection_rejects_undersized_stratum():
    rows = [{"task_id": 4, "arm": "A_original", "step": 0, "sample_id": "one"}]
    try:
        select_balanced_latency_samples(rows, 2)
    except ValueError as exc:
        assert "Insufficient P0 observations" in str(exc)
    else:
        raise AssertionError("Expected undersized stratum to fail")
