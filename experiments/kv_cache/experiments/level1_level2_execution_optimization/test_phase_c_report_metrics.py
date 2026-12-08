from experiments.kv_cache.experiments.level1_level2_execution_optimization.run_level2_hidden_state import (
    compatible_runner_report_revision,
    scenario_metrics,
)


def test_scenario_metrics_uses_recorded_active_query_field_names():
    episode={"schedule":"C1_cutoff6","task_id":4,"state_id":0,"success":True,
        "records":[{"actual_reuse_coverage":.4,"actual_reused_tokens":100,
            "k_projection_rows_skipped":10,"v_projection_rows_skipped":10,
            "token_age_max":3,"peak_gpu_memory_bytes":1000,"policy_latency_ms":50}],
        "source_extras":[{"active_rows_by_layer":[{"layer":0,"query_rows":10,
            "full_kv_context_length":261,"fresh_kv_rows":100}]}]}
    summary, flops=scenario_metrics(episode,{"hidden_size":8,"intermediate_size":16,"kv_width":4})
    assert abs(summary["hidden_query_reduction_mean"]-(1-10/261))<1e-12
    assert len(flops)==1


def test_resume_compatibility_allows_only_runner_hash_difference():
    prior={"status":"complete","configuration":{"run_fingerprint":"old","threshold":.475,
        "source_hashes":{"runner":"oldsha","hidden":"stable"}}}
    current={"run_fingerprint":"new","threshold":.475,
        "source_hashes":{"runner":"newsha","hidden":"stable"}}
    assert compatible_runner_report_revision(prior,current)
    current["threshold"]=.50
    assert not compatible_runner_report_revision(prior,current)
