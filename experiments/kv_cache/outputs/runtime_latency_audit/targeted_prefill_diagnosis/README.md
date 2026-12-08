# Targeted prefill diagnosis

Start with [MASTER_TARGETED_DIAGNOSTIC_REPORT.md](MASTER_TARGETED_DIAGNOSTIC_REPORT.md). It summarizes the matched Fresh/B2/B3/C2 timing and separates measured results from profiler-only observations.

Supporting reports:

- [Level 1 cache execution](LEVEL1_CACHE_EXECUTION_DIAGNOSIS.md)
- [Level 2 operator/kernel analysis](LEVEL2_OPERATOR_AND_KERNEL_DIAGNOSIS.md)
- [Profiler capabilities and limits](PROFILER_CAPABILITY_REPORT.md)
- [Recommended next measurement](RECOMMENDED_NEXT_IMPLEMENTATION.md)
- [Agent execution summary](AGENT_EXECUTION_SUMMARY.md)

Machine-readable evidence is in the CSVs, `runtime_environment.json`, `RUN_STATUS.json`, and `evidence_manifest.json`. Raw Chrome traces are retained only in the validated container's `/tmp/targeted_prefill_traces*`; they are not Git artifacts.
