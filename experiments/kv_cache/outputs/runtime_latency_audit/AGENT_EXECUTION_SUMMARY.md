# Agent execution summary

- Lead: coordinated evidence scope, common timing definitions, source cross-check and final synthesis.
- Agent 1: independently audited Phase A Fresh measurement scope, Phase B B1/B2/B3 source paths and profiles; wrote Fresh and Level 1 reports/tables.
- Agent 2: independently audited full-policy evidence, C2 source, layerwise shape/FLOP records and attention interface; wrote full-policy and Level 2 reports/tables.
- Concurrency: both agents inspected their separate workstreams concurrently; they did not edit shared production code.
- GPU queue: the initial unprivileged shell could not access `/var/run/docker.sock`, and local `nvidia-smi` failed NVIDIA NvRm/Nvmap initialization. The lead then used the approved elevated Docker execution path to reach the validated Orin container. All matched GPU runs were executed serially; the container process list showed no competing workload and no process was terminated.
- Cross-review: Agent 1 reviewed Agent 2's timing/FLOP/backend claims and found them conservative and consistent; Agent 2 cross-reviewed Agent 1 and found the Fresh/Level 1 scope conclusions consistent; both workstreams agreed that B2/B3 timing anomaly and attribution remain non-causal.
- Shared benchmarks: 36 saved RGB/mask pairs were used. Fresh/B2/B3 manager timing (5 repeats) and Fresh/B3/C2 prefill timing (3 repeats), plus a B2-only prefill arm (3 repeats), ran sequentially. The common-anchor setup is not aged-cache trajectory replay. CUDA event hooks measured full Llama prefill; no per-operator profiler run was performed.
- Deviation: per-operator/per-layer profiling, actual SDPA/GEMM kernel dispatch, profiler overhead, and clock/temperature traces were not collected; these remain unknown. Jetson `nvidia-smi` does not expose GPU utilization or memory stats in this image. Four recoverable harness issues were fixed and the resulting runs completed.
