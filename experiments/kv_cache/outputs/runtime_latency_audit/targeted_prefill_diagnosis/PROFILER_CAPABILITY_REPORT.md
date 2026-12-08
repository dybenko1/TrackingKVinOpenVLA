# Profiler capability report

The validated container `trackb-v1-coco-object-20261126` exposes PyTorch 2.6.0 CPU/CUDA profiler activities, CUDA 12.8, BF16, and Nsight Compute CLI 2025.1.0. JetPack on the host is R36.4.4; host `tegrastats` is available. The container did not expose `nsys` or `tegrastats`. A bounded Nsight Compute BF16 GEMM smoke test worked (eight replay passes), validating tool operation only. A host Nsight Systems trace around `docker exec` contained no model CUDA kernels.

Fifteen model traces were captured: three samples (0, 17, 35), Fresh/B3/C2 with attention capture on, plus B3/C2 with capture off. CUDA kernel launch names and durations were observed. SDPA interface/operator evidence was observed, but launch-to-SDPA correlation is unresolved. No model-level NCU counters, Tensor Core utilization, bandwidth, or occupancy are reported.

With capture enabled, trace wall spans averaged 1.377 s Fresh, 1.985 s B3, and 2.333 s C2. These substantially exceed production timing and are intrusive. CPU self, CUDA self, range and trace wall durations overlap and cannot be summed or treated as production time. See `profiling_overhead.csv` and `runtime_environment.json`.

The model source expected Transformers 4.40.1/tokenizers 0.19.1, but runtime used 4.49.0/0.21.0. The resolved model revision and checkpoint SHA were verified. No dependency, driver, clock or power configuration was changed.
