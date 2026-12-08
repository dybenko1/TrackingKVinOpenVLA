# Evidence-ranked diagnostic priorities (not implemented)

| Rank | Candidate | Evidence today | Minimal next experiment | Risk/complexity |
|---|---|---|---|---|
| 1 | Reduce/reshape dynamic row compaction and remapping in C2 | `torch.isin`, `index_select`, remapping, and rectangular mask construction are confirmed in source; their time is unmeasured | Per-layer CUDA-event/operator trace, then compare a semantically identical compact-index path on matched observations | Medium; must preserve absolute positions, RoPE and cache provenance |
| 2 | Improve reduced-row GEMM and determine SDPA dispatch | Active rows shrink physically, but kernel names/utilization are absent; small-shape inefficiency is only a hypothesis | Nsight/PyTorch profiler trace on Jetson with B3 and C2 | Medium/high; backend changes can affect numerical behavior |
| 3 | Reduce/avoid task-relevance capture synchronization cost | Layer-15 relevance capture computes from assembled Q/K and transfers scores to CPU; existing timing attribution is anomalous/non-additive | Isolated, synchronized capture timing plus production timing with existing selector unchanged | Low/medium; cannot change attention source/semantics |

Do not implement any of these before matched profiling. The current evidence does not justify selecting B2 versus B3 as the next Level 2 base, nor claiming a speedup.
