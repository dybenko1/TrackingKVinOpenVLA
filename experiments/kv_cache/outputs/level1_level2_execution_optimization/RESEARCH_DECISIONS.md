# Research Decisions

- Phase A chooses policy precision based on numerical agreement and runtime jointly; a faster sparse projection alone is insufficient.
- Phase B is the live reference for true in-place storage; report any task regressions and latency cost directly.
- Phase C hidden-state skipping is a separate algorithmic approximation. Select it only after considering task success before speed.
- Phase D is regression-calibrated on previously examined scenarios. Source-aligned K/V error is a diagnostic proxy and does not establish action safety.
- No projection-row or theoretical FLOP reduction is described as a measured end-to-end acceleration.
- None of the nine LIBERO Spatial scenarios is an independent generalization holdout.
