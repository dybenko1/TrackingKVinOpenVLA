# Architecture and implementation

KEEP-A reorders only the final eligible V2 reusable-position list before the existing Llama pruning boundaries. V2 semantic masks, gripper protection, layer-15 task relevance, adaptive schedule, candidate population, per-layer integer budgets, cache lifecycle, attention, model, and action decoding remain unchanged. S=1 prioritizes all eligible patches by descending eligible streak and row-major tie-break. S=3 prioritizes only streaks >=3, preserving V2 order for the remaining eligible candidates. Persistence resets on ineligibility and at episode boundaries.
