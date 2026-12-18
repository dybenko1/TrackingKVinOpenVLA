# V2 memory update frequency

Analysis includes 200 V2 episodes and 42376 policy decisions across spatial, object, goal, long. Update rates and semantic transitions are in `temporal/`; categories are reported from saved V2 semantic and reuse masks. Background persistence is conditional on the observed consecutive background streak and is not accuracy or a guarantee of safe reuse.

![Update frequency](figures/mem02a_update_frequency.png)

![Background persistence](figures/mem02b_background_persistence.png)

![Semantic transitions](figures/mem02g_semantic_transitions.png)

20 update-frequency rows; 128 cluster-summary rows; 5011131 patch transitions summarized in `temporal/mem02g_semantic_transition_summary.csv`. The unaggregated per-patch source table is retained locally. See `MEMORY_ANALYSIS_REPORT.md` for aggregation and limitations.
