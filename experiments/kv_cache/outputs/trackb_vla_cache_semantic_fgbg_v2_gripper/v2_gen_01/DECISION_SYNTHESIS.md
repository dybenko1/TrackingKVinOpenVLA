# V2-GEN-01 / V2-MEM-02 decision synthesis

## Cross-suite success

- All 600 episodes across 200 matched scenarios are included.
- V2 vs Fresh: paired difference -3.0 percentage points; 19 wins / 25 losses; one-sided 95% lower bound -9.0 pp; the prespecified −5 pp noninferiority criterion did not pass.
- V2 vs V0: paired difference 0.5 pp; 23 wins / 22 losses; one-sided lower bound -5.0 pp; noninferiority did not pass.
- Therefore the data do not establish preserved success relative to Fresh under the prespecified noninferiority margin. V2 is close to V0 in the paired point estimate, but this is not proof of equivalence.

## What temporal stability says about cache quality

- The four-suite temporal analysis covers 200 V2 episodes and 42376 policy decisions. Semantic background persistence is measured from consecutive saved masks; it is not ground-truth background accuracy.
- In transitions whose prior category was background, 98.6% remained background (4871562/4940965 observed transitions). See streak-conditioned task-cluster intervals in the MEM-02B table.
- Sampled age-to-K/V-error Pearson r=0.21420301589036705 over 751998 aggregate rows; feature-drift-to-K/V-error r=0.5538205323812385 over 751998 rows; action-deviation-to-cache-error r=0.14262232909211442 over 601 matched samples.
- These associations are descriptive on sampled reference calls. They do not establish causation or a safe-reuse threshold. Newly eligible/protected transitions are tabulated separately in MEM-02G; their behavior should be handled explicitly in a future selector experiment rather than inferred from a persistent-BG average.

## Layer, spatial, and schedule implications

- Layer-group direct-reference rows: 40. Use `LAYER_REUSE_OPPORTUNITY.md` and its machine-readable table to identify groups with observed reuse and low sampled incoming error; no layer is certified safe by this observational analysis.
- Spatial counterfactual drift cutoff: 0.028942670673131943, the frozen-procedure state-0 95th percentile. The manifest contains only one state-0 trajectory (LIBERO-10 task 6); no state-0 trajectories were sampled in the other suites, so this cutoff's calibration base is narrow.
- Spatial grouping summaries: 12 rows covering 14171136 group events; relevance/refresh-interval summaries: 20 rows covering 211880 decisions. These analyses support follow-up testing only where they show a measured reduction in invalidated stable members or limited drift; neither was deployed in the closed-loop benchmark.
- Group-size detail: 1x1: mean stable-member invalidation/group=0.0, group-trigger rate=0.10955641235926927; 2x2: mean stable-member invalidation/group=0.2363399971089537, group-trigger rate=0.1686414116365077; 4x4: mean stable-member invalidation/group=2.6395363780329277, group-trigger rate=0.27452743598632723. Relevance-refresh counterfactual detail: interval 1: source/current top-120 Jaccard=1.0, missed newly relevant patches/decision=0.0; interval 2: source/current top-120 Jaccard=0.9807660504745596, missed newly relevant patches/decision=1.192033715099164; interval 5: source/current top-120 Jaccard=0.9482181951399554, missed newly relevant patches/decision=3.2862273125405146; interval 10: source/current top-120 Jaccard=0.913315782279978, missed newly relevant patches/decision=5.66022903309281. Newly eligible relevance is reported as an offline missed-token count, not a policy failure.
- The evidence supports investigating layer-selective reuse and spatial grouping as controlled ablations, while retaining per-token semantic and K/V error monitoring. Less frequent relevance computation remains a counterfactual, not a validated optimization.

## KEEP-inspired decisions and limits

- Continue: bounded, evidence-gated evaluation of layer selection, spatial grouping, and relevance-mask refresh intervals using actual K/V error and paired task success.
- No KEEP-inspired policy mechanism was isolated as a causal intervention here, so none can be declared experimentally falsified. The evidence does contradict treating semantic persistence, feature similarity, or skipped K/V rows alone as proof of cache correctness or latency benefit.
- Not measured: action-generation score margins and complete per-decision K/V truth for all episodes. Action deviation is reported only for sampled matched fresh-reference calls.
- The frozen E3 training/task identity overlaps some evaluated tasks; the campaign is broad four-suite cross-state evidence, not task-disjoint generalization.

Machine-readable detail: `generalization_analysis/summary.json`, `v2_mem_02/mem02_results_index.json`, and the per-analysis CSV/JSON files.
