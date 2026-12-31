# HTA-01 task-relevance staleness report

The experiment sampled up to eight fixed phases per HTA-N2 episode. Manual relevance references were recomputed on the identical observation with a separately cloned incoming cache, so the live policy state was not advanced. There were 186 reference comparisons and 184 next-step stale-versus-refreshed counterfactuals.

| Metric | Overall |
|---|---:|
| Mean top-120 set Jaccard | 0.9622 (median 0.9672, p95 1.000) |
| Newly relevant patches still reused under stale selection | mean 0.90, p95 3, max 5 |
| Mean layer schedule components changed | 23.63 of 32 (median 26, p95 30) |
| Same-input FA2/manual action token mismatch | 24/186 (12.9%) |
| Same-input action L2 difference | median 0, p95 0.0792, max 0.1879 |
| Next-step stale/fresh counterfactual action mismatch | 22/184 (12.0%) |
| Counterfactual action L2 difference | median 0, p95 0.1088, max 0.6540 |

Mean top-120 Jaccard by suite was Spatial 0.9475 (n=43), Object 0.9701 (n=48), Goal 0.9594 (n=37), and LIBERO-10 0.9683 (n=58). The overall ranking was stable on average, although some decisions changed a few candidates.

The high set overlap does not mean the full adaptive schedule was unchanged: its layer schedule changed in many components. Nor does a changed schedule prove that a different action would be better. Newly relevant-but-reused counts are diagnostic, not error labels. The cloned-cache outputs are counterfactuals, not ground truth.
