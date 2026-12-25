# Latency

| Scope | V2 | KEEP-B50 |
|---|---:|---:|
| Mean complete policy call | 932.805 ms | 935.112 ms |
| Median complete policy call | 928.907 ms | 931.117 ms |
| P95 complete policy call | 951.638 ms | 948.008 ms |
| Mean Llama prefill loop | 200.729 ms | 199.293 ms |
| Mean selective call | 931.774 ms | 934.169 ms |
| Mean refresh call | 1038.788 ms | 1068.379 ms |
| Schedule bookkeeping host time | n/a | 0.884 ms |

Paired scenario mean-call delta is 1.453 ms; task-cluster 95% bootstrap interval [-2.241, 5.590] ms. See per-decision data for both timing scopes and fallback/refresh calls.
