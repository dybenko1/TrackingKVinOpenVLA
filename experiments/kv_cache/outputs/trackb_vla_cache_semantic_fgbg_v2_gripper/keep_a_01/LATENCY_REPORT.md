# Latency and measured K/V work

- **V2:** decision-weighted mean 993.2 ms, median 976.9 ms, P95 1070.6 ms; scenario-weighted mean 996.3 ms; measured K/V projection-row omission 33.6%.
- **KEEP-A1:** decision-weighted mean 987.9 ms, median 933.1 ms, P95 1266.5 ms; scenario-weighted mean 1024.6 ms; measured K/V projection-row omission 33.9%.
- **KEEP-A3:** decision-weighted mean 942.3 ms, median 939.9 ms, P95 962.8 ms; scenario-weighted mean 940.9 ms; measured K/V projection-row omission 34.0%.

Matched scenario-weighted latency deltas versus V2 are in `paired_latency_analysis.csv`. Latency is the recorded full policy-call wall time. Projection-row omission is reported separately and is not interpreted as speedup.
