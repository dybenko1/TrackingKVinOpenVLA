# E3 BG-streak-5 threshold comparison

| Configuration | FG threshold | Mean FG patches / 256 | FG classified | BG classified | Success | Mean steps | Actual reuse | K/V rows skipped | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fresh, previous run | — | — | — | — | 8/9 | 127.8 | 0.00% | 0 / 0 | 1408.42 |
| E2 R5, previous run | 0.417 | 224.1 | 87.5% | 12.5% | 8/9 | 123.2 | 8.92% | 810,176 / 810,176 | 1514.85 |
| E3 Global R5, previous run | 0.409 | 211.8 | 82.7% | 17.3% | 7/9 | 138.6 | 12.34% | 1,260,896 / 1,260,896 | 1519.94 |
| E3 Global BG-streak-5, original threshold run | 0.409 | 211.3 | 82.5% | 17.5% | 9/9 | 117.7 | 12.94% | 1,122,336 / 1,122,336 | 1537.05 |
| E3 Global BG-streak-5 threshold 0.430 | 0.430 | 132.2 | 51.6% | 48.4% | 7/9 | 143.3 | 35.10% | 3,709,568 / 3,709,568 | 1530.32 |
| E3 Global BG-streak-5 threshold 0.450 | 0.450 | 79.8 | 31.2% | 68.8% | 7/9 | 138.3 | 49.69% | 5,068,224 / 5,068,224 | 1529.10 |
| E3 Global BG-streak-5 threshold 0.475 | 0.475 | 61.0 | 23.8% | 76.2% | 6/9 | 145.0 | 54.99% | 5,878,912 / 5,878,912 | 1544.42 |
| E3 Global BG-streak-5 threshold 0.500 | 0.500 | 35.2 | 13.7% | 86.3% | 8/9 | 139.8 | 62.23% | 6,412,992 / 6,412,992 | 1534.57 |
| E3 Global BG-streak-5 threshold 0.525 | 0.525 | 16.2 | 6.3% | 93.7% | 5/9 | 163.1 | 67.53% | 8,120,928 / 8,120,928 | 1538.80 |

See `summary.json`, `threshold_summary.csv`, and `per_scenario_metrics.csv` for aggregate and per-cell results. Each threshold directory contains the complete episode and decision metrics.
