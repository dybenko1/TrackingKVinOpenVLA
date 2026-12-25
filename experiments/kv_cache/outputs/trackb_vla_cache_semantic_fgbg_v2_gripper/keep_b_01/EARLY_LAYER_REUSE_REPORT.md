# Early-layer reuse

Actual K/V projection row omission was 33.60% for V2 and 35.11% for KEEP-B50. Mean direct layer-2 additional target was 24.991 candidates per decision. `per_layer_reuse_metrics.csv` reports actual rows per layer, while `per_decision_metrics.csv` separates native target, direct admission target, effective schedule, and realized rows. The two-decision preflight directly omitted 23 more layer-2 rows on its tested selective input.

Additional admissions do not imply that later layers omit the same rows: the original adaptive schedule and nested reuse remain active and can catch up.
