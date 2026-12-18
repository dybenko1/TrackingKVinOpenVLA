# Sampled K/V error analysis

Matched fresh-reference sampling produced 603 direct observations, with 751998 patch/layer/tensor rows. Errors compare the existing cached K/V against a Fresh full-refresh reference at the same absolute position. These measurements are sampled diagnostics, not a full-episode K/V error census.

![Age versus K/V error](figures/mem02d_age_vs_kv_error.png)

![Feature drift versus K/V error](figures/mem02d_feature_drift_vs_kv_error.png)

Per-row data: `references/mem02d_kv_error_by_layer_category_age.csv`.
