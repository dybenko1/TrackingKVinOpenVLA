# HTA-01 refresh-predictor analysis

This is an exploratory association analysis over 186 sampled cloned-cache reference events. Spearman correlations are descriptive, unadjusted, and clustered observations come from a small fixed regression set. They are not causal estimates and do not validate a deployment gate. Full overall and per-suite tables are in `predictor_correlations_by_suite.csv`.

## Main associations

| Outcome | Predictor | Spearman rho | Reading |
|---|---|---:|---|
| Changed layer-schedule components | Consecutive feature cosine similarity statistic | +0.672 | Strong association in this sample; confirm metric sign/definition before operational use |
| Changed schedule components | Candidate reuse feature drift | +0.672 | Greater measured drift co-occurred with more schedule differences |
| Changed schedule components | Foreground feature drift | +0.666 | Similar association |
| Changed schedule components | Candidate turnover count | +0.506 | Selector-set turnover co-occurred with schedule change |
| Newly relevant but reused patches | Candidate turnover count | +0.496 | Moderate association |
| Newly relevant but reused patches | Mean foreground drift | +0.420 | Moderate association |
| Same-input action L2 deviation | Reuse-candidate feature drift | −0.002 | No useful monotonic association in this sample |
| Same-input action L2 deviation | Foreground feature drift | −0.015 | No useful monotonic association in this sample |
| Same-input action L2 deviation | Gripper drift | −0.041 | No useful monotonic association in this sample |

Metric names such as cosine “drift” follow the saved analyzer fields and should be interpreted using their exact definitions in `per_decision_metrics.csv`; direction may be non-intuitive because some fields are cosine similarity while others are distance. The robust takeaway is that feature/selection changes tracked schedule differences better than action deviation. No tested low-cost predictor was established as an action-risk trigger.

The next step, if pursued, is a pre-registered, task-disjoint validation of candidate predictors against directly measured cache error and action deviation, with an independent decision rule. These correlations do not justify adaptive policy changes by themselves.
