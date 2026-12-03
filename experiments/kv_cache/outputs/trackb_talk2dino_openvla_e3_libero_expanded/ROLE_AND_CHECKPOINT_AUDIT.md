# Role protection and checkpoint selection audit

[Corrected role distributions](role_protection_audit.csv) · [Checkpoint audit](checkpoint_selection_audit.json) · [Descriptive operating points](matched_operating_points_audit.csv) · [Partial protection gallery](visual_evaluation/partial_protection.md).

Selection originally used equal-weight visible-frame means inside the threshold sweep. Only final role reporting duplicated a pooled statistic. The historical checkpoint tie-break used own-query misses, including unavailable queries. The alternative uses final-foreground-union instance misses.

The epoch-26 RAW threshold 0.429 passed the original development eligibility floors. Replaying the original choice across existing checkpoints selected epoch26 at 0.429. Using the corrected union tie-break selected epoch26 at 0.429. The 50/125 event records remain available, while their individual weights are no longer present.

| Model | Role | Pooled | Visible-frame mean | Visible-instance mean | Own query miss | Missing query | Union instance miss | Union role-frame miss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| e2 | manipulated_object | 99.0% | 99.2% | 99.2% | 6 | 0 | 0 | 0 |
| e2 | destination_object | 93.6% | 95.6% | 95.6% | 1 | 0 | 0 | 0 |
| e2 | task_fixture | 99.1% | 99.0% | 99.0% | 0 | 0 | 0 | 0 |
| epoch26 | manipulated_object | 94.3% | 95.1% | 95.1% | 38 | 0 | 0 | 0 |
| epoch26 | destination_object | 98.8% | 96.0% | 96.0% | 18 | 0 | 0 | 0 |
| epoch26 | task_fixture | 99.4% | 99.3% | 99.3% | 0 | 0 | 0 | 0 |

Matched operating points are descriptive on already examined evaluation images. None of their thresholds was used for selection.
Stages such as approaching or grasping were not inferred from a single saved view. See paired-state physical contact in the failure audit.
