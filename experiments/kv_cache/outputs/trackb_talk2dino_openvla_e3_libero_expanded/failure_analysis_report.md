# Complete object misses

Published misses use the matching query. A union miss requires zero occupied patches protected by any query. Visible but unmatched instances are retained separately.
Contact, occlusion and manipulation phase are not determined from patch overlap. Shared gripper patches are reported as a geometric diagnostic.

- e2 manipulated_object: 6/567 scored own-query misses, 0/567 union misses; own-query misses by task: {'libero_90/KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet_and_close_it': 6}.
- e2 destination_object: 1/381 scored own-query misses, 0/381 union misses; own-query misses by task: {'libero_90/KITCHEN_SCENE2_stack_the_black_bowl_at_the_front_on_the_black_bowl_in_the_middle': 1}.
- epoch26 manipulated_object: 38/567 scored own-query misses, 0/567 union misses; own-query misses by task: {'libero_90/KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet_and_close_it': 38}.
- epoch26 destination_object: 18/381 scored own-query misses, 0/381 union misses; own-query misses by task: {'libero_90/KITCHEN_SCENE2_stack_the_black_bowl_at_the_front_on_the_black_bowl_in_the_middle': 18}.

[Failure table](failure_analysis.csv) · [Stratification and denominators](object_size_stratified_metrics.csv) · [Paired gallery](visual_evaluation/README.md)

## Recorded-state contact

Checked 948 visible manipulated/destination instances across 24 recorded demonstrations. Physical contact uses nonpositive distance in the MuJoCo contact list at the paired state. The table also stratifies similar visible neighbors by one native patch of proximity.
