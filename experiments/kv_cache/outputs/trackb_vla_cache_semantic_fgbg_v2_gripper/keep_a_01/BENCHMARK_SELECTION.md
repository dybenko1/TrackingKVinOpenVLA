# KEEP-A-01 benchmark selection

For each suite, eligible task IDs with three sampled states and complete V2 references are ordered by SHA256('KEEP-A-01|suite|task_id'); select first three tasks; within each choose the three smallest sampled state IDs. Selection never reads success outcomes.

The 36 corresponding historical V2 rows were verified complete after this deterministic selection. Historical outcomes were not inputs to selection.

| Suite | Task ID | Task | Initial states | Seed | Settling | Horizon |
|---|---:|---|---|---:|---:|---:|
| libero_spatial | 9 | pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate | 13, 27, 34 | 7 | 10 | 220 |
| libero_spatial | 0 | pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate | 28, 29, 32 | 7 | 10 | 220 |
| libero_spatial | 7 | pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate | 5, 10, 24 | 7 | 10 | 220 |
| libero_object | 3 | pick_up_the_bbq_sauce_and_place_it_in_the_basket | 10, 24, 26 | 7 | 10 | 280 |
| libero_object | 5 | pick_up_the_tomato_sauce_and_place_it_in_the_basket | 5, 6, 25 | 7 | 10 | 280 |
| libero_object | 2 | pick_up_the_salad_dressing_and_place_it_in_the_basket | 31, 35, 37 | 7 | 10 | 280 |
| libero_goal | 4 | put_the_bowl_on_top_of_the_cabinet | 4, 16, 23 | 7 | 10 | 300 |
| libero_goal | 5 | push_the_plate_to_the_front_of_the_stove | 10, 26, 28 | 7 | 10 | 300 |
| libero_goal | 8 | put_the_bowl_on_the_plate | 15, 36, 44 | 7 | 10 | 300 |
| libero_10 | 1 | LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket | 2, 12, 18 | 7 | 10 | 520 |
| libero_10 | 7 | LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket | 7, 19, 38 | 7 | 10 | 520 |
| libero_10 | 0 | LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket | 17, 25, 33 | 7 | 10 | 520 |

Historical references verified: 36/36. New KEEP-A rollouts: 72.
Source manifest and result ledger SHA-256 values are recorded in `benchmark_selection.json`.
