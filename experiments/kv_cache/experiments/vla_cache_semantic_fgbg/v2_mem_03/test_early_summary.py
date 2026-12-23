#!/usr/bin/env python3
"""MEM-03C accounting checks for cumulative layer savings and admission nesting."""
import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_early import omitted_row_savings
from compute_early_drift_quantiles import (policy_masks, counterfactual_key,
    weighted_percentile, unique_source_token_pairs)
from analyze_early import episode_identity
from select_keepb_admission import task_key
from finalize_reports import task_equal_episode_p95

class EarlySummaryTests(unittest.TestCase):
    def test_resume_identity_includes_suite(self):
        self.assertNotEqual(episode_identity('libero_goal','1_25'), episode_identity('libero_object','1_25'))
        self.assertNotEqual(counterfactual_key('libero_goal','1_25',4,'V2'), counterfactual_key('libero_object','1_25',4,'V2'))
        self.assertNotEqual(task_key('libero_goal', 1), task_key('libero_object', 1))

    def test_incremental_rows_are_summed_only_until_budget_converges(self):
        base=np.full(32,256,dtype=np.int64)
        treatment=base.copy();treatment[2:6]=236
        self.assertEqual(omitted_row_savings(base,treatment),{
            'hidden_state_rows':80,'k_projection_rows':80,'v_projection_rows':80})

    def test_no_hidden_compute_double_count_from_k_and_v(self):
        base=np.full(32,256,dtype=np.int64)
        treatment=base.copy();treatment[2:]=236
        savings=omitted_row_savings(base,treatment)
        self.assertEqual(savings['hidden_state_rows'],30*20)
        self.assertEqual(savings['k_projection_rows'],30*20)
        self.assertEqual(savings['v_projection_rows'],30*20)
        self.assertNotEqual(savings['hidden_state_rows'],savings['k_projection_rows']+savings['v_projection_rows'])

    def test_drift_replay_uses_longest_eligible_streak_before_spatial_tie_break(self):
        eligible=np.zeros(256,dtype=bool); eligible[[1,3,5]]=True
        static=eligible.copy(); streak=np.zeros(256,dtype=np.int32); streak[[1,3,5]]=[2,9,1]
        base=np.ones((32,256),dtype=bool)
        # Baseline has two reusable rows at layer 2. KEEP-A must preserve this
        # exact count while selecting the two longest-streak candidates.
        base[2,[0,2]]=False
        masks=policy_masks(eligible,static,streak,base,[0.0]*32,False)
        self.assertEqual(set(np.flatnonzero(~masks['KEEP_A'][2])),{1,3})

    def test_weighted_percentile_matches_expanded_numpy_population(self):
        rng=np.random.default_rng(31)
        for _ in range(30):
            values=rng.normal(size=12)
            weights=rng.integers(1,8,size=len(values))
            expanded=np.repeat(values,weights)
            for q in (0,25,50,95,100):
                self.assertAlmostEqual(weighted_percentile(values,weights,q),
                    float(np.percentile(expanded,q)),places=12)

    def test_drift_dedup_preserves_layer_row_multiplicity(self):
        source=np.full((32,256),-1,dtype=np.int32)
        source[:8,7]=3
        source[8:10,7]=5
        source[4,9]=2
        retained=source>=0
        pairs,weights=unique_source_token_pairs(source,retained)
        got={(int(s),int(t)):int(w) for (s,t),w in zip(pairs,weights)}
        self.assertEqual(got,{(3,7):8,(5,7):2,(2,9):1})

    def test_task_equal_p95_aggregation_keeps_suite_identity(self):
        rows=[
            {'suite':'goal','task':'1','source_drift_p95':'0.2'},
            {'suite':'goal','task':'1','source_drift_p95':'0.4'},
            {'suite':'object','task':'1','source_drift_p95':'0.8'},
            {'suite':'object','task':'1','source_drift_p95':'1.0'},
            {'suite':'goal','task':'2','source_drift_p95':'0.6'},
        ]
        means=task_equal_episode_p95(rows)
        for actual, expected in zip(sorted(means),[0.3,0.6,0.9]):
            self.assertAlmostEqual(actual,expected,places=12)

if __name__=='__main__': unittest.main(verbosity=2)
