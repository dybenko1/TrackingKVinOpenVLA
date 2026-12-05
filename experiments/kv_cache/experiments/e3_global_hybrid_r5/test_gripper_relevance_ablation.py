import unittest

import numpy as np
import torch

from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import (
    GripperKeypointHead, gripper_protection_mask, project_world_to_camera_pixel,
    select_tokens, transform_raw_point_to_policy,
)


def stable_top_background(attention, mandatory, fraction):
    attention = np.asarray(attention, np.float64)
    candidates = np.flatnonzero(~np.asarray(mandatory, bool))
    k = int(np.floor(len(candidates) * fraction + 0.5))
    order = candidates[np.lexsort((candidates, -attention[candidates]))]
    out = np.zeros(256, bool); out[order[:k]] = True
    return out, k


class HybridSelectionTests(unittest.TestCase):
    def test_gripper_center_and_edges_clip_to_3x3(self):
        interior = gripper_protection_mask(112, 112)
        self.assertEqual(int(interior.sum()), 9)
        self.assertEqual(np.flatnonzero(interior).tolist(), [119,120,121,135,136,137,151,152,153])
        edge = gripper_protection_mask(0, 0)
        self.assertEqual(np.flatnonzero(edge).tolist(), [0,1,16,17])

    def test_union_budget_streak_and_no_reuse_inside_gripper(self):
        scores = np.full((2,256), .1, np.float32); scores[0,0:4] = .8
        grip = gripper_protection_mask(112,112)
        attention = np.arange(256, dtype=np.float32)
        prior = np.zeros(256, np.int16); prior[30:34] = 4
        s = select_tokens(scores,.475,prior,attention,.10,grip,detection_valid=True,
                          top_background_fn=stable_top_background)
        self.assertTrue(np.all(s.fresh[grip]))
        self.assertTrue(np.all(s.fresh[30:34]))
        self.assertFalse(np.any(s.attention[s.mandatory_fg]))
        self.assertEqual(int(s.attention.sum()), round((256-int(s.mandatory_fg.sum()))*.10))
        self.assertTrue(np.array_equal(s.fresh, s.mandatory_fg | s.attention | s.streak_due))
        self.assertTrue(np.array_equal(s.reused, ~s.fresh))
        self.assertTrue(np.all(s.streak_after[s.fresh] == 0))

    def test_disabled_detector_matches_semantic_streak_rule(self):
        scores=np.full((3,256),.2,np.float32); scores[:,[3,8,11]]=.8
        prior=np.zeros(256,np.int16);prior[[20,30]]=4
        a=select_tokens(scores,.475,prior,np.arange(256),.10,None,detection_valid=True,
                        top_background_fn=stable_top_background)
        b=select_tokens(scores,.475,prior,None,0,None,detection_valid=True)
        self.assertTrue(np.array_equal(a.semantic_fg,b.mandatory_fg))
        self.assertTrue(np.array_equal(b.fresh,b.semantic_fg|b.streak_due))
        self.assertFalse(b.attention.any())

    def test_invalid_detector_falls_back_to_full_refresh(self):
        s=select_tokens(np.full((1,256),.1,np.float32),.475,np.ones(256,np.int16),
                        np.zeros(256),.1,None,detection_valid=False)
        self.assertTrue(s.fallback);self.assertTrue(s.fresh.all());self.assertFalse(s.reused.any())
        self.assertFalse(s.streak_after.any())

    def test_keypoint_dimensions_and_decode(self):
        m=GripperKeypointHead();x=torch.randn(2,256,1024);y=m(x)
        self.assertEqual(tuple(y.shape),(2,256))
        xy,conf=m.decode(y);self.assertEqual(tuple(xy.shape),(2,2));self.assertEqual(tuple(conf.shape),(2,))
        self.assertTrue(torch.all((xy>=0)&(xy<=224)))

    def test_point_projection_and_policy_geometry(self):
        x,y,z=project_world_to_camera_pixel([0,0,0],[0,0,2],np.eye(3),45,224,224)
        self.assertGreater(z,0);self.assertAlmostEqual(x,111.5,places=4);self.assertAlmostEqual(y,111.5,places=4)
        px,py=transform_raw_point_to_policy(x,y,224,224,.9)
        self.assertAlmostEqual(px,111.5,delta=1.0);self.assertAlmostEqual(py,111.5,delta=1.0)


if __name__ == '__main__':
    unittest.main()
