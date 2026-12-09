import unittest

import numpy as np
import torch

from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import (
    GripperKeypointHead, gripper_protection_mask,
)
from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.integration import E3SelectionTrace, validate_selection_trace


class V2GripperSelectorTests(unittest.TestCase):
    def test_center_and_edge_patch_mapping(self):
        center = gripper_protection_mask(112.0, 112.0)
        corner = gripper_protection_mask(0.0, 0.0)
        self.assertEqual(int(center.sum()), 9)
        self.assertEqual(int(corner.sum()), 4)
        self.assertTrue(center[8 * 16 + 8])
        self.assertTrue(corner[0])
        self.assertEqual(np.flatnonzero(corner).tolist(), [0, 1, 16, 17])

    def test_s1_head_tensor_geometry(self):
        head = GripperKeypointHead().eval()
        logits = head(torch.zeros(1, 256, 1024))
        center, confidence = head.decode(logits)
        self.assertEqual(tuple(logits.shape), (1, 256))
        self.assertEqual(tuple(center.shape), (1, 2))
        self.assertEqual(tuple(confidence.shape), (1,))

    def test_trace_rejects_gripper_protected_lm_position(self):
        mask = np.zeros(256, dtype=bool)
        mask[7] = True
        trace = E3SelectionTrace(
            calls=1, scores=np.zeros((1, 256), np.float32),
            foreground=np.zeros(256, dtype=bool), background_candidates=np.arange(256).tolist(),
            reusable_lm_positions=[8], gripper_mask=mask, gripper_valid=True,
        )
        with self.assertRaisesRegex(RuntimeError, "gripper-protected"):
            validate_selection_trace(trace, allow_reuse=True)


if __name__ == "__main__":
    unittest.main()
