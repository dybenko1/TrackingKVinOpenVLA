import unittest

import numpy as np
import torch

from experiments.kv_cache.experiments.adaptive_hybrid_kv_policy import (
    confidence_requires_refresh, rolling_merge_rows,
)
from experiments.kv_cache.experiments.hybrid_error_characterization import (
    CacheState, choose_mask, current_fg, js_divergence, last_prefill_distribution,
    mask_from_hex, mask_hex,
)


class HybridErrorCharacterizationTests(unittest.TestCase):
    def test_mask_bitpack_roundtrip(self):
        mask = np.arange(256) % 3 == 0
        np.testing.assert_array_equal(mask_from_hex(mask_hex(mask)), mask)

    def test_lower_probability_threshold_semantic_fg_superset(self):
        p = np.linspace(0, 1, 256, dtype=np.float32)[None, :]
        self.assertTrue(np.all(~current_fg(p, .20) | current_fg(p, .15)))

    def test_a3_is_union_of_complete_a1_and_a2_masks(self):
        rng = np.random.default_rng(73)
        p = rng.uniform(0, 1, size=(3, 256)).astype(np.float32)
        attn = rng.normal(size=256).astype(np.float32)
        a1 = choose_mask("A1_B0", p, attn, None, CacheState("A1_B0", .20))
        a2 = choose_mask("A2", p, attn, None, CacheState("A2", .15))
        a3 = choose_mask("A3", p, attn, None, CacheState("A3", .20))
        np.testing.assert_array_equal(a3["fresh"], a1["fresh"] | a2["fresh"])
        self.assertEqual(int(a3["fresh"].sum() + a3["reused"].sum()), 256)

    def test_transition_mask_is_previous_fg_to_current_bg(self):
        p = np.zeros((1,256), dtype=np.float32)
        p[0,:20] = .8
        previous = np.zeros(256, dtype=bool); previous[:40] = True
        choice = choose_mask("B1", p, np.arange(256,dtype=np.float32), previous,
                             CacheState("B1", .20, transition=True))
        self.assertTrue(np.all(choice["transition"][:20] == 0))
        self.assertEqual(int(choice["transition"].sum()), 20)
        self.assertTrue(np.all(choice["fresh"] | choice["reused"]))
        self.assertFalse(np.any(choice["fresh"] & choice["reused"]))

    def test_rolling_merge_is_copy_on_write(self):
        source = torch.arange(2*6*3).reshape(2,6,3)
        before = source.clone()
        fresh = torch.tensor([[[99,98,97],[96,95,94]],[[93,92,91],[90,89,88]]])
        merged = rolling_merge_rows(source, fresh, torch.tensor([1,4]), axis=1)
        torch.testing.assert_close(source, before, rtol=0, atol=0)
        torch.testing.assert_close(merged[:,1,:], fresh[:,0,:], rtol=0, atol=0)
        torch.testing.assert_close(merged[:,4,:], fresh[:,1,:], rtol=0, atol=0)

    def test_confidence_gate_uses_one_step_threshold(self):
        self.assertTrue(confidence_requires_refresh(None, .65))
        self.assertTrue(confidence_requires_refresh(.649, .65))
        self.assertFalse(confidence_requires_refresh(.65, .65))

    def test_first_action_jsd_is_finite_and_symmetric(self):
        a = torch.tensor([[0.0, 1.0, -2.0]])
        b = torch.tensor([[0.1, .9, -1.9]])
        x = js_divergence(a,b)[0]
        y = js_divergence(b,a)[0]
        self.assertTrue(np.isfinite(x))
        self.assertAlmostEqual(x,y,places=7)

    def test_prefill_logits_accept_snapshot_and_sequence_layouts(self):
        snapshot = torch.randn(1, 32)
        sequence = torch.stack([torch.randn(1, 32), snapshot], dim=1)
        torch.testing.assert_close(last_prefill_distribution(snapshot), snapshot)
        torch.testing.assert_close(last_prefill_distribution(sequence), snapshot)


if __name__ == "__main__":
    unittest.main()
