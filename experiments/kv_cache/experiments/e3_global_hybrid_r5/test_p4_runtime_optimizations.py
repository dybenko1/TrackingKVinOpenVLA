"""CPU tests for opt-in P4 index/merge fast paths; no model or CUDA required."""
import unittest

import torch
from transformers.cache_utils import DynamicCache

from experiments.kv_cache.experiments.adaptive_hybrid_kv_policy import rolling_merge_rows
from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip


class P4RuntimeOptimizationTests(unittest.TestCase):
    def test_fast_merge_matches_checked_copy_on_write(self):
        source = torch.arange(2 * 3 * 12 * 4, dtype=torch.float32).reshape(2, 3, 12, 4)
        original = source.clone()
        indices = torch.tensor([0, 4, 9], dtype=torch.long)
        fresh = torch.full((2, 3, 3, 4), -7.0)
        checked = rolling_merge_rows(source, fresh, indices, validate_bounds=True)
        fast = rolling_merge_rows(source, fresh, indices, validate_bounds=False)
        self.assertTrue(torch.equal(checked, fast))
        self.assertTrue(torch.equal(source, original))
        self.assertTrue(torch.equal(fast.index_select(2, indices), fresh))

    def test_precomputed_indices_match_reference_layout(self):
        length = 271
        cache = DynamicCache()
        cache.key_cache = [torch.zeros(1, 1, length, 2) for _ in range(32)]
        cache.value_cache = [torch.zeros(1, 1, length, 2) for _ in range(32)]
        layout = {"visual": (1, 256), "language": (257, 270), "prefill_length": length}
        mask = torch.zeros(256, dtype=torch.bool).numpy()
        mask[[0, 15, 128, 255]] = True
        optimized = AdaptiveRollingKVSkip(None, cache, layout, capture_attention=False,
                                          optimized_indices=True)
        optimized.set_mask(mask)
        ref_fresh = torch.as_tensor([0, 1, 16, 129, 256, *range(257, 271)])
        ref_reused = torch.as_tensor([i + 1 for i in range(256) if i not in {0, 15, 128, 255}])
        self.assertTrue(torch.equal(optimized._prepared_indices["fresh"], ref_fresh))
        self.assertTrue(torch.equal(optimized._prepared_indices["visual_reused"], ref_reused))
        self.assertEqual(optimized._prepared_indices["fresh"].numel(), 1 + int(mask.sum()) + 14)


if __name__ == "__main__":
    unittest.main()
