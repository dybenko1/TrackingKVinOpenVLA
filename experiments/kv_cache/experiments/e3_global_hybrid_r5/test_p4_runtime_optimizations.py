"""CPU tests for opt-in P4 index/merge fast paths; no model or CUDA required."""
import unittest

import torch
from transformers.cache_utils import DynamicCache

from experiments.kv_cache.experiments.adaptive_hybrid_kv_policy import rolling_merge_rows
from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip
from experiments.kv_cache.experiments.e3_global_hybrid_r5.p4_execution_optimization import PersistentRollingBufferPool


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

    def test_persistent_buffers_alternate_without_mutating_current_source(self):
        pool = PersistentRollingBufferPool()
        source0 = torch.arange(1 * 2 * 8 * 3, dtype=torch.float32).reshape(1, 2, 8, 3)
        source0_before = source0.clone()
        positions = torch.tensor([1, 5], dtype=torch.long)
        fresh0 = torch.full((1, 2, 2, 3), 91.0)
        source1 = pool.merge(0, "key", source0, fresh0, positions)
        self.assertNotEqual(source1.data_ptr(), source0.data_ptr())
        self.assertTrue(torch.equal(source0, source0_before))
        self.assertTrue(torch.equal(source1.index_select(2, positions), fresh0))
        source1_before = source1.clone()
        fresh1 = torch.full_like(fresh0, -12.0)
        source2 = pool.merge(0, "key", source1, fresh1, positions)
        self.assertNotEqual(source2.data_ptr(), source1.data_ptr())
        self.assertTrue(torch.equal(source1, source1_before))
        self.assertTrue(torch.equal(source2, rolling_merge_rows(source1, fresh1, positions)))
        self.assertEqual(pool.merge_calls, 2)
        self.assertEqual(pool.allocated_bytes, 2 * source0.numel() * source0.element_size())

    def test_fused_selected_kv_projection_matches_separate_fp32_projections(self):
        torch.manual_seed(123)
        hidden = torch.randn(2, 7, 16, dtype=torch.float32)
        k = torch.nn.Linear(16, 8, bias=True)
        v = torch.nn.Linear(16, 8, bias=True)
        separate_k = k(hidden)
        separate_v = v(hidden)
        fused_weight = torch.cat((k.weight, v.weight), dim=0)
        fused_bias = torch.cat((k.bias, v.bias), dim=0)
        fused = torch.nn.functional.linear(hidden, fused_weight, fused_bias)
        fused_k, fused_v = fused.split(k.out_features, dim=-1)
        self.assertTrue(torch.allclose(separate_k, fused_k, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(separate_v, fused_v, atol=1e-6, rtol=1e-6))


if __name__ == "__main__":
    unittest.main()
