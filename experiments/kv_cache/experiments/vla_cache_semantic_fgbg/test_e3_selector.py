"""CPU tests for the isolated E3 selector adapter's NumPy path."""
import unittest

import numpy as np

from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.e3_selector import (
    E3_THRESHOLD,
    NUM_PATCHES,
    PATCH_WIDTH,
    predict,
    raw_query_scores,
    select_foreground,
)


class E3SelectorTests(unittest.TestCase):
    def test_matches_sigmoid_cosine_and_query_union(self):
        patches = np.zeros((NUM_PATCHES, PATCH_WIDTH), dtype=np.float32)
        patches[:, 0] = 1.0
        queries = np.zeros((2, PATCH_WIDTH), dtype=np.float32)
        queries[0, 0] = 1.0
        queries[1, 0] = -1.0

        scores, fg = predict(patches, queries)
        np.testing.assert_allclose(scores[0], 1.0 / (1.0 + np.exp(-1.0)), rtol=1e-6)
        np.testing.assert_allclose(scores[1], 1.0 / (1.0 + np.exp(1.0)), rtol=1e-6)
        self.assertEqual(scores.shape, (2, NUM_PATCHES))
        self.assertEqual(fg.shape, (NUM_PATCHES,))
        self.assertTrue(fg.all())

    def test_threshold_is_inclusive_at_exactly_0475(self):
        scores = np.zeros((1, NUM_PATCHES), dtype=np.float32)
        scores[0, 0] = E3_THRESHOLD
        scores[0, 1] = np.nextafter(np.float32(E3_THRESHOLD), np.float32(0.0))
        mask = select_foreground(scores)
        self.assertTrue(mask[0])
        self.assertFalse(mask[1])
        self.assertEqual(int(mask.sum()), 1)

    def test_global_mask_is_union_of_independent_query_masks(self):
        scores = np.zeros((3, NUM_PATCHES), dtype=np.float32)
        scores[0, [1, 7]] = 0.60
        scores[1, [7, 11]] = 0.80
        scores[2, 20] = E3_THRESHOLD
        expected = np.zeros(NUM_PATCHES, dtype=bool)
        expected[[1, 7, 11, 20]] = True
        np.testing.assert_array_equal(select_foreground(scores), expected)

    def test_rejects_invalid_shapes_and_nonfinite_values(self):
        with self.assertRaises(ValueError):
            raw_query_scores(np.zeros((255, PATCH_WIDTH)), np.zeros((1, PATCH_WIDTH)))
        with self.assertRaises(ValueError):
            raw_query_scores(np.zeros((NUM_PATCHES, PATCH_WIDTH)), np.zeros((0, PATCH_WIDTH)))
        bad = np.zeros((1, NUM_PATCHES), dtype=np.float32)
        bad[0, 7] = np.nan
        with self.assertRaises(ValueError):
            select_foreground(bad)

    def test_rejects_mismatched_embedding_width_and_empty_scores(self):
        with self.assertRaises(ValueError):
            raw_query_scores(np.zeros((NUM_PATCHES, PATCH_WIDTH)), np.zeros((1, PATCH_WIDTH - 1)))
        with self.assertRaises(ValueError):
            select_foreground(np.zeros((0, NUM_PATCHES)))


if __name__ == "__main__":
    unittest.main()
