"""Prove the narrow view_as_blocks compatibility shim preserves row-major patches."""
import unittest

import numpy as np

from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.compat.skimage.util import view_as_blocks


class RuntimeCompatTests(unittest.TestCase):
    def test_rgb_blocks_match_explicit_row_major_14px_slices(self):
        image = np.arange(224 * 224 * 3, dtype=np.uint32).reshape(224, 224, 3)
        blocks = view_as_blocks(image, (14, 14, 3))
        self.assertEqual(blocks.shape, (16, 16, 1, 14, 14, 3))
        flat = blocks.reshape(256, 14, 14, 3)
        for r, c in ((0, 0), (0, 15), (7, 9), (15, 0), (15, 15)):
            np.testing.assert_array_equal(flat[r * 16 + c], image[r * 14:(r + 1) * 14, c * 14:(c + 1) * 14])

    def test_rejects_nondivisible_geometry(self):
        with self.assertRaises(ValueError):
            view_as_blocks(np.zeros((223, 224, 3)), (14, 14, 3))


if __name__ == "__main__":
    unittest.main()
