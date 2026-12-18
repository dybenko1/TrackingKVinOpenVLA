import unittest
import numpy as np
import torch

from passive_reference import (
    compare_patch_kv, compare_snapshot_to_reference, maybe_capture_decision,
    snapshot_patch_kv,
)


class PassiveReferenceTests(unittest.TestCase):
    def _state(self):
        # Mini-cache helper functions expect 32 layers and BOS + 256 patches.
        return {"past_key_values": [(torch.randn(1, 2, 260, 4), torch.randn(1, 2, 260, 4)) for _ in range(32)]}

    def test_selected_incoming_snapshot_is_immutable_and_matches_reference(self):
        state = self._state()
        ids = np.array([0, 17, 255])
        snapshot = snapshot_patch_kv(state, ids)
        direct = compare_patch_kv(state, state, ids)
        self.assertEqual(direct["key_relative_l2"].shape, (32, 3))
        np.testing.assert_allclose(direct["key_cosine_distance"], 0, atol=1e-6)
        compared = compare_snapshot_to_reference(snapshot, state)
        np.testing.assert_allclose(compared["incoming_value_relative_l2"], 0, atol=1e-6)
        self.assertEqual(snapshot["patch_ids"].tolist(), ids.tolist())

    def test_empty_selected_snapshot_has_valid_shapes(self):
        state = self._state()
        snapshot = snapshot_patch_kv(state, np.empty(0, dtype=np.int64))
        compared = compare_snapshot_to_reference(snapshot, state)
        self.assertEqual(compared["incoming_key_relative_l2"].shape, (32, 0))


if __name__ == "__main__":
    unittest.main()
