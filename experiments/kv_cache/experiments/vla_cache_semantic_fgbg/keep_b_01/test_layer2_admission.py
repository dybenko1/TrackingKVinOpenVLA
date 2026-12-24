import unittest

from .layer2_admission import expanded_schedule, layer2_admission


class Layer2AdmissionTests(unittest.TestCase):
    def test_definition_uses_native_prefix_and_floor_half_of_remainder(self):
        result = layer2_admission(120, 20 / 120, 0.50)
        self.assertEqual((result.native_target, result.added_count, result.expanded_target), (20, 50, 70))

    def test_fractional_native_target_matches_upstream_int_floor(self):
        result = layer2_admission(127, 0.333, 0.50)
        self.assertEqual(result.native_target, max(1, int(0.333 * 127)))
        self.assertEqual(result.added_count, (127 - result.native_target) // 2)

    def test_b0_returns_original_schedule_object_without_mutation(self):
        schedule = [0.1, 0.2, 0.3, 0.4]
        adjusted, result = expanded_schedule(schedule, 120, 0.0)
        self.assertIs(adjusted, schedule)
        self.assertEqual(adjusted, [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(result.added_count, 0)

    def test_b50_changes_only_layer_two_and_upstream_recovers_exact_target(self):
        import torch
        schedule = torch.tensor([0.11, 0.22, 0.31, 0.42, 0.53])
        adjusted, result = expanded_schedule(schedule, 120, 0.50)
        self.assertIsNot(adjusted, schedule)
        self.assertTrue(torch.equal(adjusted[[0, 1, 3, 4]], schedule[[0, 1, 3, 4]]))
        self.assertEqual(max(1, int(float(adjusted[2]) * 120)), result.expanded_target)
        self.assertEqual(result.expanded_target, result.native_target + result.added_count)

    def test_empty_and_full_native_candidates(self):
        self.assertEqual(layer2_admission(0, 0.25, 0.50).expanded_target, 0)
        full = layer2_admission(12, 1.0, 0.50)
        self.assertEqual((full.native_target, full.added_count, full.expanded_target), (12, 0, 12))

    def test_rejects_invalid_fraction(self):
        with self.assertRaises(ValueError):
            layer2_admission(12, 0.5, 1.01)


if __name__ == "__main__":
    unittest.main()
