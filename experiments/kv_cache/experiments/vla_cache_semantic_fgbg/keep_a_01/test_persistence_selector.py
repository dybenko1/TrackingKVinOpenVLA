from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.keep_a_01.persistence_selector import (
    PersistenceOrdering, boundary_prefixes,
)
from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.integration import (
    E3SelectionTrace, force_full_refresh_for_empty_reuse,
)


class PersistenceOrderingTests(unittest.TestCase):
    def test_empty_keepa_population_discards_incoming_cache_and_resets_controls(self):
        config = SimpleNamespace(reusable_patches=[1, 5], proportion_attn_var=[0.0] * 32)
        vla = SimpleNamespace(language_model=SimpleNamespace(config=config))
        trace = E3SelectionTrace()
        force_full_refresh_for_empty_reuse(vla, trace)
        self.assertIsNone(config.reusable_patches)
        self.assertIsNone(config.proportion_attn_var)
        self.assertTrue(vla._vla_cache_force_full_refresh)
        self.assertTrue(trace.full_refresh_fallback)

    def test_s1_first_observation_keeps_population_and_v2_order_on_row_major_ties(self):
        state = PersistenceOrdering(1)
        v2 = np.array([9, 2, 7], dtype=np.int64)
        got = state.order(v2)
        np.testing.assert_array_equal(got, np.array([2, 7, 9]))
        self.assertEqual(set(got), set(v2))

    def test_s3_unqualified_positions_keep_v2_fallback_order(self):
        state = PersistenceOrdering(3)
        v2 = np.array([20, 3, 14], dtype=np.int64)
        np.testing.assert_array_equal(state.order(v2), v2)
        np.testing.assert_array_equal(state.order(v2), v2)
        got = state.order(v2)
        np.testing.assert_array_equal(got, np.array([3, 14, 20]))

    def test_longer_streaks_precede_shorter_and_ties_use_row_major(self):
        state = PersistenceOrdering(3)
        state.order([2, 4, 6])
        state.order([2, 6])
        got = state.order([6, 2, 8, 4])
        # 2 and 6 have streak 3; 8 and 4 have streak 1. Persistent tie order
        # is patch ID ascending; nonpersistent fallback retains V2 order [8,4].
        np.testing.assert_array_equal(got, np.array([2, 6, 8, 4]))

    def test_ineligibility_resets_streak_and_later_observation_starts_at_one(self):
        state = PersistenceOrdering(3)
        state.order([5])
        state.order([5])
        state.order([])
        self.assertEqual(int(state.streak[4]), 0)
        state.order([5])
        self.assertEqual(int(state.streak[4]), 1)

    def test_episode_reset_prevents_state_leakage(self):
        state = PersistenceOrdering(3)
        state.order([5]); state.order([5]); state.order([5])
        state.reset_episode()
        self.assertEqual(state.decisions, 0)
        self.assertEqual(int(state.streak[4]), 0)
        np.testing.assert_array_equal(state.order([5]), np.array([5]))

    def test_budget_and_membership_are_exact_for_every_prefix(self):
        state = PersistenceOrdering(1)
        v2 = np.arange(1, 257, dtype=np.int64)
        # Create different streaks without changing the final candidate set.
        for _ in range(4):
            state.order(v2[::2])
        ordered = state.order(v2)
        self.assertEqual(len(ordered), 256)
        self.assertEqual(set(ordered.tolist()), set(v2.tolist()))
        for k in (1, 60, 120, 180, 256):
            self.assertEqual(len(ordered[:k]), k)
            self.assertEqual(len(v2[:k]), k)

    def test_invalid_positions_rejected(self):
        state = PersistenceOrdering(1)
        for bad in ([0], [257], [3, 3]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                state.order(bad)

    def test_threshold_is_frozen_to_s1_or_s3(self):
        for bad in (0, 2, 5, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                PersistenceOrdering(bad)

    def test_snapshot_restore_is_replay_equivalent(self):
        state = PersistenceOrdering(3)
        state.order([2, 8])
        snapshot = state.snapshot_state()
        first = state.order([2, 8, 9])
        first_streak = state.last.streak_after.copy()
        state.restore_state(snapshot)
        replay = state.order([2, 8, 9])
        np.testing.assert_array_equal(first, replay)
        np.testing.assert_array_equal(state.last.streak_after, first_streak)

    def test_boundary_budgets_are_exact_and_nested(self):
        order = list(range(1, 257))
        schedule = np.full(32, np.float32(0.0), dtype=np.float32)
        schedule[2] = np.float32(0.25)
        schedule[6] = np.float32(0.50)
        schedule[9] = np.float32(0.375)
        schedule[11] = np.float32(0.75)
        selected = boundary_prefixes(order, schedule)
        self.assertEqual({k: len(v) for k, v in selected.items()}, {"2": 64, "6": 128, "9": 128, "11": 192})
        self.assertTrue(set(selected["2"]).issubset(selected["6"]))
        self.assertTrue(set(selected["6"]).issubset(selected["9"]))
        self.assertTrue(set(selected["9"]).issubset(selected["11"]))
        for key, n in (("2", 64), ("6", 128), ("9", 128), ("11", 192)):
            self.assertEqual(selected[key], order[:n])


if __name__ == "__main__":
    unittest.main()
