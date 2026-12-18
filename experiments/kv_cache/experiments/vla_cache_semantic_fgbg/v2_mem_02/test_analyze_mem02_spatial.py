import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyze_mem02_spatial import (
    analyze_grouping, analyze_intervals, load_episodes, tile_ids,
)


def frame(decision, features, relevance=None, categories=None, processed=None):
    return {"decision": decision, "features": np.asarray(features, np.float32),
            "categories": np.zeros(256, np.uint8) if categories is None else categories,
            "processed": np.zeros((32, 256), bool) if processed is None else processed,
            "relevance": relevance, "path": str(decision)}


class Mem02SpatialTests(unittest.TestCase):
    def test_tile_geometry(self):
        self.assertEqual(len(np.unique(tile_ids(16, 1))), 256)
        self.assertEqual(len(np.unique(tile_ids(16, 2))), 64)
        self.assertEqual(len(np.unique(tile_ids(16, 4))), 16)
        with self.assertRaises(ValueError):
            tile_ids(16, 3)

    def test_group_change_invalidates_only_stable_finite_members(self):
        a = np.ones((256, 4), np.float32)
        b = a.copy()
        # A single patch in the first 2x2 tile changes; other members are stable.
        b[0] = np.array([0, 1, 0, 1], np.float32)
        ep = {"episode": "4_1", "task": 4, "state": 1,
              "frames": [frame(0, a), frame(1, b)]}
        rows, lifetimes = analyze_grouping([ep], cutoff=.1)
        r = next(x for x in rows if x["group_size"] == 2 and x["group_id"] == 0)
        self.assertTrue(r["group_refresh_triggered"])
        self.assertEqual(r["changed_patch_count"], 1)
        self.assertEqual(r["stable_members_invalidated_counterfactual"], 3)
        self.assertEqual(r["within_group_valid_pair_count"], 6)

    def test_interval_reports_new_relevance_and_overlap(self):
        x = np.eye(256, 4, dtype=np.float32)
        rel0 = np.zeros(256, bool); rel0[0] = True
        rel1 = rel0.copy(); rel1[1] = True
        ep = {"episode": "4_1", "task": 4, "state": 1,
              "frames": [frame(0, x, rel0), frame(1, x, rel1)]}
        rows = analyze_intervals([ep], relevance_available=True)
        r = next(x for x in rows if x["interval"] == 2 and x["decision"] == 1)
        self.assertEqual(r["new_relevant_patch_count"], 1)
        self.assertEqual(r["missed_new_relevant_patch_count"], 1)
        self.assertEqual(r["source_current_relevance_jaccard"], .5)

    def test_missing_top120_relevance_is_explicit(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); mem = root / "mem" / "4_1"; led = root / "led"; mem.mkdir(parents=True); led.mkdir()
            (led / "4_1.json").write_text('{"task_id":4,"initial_state_id":1}')
            np.savez(mem / "0000.npz", features=np.ones((256,1024), np.float16),
                     categories=np.zeros(256,np.uint8), processed_by_layer=np.zeros((32,256),bool),
                     task_relevant_background=np.zeros(256,bool))
            episodes, available, missing = load_episodes(root / "mem", led)
            self.assertFalse(available)
            self.assertEqual(len(missing), 1)
            self.assertIsNone(episodes[0]["frames"][0]["relevance"])


if __name__ == "__main__":
    unittest.main()
