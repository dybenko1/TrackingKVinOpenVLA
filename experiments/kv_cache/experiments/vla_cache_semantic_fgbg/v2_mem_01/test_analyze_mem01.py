"""Lightweight CPU tests for V2-MEM-01 NPZ joins and age semantics."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyze_mem01 import load_records


def save_decision(path, decision, previous_age, selected, full=False):
    processed = np.zeros((32, 256), bool)
    processed[:, selected] = True
    captured_before = np.full((32, 256), -1, np.int32)
    after = np.full((32, 256), -1, np.int32)
    if decision == 0:
        after[:] = 0
    else:
        captured_before[:] = previous_age + 1
        after[:] = captured_before
        after[:, selected] = 0
    fg = np.zeros(256, bool); fg[0] = True
    grip = np.zeros(256, bool); grip[1] = True
    bg = ~(fg | grip)
    taskrel = np.zeros(256, bool); taskrel[2:5] = True
    reusable = bg & ~taskrel
    cats = np.full(256, 3, np.uint8)
    cats[taskrel] = 2; cats[fg] = 1; cats[grip] = 0
    if full:
        cats[bg] = 255
    np.savez_compressed(
        path,
        features=np.ones((256, 1024), np.float32),
        scores=np.zeros((1, 256), np.float32), categories=cats,
        processed_by_layer=processed, age_before=captured_before,
        age_after=after,
        source_relative_cosine_distance=np.zeros((32, 256), np.float32),
        layer_hidden_rows=np.full(32, 300, np.int32),
        foreground=fg, gripper=grip, background_candidates=bg,
        task_relevant_background=taskrel, selector_reusable=reusable,
        consecutive_cosine_distance=np.zeros(256, np.float32),
    )
    return after


class AnalyzerValidationTests(unittest.TestCase):
    def test_age_reset_increment_and_image_join(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); mem = root / "memory" / "4_0"; mem.mkdir(parents=True)
            ages = np.zeros((32, 256), np.int32)
            ages = save_decision(mem / "0000.npz", 0, ages, np.arange(256), full=True)
            ages = save_decision(mem / "0001.npz", 1, ages, np.arange(10))
            ages = save_decision(mem / "0002.npz", 2, ages, np.array([10]))
            epdir = root / "episodes"; epdir.mkdir()
            (epdir / "4_0.json").write_text(json.dumps({
                "task_id": 4, "initial_state_id": 0,
                "decisions": [
                    {"policy_decision": 0, "full_refresh_decision": True},
                    {"policy_decision": 1, "full_refresh_decision": False},
                    {"policy_decision": 2, "full_refresh_decision": False},
                ],
            }))
            records, warnings = load_records(root / "memory", epdir)
            self.assertEqual(len(records), 3)
            self.assertEqual(warnings, [])
            self.assertTrue(np.all(records[1]["age_after"][:, :10] == 0))
            self.assertTrue(np.all(records[2]["age_after"][:, 10] == 0))
            self.assertTrue(np.all(records[2]["age_after"][:, 11:] == 2))


if __name__ == "__main__":
    unittest.main()
