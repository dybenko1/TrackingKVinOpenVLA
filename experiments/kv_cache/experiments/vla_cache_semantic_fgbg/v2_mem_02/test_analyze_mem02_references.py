import json
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyze_mem02_references import analyze


class ReferenceAnalysisTests(unittest.TestCase):
    def test_separates_retained_error_from_hypothetical_skip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "libero_spatial" / "V2-E3-Gripper" / "mem02_reference"
            root.mkdir(parents=True)
            n = 256
            arrays = {
                "decision": np.asarray(10), "fixed_sample": np.asarray(True),
                "aged_drift_event": np.asarray(False), "patch_ids": np.arange(n),
                "eligible_reused_patch_ids": np.arange(100), "categories": np.full(n, 3, np.uint8),
                "previous_categories": np.full(n, 3, np.uint8),
                "processed_by_layer": np.zeros((32, n), bool),
                "source_age_before": np.ones((32, n), np.int32) * 10,
                "incoming_age_by_layer": np.ones((32, n), np.int32) * 10,
                "incoming_source_known_by_layer": np.ones((32, n), bool),
                "consecutive_cosine_distance": np.ones(n, np.float32) * .01,
                "source_relative_cosine_distance": np.ones((32, n), np.float32) * .02,
                "policy_action": np.zeros(7, np.float32), "fresh_action": np.ones(7, np.float32),
                "policy_action_token_ids": np.array([[1, 2]]), "fresh_action_token_ids": np.array([[1, 2]]),
                "action_exact_match": np.asarray(False), "action_max_abs_error": np.asarray(1.),
                "cache_unchanged_after_reference": np.asarray(True),
            }
            for tensor in ("key", "value"):
                arrays[f"outgoing_{tensor}_relative_l2"] = np.ones((32, n), np.float32) * .03
                arrays[f"outgoing_{tensor}_cosine_distance"] = np.ones((32, n), np.float32) * .01
                arrays[f"incoming_{tensor}_relative_l2"] = np.ones((32, n), np.float32) * .04
                arrays[f"incoming_{tensor}_cosine_distance"] = np.ones((32, n), np.float32) * .02
            np.savez_compressed(root / "4_0_decision_0010.npz", **arrays)
            # The campaign tree also contains 42k per-decision memory-cache
            # NPZs. Only direct-reference records are valid inputs here.
            unrelated = Path(td) / "libero_spatial" / "V2-E3-Gripper" / "memory" / "4_0"
            unrelated.mkdir(parents=True)
            np.savez_compressed(unrelated / "0000.npz", unrelated=np.asarray([1]))
            out = Path(td) / "analysis"
            analyze(Path(td) / "libero_spatial", out)
            summary = json.loads((out / "mem02d_evidence_summary.json").read_text())
            self.assertEqual(summary["reference_samples"], 1)
            self.assertTrue((out / "mem02e_action_deviations.csv").is_file())
            with (out / "mem02e_action_deviations.csv").open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual((row["suite"], row["task_id"], row["state_id"], row["decision"]),
                             ("spatial", "4", "0", "10"))
            frows = (out / "mem02f_layer_reuse_opportunity.csv").read_text()
            self.assertIn("incoming_reference_rows_relative_l2_le_0_05_descriptive_only", frows)


if __name__ == "__main__":
    unittest.main()
