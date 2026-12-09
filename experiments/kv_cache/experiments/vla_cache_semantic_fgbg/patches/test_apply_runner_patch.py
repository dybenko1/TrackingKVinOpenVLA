"""CPU tests for the exact-anchor official-runner harness patch."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.patches.apply_runner_patch import (
    UPSTREAM_SHA,
    apply,
)

UPSTREAM_REPO = Path(os.environ.get("VLA_CACHE_REPO", "/opt/openvla/cache/references/vla-cache-a490988"))


def pristine(relative: str) -> bytes:
    return subprocess.check_output([
        "git", "-c", "safe.directory=*", "-C", str(UPSTREAM_REPO),
        "show", f"{UPSTREAM_SHA}:src/openvla/{relative}",
    ])


class RunnerPatchTests(unittest.TestCase):
    def test_applies_once_and_contains_fixed_resumable_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src" / "openvla"
            target = root / "experiments/robot/libero/run_libero_eval.py"
            target.parent.mkdir(parents=True)
            target.write_bytes(pristine("experiments/robot/libero/run_libero_eval.py"))
            with patch("subprocess.check_output", return_value=UPSTREAM_SHA + "\n"):
                apply(root)
                apply(root)
            text = target.read_text()
            self.assertIn("VLA_CACHE_CONDITION", text)
            self.assertIn("for task_id in tqdm.tqdm((4, 5, 7))", text)
            self.assertIn("enumerate((0, 1, 2))", text)
            self.assertIn("episode_decision_rows", text)
            self.assertEqual(text.count("condition = os.environ.get"), 1)

    def test_wrong_source_revision_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src" / "openvla"
            (root / "experiments/robot/libero").mkdir(parents=True)
            (root / "experiments/robot/libero/run_libero_eval.py").write_bytes(pristine("experiments/robot/libero/run_libero_eval.py"))
            with patch("subprocess.check_output", return_value="deadbeef\n"):
                with self.assertRaisesRegex(RuntimeError, "Expected official VLA-Cache"):
                    apply(root)


if __name__ == "__main__":
    unittest.main()
