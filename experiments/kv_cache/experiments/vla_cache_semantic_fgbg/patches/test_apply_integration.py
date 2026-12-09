"""CPU-only exact-anchor patch tests; upstream source remains untouched."""
import shutil
import tempfile
import unittest
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.patches.apply_integration import apply


UPSTREAM_REPO = Path(os.environ.get("VLA_CACHE_REPO", "/opt/openvla/cache/references/vla-cache-a490988"))


def pristine(relative: str) -> bytes:
    return subprocess.check_output([
        "git", "-c", "safe.directory=*", "-C", str(UPSTREAM_REPO),
        "show", f"a4909880573868dee2769343d52e793c0341678b:src/openvla/{relative}",
    ])


class IntegrationPatchTests(unittest.TestCase):
    def test_applies_once_and_preserves_official_static_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src" / "openvla"
            (root / "experiments/robot").mkdir(parents=True)
            (root / "prismatic/extern/hf").mkdir(parents=True)
            (root / "experiments/robot/openvla_utils.py").write_bytes(pristine("experiments/robot/openvla_utils.py"))
            (root / "experiments/robot/robot_utils.py").write_bytes(pristine("experiments/robot/robot_utils.py"))
            (root / "prismatic/extern/hf/modeling_prismatic.py").write_bytes(pristine("prismatic/extern/hf/modeling_prismatic.py"))
            with patch("subprocess.check_output", return_value="a4909880573868dee2769343d52e793c0341678b\n"):
                apply(root)
                # The exact-anchor patch is idempotent.
                apply(root)
            openvla = (root / "experiments/robot/openvla_utils.py").read_text()
            robot = (root / "experiments/robot/robot_utils.py").read_text()
            model = (root / "prismatic/extern/hf/modeling_prismatic.py").read_text()
            self.assertIn("find_static_patches(image, prev_image, top_k=130)", openvla)
            self.assertIn("install_e3_selection_hook", openvla)
            self.assertIn("validate_selection_trace", openvla)
            self.assertIn("e3_projected_queries=getattr(cfg", robot)
            self.assertIn("_vla_cache_force_full_refresh", model)
            self.assertEqual(openvla.count("install_e3_selection_hook("), 1)

    def test_refuses_wrong_source_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src" / "openvla"
            (root / "experiments/robot").mkdir(parents=True)
            (root / "prismatic/extern/hf").mkdir(parents=True)
            (root / "experiments/robot/openvla_utils.py").write_bytes(pristine("experiments/robot/openvla_utils.py"))
            (root / "experiments/robot/robot_utils.py").write_bytes(pristine("experiments/robot/robot_utils.py"))
            (root / "prismatic/extern/hf/modeling_prismatic.py").write_bytes(pristine("prismatic/extern/hf/modeling_prismatic.py"))
            with patch("subprocess.check_output", return_value="deadbeef\n"):
                with self.assertRaisesRegex(RuntimeError, "Expected official VLA-Cache"):
                    apply(root)


if __name__ == "__main__":
    unittest.main()
