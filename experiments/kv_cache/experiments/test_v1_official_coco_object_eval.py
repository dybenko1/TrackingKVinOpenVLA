"""CPU-only checks for the official-protocol V1 evaluation utilities."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch

SCRIPT = Path(__file__).with_name("v1_official_coco_object_eval.py")
spec = importlib.util.spec_from_file_location("v1_official_coco_eval", SCRIPT)
module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(module)


class EvaluationProtocolTests(unittest.TestCase):
    def test_official_mapping_and_classes(self):
        names = module.load_official_class_names()
        lut = module.official_raw_to_trainid()
        self.assertEqual(len(names), 81)
        self.assertEqual(names[0], "background")
        self.assertEqual(int(lut[0]), 1)  # person
        self.assertEqual(int(lut[1]), 2)  # bicycle
        self.assertEqual(int(lut[255]), 0)  # upstream converter maps void to bg
        self.assertTrue(np.isin(lut, np.arange(81)).all())

    def test_sliding_windows_cover_exactly_with_overlap(self):
        windows = list(module.sliding_windows(672, 896, crop=448, stride=224))
        self.assertEqual(windows[0], (0, 448, 0, 448))
        self.assertEqual(len(windows), 2 * 3)
        coverage = np.zeros((672, 896), np.int32)
        for y1, y2, x1, x2 in windows:
            coverage[y1:y2, x1:x2] += 1
        self.assertTrue((coverage >= 1).all())
        self.assertTrue((coverage <= 4).all())

    def test_mmcv_scale_keeps_short_edge_at_448_for_portrait_and_landscape(self):
        portrait = module.resize_keep_ratio(np.zeros((600, 400, 3), dtype=np.uint8))
        landscape = module.resize_keep_ratio(np.zeros((400, 600, 3), dtype=np.uint8))
        self.assertEqual(portrait.shape[:2], (672, 448))
        self.assertEqual(landscape.shape[:2], (448, 672))

    def test_background_cleaning_matches_upstream_raw_attention_order(self):
        from experiments.kv_cache.experiments.trackb_talk2dino_siglip.phase3_spatial import weighted_background_cleaning

        torch.manual_seed(5)
        mask = torch.rand(1, 3, 2, 2)
        features = torch.randn(1, 4, 2, 2)
        raw_attn = torch.randn(1, 2, 4)  # upstream passes raw scaled QK logits
        text = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)

        actual, _ = weighted_background_cleaning(mask, features, raw_attn, text, 0.2)

        # Literal operation order from Talk2DINO DINOText.similarity_assignment_weighted.
        image_features = features.reshape(1, 4, 4)
        region = (raw_attn.unsqueeze(2) * image_features.unsqueeze(1)).mean(dim=-1)
        region = region / region.norm(dim=-1, keepdim=True)
        region = region.permute(0, 2, 1)
        head_text_sim = (text.unsqueeze(0) @ region).softmax(dim=-1)
        head_text_sim_sum = head_text_sim.sum(dim=-1)
        class_attn = (raw_attn.unsqueeze(1) * head_text_sim.unsqueeze(-1)).sum(dim=2)
        class_attn = class_attn / head_text_sim_sum.unsqueeze(-1)
        class_attn = class_attn.softmax(dim=-1)
        minimum, maximum = class_attn.min().item(), class_attn.max().item()
        maximum = max(maximum, maximum - minimum)
        class_attn = (class_attn - minimum) / maximum
        class_attn = class_attn * (mask.max() - mask.min()) + mask.min()
        expected = (mask.reshape(3, 4) + 0.2 * class_attn).reshape(1, 3, 2, 2) / 1.2
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_global_confusion_and_including_background_miou(self):
        gt = np.array([[0, 1, 1], [2, 2, 255]], dtype=np.uint8)
        pred = np.array([[0, 1, 0], [2, 0, 1]], dtype=np.uint8)
        matrix = module.confusion(pred, gt)
        self.assertEqual(int(matrix.sum()), 5)
        names = ["background"] + [f"c{i}" for i in range(1, 81)]
        overall, rows = module.semantic_metrics(matrix, names)
        self.assertEqual(len(rows), 81)
        self.assertEqual(overall["classes_in_macro_miou"], 3)
        self.assertEqual(overall["classes_with_ground_truth"], 3)
        # IoU: background 1/3 (two foreground pixels incorrectly predicted as bg),
        # class 1 1/2, class 2 1/2.
        self.assertAlmostEqual(overall["dataset_miou_including_background"], 4 / 9)
        self.assertAlmostEqual(overall["foreground_only_miou"], 0.5)


if __name__ == "__main__":
    unittest.main()
