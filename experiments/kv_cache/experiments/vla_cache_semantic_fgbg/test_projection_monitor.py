"""CPU tests for true projection-row accounting and immutable snapshots."""
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.integration import ProjectionRowMonitor


class TinyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.k_proj = nn.Linear(4, 4, bias=False)
        self.v_proj = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.k_proj(x) + self.v_proj(x)


class TinyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = TinyAttention()

    def forward(self, x):
        return self.self_attn(x)


class TinyCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([TinyLayer(), TinyLayer()])
        self.pruning_loc = [1]
        self.trim = False

    def forward(self, x):
        for index, layer in enumerate(self.layers):
            if index == 1 and self.trim:
                x = x[:, :4]
            x = layer(x)
        return x


class ProjectionMonitorTests(unittest.TestCase):
    def test_actual_kv_rows_and_snapshot_are_per_call(self):
        core = TinyCore()
        model = SimpleNamespace(language_model=SimpleNamespace(model=core))
        monitor = ProjectionRowMonitor(model)
        full = torch.randn(1, 7, 4)
        core(full)
        full_snapshot = monitor.snapshot()
        self.assertEqual(full_snapshot["prompt_sequence_rows"], 7)
        self.assertEqual(full_snapshot["pruning_layer_rows"]["1"]["prompt_k_projection_rows"], 7)
        self.assertEqual(full_snapshot["kv_projection_rows_omitted_across_pruning_layers"], 0)

        monitor.clear()
        core.trim = True
        core(full)
        reused = monitor.snapshot()
        self.assertEqual(reused["prompt_sequence_rows"], 7)
        self.assertEqual(reused["hidden_state_rows_omitted_across_pruning_layers"], 3)
        self.assertEqual(reused["kv_projection_rows_omitted_across_pruning_layers"], 6)
        self.assertEqual(full_snapshot["prompt_sequence_rows"], 7)
        self.assertEqual(full_snapshot["all_kv_projection_input_rows"]["0.k_proj"], [7])
        monitor.close()


if __name__ == "__main__":
    unittest.main()
