#!/usr/bin/env python3
"""Focused CPU-only invariants for MEM-03 analyses (not runtime KEEP code)."""
import sys, unittest
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from validate_derived import bitwise_array_equal
from analyze_recycling import simulate_rows
from grouping_analysis import groups

class TestMem03(unittest.TestCase):
    def test_exact_array_parity_handles_nan_by_bits(self):
        source = np.asarray([np.nan, 0.0, -0.0], dtype=np.float32)
        same = source.copy()
        changed = source.copy(); changed[1] = 1.0
        self.assertTrue(bitwise_array_equal(source, same))
        self.assertFalse(bitwise_array_equal(source, changed))

    def test_fp32_schedule_rounding_matches_runtime(self):
        ids=np.arange(99); schedule=np.zeros(32,dtype=np.float32); schedule[2]=np.float32(0.939393937587738
        )
        mask=simulate_rows(ids,schedule)
        self.assertEqual(int((~mask[2]).sum()),93)
        self.assertEqual(int((~mask[6]).sum()),93)

    def test_reuse_masks_are_nested(self):
        ids=np.arange(128); schedule=np.linspace(.2,.8,32,dtype=np.float32); mask=simulate_rows(ids,schedule)
        for layer in (2,6,9,11):
            self.assertGreaterEqual(int((~mask[layer]).sum()),0)
        for l in range(31):
            self.assertFalse(np.any((~mask[l]) & mask[l+1]))

    def test_group_shapes_cover_row_major_grid_exactly(self):
        expected={'1x1':256,'1x2':128,'1x4':64,'2x2':64,'4x4':16}
        static=np.ones(256,dtype=bool)
        for kind,n in expected.items():
            gs=groups(kind,static)
            self.assertEqual(len(gs),n)
            flat=np.concatenate(gs)
            self.assertEqual(len(flat),256)
            self.assertEqual(set(map(int,flat)),set(range(256)))

    def test_adaptive_groups_are_nonoverlapping_and_total(self):
        for seed in range(5):
            static=np.random.default_rng(seed).random(256)>.35
            gs=groups('adaptive',static);flat=np.concatenate(gs)
            self.assertEqual(len(flat),256)
            self.assertEqual(set(map(int,flat)),set(range(256)))

if __name__=='__main__':unittest.main(verbosity=2)
