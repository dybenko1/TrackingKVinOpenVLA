#!/usr/bin/env python3
"""Run the authoritative E3 trainer unchanged against isolated robotics prompts."""
import importlib.util, sys
from pathlib import Path
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
SRC=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded'
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts'
CACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_robotics_prompts')
spec=importlib.util.spec_from_file_location('e3_reference_train',SRC/'train.py');train=importlib.util.module_from_spec(spec);sys.modules[spec.name]=train;spec.loader.exec_module(train)
train.OUT=OUT;train.CACHE=CACHE
train.main()
