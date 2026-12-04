#!/usr/bin/env python3
"""Process-local Robosuite compatibility wrapper for the diagnostic runner.

The installed Robosuite source in the validated Orin container is not located
through a cache-capable filesystem path. Disable only Numba's disk cache for
this process; retain Numba JIT and do not edit the installed package.
"""
from __future__ import annotations

import runpy
import sys
import types
from pathlib import Path


private_macros = types.ModuleType("robosuite.macros_private")
private_macros.ENABLE_NUMBA = True
private_macros.CACHE_NUMBA = False
sys.modules.setdefault("robosuite.macros_private", private_macros)

runner = Path(__file__).with_name("hybrid_error_characterization.py")
sys.argv = [str(runner), *sys.argv[1:]]
runpy.run_path(str(runner), run_name="__main__")
