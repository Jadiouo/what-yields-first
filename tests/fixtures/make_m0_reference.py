"""Regenerate m0_reference.npz. Run it ONLY on pre-E5 code (it defines "unchanged"): git stash / checkout 583611d.
    .venv/bin/python tests/fixtures/make_m0_reference.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m0_reference_cases import CASES, run_case  # noqa: E402

out = {}
for name in CASES:
    states, stats = run_case(name)
    out[f"{name}__states"], out[f"{name}__stats"] = states, stats
    print(name, states.shape, stats.sum(axis=0).tolist(), flush=True)
np.savez_compressed(Path(__file__).resolve().parent / "m0_reference.npz", **out)
