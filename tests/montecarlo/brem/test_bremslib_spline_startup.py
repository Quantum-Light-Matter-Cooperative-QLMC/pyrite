"""Importing reduced-energy utilities does not initialize spline machinery."""

import os
import subprocess
import sys


def test_linear_reduced_energy_path_defers_splines():
    env = dict(os.environ)
    env.update(PYRITE_MC_BACKEND="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHON_LAZY_IMPORTS", None)
    code = """
import sys
import numpy as np
from pyrite._bremslib_reduced_energy import _repair_born, _sub_node_sdcs
assert _repair_born(None) is None
x = np.array([0., .1])
y = np.array([2., 4.])
np.testing.assert_allclose(_sub_node_sdcs(.01, x, y, None, np.array([.05])), [3.])
assert 'scipy.interpolate' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=120)
