"""Import boundaries and compatibility of the historical spectrum facade."""

import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("first", ["leaf", "brem", "cxr", "characteristic", "facade"])
def test_import_order_and_pickle_owners(first):
    env = dict(os.environ)
    env.update(PYRITE_MC_BACKEND="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHON_LAZY_IMPORTS", None)
    code = """
import importlib
import pickle
import sys
from pyrite.montecarlo import spectrum
assert 'pyrite.montecarlo.spectrum.brem' not in sys.modules
assert 'pyrite.montecarlo.spectrum.cxr' not in sys.modules
assert 'mc_brem_spectrum' in dir(spectrum)
first = sys.argv[1]
if first == 'leaf':
    from pyrite.montecarlo.spectrum import brem_bremslib
    assert callable(brem_bremslib.evaluate_bremslib)
    assert 'pyrite.montecarlo.spectrum.brem' not in sys.modules
    assert 'pyrite.montecarlo.spectrum.cxr' not in sys.modules
elif first != 'facade':
    importlib.import_module('pyrite.montecarlo.spectrum.' + first)
for name, module in (
    ('mc_brem_spectrum', 'brem'),
    ('mc_characteristic_spectrum', 'characteristic'),
    ('mc_cxr_spectrum', 'cxr'),
    ('mc_cxr_spectrum_solid_angle', 'cxr'),
    ('load_external_brem', 'external_brem'),
    ('subdivide_flights', 'diagnostics'),
):
    owner = importlib.import_module('pyrite.montecarlo.spectrum.' + module)
    obj = getattr(owner, name)
    assert obj.__module__ == spectrum.__name__
    assert pickle.loads(pickle.dumps(obj)) is obj
    assert getattr(spectrum, name) is obj
from pyrite._backend import REAL, xp
assert spectrum.REAL is REAL and spectrum.xp is xp
"""
    subprocess.run([sys.executable, "-c", code, first], env=env, check=True, timeout=120)
