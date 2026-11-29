"""Canonical shell atomic-number lookup does not need the X-ray database."""

import os
import subprocess
import sys

from pyrite.materials._transport_data import TRANSPORT_ELEMENTS
from pyrite.materials.atomic import _atomic_number, _atomic_symbol


def test_lookup_matches_database():
    import xraydb

    for element in (*TRANSPORT_ELEMENTS, "Ne"):
        z = xraydb.atomic_number(element)
        assert _atomic_number(element) == z
        assert _atomic_symbol(z) == xraydb.atomic_symbol(z)


def test_bundled_conduction_bands_do_not_import_database():
    env = dict(os.environ)
    env.update(PYRITE_MC_BACKEND="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHON_LAZY_IMPORTS", None)
    code = """
import sys
from pyrite.materials._transport_data import TRANSPORT_ELEMENTS
from pyrite.materials.atomic import _atomic_number, _atomic_symbol
from pyrite.montecarlo.transport.shell_oscillators import load_conduction_bands
for element, row in TRANSPORT_ELEMENTS.items():
    assert _atomic_number(element) == row['Z']
    assert _atomic_symbol(row['Z']) == element
bands = load_conduction_bands()
assert bands['hopg'].formula == {6: 1.0}
assert bands['hbn'].formula == {5: 1.0, 7: 1.0}
assert 'xraydb' not in sys.modules
assert 'sqlalchemy' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=120)
