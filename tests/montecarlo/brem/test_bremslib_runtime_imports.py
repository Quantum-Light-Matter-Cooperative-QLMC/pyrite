"""Already-staged table readers need not import preparation extensions."""

import os
import subprocess
import sys


def test_runtime_table_import_does_not_load_preparation_extensions():
    env = dict(os.environ)
    env.pop("PYTHON_LAZY_IMPORTS", None)
    code = """
import sys
from pyrite._bremslib_table import BremsLibBremsstrahlungTable, top_reduced_energy
assert BremsLibBremsstrahlungTable is not None
assert top_reduced_energy(1.0) > 0
assert 'pyrite._bremslib_extension' not in sys.modules
assert 'pyrite._bremslib_electron' not in sys.modules
assert 'scipy.interpolate' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=120)
