"""Fresh worker process: no database work until a caller needs it."""

import os
import subprocess
import sys


def test_runner_defers_atomic_database():
    env = dict(os.environ)
    env.update(PYRITE_MC_BACKEND="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHON_LAZY_IMPORTS", None)
    code = """
import pickle
import sys
from pyrite.montecarlo import runner
runner._worker_init(force_cpu=True)
assert 'xraydb' not in sys.modules, 'runner loaded xraydb before doing work'
assert 'sqlalchemy' not in sys.modules, 'runner loaded SQLAlchemy before doing work'
for function in (runner._worker_init, runner._transport_case, runner.run_case):
    assert pickle.loads(pickle.dumps(function)) is function
from pyrite.materials import atomic, crystal
assert crystal.CRYSTALS['hopg']['V_cell'] > 0
assert 'xraydb' not in sys.modules
assert atomic.Z_TABLE['C'] == 6
assert 'xraydb' not in sys.modules
assert float(atomic.cromer_mann_f0('C', 0.0)) > 0
assert 'xraydb' in sys.modules
from pyrite.montecarlo.spectrum import characteristic
import xraydb
assert characteristic.xraydb is xraydb
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=120)
