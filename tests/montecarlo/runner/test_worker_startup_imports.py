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


def test_pool_initializer_runs_before_importing_simulation_stack():
    code = """
import os
import pickle
import sys
from pyrite.montecarlo._worker_bootstrap import _worker_init

os.environ['PYRITE_MC_TRANSPORT_CORE'] = 'cuda'
os.environ['PYRITE_MC_BACKEND'] = 'cuda'
pickle.loads(pickle.dumps(_worker_init))(force_cpu=True, grid_dtype='float32')
assert 'pyrite.montecarlo.runner' not in sys.modules
assert 'pyrite._backend' not in sys.modules
assert 'numpy' not in sys.modules
assert 'numba' not in sys.modules

import numba
from pyrite.montecarlo import runner
assert runner._worker_init is _worker_init
assert runner._WORKER_INHERITED_CORE == 'cuda'
assert not runner._RESOURCE_POLICY.gpu
assert runner.BACKEND.name == 'cpu'
# Grid resolution follows the scoring process's precision, not the worker's.
from pyrite.montecarlo.runner import cxr_grid, node_local_grid
import numpy as np
assert cxr_grid.REAL is np.float32 and node_local_grid.REAL is np.float32
assert 'cupy' not in sys.modules, 'a forced-CPU worker must not load a device runtime'
assert os.environ['PYRITE_MC_TRANSPORT_CORE'] == 'lockstep'
assert numba.get_num_threads() == 1
"""
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHON_LAZY_IMPORTS", None)
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=120)
