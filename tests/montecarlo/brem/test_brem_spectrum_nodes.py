"""Photon nodes per block of the BremsLib JIT spectrum reduction (#1621)."""

import numpy as np
import pytest

from pyrite._backend import BACKEND, CUPY_BACKENDS, REAL
from pyrite.montecarlo.spectrum import brem
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from tests.helpers.bremslib import synthetic_bremslib_arrays
from tests.montecarlo.brem.test_brem_photon_blocking import _LAYERS, _segments

# Each node sums the same rows in the same order; only FP32 cell rounding may
# differ once row terms are hoisted out of the node loop.
_RTOL = 128 * np.finfo(np.float32).eps

pytestmark = pytest.mark.skipif(
    BACKEND.name not in CUPY_BACKENDS or np.dtype(REAL) != np.dtype(np.float32),
    reason="BremsLib JIT spectrum kernel is GPU FP32 only",
)


@pytest.fixture
def table():
    return prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=6)


def test_vendor_default_and_override(monkeypatch):
    from pyrite.montecarlo.spectrum import _brem_spectrum_nodes as kernel

    expected = kernel.SPECTRUM_NODES_HIP if BACKEND.name == "rocm" else kernel.SPECTRUM_NODES_CUDA
    assert kernel.spectrum_nodes() == expected
    assert kernel.SPECTRUM_NODES_CUDA == 1  # CUDA output unchanged by #1621
    monkeypatch.setattr(kernel, "SPECTRUM_ENERGIES_PER_BLOCK", 5)
    assert kernel.spectrum_nodes() == 5


@pytest.mark.parametrize("layered,plasma", [(False, 0.0), (True, 0.0), (True, 30.0)])
def test_nodes_per_block_agree_and_replay(monkeypatch, table, layered, plasma):
    from pyrite.montecarlo.spectrum import _brem_spectrum_nodes as kernel

    segments = _segments(n=1031, n_electrons=7)
    grid = np.geomspace(1000.0, 190000.0, 177)  # not a multiple of any node count
    kwargs = dict(
        composition=[("C", 0.1)],
        cross_section_model="bremslib",
        bremslib_tables={"C": table},
        layers=_LAYERS if layered else None,
        dielectric_plasma_eV=plasma,
        electron_limit=7,
    )
    monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", True)
    results = {}
    for nodes in (1, 3, 16):
        monkeypatch.setattr(kernel, "SPECTRUM_ENERGIES_PER_BLOCK", nodes)
        results[nodes] = brem.mc_brem_spectrum(segments, grid, **kwargs)
        np.testing.assert_array_equal(
            brem.mc_brem_spectrum(segments, grid, **kwargs), results[nodes]
        )
    reference = results[1]
    assert np.any(reference)
    for nodes in (3, 16):
        np.testing.assert_allclose(results[nodes], reference, rtol=_RTOL, atol=0.0)
