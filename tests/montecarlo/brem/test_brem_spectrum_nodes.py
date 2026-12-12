"""Photon nodes per block of the BremsLib JIT spectrum reduction (#1621)."""

import numpy as np
import pytest

from pyrite._backend import BACKEND, CUPY_BACKENDS, REAL
from pyrite.montecarlo.spectrum import _brem_row_tiles, brem
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from tests.helpers.bremslib import synthetic_bremslib_arrays
from tests.montecarlo.brem.test_brem_photon_blocking import _LAYERS, _segments

# Each node sums the same rows in the same order; only FP32 cell rounding may
# differ once row terms are hoisted out of the node loop.
_RTOL = 128 * np.finfo(np.float32).eps

_requires_fp32 = pytest.mark.skipif(
    BACKEND.name not in CUPY_BACKENDS or np.dtype(REAL) != np.dtype(np.float32),
    reason="BremsLib JIT spectrum kernel is GPU FP32 only",
)


@pytest.fixture
def table():
    return prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=6)


@_requires_fp32
def test_vendor_default_and_override(monkeypatch):
    from pyrite.montecarlo.spectrum import _brem_spectrum_nodes as kernel

    expected = kernel.SPECTRUM_NODES_HIP if BACKEND.name == "rocm" else kernel.SPECTRUM_NODES_CUDA
    assert kernel.spectrum_nodes() == expected
    assert kernel.SPECTRUM_NODES_CUDA == 1  # CUDA output unchanged by #1621
    monkeypatch.setattr(kernel, "SPECTRUM_ENERGIES_PER_BLOCK", 5)
    assert kernel.spectrum_nodes() == 5


@_requires_fp32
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


def test_split_admission_bounds():
    split = _brem_row_tiles.split_warps
    assert split(29, 256, 8192) == 8
    assert not split(29, 256, 8191)
    assert not split(65, 256, 8192)
    assert not split(29, 128, 8192)
    assert not split(29, 256, 2**32 - 1)


def test_split_retains_every_serial_sum():
    # An incomplete tile and a wide dynamic range so regrouping matters.
    rng = np.random.default_rng(2013)
    cells = np.exp2(rng.uniform(-100, 50, 10_271)).astype(np.float32)
    threads = 256
    reference = np.zeros(threads)
    for row, cell in enumerate(cells):
        reference[row % threads] += cell

    warps = _brem_row_tiles.split_warps(29, threads, len(cells))
    width = threads // warps
    tile = threads * warps
    padded = np.pad(cells, (0, -len(cells) % tile))
    sums = np.zeros(threads)
    warp, lane = np.divmod(np.arange(threads), width)
    for block in range(warps):
        offsets = _brem_row_tiles.row_offset(block, lane, warp, width, threads)
        for start in range(0, len(cells), tile):
            shared = padded[start + offsets].astype(np.float64)
            for i in range(width):
                col = offsets[i]
                sums[col] = _brem_row_tiles.fold_tile(shared, sums[col], i, width, threads)
    np.testing.assert_array_equal(sums, reference)


@pytest.mark.skipif(BACKEND.name != "cuda", reason="CUDA narrow-grid launch")
@pytest.mark.parametrize("plasma", [0.0, 30.0])
def test_split_bremslib_preserves_one_block_sums(monkeypatch, table, plasma):
    """Use explicit FP32 rows even when the backend defaults to FP64."""
    import cupy as cp

    from pyrite.montecarlo.spectrum import _brem_spectrum_nodes as kernel
    from pyrite.montecarlo.spectrum.brem_bremslib import stage_bremslib_table
    from pyrite.montecarlo.spectrum.brem_jit_kernel import run_bremslib_element_reduction

    segments = _segments(n=10_271, n_electrons=7)
    grid = cp.asarray(np.geomspace(100.0, 190000.0, 29), dtype=cp.float32)
    energy = cp.asarray(segments["E_keV"], dtype=cp.float32)
    length = cp.asarray(segments["L_ang"], dtype=cp.float32)
    cosine = cp.asarray(segments["v_hat"][:, 2])
    paths = cp.tile(cp.asarray([20, 10, 22, 11], dtype=cp.float32), energy.size)
    mu = cp.linspace(0, 0.01, 2 * grid.size, dtype=cp.float32)
    staged = stage_bremslib_table(table)
    unused = cp.zeros_like(energy)  # Every row is covered, no fallback.

    def score():
        output = cp.full(grid.size, 1e-15, dtype=cp.float64)
        run_bremslib_element_reduction(
            energy,
            length,
            unused,
            unused,
            paths,
            mu,
            grid,
            staged,
            cosine,
            None,
            Z=6,
            number_density_ang3=0.1,
            n_layers=2,
            out=output,
            plasma_eV=plasma,
        )
        return output.get()

    launches = []
    split = kernel._bremslib_split_1e

    def record(grid, *args, **kwargs):
        launches.append(grid)
        return split(grid, *args, **kwargs)

    monkeypatch.setattr(kernel, "_bremslib_split_1e", record)
    result = score()
    assert launches == [(29, 8)]
    assert np.any(result > 1e-15)
    monkeypatch.setattr(kernel, "try_split_spectrum", lambda *_args: False)
    reference = score()
    assert launches == [(29, 8)]
    np.testing.assert_array_equal(result, reference)
