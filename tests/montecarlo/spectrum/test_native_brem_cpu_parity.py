"""Same-machine bit parity for the fused BremsLib CPU reduction kernels.

Compares every ported Rust kernel of ``pyrite._native`` (``spectrum_brem_*``)
with its Numba twin in ``pyrite.montecarlo.spectrum._brem_cpu_fused`` bit for
bit on fixed-seed inputs built the way ``_staged_rows`` and
``accumulate_bremslib_fused`` build them (synthetic BremsLib-shaped tables from
``tests/helpers/bremslib.py``, since CI holds no released BremsLib library),
reaching every branch: ``k/T`` at and beside the 18 nodes and the held top
node, the physical mask edges ``k = T`` and ``k -> 0``, the Ter--Mikaelian
factor on and off, several layers, and the ``d <= 1e-4`` series switch of the
segment-mean transmission.

Validation: bremslib-angular-model, segment-escape-average, dielectric-suppression
"""

from types import SimpleNamespace

import numpy as np
import pytest

from pyrite import _native
from pyrite._backend import REAL, xp
from pyrite.montecarlo.spectrum import _brem_cpu_fused
from pyrite.montecarlo.spectrum._brem_cpu_fused import (
    _band_rows,
    _cross_section,
    _lower_node,
    _reduced,
    _scaled_along,
    _spectrum_tile,
    _transmission,
)
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table, stage_bremslib_table
from tests.helpers.bremslib import synthetic_bremslib_arrays
from tests.helpers.native_parity import assert_same_bits

#: Thread counts the parallel Rust kernels are checked at: 1 (inline, no
#: pool), 2 and 7 (an odd count catches chunk-boundary errors).
THREAD_COUNTS = (1, 2, 7)

pytestmark = pytest.mark.skipif(
    getattr(xp, "__name__", "") != "numpy" or np.dtype(REAL) != np.dtype(np.float64),
    reason="the fused reducer scores the float64 NumPy backend only",
)

_N_EL = 2
_N_ROWS = 9
_N_NODES = 18  # STAGED_RATIO_COUNT of pyrite._bremslib_table


def _table(z):
    arrays = synthetic_bremslib_arrays()
    return prepare_bremslib_table(arrays, atomic_number=z, key=f"k{z}", digest=f"d{z}")


@pytest.fixture(scope="module")
def staged():
    return [stage_bremslib_table(_table(z)) for z in (6, 7)]


def _reduced_values(staged):
    """``k/T`` values at and beside every node, the held top node, and beyond."""
    nominal = staged[0].nominal_reduced_energy
    pieces = [
        nominal,
        np.nextafter(nominal, np.inf),
        np.nextafter(nominal, -np.inf),
        np.array([0.98, 0.999, 1.0, np.nextafter(1.0, np.inf), -1.0, 0.0, np.nan]),
    ]
    return np.unique(np.concatenate(pieces))


def _case(staged, *, n_layers, plasma_eV, seed=81066):
    """Build one input set the way ``accumulate_bremslib_fused`` builds it."""
    rng = np.random.default_rng(seed)
    n_el = len(staged)
    # Incident energies inside the synthetic table (10..200 keV), one at the tip.
    T_keV = np.linspace(12.0, 190.0, _N_ROWS)
    T_keV[0] = 190.0
    cos_theta = np.concatenate(([1.0, -1.0, 0.0], rng.uniform(-1.0, 1.0, _N_ROWS - 3)))
    path_start = rng.uniform(0.0, 60.0, (_N_ROWS, n_layers))
    path_end = path_start + rng.uniform(0.0, 40.0, (_N_ROWS, n_layers))
    if n_layers == 1:
        # Rows that hit the d <= 1e-4 series switch exactly, just above it,
        # and at d == 0 (mu[0, 0] == 1.0 below makes d == |end - start| there).
        path_start[1, 0] = 0.0
        path_end[1, 0] = 1.0e-4
        path_start[2, 0] = 0.0
        path_end[2, 0] = np.nextafter(1.0e-4, np.inf)
        path_start[3] = path_end[3]
    rows = _brem_cpu_fused._staged_rows(staged, T_keV, cos_theta, path_start, path_end, n_layers)
    table = (
        np.ascontiguousarray([s.nominal_reduced_energy for s in staged], dtype=np.float64),
        np.ascontiguousarray([s.table.atomic_number for s in staged], dtype=np.float64),
        float(plasma_eV),
    )
    nominal = table[0][0]
    # Photon grid: every node of every row's k/T with its float64 neighbours,
    # the mask edges k = T and k -> 0, and masked-out k > T / k <= 0.
    t_ev = T_keV * 1.0e3
    pieces = [np.array([0.0, -3.0, 5.0e-324, 1.0e-300, np.inf, np.nan])]
    for r in range(_N_ROWS):
        base = t_ev[r]
        node_ks = nominal * base
        pieces.append(node_ks)
        pieces.append(np.nextafter(node_ks, np.inf))
        pieces.append(np.nextafter(node_ks, -np.inf))
        pieces.append(np.array([base, np.nextafter(base, np.inf), np.nextafter(base, -np.inf)]))
    E_grid = np.ascontiguousarray(np.unique(np.concatenate(pieces)))
    n_e = E_grid.size
    layer_mu = rng.uniform(0.0, 0.05, (n_layers, n_e))
    if n_layers == 1:
        layer_mu[0, 0] = 1.0
    weight = rng.uniform(1.0, 100.0, (n_el, _N_ROWS))
    band_q = rng.uniform(0.0, 2.0, n_e)
    band_q[::7] = 0.0
    return SimpleNamespace(
        rows=rows,
        table=table,
        weight=np.ascontiguousarray(weight),
        E_grid=E_grid,
        layer_mu=np.ascontiguousarray(layer_mu),
        band_q=np.ascontiguousarray(band_q),
        out_spectrum=rng.normal(size=n_e),
        out_band=rng.normal(size=_N_ROWS),
    )


def test_lower_node_parity(staged):
    reds = _reduced_values(staged)
    for el in range(_N_EL):
        grid = np.ascontiguousarray(staged[el].nominal_reduced_energy)
        for reduced in reds:
            got = _native.spectrum_brem_lower_node(reduced, grid)
            want = _lower_node(reduced, grid)
            assert got == want
            assert isinstance(got, int)


def test_scaled_along_parity(staged):
    case = _case(staged, n_layers=2, plasma_eV=0.0)
    rows, table = case.rows, case.table
    reds = _reduced_values(staged)
    for el in range(_N_EL):
        grid = np.ascontiguousarray(table[0][el])
        for values in (rows[4], rows[5]):
            for r in range(_N_ROWS):
                for lower in range(_N_NODES - 1):
                    for top in (rows[2][el, r], rows[3][el, r], 0.5):
                        for reduced in reds:
                            assert_same_bits(
                                _native.spectrum_brem_scaled_along(
                                    reduced, lower, top, values, el, r, grid
                                ),
                                _scaled_along(reduced, lower, top, values, el, r, grid),
                            )


@pytest.mark.parametrize("plasma_eV", [0.0, 30.0], ids=["tm-off", "tm-on"])
def test_cross_section_parity(staged, plasma_eV):
    case = _case(staged, n_layers=2, plasma_eV=plasma_eV)
    rows, table = case.rows, case.table
    ks = np.array([0.0, -1.0, 5.0e-324, 1.0e-30, 1.0e-10, 800.0, 1.0e5, 1.0e300, np.inf, np.nan])
    reds = _reduced_values(staged)
    for el in range(_N_EL):
        for r in range(_N_ROWS):
            for k in ks:
                for reduced in reds:
                    assert_same_bits(
                        _native.spectrum_brem_cross_section(el, r, k, reduced, rows, table),
                        _cross_section(el, r, k, reduced, rows, table),
                    )


@pytest.mark.parametrize("n_layers", [1, 2, 3])
def test_transmission_parity(staged, n_layers):
    case = _case(staged, n_layers=n_layers, plasma_eV=0.0)
    rows, layer_mu = case.rows, case.layer_mu
    for r in range(_N_ROWS):
        for e in range(case.E_grid.size):
            assert_same_bits(
                _native.spectrum_brem_transmission(r, e, rows, layer_mu),
                _transmission(r, e, rows, layer_mu),
            )


def test_reduced_parity(staged):
    case = _case(staged, n_layers=1, plasma_eV=0.0)
    rows = case.rows
    ks = np.concatenate((case.E_grid, [0.0, -1.0, np.inf, np.nan]))
    for r in range(_N_ROWS):
        for k in ks:
            assert_same_bits(
                _native.spectrum_brem_reduced(r, k, rows),
                _reduced(r, k, rows),
            )


@pytest.mark.parametrize("n_layers", [1, 2, 3])
@pytest.mark.parametrize("plasma_eV", [0.0, 30.0], ids=["tm-off", "tm-on"])
def test_spectrum_tile_parity(staged, n_layers, plasma_eV):
    case = _case(staged, n_layers=n_layers, plasma_eV=plasma_eV)
    for first, stop in [(0, _N_ROWS), (2, 7), (4, 4)]:
        out_numba = case.out_spectrum.copy()
        _spectrum_tile(
            case.rows, case.weight, first, stop, case.E_grid, case.layer_mu, case.table, out_numba
        )
        for threads in THREAD_COUNTS:
            out_native = case.out_spectrum.copy()
            _native.spectrum_brem_spectrum_tile(
                case.rows,
                case.weight,
                first,
                stop,
                case.E_grid,
                case.layer_mu,
                case.table,
                out_native,
                threads=threads,
            )
            assert_same_bits(out_native, out_numba)


@pytest.mark.parametrize("n_layers", [1, 2, 3])
@pytest.mark.parametrize("plasma_eV", [0.0, 30.0], ids=["tm-off", "tm-on"])
def test_band_rows_parity(staged, n_layers, plasma_eV):
    case = _case(staged, n_layers=n_layers, plasma_eV=plasma_eV)
    out_numba = case.out_band.copy()
    _band_rows(
        case.rows, case.weight, case.band_q, case.E_grid, case.layer_mu, case.table, out_numba
    )
    for threads in THREAD_COUNTS:
        out_native = case.out_band.copy()
        _native.spectrum_brem_band_rows(
            case.rows,
            case.weight,
            case.band_q,
            case.E_grid,
            case.layer_mu,
            case.table,
            out_native,
            threads=threads,
        )
        assert_same_bits(out_native, out_numba)


def test_fortran_order_inputs_raise_value_error(staged):
    case = _case(staged, n_layers=2, plasma_eV=0.0)
    rows_f = list(case.rows)
    rows_f[1] = np.asfortranarray(case.rows[1])
    with pytest.raises(ValueError, match="C-contiguous"):
        _native.spectrum_brem_cross_section(0, 0, 1.0e3, 0.5, tuple(rows_f), case.table)
    with pytest.raises(ValueError, match="C-contiguous"):
        _native.spectrum_brem_spectrum_tile(
            case.rows,
            np.asfortranarray(case.weight),
            0,
            _N_ROWS,
            case.E_grid,
            case.layer_mu,
            case.table,
            case.out_spectrum.copy(),
        )
    with pytest.raises(ValueError, match="C-contiguous"):
        _native.spectrum_brem_transmission(0, 0, case.rows, np.asfortranarray(case.layer_mu))
    with pytest.raises(ValueError, match="C-contiguous"):
        _native.spectrum_brem_scaled_along(
            0.5,
            3,
            0.9,
            np.asfortranarray(case.rows[4]),
            0,
            0,
            np.ascontiguousarray(case.table[0][0]),
        )


def test_other_dtypes_raise_type_error(staged):
    case = _case(staged, n_layers=2, plasma_eV=0.0)
    rows32 = list(case.rows)
    rows32[0] = case.rows[0].astype(np.float32)
    with pytest.raises(TypeError, match="float64"):
        _native.spectrum_brem_reduced(0, 1.0e3, tuple(rows32))
    with pytest.raises(TypeError, match="float64"):
        _native.spectrum_brem_lower_node(0.5, case.table[0][0].astype(np.float32))
    with pytest.raises(TypeError, match="float64"):
        _native.spectrum_brem_spectrum_tile(
            case.rows,
            case.weight.astype(np.float32),
            0,
            _N_ROWS,
            case.E_grid,
            case.layer_mu,
            case.table,
            case.out_spectrum.copy(),
        )


def test_shape_mismatch_raises_value_error(staged):
    case = _case(staged, n_layers=2, plasma_eV=0.0)
    with pytest.raises(ValueError, match="weight"):
        _native.spectrum_brem_spectrum_tile(
            case.rows,
            np.ascontiguousarray(case.weight[:, :-1]),
            0,
            _N_ROWS,
            case.E_grid,
            case.layer_mu,
            case.table,
            case.out_spectrum.copy(),
        )
    with pytest.raises(ValueError, match="out"):
        _native.spectrum_brem_band_rows(
            case.rows,
            case.weight,
            case.band_q,
            case.E_grid,
            case.layer_mu,
            case.table,
            case.out_band[:-1].copy(),
        )
    with pytest.raises(ValueError, match="index out of range"):
        _native.spectrum_brem_reduced(_N_ROWS, 1.0e3, case.rows)
    # A negative thread count is a ValueError, not a panic.
    with pytest.raises(ValueError, match="threads"):
        _native.spectrum_brem_spectrum_tile(
            case.rows,
            case.weight,
            0,
            _N_ROWS,
            case.E_grid,
            case.layer_mu,
            case.table,
            case.out_spectrum.copy(),
            threads=-1,
        )
