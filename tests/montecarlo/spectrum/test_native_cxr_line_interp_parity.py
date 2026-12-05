"""Same-machine bit parity for the fused CPU line bracket and table gather.

Compares the ``pyrite._native`` twins ``spectrum_line_bracket``,
``spectrum_interp_index``, ``spectrum_line_gather`` and
``spectrum_interp_gather1d`` with their NumPy references in
``montecarlo/spectrum/cxr/_batched.py`` (``_line_bracket``) and
``cxr/_kernels.py`` (``_interp_index``, ``_log_interp_fraction``,
``_interp_gather2d``, ``_interp_gather1d``, ``_interp_elemental_mu``,
``_interp_gather_cxr_tables``) bit for bit on fixed-seed random and
adversarial inputs: exact knot hits, values outside the grid at both ends,
NaN, signed zeros, ``grad2 == 0`` (and ``-0.0``/NaN), 1-D and 2-D pair
shapes, permuted and repeated ``gcol`` mappings, and multi-element
``log_mu`` tables -- at ``threads`` 1, 2 and 7.
"""

import numpy as np
import pytest

from pyrite import _native
from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.spectrum.cxr import _batched
from pyrite.montecarlo.spectrum.cxr._kernels import (
    _interp_gather1d,
    _interp_gather_cxr_tables,
    _interp_index,
    _log_interp_fraction,
)
from tests.helpers.native_parity import assert_same_bits

#: Thread counts the parallel kernels are checked at: 1 (inline, no pool),
#: 2 and 7 (an odd count catches chunk-boundary errors).
THREAD_COUNTS = (1, 2, 7)


@pytest.fixture(autouse=True)
def _numba_backend(monkeypatch):
    """Keep the NumPy reference at the dispatch points these tests compare.

    The expected values come from the NumPy fallback of ``_batched._line_bracket``
    and friends, so the kernel-backend selector must not swap them out first.
    """
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)


def _grid(rng, n=97):
    """An ascending tabulation-like grid with knots, a knot cluster and a tail."""
    grid = np.concatenate(
        (
            np.linspace(1.0e3, 8.0e3, n - 8),
            np.array([8.0e3, 8.0e3 + 1.0e-9, 8.049e3, 8.05e3]),
            np.geomspace(9.0e3, 1.2e5, 4),
        )
    )
    return np.unique(grid)


def _energies(rng, grid, n):
    """Resonance energies reaching every branch: exact knots, knot neighbors,
    outside both ends, NaN and signed zeros."""
    knots = rng.choice(grid, size=max(1, n // 4), replace=False)
    neighbors = np.concatenate((np.nextafter(knots, -np.inf), np.nextafter(knots, np.inf)))
    random = rng.uniform(grid[0] * 0.5, grid[-1] * 1.5, n - len(neighbors) - len(knots))
    out_of_range = np.array([grid[0] * 0.5, grid[-1] * 2.0, -1.0, 1.0e12])
    special = np.array([np.nan, 0.0, -0.0, np.inf, -np.inf])
    return np.concatenate((knots, neighbors, random, out_of_range, special))[:n]


def _pair_shapes(rng, grid):
    """1-D and 2-D ``(omega_res, delta, grad2, cxr_electron)`` input sets."""
    n = _energies(rng, grid, 53).size
    omega = _energies(rng, grid, n)
    delta = rng.uniform(-1.0e-4, 1.0e-4, n) * np.where(rng.random(n) < 0.1, np.nan, 1.0)
    sets = []
    # 1-D pair arrays, scalar-broadcast grad2/cxr.
    sets.append((omega, delta, np.array([0.0]), np.array([True])))
    # 1-D pair arrays, elementwise grad2/cxr.
    sets.append((omega, delta, rng.uniform(0.0, 0.5, n), rng.random(n) < 0.8))
    # 2-D (nb, N_g) pair arrays, per-row broadcast grad2/cxr (production shape).
    nb, n_g = 5, 11
    omega2 = _energies(rng, grid, nb * n_g).reshape(nb, n_g)
    delta2 = rng.uniform(-1.0e-4, 1.0e-4, (nb, n_g))
    grad2 = (rng.uniform(0.0, 0.5, nb) ** 2)[:, None]
    grad2[2, 0] = 0.0
    grad2[4, 0] = np.nan
    cxr = (rng.random(nb) < 0.7)[:, None]
    sets.append((omega2, delta2, grad2, cxr))
    # 2-D with elementwise grad2/cxr and a -0.0 grad2 entry.
    grad2_full = rng.uniform(0.0, 0.5, (nb, n_g))
    grad2_full[1, 3] = -0.0
    cxr_full = rng.random((nb, n_g)) < 0.8
    sets.append((omega2, delta2, grad2_full, cxr_full))
    return sets


def _assert_bracket_same_bits(got, want):
    """Compare the eight bracket outputs: floats bit for bit, idx/bools exact."""
    names = ("k_mag", "E_res", "keep", "idx", "frac", "log_frac", "below", "above")
    assert len(got) == len(want) == len(names)
    for name, g, w in zip(names, got, want, strict=True):
        assert g.shape == w.shape and g.dtype == w.dtype, name
        if g.dtype == np.bool_ or g.dtype.kind in "iu":
            assert np.array_equal(g, w), name
        else:
            assert_same_bits(g, w)


def test_line_bracket_parity():
    rng = np.random.default_rng(701)
    grid = _grid(rng)
    lo_keep, hi_keep = grid[0] * 0.9, grid[-1] * 1.1
    for omega, delta, grad2, cxr in _pair_shapes(rng, grid):
        # The production hbarc: `_line_bracket` fixes it to HBARC_EV_ANG.
        want = _batched._line_bracket(omega, delta, grad2, cxr, grid, lo_keep, hi_keep)
        for threads in THREAD_COUNTS:
            got = _native.spectrum_line_bracket(
                omega,
                delta,
                grad2,
                cxr,
                grid,
                HBARC_EV_ANG,
                lo_keep,
                hi_keep,
                threads=threads,
            )
            _assert_bracket_same_bits(got, want)


def test_interp_index_parity():
    rng = np.random.default_rng(702)
    grid = _grid(rng)
    for x in (_energies(rng, grid, 61), _energies(rng, grid, 4 * 9).reshape(4, 9)):
        want = _interp_index(x, grid)
        for threads in THREAD_COUNTS:
            got = _native.spectrum_interp_index(x, grid, threads=threads)
            assert got[0].dtype == want[0].dtype == np.intp
            assert np.array_equal(got[0], want[0])
            assert_same_bits(got[1], want[1])
            assert np.array_equal(got[2], want[2])
            assert np.array_equal(got[3], want[3])


def _mesh_queries(rng, grid, n_random):
    """Every node, its float neighbours, the midpoints, log-uniform draws
    across and beyond the mesh, and the special values, shuffled."""
    x = np.concatenate(
        (
            grid,
            np.nextafter(grid, -np.inf),
            np.nextafter(grid, np.inf),
            0.5 * (grid[:-1] + grid[1:]),
            np.exp(rng.uniform(np.log(0.5 * grid[0]), np.log(2.0 * grid[-1]), n_random)),
            [np.nan, 0.0, -0.0, np.inf, -np.inf, -1.0, 1.0e300],
        )
    )
    rng.shuffle(x)
    return x


def test_searches_on_the_line_table_mesh_match_numpy():
    """The production mesh: 1 eV windows around absorption edges and 0.1 %
    geometric spacing elsewhere. The native bracket, line bracket and
    in-medium root search it through an exact bucket index, which must give
    NumPy's ``searchsorted`` index for every query."""
    from pyrite.montecarlo.spectrum.cxr._kernels import (
        _RESONANCE_ROOT_RTOL,
        _in_medium_kinematics,
    )
    from pyrite.montecarlo.spectrum.cxr._tabulation_mesh import _line_mesh

    rng = np.random.default_rng(706)
    grid = _line_mesh(1.0e3, 1.2e5, [2472.0, 20000.0, 24000.0, 60000.0])
    assert grid.size > 8000
    x = _mesh_queries(rng, grid, 100_000)
    want = _interp_index(x, grid)
    for threads in (1, 4):
        got = _native.spectrum_interp_index(x, grid, threads=threads)
        assert np.array_equal(got[0], want[0])
        assert_same_bits(got[1], want[1])
        assert np.array_equal(got[2], want[2])
        assert np.array_equal(got[3], want[3])

    omega = x / HBARC_EV_ANG
    delta = rng.uniform(-1.0e-4, 1.0e-4, x.size)
    grad2, cxr = np.array([0.0]), np.array([True])
    lo_keep, hi_keep = grid[0] * 0.9, grid[-1] * 1.1
    want = _batched._line_bracket(omega, delta, grad2, cxr, grid, lo_keep, hi_keep)
    got = _native.spectrum_line_bracket(
        omega, delta, grad2, cxr, grid, HBARC_EV_ANG, lo_keep, hi_keep, threads=4
    )
    _assert_bracket_same_bits(got, want)

    # The in-medium root: resonances spread over the whole mesh.
    nb, n_g = 64, 97
    denom_vac = rng.uniform(0.8, 1.2, (nb, n_g))
    e_target = np.exp(rng.uniform(np.log(grid[0]), np.log(grid[-1]), (nb, n_g)))
    v_dot_g = e_target * denom_vac / HBARC_EV_ANG
    v_dot_grad = rng.uniform(-0.5, 0.5, (nb, 1))
    grad2 = rng.uniform(0.0, 0.4, (nb, 1))
    delta_tab = 1.0e-5 * (grid / 1.0e4) ** -2
    want = _in_medium_kinematics(denom_vac, v_dot_g, delta_tab, grid, v_dot_grad, grad2)
    for threads in (1, 4):
        got = _native.spectrum_host_in_medium_kinematics(
            denom_vac,
            v_dot_g,
            v_dot_grad,
            grad2,
            delta_tab,
            grid,
            HBARC_EV_ANG,
            _RESONANCE_ROOT_RTOL,
            threads=threads,
        )
        assert len(got) == len(want) == 2
        for g, w in zip(got, want, strict=True):
            assert_same_bits(g, w)


def _log_frac_of(x, grid, idx):
    return _log_interp_fraction(x, grid, idx)


def _gather_inputs(rng, grid, shape, n_rows, n_mu, gcol_kind):
    """Bracket + tables the way the batched route builds them."""
    x = _energies(rng, grid, int(np.prod(shape))).reshape(shape)
    idx, frac, below, above = _interp_index(x, grid)
    log_frac = _log_frac_of(x, grid, idx)
    n_tab = grid.size
    tables = tuple(rng.normal(0.0, 1.0, (n_rows, n_tab)) for _ in range(4))
    log_mu = rng.normal(-8.0, 2.0, (n_mu, n_tab))
    n_g = shape[-1]
    if gcol_kind == "identity":
        table_row = np.arange(n_g, dtype=np.int32)
    elif gcol_kind == "permuted":
        table_row = rng.permutation(n_g).astype(np.int32)
    else:  # repeated rows
        table_row = rng.integers(0, n_rows, n_g).astype(np.int32)
    return (idx, frac, log_frac, below, above), tables, log_mu, table_row


def test_line_gather_parity():
    rng = np.random.default_rng(703)
    grid = _grid(rng)
    for shape, n_rows, n_mu, gcol_kind in (
        ((6, 8), 8, 2, "identity"),
        ((6, 8), 8, 1, "permuted"),
        ((6, 8), 4, 4, "repeated"),
        ((23,), 23, 3, "permuted"),
        ((1, 17), 17, 2, "repeated"),
    ):
        bracket, tables, log_mu, table_row = _gather_inputs(
            rng, grid, shape, n_rows, n_mu, gcol_kind
        )
        idx, frac, log_frac, below, above = bracket
        want = _interp_gather_cxr_tables(
            idx, frac, log_frac, below, above, *tables, log_mu, table_row
        )
        for threads in THREAD_COUNTS:
            got = _native.spectrum_line_gather(
                idx, frac, log_frac, below, above, *tables, log_mu, table_row, threads=threads
            )
            assert len(got) == len(want) == 5
            for g, w in zip(got, want, strict=True):
                assert g.shape == w.shape and g.dtype == w.dtype == np.float64
                assert_same_bits(g, w)


def test_interp_gather1d_parity():
    rng = np.random.default_rng(704)
    grid = _grid(rng)
    f = rng.normal(1.0e-6, 1.0e-7, grid.size)
    for x in (_energies(rng, grid, 41), _energies(rng, grid, 3 * 7).reshape(3, 7)):
        idx, frac, below, above = _interp_index(x, grid)
        want = _interp_gather1d(idx, frac, below, above, f)
        for threads in THREAD_COUNTS:
            got = _native.spectrum_interp_gather1d(idx, frac, below, above, f, threads=threads)
            assert got.shape == want.shape and got.dtype == want.dtype == np.float64
            assert_same_bits(got, want)


def test_bindings_reject_bad_inputs():
    rng = np.random.default_rng(705)
    grid = _grid(rng)
    x = _energies(rng, grid, 12)
    omega = x.copy()
    delta = rng.uniform(-1.0e-4, 1.0e-4, 12)
    grad2 = np.zeros((1, 1))
    cxr = np.ones((1, 1), dtype=np.bool_)
    # Non-contiguous pair input.
    strided = np.arange(24.0)[::2]
    with pytest.raises(ValueError, match="omega_res"):
        _native.spectrum_line_bracket(strided, delta, grad2, cxr, grid, 1.0, 0.0, 2.0e3)
    # float32 pair input keeps the NumPy reference (ValueError here).
    with pytest.raises(ValueError, match="delta"):
        _native.spectrum_line_bracket(
            omega, delta.astype(np.float32), grad2, cxr, grid, 1.0, 0.0, 2.0e3
        )
    # A one-node grid is rejected, not panicked on.
    with pytest.raises(ValueError, match="grid"):
        _native.spectrum_interp_index(x, np.array([1.0]))
    # table_row naming a row outside the tables.
    idx, frac, below, above = _interp_index(x, grid)
    log_frac = _log_frac_of(x, grid, idx)
    tabs = tuple(rng.normal(size=(2, grid.size)) for _ in range(4))
    log_mu = rng.normal(-8.0, 2.0, (2, grid.size))
    bad_row = np.full(x.shape[-1], 5, dtype=np.int32)
    with pytest.raises(ValueError, match="table_row"):
        _native.spectrum_line_gather(idx, frac, log_frac, below, above, *tabs, log_mu, bad_row)
    # An out-of-range bracket index.
    with pytest.raises(ValueError, match="index"):
        _native.spectrum_interp_gather1d(
            np.full(x.shape, grid.size + 3, dtype=np.intp), frac, below, above, grid
        )
    # A negative thread count is a ValueError, not a panic.
    with pytest.raises(ValueError, match="threads"):
        _native.spectrum_interp_index(x, grid, threads=-1)
    # A 3-D pair array is not one of the supported shapes.
    with pytest.raises(ValueError, match="omega_res"):
        _native.spectrum_line_bracket(
            np.zeros((2, 2, 2)), np.zeros((2, 2, 2)), grad2, cxr, grid, 1.0, 0.0, 2.0e3
        )
