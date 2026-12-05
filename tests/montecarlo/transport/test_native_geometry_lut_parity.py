"""Same-machine bit parity for the Rust geometry/LUT/cutoff/kinematics kernels.

ADR-0024: each `pyrite._native` function must reproduce its Numba twin bit
for bit on the same machine. Floats go through `assert_same_bits`; integers
and booleans through `==`.
"""

import numpy as np
import pytest

from pyrite import _native
from pyrite.montecarlo.transport import _jit_cutoff_bound as cutoff
from pyrite.montecarlo.transport import core_geometry, kinematics, lut
from tests.helpers.native_parity import assert_same_bits


def _neighbors(x):
    """Each value and its immediate float64 neighbors."""
    return np.array([np.nextafter(x, -np.inf), x, np.nextafter(x, np.inf)], dtype=np.float64)


def _check_mutating(got, bound_in, want_ok):
    """Compare a native `(bound, ok)` result with the Numba twin's in-place fill."""
    got_bound, got_ok = got
    assert got_ok == want_ok
    assert_same_bits(got_bound, bound_in)


# ---- kinematics -------------------------------------------------------------


def test_beta_from_keV_scalar():
    rng = np.random.default_rng(4201)
    energies = np.concatenate(
        (
            [0.0, 0.1, 30.0, 300.0, 100_000.0, 510.99895],
            _neighbors(0.0),
            _neighbors(510.99895),
            10.0 ** rng.uniform(-3.0, 5.0, 512),
        )
    )
    for e in energies:
        assert_same_bits(
            _native.kinematics_beta_from_kev_scalar(e), kinematics.beta_from_keV_scalar(e)
        )


# ---- core geometry ----------------------------------------------------------


def _directions(rng, n):
    """Unit vectors, including ones near the poles (dx close to +/-1)."""
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    special = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.9, 0.0, 0.0],
            [np.nextafter(0.9, 0.0), 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    special /= np.linalg.norm(special, axis=1)[:, None]
    return np.concatenate((special, d))


def test_rotate_direction_scalar():
    rng = np.random.default_rng(4202)
    d = _directions(rng, 256)
    n = d.shape[0]
    cos_t = np.concatenate(
        (
            [-1.0, 1.0, 0.0, -0.9999999999999999],
            _neighbors(1.0),
            _neighbors(-1.0),
            rng.uniform(-1.0, 1.0, n - 10),
        )
    )
    phi = np.concatenate(([0.0, np.pi, -np.pi], rng.uniform(-4.0 * np.pi, 4.0 * np.pi, n - 3)))
    for i in range(n):
        got = _native.geometry_rotate_direction_scalar(d[i, 0], d[i, 1], d[i, 2], cos_t[i], phi[i])
        want = core_geometry._rotate_direction_scalar(d[i, 0], d[i, 1], d[i, 2], cos_t[i], phi[i])
        assert_same_bits(got, want)


def test_rotate_directions():
    rng = np.random.default_rng(4203)
    d = _directions(rng, 64)
    cos_t = np.concatenate(([-1.0, 1.0], rng.uniform(-1.0, 1.0, d.shape[0] - 2)))
    phi = rng.uniform(-np.pi, np.pi, d.shape[0])
    assert_same_bits(
        _native.geometry_rotate_directions(d, cos_t, phi),
        core_geometry._rotate_directions(d.copy(), cos_t, phi),
    )


def test_first_prism_exit_scalar():
    rng = np.random.default_rng(4204)
    z_min, z_max, width, height = -10.0, 25.0, 4.0, 6.0
    cases = [
        # Exits through every face.
        (0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, -1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, -1.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, -1.0),
        # Rays parallel to faces.
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 1.0, 0.0, 1.0),
        # Corner/edge ties: equal t on several faces, face order decides.
        (0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
        (0.0, 0.0, 0.0, -1.0, 1.0, -1.0),
        # Starting on a face: t == 0 is not strictly positive.
        (2.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        (-2.0, 0.0, 0.0, -1.0, 0.0, 0.0),
        # Point outside the prism, ray away / through.
        (10.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        (10.0, 0.0, 0.0, -1.0, 0.0, 0.0),
    ]
    for _ in range(256):
        cases.append(
            tuple(rng.uniform(-12.0, 30.0, 3).tolist()) + tuple(rng.normal(size=3).tolist())
        )
    for case in cases:
        got = _native.geometry_first_prism_exit_scalar(*case, z_min, z_max, width, height)
        want = core_geometry._first_prism_exit_scalar(*case, z_min, z_max, width, height)
        assert_same_bits(got[0], want[0])
        assert got[1] == want[1]


def test_searchsorted_right_scalar():
    rng = np.random.default_rng(4205)
    bounds = np.sort(rng.uniform(-5.0, 5.0, 64))
    bounds[10] = bounds[9]  # duplicate node
    queries = np.concatenate(
        (
            _neighbors(bounds[0]),
            _neighbors(bounds[-1]),
            _neighbors(bounds[9]),
            _neighbors(bounds[10]),
            [-np.inf, np.inf, 0.0],
            rng.uniform(-6.0, 6.0, 256),
        )
    )
    for x in queries:
        for n in (bounds.size, bounds.size - 1, 1):
            assert _native.geometry_searchsorted_right_scalar(bounds, x, n) == (
                core_geometry._searchsorted_right_scalar(bounds, x, n)
            )


def _surface_depth(x, spacing, depth, st, ct):
    u = np.mod(x, spacing)
    tan_tp = st / ct
    x_valley = depth * tan_tp
    return u / tan_tp if u <= x_valley else (spacing - u) * tan_tp


def _groove_specs():
    """Groove geometries as the cores build them (`groove.blazed_groove_spec`)."""
    specs = []
    for tp in (np.pi / 6.0, np.pi / 4.0, np.pi / 3.0, 0.2, 1.2):
        for lam in (100.0, 500.0, 2500.0):
            st, ct = np.sin(tp), np.cos(tp)
            specs.append(np.array([lam, lam * st * ct, st, ct]))
    return specs


def test_groove_reentry_scalar():
    rng = np.random.default_rng(4206)
    footprints = [
        np.array([80.0, 0.0, 10.0, 12.0]),
        np.array([80.0, 1.0, 10.0, 12.0]),
        np.array([80.0, 1.0, 0.5, 0.75]),
    ]
    for geom in _groove_specs():
        spacing, depth, st, ct = geom
        for _ in range(48):
            # Start on the sawtooth surface, head into the vacuum above it.
            sx = rng.uniform(-2.0 * spacing, 2.0 * spacing)
            sz = _surface_depth(sx, spacing, depth, st, ct)
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            if direction[2] < 0.05:
                direction[2] = abs(direction[2]) + 0.05
                direction /= np.linalg.norm(direction)
            sy = rng.uniform(-6.0, 6.0)
            for footprint in footprints:
                got = _native.geometry_groove_reentry_scalar(
                    sx, sy, sz, direction[0], direction[1], direction[2], geom, footprint
                )
                want = core_geometry._groove_reentry_scalar(
                    sx, sy, sz, direction[0], direction[1], direction[2], geom, footprint
                )
                assert_same_bits(got[0], want[0])
                assert got[1] == want[1]


# ---- lookup tables ----------------------------------------------------------


def test_lut_index_frac_scalar():
    rng = np.random.default_rng(4207)
    log_e_min = np.log(0.1)
    inv_dlog_e = 1024.0 / np.log(1.0e6)  # 1024 intervals per decade over 0.1..1e6 keV
    n_energy = 6145
    energies = np.concatenate(
        (
            [0.1, 1.0e5, 1.0e6, 0.05, 2.0e6],
            _neighbors(0.1),
            _neighbors(1.0e5),
            [0.1 * 10.0 ** (k / 1024.0) for k in (0, 1, 1023, 1024, 6143, 6144)],
            10.0 ** rng.uniform(-1.0, 6.0, 512),
        )
    )
    for e in energies:
        got = _native.lut_lut_index_frac_scalar(e, log_e_min, inv_dlog_e, n_energy)
        want = lut._lut_index_frac_scalar(e, log_e_min, inv_dlog_e, n_energy)
        assert got[0] == want[0]
        assert_same_bits(got[1], want[1])


def test_lut_lerp_tables():
    rng = np.random.default_rng(4208)
    table1 = rng.uniform(-9.0, -0.5, 257)
    table2 = rng.uniform(-9.0, -0.5, (5, 130))
    table3 = rng.uniform(-9.0, -0.5, (4, 6, 65))
    fracs = np.concatenate(
        ([0.0, 1.0, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)], rng.random(64))
    )
    for i in (0, 1, table1.size - 2):
        for f in fracs:
            assert_same_bits(_native.lut_lut_lerp_1d(table1, i, f), lut._lut_lerp_1d(table1, i, f))
    for row in range(table2.shape[0]):
        for i in (0, table2.shape[1] - 2):
            for f in fracs:
                assert_same_bits(
                    _native.lut_lut_lerp_2d(table2, row, i, f),
                    lut._lut_lerp_2d(table2, row, i, f),
                )
    for row in range(table3.shape[0]):
        for col in range(table3.shape[1]):
            for i in (0, table3.shape[2] - 2):
                for f in fracs:
                    assert_same_bits(
                        _native.lut_lut_lerp_3d(table3, row, col, i, f),
                        lut._lut_lerp_3d(table3, row, col, i, f),
                    )


# ---- cutoff bounds ----------------------------------------------------------


def test_cutoff_solve_idle():
    for lazy in (False, True):
        for bound, e, e_cut, step in (
            (2.0, 3.0, 1.0, 0.5),
            (2.0, 3.0, 1.0, 1.0),  # delta / bound == step: not strictly greater
            (2.0, 1.0, 3.0, 0.5),  # delta < 0
            (2.0, 3.0, 3.0, 0.5),  # delta == 0
            (0.5, 3.0, 1.0, 8.0),
        ):
            assert _native.cutoff_cutoff_solve_idle(lazy, bound, e, e_cut, step) == (
                cutoff.cutoff_solve_idle(lazy, bound, e, e_cut, step)
            )


def test_sbethe_cutoff_bound():
    rng = np.random.default_rng(4209)
    n_layers, n_nodes = 3, 40
    log_stopping = rng.uniform(-8.0, -0.2, (n_layers, n_nodes))
    counts = np.full(n_layers, n_nodes, dtype=np.int64)
    grid = np.arange(n_nodes * n_layers).reshape(n_layers, n_nodes)
    tables = [
        (True, counts, log_stopping),
        (False, counts, log_stopping),
        (True, np.array([0, n_nodes, n_nodes], dtype=np.int64), log_stopping),
        (True, counts, np.where(grid == 5, -700.0, log_stopping)),
        (True, counts, np.where(grid == 7, np.nan, log_stopping)),
        (True, counts, np.where(grid == 9, np.inf, log_stopping)),
    ]
    for enabled, counts_arg, table in tables:
        bound_in = np.zeros(n_layers)
        want_ok = cutoff.sbethe_cutoff_bound(bound_in, enabled, counts_arg, table)
        _check_mutating(
            _native.cutoff_sbethe_cutoff_bound(np.zeros(n_layers), enabled, counts_arg, table),
            bound_in,
            want_ok,
        )


def test_lut_cutoff_bound():
    rng = np.random.default_rng(4210)
    n_layers, n_energy = 4, 50
    lut_deds = -rng.uniform(0.1, 20.0, (n_layers, n_energy))
    bad_sign = lut_deds.copy()
    bad_sign[1, 3] = 0.0
    bad_nan = lut_deds.copy()
    bad_nan[2, 4] = np.nan
    bad_range = lut_deds.copy()
    bad_range[3, 5] = -1.0e9
    for table in (lut_deds, bad_sign, bad_nan, bad_range):
        bound_in = np.zeros(n_layers)
        want_ok = cutoff.lut_cutoff_bound(bound_in, table)
        _check_mutating(
            _native.cutoff_lut_cutoff_bound(np.zeros(n_layers), table), bound_in, want_ok
        )


def _plasma_pack(rng, n_layers, nodes_per_layer):
    """Pack a radiative moment table in the `_jit_moment_lookup` layout."""
    total = sum(nodes_per_layer)
    plasma = np.zeros(3 * n_layers + 5 * total)
    node = 0
    for layer in range(n_layers):
        count = nodes_per_layer[layer]
        plasma[n_layers + layer] = node
        plasma[2 * n_layers + layer] = count
        energies = np.sort(rng.uniform(50.0, 1.0e6, count))
        plasma[3 * n_layers + node : 3 * n_layers + node + count] = energies
        plasma[3 * n_layers + total + node : 3 * n_layers + total + node + count] = np.log(energies)
        for k in range(count):
            plasma[3 * n_layers + 2 * total + 3 * (node + k)] = rng.uniform(0.0, 5.0)
            plasma[3 * n_layers + 2 * total + 3 * (node + k) + 1] = rng.uniform(0.0, 1.0)
            plasma[3 * n_layers + 2 * total + 3 * (node + k) + 2] = rng.uniform(0.0, 1.0)
        node += count
    return plasma


def test_add_soft_moment_bound():
    rng = np.random.default_rng(4211)
    n_layers = 3
    nel = np.array([2, 1, 3], dtype=np.int64)
    plasma = _plasma_pack(rng, n_layers, [6, 4, 8])
    cutoff_kev = np.array([0.5, 0.4, 1.0, 0.45])
    total = (plasma.size - 3 * n_layers) // 5
    bad_value = plasma.copy()
    bad_value[3 * n_layers + 2 * total] = -1.0  # first value node of layer 0
    cases = [
        (True, plasma, cutoff_kev),
        (False, plasma, cutoff_kev),
        (True, plasma, np.array([0.00001])),  # coverage below the first node
        (True, bad_value, cutoff_kev),
    ]
    for ok, plasma_arg, cutoff_arg in cases:
        base = np.full(n_layers, 2.0)
        bound_in = base.copy()
        want_ok = cutoff.add_soft_moment_bound(ok, bound_in, nel, plasma_arg, cutoff_arg)
        _check_mutating(
            _native.cutoff_add_soft_moment_bound(ok, base.copy(), nel, plasma_arg, cutoff_arg),
            bound_in,
            want_ok,
        )


def test_widen_cutoff_bound():
    rng = np.random.default_rng(4212)
    bounds = [
        np.array([0.5, 2.0, 1.0e-8]),
        np.array([0.0, 2.0, 1.0]),  # nonpositive: refused
        np.array([np.nan, 2.0, 1.0]),  # nonfinite: refused
        rng.uniform(1e-6, 10.0, 8),
    ]
    for ok in (True, False):
        for bound in bounds:
            bound_in = bound.copy()
            want_ok = cutoff.widen_cutoff_bound(ok, bound_in)
            _check_mutating(_native.cutoff_widen_cutoff_bound(ok, bound.copy()), bound_in, want_ok)


def test_fortran_order_arguments_are_rejected():
    rng = np.random.default_rng(4213)
    d = rng.normal(size=(8, 3))
    with pytest.raises(ValueError, match="d.*C-contiguous"):
        _native.geometry_rotate_directions(np.asfortranarray(d), np.ones(8), np.zeros(8))
    table2 = rng.uniform(-9.0, -0.5, (5, 130))
    with pytest.raises(ValueError, match="table.*C-contiguous"):
        _native.lut_lut_lerp_2d(np.asfortranarray(table2), 0, 3, 0.5)
    table3 = rng.uniform(-9.0, -0.5, (4, 6, 65))
    with pytest.raises(ValueError, match="table.*C-contiguous"):
        _native.lut_lut_lerp_3d(np.asfortranarray(table3), 0, 0, 3, 0.5)
    log_stopping = rng.uniform(-8.0, -0.2, (3, 40))
    counts = np.full(3, 40, dtype=np.int64)
    with pytest.raises(ValueError, match="log_stopping.*C-contiguous"):
        _native.cutoff_sbethe_cutoff_bound(
            np.zeros(3), True, counts, np.asfortranarray(log_stopping)
        )
    lut_deds = -rng.uniform(0.1, 20.0, (4, 50))
    with pytest.raises(ValueError, match="lut_deds.*C-contiguous"):
        _native.cutoff_lut_cutoff_bound(np.zeros(4), np.asfortranarray(lut_deds))
