"""Bit-exact parity of the Rust radiative kernels with their Numba twins.

ADR-0024, P0 spike. On one machine ``pyrite._native`` must reproduce the Numba
kernels of ``dielectric_radiative.py``, ``_jit_radiative.py``,
``_jit_moment_lookup.py`` and ``radiative_moments.py`` bit for bit. The corpus
uses synthetic BremsLib tables (no downloaded data) and reaches every branch:
dielectric suppression on and off, energies at and beside incident nodes and
cutoffs (``np.nextafter``), every layer, zero-width cells, the table and exact
moment-lookup paths, and the hard-photon sampler's bisection.
"""

import threading

import numpy as np
import pytest

from pyrite import _native
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from pyrite.montecarlo.transport._jit_moment_lookup import (
    exact_moments,
    table_moments,
    transport_layer_moments,
)
from pyrite.montecarlo.transport._jit_radiative import (
    _incident_row,
    _linear_cell,
    _photon_nodes,
    _sample_hard_photon,
    _scaled_sdcs_at,
    radiative_layer_moments_scalar,
    radiative_moments_scalar,
    sample_hard_photon_energy_scalar,
)
from pyrite.montecarlo.transport.dielectric_radiative import (
    dielectric_cell_moments,
    dielectric_scale_eV,
)
from pyrite.montecarlo.transport.radiative_moments import (
    _exact_layer,
    interpolate_moments,
)
from tests.helpers.bremslib import synthetic_bremslib_arrays
from tests.helpers.native_parity import assert_same_bits


def _table(t1_MeV, z):
    return prepare_bremslib_table(
        synthetic_bremslib_arrays(t1_MeV=np.asarray(t1_MeV, dtype=float)),
        atomic_number=z,
        key=f"synthetic/{z}",
        digest="0" * 64,
    )


# Two layers of two elements each, with different incident grids so the packed
# padding (n_incident < max_incident) is exercised.
LAYERS = [
    [
        _table([1.0e-2, 2.0e-2, 5.0e-2, 1.0e-1, 2.0e-1], 6),
        _table([2.0e-2, 1.0e-1, 0.5, 2.0], 14),
    ],
    [
        _table([5.0e-2, 2.0e-1, 1.0], 74),
        _table([1.0e-2, 5.0e-2, 2.0e-1, 1.0, 3.0], 8),
    ],
]


def _packed():
    n_layers = len(LAYERS)
    max_elements = max(len(layer) for layer in LAYERS)
    max_incident = max(t.incident_energy_keV.size for layer in LAYERS for t in layer)
    n_reduced = LAYERS[0][0].nominal_reduced_energy.size
    nel = np.array([len(layer) for layer in LAYERS], dtype=np.int32)
    nt = np.zeros((n_layers, max_elements), dtype=np.int32)
    z = np.zeros((n_layers, max_elements), dtype=np.int32)
    density = np.zeros((n_layers, max_elements), dtype=float)
    incident = np.zeros((n_layers, max_elements, max_incident), dtype=float)
    nominal = np.zeros((n_layers, max_elements, n_reduced), dtype=float)
    top = np.zeros_like(incident)
    chi = np.zeros((n_layers, max_elements, max_incident, n_reduced), dtype=float)
    for layer_index, layer in enumerate(LAYERS):
        for element_index, table in enumerate(layer):
            count = table.incident_energy_keV.size
            nt[layer_index, element_index] = count
            z[layer_index, element_index] = table.atomic_number
            density[layer_index, element_index] = 0.05e24 * (layer_index + 1) * (element_index + 1)
            incident[layer_index, element_index, :count] = table.incident_energy_keV
            nominal[layer_index, element_index] = table.nominal_reduced_energy
            top[layer_index, element_index, :count] = table.top_reduced_energy
            chi[layer_index, element_index, :count] = table.scaled_sdcs_mb
    plasma = np.array([0.0, 31.05])
    return (nel, nt, z, density, incident, nominal, top, chi, plasma)


PACKED = _packed()
NEL, NT, Z, DENSITY, INCIDENT, NOMINAL, TOP, CHI, PLASMA = PACKED
N_LAYERS = NEL.size
MAX_ELEMENTS = NT.shape[1]


def _element_args(layer_index, element_index):
    table = LAYERS[layer_index][element_index]
    return (
        table.incident_energy_keV,
        table.nominal_reduced_energy,
        table.top_reduced_energy,
        table.scaled_sdcs_mb,
        float(table.atomic_number),
    )


def _query_energies():
    """Every incident node, both 1-ulp neighbours, a log sweep and the ends."""
    nodes = np.concatenate([t.incident_energy_keV * 1e3 for layer in LAYERS for t in layer])
    edges = np.concatenate([nodes, np.nextafter(nodes, -np.inf), np.nextafter(nodes, np.inf)])
    sweep = np.geomspace(5.0e3, 4.0e5, 25)
    return np.unique(np.concatenate([sweep, edges, [1.0e3, 1.0e6]]))


ENERGIES_EV = _query_energies()
CUTOFFS_EV = [100.0, 1.0e3, 2.5e3, 3.0e4]
PLASMAS_EV = [0.0, 31.05]


def test_dielectric_scale_eV_matches():
    for plasma in (0.0, 31.05, 80.0):
        for energy in (1.0e3, 510_998.95, 30.0e6, 100.0e6):
            assert_same_bits(
                _native.radiative_dielectric_scale_ev(energy, plasma),
                dielectric_scale_eV(energy, plasma),
            )


def test_dielectric_cell_moments_matches():
    rng = np.random.default_rng(12)
    cases = [
        (0.0, 100.0, 5.0, 1.5, 0.0),  # vacuum, infrared cell
        (0.0, 100.0, 5.0, 1.5, 31.05),  # Taylor branch (v < 0.1)
        (2.0, 5.0, 3.0, 1.0, 0.0),
        (2.0, 5.0, 3.0, 1.0, 1.0e7),  # analytic branch
        (3.0, 3.0, 1.0, 2.0, 10.0),  # zero-width cell
        (4.0, 3.0, 1.0, 2.0, 0.0),  # reversed cell
        (1.0e-3, 0.09, 2.0, 2.5, 1.0),  # Taylor branch, u > 0
    ]
    for _ in range(200):
        left, right = sorted(rng.uniform(0.0, 1.0e6, 2))
        cases.append(
            (
                left,
                right,
                float(rng.uniform(0.1, 10.0)),
                float(rng.uniform(0.1, 10.0)),
                float(rng.choice([0.0, 31.05, 1.0e3, 1.0e7, 1.0e9])),
            )
        )
    for left, right, chi_left, chi_right, scale in cases:
        assert_same_bits(
            _native.radiative_dielectric_cell_moments(left, right, chi_left, chi_right, scale),
            dielectric_cell_moments(left, right, chi_left, chi_right, scale),
        )


def test_incident_row_matches():
    for layer in range(N_LAYERS):
        for element in range(NEL[layer]):
            incident_keV = INCIDENT[layer, element, : NT[layer, element]]
            for energy in ENERGIES_EV:
                row, fraction = _incident_row(incident_keV, energy)
                got_row, got_fraction = _native.radiative_incident_row(incident_keV, energy)
                assert got_row == int(row)
                assert_same_bits(got_fraction, fraction)


def test_scaled_sdcs_at_matches():
    for layer in range(N_LAYERS):
        for element in range(NEL[layer]):
            count = int(NT[layer, element])
            nominal = NOMINAL[layer, element]
            top = TOP[layer, element, :count]
            sdcs = CHI[layer, element, :count]
            reduced_values = np.concatenate(
                [
                    nominal,
                    np.nextafter(nominal, np.inf),
                    top,
                    [float(top.max()) * 1.5],
                    [0.0, 0.5, np.nextafter(1.0, 0.0), 1.0],
                ]
            )
            for row in range(count - 1):
                for fraction in (0.0, 0.37, 1.0):
                    for reduced in reduced_values:
                        assert_same_bits(
                            _native.radiative_scaled_sdcs_at(
                                reduced, row, fraction, nominal, top, sdcs
                            ),
                            _scaled_sdcs_at(reduced, row, fraction, nominal, top, sdcs),
                        )


def test_photon_nodes_matches():
    for layer in range(N_LAYERS):
        for element in range(NEL[layer]):
            count = int(NT[layer, element])
            nominal = NOMINAL[layer, element]
            top = TOP[layer, element, :count]
            for row in range(count - 1):
                for energy in (2.0e4, 6.0e4, 2.0e5):
                    cutoffs = list(CUTOFFS_EV) + [
                        energy,
                        float(nominal[3]) * energy,  # node-valued cutoff: restored exactly
                        float(top[row]) * energy,
                        np.nextafter(energy, 0.0),
                    ]
                    for cutoff in cutoffs:
                        assert_same_bits(
                            _native.radiative_photon_nodes(energy, cutoff, row, nominal, top),
                            _photon_nodes(energy, cutoff, row, nominal, top),
                        )


def test_linear_cell_matches():
    rng = np.random.default_rng(31)
    cases = [(3.0, 3.0, 1.0, 2.0), (5.0, 2.0, 1.0, 2.0)]
    for _ in range(100):
        left, right = sorted(rng.uniform(1.0e-6, 1.0e6, 2))
        cases.append((left, right, float(rng.uniform(0.1, 10.0)), float(rng.uniform(0.1, 10.0))))
    for left, right, chi_left, chi_right in cases:
        assert_same_bits(
            _native.radiative_linear_cell(left, right, chi_left, chi_right),
            _linear_cell(left, right, chi_left, chi_right),
        )


def test_radiative_moments_scalar_matches():
    for layer in range(N_LAYERS):
        for element in range(NEL[layer]):
            args = _element_args(layer, element)
            for energy in ENERGIES_EV:
                for cutoff in CUTOFFS_EV + [energy, np.nextafter(energy, 0.0)]:
                    for plasma in PLASMAS_EV:
                        assert_same_bits(
                            _native.radiative_radiative_moments_scalar(
                                *args, energy, cutoff, plasma
                            ),
                            radiative_moments_scalar(*args, energy, cutoff, plasma),
                        )


def test_sample_hard_photon_energy_scalar_matches():
    uniforms = [0.0, 1.0e-4, 0.25, 0.5, 0.9, np.nextafter(1.0, 0.0)]
    for layer in range(N_LAYERS):
        for element in range(NEL[layer]):
            args = _element_args(layer, element)
            for energy in (2.0e4, 6.0e4, 2.0e5):
                for cutoff in [c for c in CUTOFFS_EV if c < energy] + [0.5 * energy]:
                    for plasma in PLASMAS_EV:
                        for uniform in uniforms:
                            assert_same_bits(
                                _native.radiative_sample_hard_photon_energy_scalar(
                                    *args, energy, cutoff, uniform, plasma
                                ),
                                sample_hard_photon_energy_scalar(
                                    *args, energy, cutoff, uniform, plasma
                                ),
                            )


def test_sample_hard_photon_energy_scalar_raises_without_hard_photons():
    args = _element_args(0, 0)
    energy, cutoff = 6.0e4, 6.0e4  # cutoff == energy: the hard rate vanishes
    with pytest.raises(ValueError, match="partition has no hard photons"):
        sample_hard_photon_energy_scalar(*args, energy, cutoff, 0.5)
    with pytest.raises(ValueError, match="partition has no hard photons"):
        _native.radiative_sample_hard_photon_energy_scalar(*args, energy, cutoff, 0.5)


def test_radiative_layer_moments_scalar_matches():
    for layer in range(N_LAYERS):
        for energy in (1.2e4, 6.0e4, 2.0e5):
            for cutoff in CUTOFFS_EV:
                for plasma_arg in (None, PLASMA):
                    rates = np.full(MAX_ELEMENTS, np.nan)
                    expected_rates = np.full(MAX_ELEMENTS, np.nan)
                    got = _native.radiative_radiative_layer_moments_scalar(
                        NEL,
                        NT,
                        Z,
                        DENSITY,
                        INCIDENT,
                        NOMINAL,
                        TOP,
                        CHI,
                        layer,
                        energy,
                        cutoff,
                        rates,
                        plasma_arg,
                    )
                    want = radiative_layer_moments_scalar(
                        NEL,
                        NT,
                        Z,
                        DENSITY,
                        INCIDENT,
                        NOMINAL,
                        TOP,
                        CHI,
                        layer,
                        energy,
                        cutoff,
                        expected_rates,
                        plasma_arg,
                    )
                    assert_same_bits(got, want)
                    assert_same_bits(rates, expected_rates)


def test_sample_hard_photon_matches():
    for layer in range(N_LAYERS):
        rates = np.zeros(MAX_ELEMENTS)
        radiative_layer_moments_scalar(
            NEL,
            NT,
            Z,
            DENSITY,
            INCIDENT,
            NOMINAL,
            TOP,
            CHI,
            layer,
            6.0e4,
            2.5e3,
            rates,
            PLASMA,
        )
        total = float(rates[: NEL[layer]].sum())
        targets = [total * f for f in (1.0e-6, 0.2, 0.5, 0.8, 0.999999)]
        # A target between the two elements' cumulative rates picks element 0.
        targets.append(0.5 * float(rates[0]))
        for target in targets:
            for u_k in (0.0, 0.3, 0.5, 0.77, np.nextafter(1.0, 0.0)):
                photon_eV, z = _sample_hard_photon(
                    target,
                    u_k,
                    layer,
                    NEL,
                    NT,
                    Z,
                    INCIDENT,
                    NOMINAL,
                    TOP,
                    CHI,
                    6.0e4,
                    2.5e3,
                    rates,
                    PLASMA,
                )
                got_eV, got_z = _native.radiative_sample_hard_photon(
                    target,
                    u_k,
                    layer,
                    NEL,
                    NT,
                    Z,
                    INCIDENT,
                    NOMINAL,
                    TOP,
                    CHI,
                    6.0e4,
                    2.5e3,
                    rates,
                    PLASMA,
                )
                assert_same_bits(got_eV, photon_eV)
                assert got_z == int(z)


def _table_mode_plasma():
    """The packed moment buffer of `pack_transport_moments`, built by hand."""
    grids = [np.geomspace(1.0e3, 3.0e5, 40), np.geomspace(2.0e3, 3.0e5, 33)]
    rng = np.random.default_rng(7)
    moments = [rng.uniform(1.0e-30, 1.0e-20, (grid.size, 3)) for grid in grids]
    counts = np.array([grid.size for grid in grids], dtype=np.int64)
    starts = np.r_[0, np.cumsum(counts[:-1])]
    packed = np.ascontiguousarray(
        np.r_[
            PLASMA,
            starts,
            counts,
            *grids,
            *[np.log(grid) for grid in grids],
            *[moment.ravel() for moment in moments],
        ]
    )
    return packed, grids


TABLE_PLASMA, TABLE_GRIDS = _table_mode_plasma()


def _table_queries(layer):
    grid = TABLE_GRIDS[layer]
    nodes = np.concatenate([grid, np.nextafter(grid, -np.inf), np.nextafter(grid, np.inf)])
    nodes = nodes[(nodes >= grid[0]) & (nodes <= grid[-1])]
    return np.concatenate([np.geomspace(grid[0], grid[-1], 51), nodes])


def test_table_moments_matches():
    for layer in range(N_LAYERS):
        for energy in _table_queries(layer):
            assert_same_bits(
                _native.radiative_table_moments(TABLE_PLASMA, N_LAYERS, layer, energy),
                table_moments(TABLE_PLASMA, N_LAYERS, layer, energy),
            )


def test_table_moments_rejects_out_of_coverage_queries():
    for bad in (np.nextafter(TABLE_GRIDS[1][0], -np.inf), np.inf, np.nan, -1.0):
        with pytest.raises(ValueError, match="outside prepared energy coverage"):
            table_moments(TABLE_PLASMA, N_LAYERS, 1, bad)
        with pytest.raises(ValueError, match="outside prepared energy coverage"):
            _native.radiative_table_moments(TABLE_PLASMA, N_LAYERS, 1, bad)


def test_transport_layer_moments_matches_in_both_modes():
    keys = np.arange(3, dtype=np.uint64)
    cutoff = 2.5e3
    for layer in range(N_LAYERS):
        for energy in (1.2e4, 6.0e4, 2.0e5):
            # Exact mode: per-layer plasma vector.
            rates = np.full(MAX_ELEMENTS, np.nan)
            expected_rates = np.full(MAX_ELEMENTS, np.nan)
            assert_same_bits(
                _native.radiative_transport_layer_moments(
                    NEL,
                    NT,
                    Z,
                    DENSITY,
                    INCIDENT,
                    NOMINAL,
                    TOP,
                    CHI,
                    layer,
                    energy,
                    cutoff,
                    rates,
                    PLASMA,
                ),
                transport_layer_moments(
                    NEL,
                    NT,
                    Z,
                    DENSITY,
                    INCIDENT,
                    NOMINAL,
                    TOP,
                    CHI,
                    layer,
                    energy,
                    cutoff,
                    expected_rates,
                    PLASMA,
                ),
            )
            assert_same_bits(rates, expected_rates)
            # Table mode: packed moment buffer.
            rates = np.full(MAX_ELEMENTS, np.nan)
            expected_rates = np.full(MAX_ELEMENTS, np.nan)
            assert_same_bits(
                _native.radiative_transport_layer_moments(
                    NEL,
                    NT,
                    Z,
                    DENSITY,
                    INCIDENT,
                    NOMINAL,
                    TOP,
                    CHI,
                    layer,
                    energy,
                    cutoff,
                    rates,
                    TABLE_PLASMA,
                ),
                transport_layer_moments(
                    NEL,
                    NT,
                    Z,
                    DENSITY,
                    INCIDENT,
                    NOMINAL,
                    TOP,
                    CHI,
                    layer,
                    energy,
                    cutoff,
                    expected_rates,
                    TABLE_PLASMA,
                ),
            )
            assert_same_bits(rates, expected_rates)
            # exact_moments on the transport tuple, both modes.
            radiative_args = (keys, cutoff, NEL, NT, Z, DENSITY, INCIDENT, NOMINAL, TOP, CHI)
            for plasma in (PLASMA, TABLE_PLASMA):
                rates = np.full(MAX_ELEMENTS, np.nan)
                expected_rates = np.full(MAX_ELEMENTS, np.nan)
                assert_same_bits(
                    _native.radiative_exact_moments(
                        keys,
                        cutoff,
                        NEL,
                        NT,
                        Z,
                        DENSITY,
                        INCIDENT,
                        NOMINAL,
                        TOP,
                        CHI,
                        plasma,
                        layer,
                        energy,
                        rates,
                    ),
                    exact_moments((*radiative_args, plasma), layer, energy, expected_rates),
                )
                assert_same_bits(rates, expected_rates)


def _moment_tables():
    grids = [np.geomspace(1.0e3, 3.0e5, 60), np.geomspace(2.0e3, 3.0e5, 45)]
    rng = np.random.default_rng(19)
    moments = [rng.uniform(1.0e-30, 1.0e-20, (grid.size, 3)) for grid in grids]
    return grids, [np.log(grid) for grid in grids], moments


def test_interpolate_moments_matches():
    grids, logs, moments = _moment_tables()
    for layer in range(N_LAYERS):
        energy, log_energy, moment = grids[layer], logs[layer], moments[layer]
        nodes = np.concatenate(
            [energy, np.nextafter(energy, -np.inf), np.nextafter(energy, np.inf)]
        )
        nodes = nodes[(nodes >= energy[0]) & (nodes <= energy[-1])]
        queries = np.unique(np.concatenate([nodes, np.geomspace(energy[0], energy[-1], 97)]))
        for query in queries:
            assert_same_bits(
                _native.radiative_interpolate_moments(energy, log_energy, moment, query),
                interpolate_moments(energy, log_energy, moment, query),
            )


def test_interpolate_moments_rejects_out_of_coverage_queries():
    grids, logs, moments = _moment_tables()
    energy, log_energy, moment = grids[0], logs[0], moments[0]
    for bad in (np.nextafter(energy[0], -np.inf), energy[-1] * 1.5, np.nan, np.inf):
        with pytest.raises(ValueError, match="outside prepared coverage"):
            interpolate_moments(energy, log_energy, moment, bad)
        with pytest.raises(ValueError, match="outside prepared coverage"):
            _native.radiative_interpolate_moments(energy, log_energy, moment, bad)


def test_exact_layer_matches():
    energies = np.concatenate(
        [
            np.geomspace(1.0e4, 2.5e5, 9),
            np.array([2.5e4, 6.0e4, np.nextafter(6.0e4, 0.0)]),
            np.array(CUTOFFS_EV) * 10.0,
        ]
    )
    for layer in range(N_LAYERS):
        for cutoff in (2.5e3, 3.0e4):
            for uncut in (False, True):
                assert_same_bits(
                    _native.radiative_exact_layer(
                        NEL,
                        NT,
                        Z,
                        DENSITY,
                        INCIDENT,
                        NOMINAL,
                        TOP,
                        CHI,
                        PLASMA,
                        layer,
                        energies,
                        cutoff,
                        uncut,
                    ),
                    _exact_layer(PACKED, layer, energies, cutoff, uncut),
                )


# ---- review findings: contiguity, GIL-detached borrows, packed layout, NaN ----


def test_fortran_order_arguments_are_rejected():
    # `as_slice` alone would accept the F-order table and read its columns as
    # rows; every multi-dimensional argument must be C-contiguous.
    nominal = np.array([1.0, 2.0])
    top = np.array([1.0, 2.0])
    sdcs = np.asfortranarray(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    with pytest.raises(ValueError, match="scaled_sdcs.*C-contiguous"):
        _native.radiative_scaled_sdcs_at(1.0, 0, 0.5, nominal, top, sdcs)
    with pytest.raises(ValueError, match="nt.*C-contiguous"):
        _native.radiative_radiative_layer_moments_scalar(
            NEL,
            np.asfortranarray(NT),
            Z,
            DENSITY,
            INCIDENT,
            NOMINAL,
            TOP,
            CHI,
            0,
            6.0e4,
            2.5e3,
            np.full(MAX_ELEMENTS, np.nan),
        )
    with pytest.raises(ValueError, match="chi.*C-contiguous"):
        _native.radiative_exact_layer(
            NEL,
            NT,
            Z,
            DENSITY,
            INCIDENT,
            NOMINAL,
            TOP,
            np.asfortranarray(CHI),
            PLASMA,
            0,
            np.array([6.0e4]),
            2.5e3,
        )
    with pytest.raises(ValueError, match="moments.*C-contiguous"):
        _native.radiative_interpolate_moments(
            np.array([1.0e3, 1.0e4]),
            np.log([1.0e3, 1.0e4]),
            np.asfortranarray(np.ones((2, 3))),
            5.0e3,
        )


def test_detached_kernels_copy_inputs_before_releasing_the_gil():
    # While the GIL is released another thread can rewrite a Python-owned
    # buffer; the binding must have copied it first, so every result is
    # bit-exactly the exact-layer result of one of the two whole states.
    # The writer flips a private copy of the small density table: NumPy
    # releases the GIL while copying arrays above 500 elements, so a flip of
    # a large table would itself be torn and the test would be flaky.
    energies = np.geomspace(1.0e4, 2.5e5, 48)
    density = DENSITY.copy()
    density_a = DENSITY.copy()
    density_b = DENSITY * 3.0
    assert density.size < 500
    head, tail = (NEL, NT, Z), (INCIDENT, NOMINAL, TOP, CHI, PLASMA, 0, energies, 2.5e3)
    expected_a = _native.radiative_exact_layer(*head, density_a, *tail)
    expected_b = _native.radiative_exact_layer(*head, density_b, *tail)
    assert not np.array_equal(expected_a, expected_b)
    stop = threading.Event()

    def writer():
        while not stop.is_set():
            density[...] = density_a
            density[...] = density_b

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        for _ in range(60):
            got = _native.radiative_exact_layer(*head, density, *tail)
            same_a = np.array_equal(got.view(np.uint64), expected_a.view(np.uint64))
            same_b = np.array_equal(got.view(np.uint64), expected_b.view(np.uint64))
            assert same_a or same_b
    finally:
        stop.set()
        thread.join()


def test_table_moments_rejects_malformed_buffers_without_panicking():
    # The header-length check passes (3 >= 3 * 1), but the three-entry buffer
    # holds no energies: reading index 3 must raise, not panic.
    with pytest.raises(ValueError, match="malformed packed radiative moment buffer"):
        _native.radiative_table_moments(np.array([0.0, 0.0, 2.0]), 1, 0, 1.0)
    # A bracket beyond the stored nodes.
    bad = TABLE_PLASMA.copy()
    bad[N_LAYERS] = 10_000.0  # start of layer 0, far beyond the node count
    with pytest.raises(ValueError, match="malformed packed radiative moment buffer"):
        _native.radiative_table_moments(bad, N_LAYERS, 0, 6.0e4)
    # Out-of-range layer, too-short buffer, non-finite header value.
    with pytest.raises(ValueError, match="out of range"):
        _native.radiative_table_moments(TABLE_PLASMA, N_LAYERS, 99, 6.0e4)
    with pytest.raises(ValueError, match="too short"):
        _native.radiative_table_moments(np.array([0.0, 0.0]), 1, 0, 1.0)
    nan_header = TABLE_PLASMA.copy()
    nan_header[N_LAYERS] = np.nan
    with pytest.raises(ValueError, match="malformed packed radiative moment buffer"):
        _native.radiative_table_moments(nan_header, N_LAYERS, 0, 6.0e4)


def test_negative_incident_count_slices_from_the_end_like_python():
    # Python's `incident_keV[layer, element, :-1]` drops the last padded row;
    # the exact kernels must reproduce that instead of casting -1 to usize.
    nt = NT.copy()
    nt[0, 0] = -1
    rates = np.full(MAX_ELEMENTS, np.nan)
    expected_rates = np.full(MAX_ELEMENTS, np.nan)
    assert_same_bits(
        _native.radiative_radiative_layer_moments_scalar(
            NEL, nt, Z, DENSITY, INCIDENT, NOMINAL, TOP, CHI, 0, 6.0e4, 2.5e3, rates, PLASMA
        ),
        radiative_layer_moments_scalar(
            NEL,
            nt,
            Z,
            DENSITY,
            INCIDENT,
            NOMINAL,
            TOP,
            CHI,
            0,
            6.0e4,
            2.5e3,
            expected_rates,
            PLASMA,
        ),
    )
    assert_same_bits(rates, expected_rates)
    # exact_layer takes the same sliced view.
    energies = np.array([6.0e4, 1.2e5])
    assert_same_bits(
        _native.radiative_exact_layer(
            NEL, nt, Z, DENSITY, INCIDENT, NOMINAL, TOP, CHI, PLASMA, 0, energies, 2.5e3
        ),
        _exact_layer(
            (NEL, nt, Z, DENSITY, INCIDENT, NOMINAL, TOP, CHI, PLASMA), 0, energies, 2.5e3
        ),
    )


def test_negative_element_count_is_an_empty_layer():
    nel = NEL.copy()
    nel[0] = -1  # Python's range(-1) is empty: (0, 0) and untouched rates.
    rates = np.full(MAX_ELEMENTS, np.nan)
    expected_rates = np.full(MAX_ELEMENTS, np.nan)
    assert_same_bits(
        _native.radiative_radiative_layer_moments_scalar(
            nel, NT, Z, DENSITY, INCIDENT, NOMINAL, TOP, CHI, 0, 6.0e4, 2.5e3, rates, PLASMA
        ),
        radiative_layer_moments_scalar(
            nel,
            NT,
            Z,
            DENSITY,
            INCIDENT,
            NOMINAL,
            TOP,
            CHI,
            0,
            6.0e4,
            2.5e3,
            expected_rates,
            PLASMA,
        ),
    )
    assert_same_bits(rates, expected_rates)


def test_oversized_or_short_counts_are_rejected():
    nel = NEL.copy()
    nel[0] = MAX_ELEMENTS + 5  # beyond the table width: Python indexes out of range
    with pytest.raises(ValueError, match="malformed packed radiative layer tables"):
        _native.radiative_radiative_layer_moments_scalar(
            nel,
            NT,
            Z,
            DENSITY,
            INCIDENT,
            NOMINAL,
            TOP,
            CHI,
            0,
            6.0e4,
            2.5e3,
            np.full(MAX_ELEMENTS + 6, np.nan),
            PLASMA,
        )
    nt = NT.copy()
    nt[0, 0] = 1  # [:1] leaves a one-row grid; _incident_row then indexes out of range
    with pytest.raises(ValueError, match="fewer than two rows"):
        _native.radiative_radiative_layer_moments_scalar(
            NEL,
            nt,
            Z,
            DENSITY,
            INCIDENT,
            NOMINAL,
            TOP,
            CHI,
            0,
            5.0,
            2.5,
            np.full(MAX_ELEMENTS, np.nan),
        )
    nt[0, 0] = 0  # empty incident grid
    with pytest.raises(ValueError, match="fewer than two rows"):
        _native.radiative_radiative_layer_moments_scalar(
            NEL,
            nt,
            Z,
            DENSITY,
            INCIDENT,
            NOMINAL,
            TOP,
            CHI,
            0,
            6.0e4,
            2.5e3,
            np.full(MAX_ELEMENTS, np.nan),
        )
    # element_rates shorter than the layer's element count.
    with pytest.raises(ValueError, match="element_rates"):
        _native.radiative_radiative_layer_moments_scalar(
            NEL, NT, Z, DENSITY, INCIDENT, NOMINAL, TOP, CHI, 0, 6.0e4, 2.5e3, np.array([1.0])
        )


def test_photon_nodes_sorts_nan_last_like_numba():
    # A negative-sign NaN cutoff: `total_cmp` would sort it first and the `>`
    # dedup would keep only the NaN; Numba's float sort puts every NaN last.
    neg_nan = np.float64(-np.nan)
    assert int(neg_nan.view(np.uint64)) >> 63 == 1  # sign bit set
    nominal = np.array([0.0, 0.5, 1.0])
    top = np.array([0.9, 0.95])
    assert_same_bits(
        _native.radiative_photon_nodes(10.0, neg_nan, 0, nominal, top),
        _photon_nodes(10.0, neg_nan, 0, nominal, top),
    )
    assert_same_bits(
        _native.radiative_photon_nodes(10.0, neg_nan, 0, nominal, top),
        np.array([0.0, 5.0, 9.0, 9.5, 10.0]),
    )
