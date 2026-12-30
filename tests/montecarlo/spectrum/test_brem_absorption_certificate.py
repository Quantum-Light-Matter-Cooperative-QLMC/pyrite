"""Conservative continuum omission bounds, independent of the certificate reduction.

Validation: absorption-pruning-escape-bound
"""

from dataclasses import replace
from decimal import Decimal, localcontext

import numpy as np
import pytest

from pyrite.montecarlo.spectrum._brem_absorption_certificate import (
    CertificateRefused,
    _normalization_scale,
    _transmission_upper,
    brem_certificate_scope,
    cell_envelope,
)
from pyrite.montecarlo.spectrum._brem_block_setup import brem_setup_override
from pyrite.montecarlo.spectrum._escape_pruning import escape_pruning_override
from pyrite.montecarlo.spectrum.brem_bremslib import (
    BremsLibBremsstrahlungTable,
    bremslib_segment_state,
    evaluate_bremslib,
    solid_angle_integral,
    stage_bremslib_table,
)


def _table(*, constant=None, atomic_number=74):
    """Nonmonotone positive nodes; both super-cell dimensions end partway through a tile."""
    rng = np.random.default_rng(1939)
    incident = np.geomspace(1.0, 1000.0, 34)
    theta = np.linspace(0.0, np.pi, 35)
    nominal = np.linspace(0.0, 1.0, 18)
    shape = (incident.size, nominal.size, theta.size)
    values = rng.lognormal(0.0, 1.5, shape) if constant is None else np.full(shape, constant)
    return BremsLibBremsstrahlungTable(
        atomic_number=atomic_number,
        key="certificate-synthetic",
        digest="certificate-synthetic",
        incident_energy_keV=incident,
        nominal_reduced_energy=nominal,
        top_reduced_energy=np.linspace(0.99, 0.9999, incident.size),
        scaled_sdcs_mb=solid_angle_integral(theta, values),
        theta_rad=theta,
        scaled_ddcs_mb_sr=values,
    )


def _boundary_rows(table):
    rng = np.random.default_rng(19391)
    incident = table.incident_energy_keV
    knots = incident[[0, 1, 15, 16, 17, 31, 32, 33]]
    adjacent = np.r_[np.nextafter(knots[1:-1], 0), np.nextafter(knots[1:-1], np.inf)]
    energy = np.r_[knots, adjacent, rng.uniform(incident[0], incident[-1], 97)]
    theta = np.resize(table.theta_rad[[0, 1, 15, 16, 17, 31, 32, 34]], energy.size)
    cosine = np.cos(theta)
    cosine[20:] = rng.uniform(-1, 1, energy.size - 20)
    length = rng.uniform(0.01, 1000, energy.size)
    keep = np.arange(energy.size) % 5 == 4
    depth = rng.uniform(19, 80, energy.size)
    tips = knots * 1000
    grid = np.unique(
        np.r_[
            np.geomspace(10, 1.2e6, 53),
            np.nextafter(tips, 0),
            tips,
            np.nextafter(tips, np.inf),
            table.nominal_reduced_energy[1:] * 1e5,
            table.top_reduced_energy[[0, 16, -1]] * 1e5,
        ]
    )
    return energy, cosine, length, keep, depth, grid


def _exact_depth_weighted(table, energy, cosine, length, keep, depth, grid):
    """Score actual interpolants, without grouping or table-node maxima."""
    staged = stage_bremslib_table(table, array_module=np)
    state = bremslib_segment_state(staged, energy[~keep], cosine[~keep])
    density = evaluate_bremslib(staged, state, grid)
    scaled_ddcs = density * grid[None, :] / (1e-27 * table.atomic_number**2)
    return (length[~keep] * np.exp(-depth[~keep])) @ scaled_ddcs


@pytest.mark.parametrize("coarsen", [(1, 1), (4, 4), (16, 16)])
def test_envelope_dominates_interpolated_source_at_cell_and_kinematic_boundaries(coarsen):
    table = _table()
    rows = _boundary_rows(table)
    expected = _exact_depth_weighted(table, *rows)
    result = cell_envelope(stage_bremslib_table(table, array_module=np), *rows, coarsen=coarsen)
    assert result.shape == expected.shape
    assert np.all(np.isfinite(result))
    assert np.all(result >= expected)
    assert expected.max() > 0
    assert result[-1] == 0  # Above every incident energy, including the last partial tile.


def test_constant_envelope_has_analytic_path_weight_and_ignores_retained_source():
    table = _table(constant=2.0)
    staged = stage_bremslib_table(table, array_module=np)
    energy = np.array([5.0, 50.0, 500.0])
    cosine = np.array([-1.0, 0.0, 1.0])
    length = np.array([3.0, 7.0, 1e100])
    keep = np.array([False, False, True])
    depth = np.array([20.0, 40.0, 0.0])
    grid = np.array([50.0, 500.0, 1500.0, 1.1e6])
    result = cell_envelope(staged, energy, cosine, length, keep, depth, grid)
    exact = 2.0 * (3.0 * np.exp(-20.0) + 7.0 * np.exp(-40.0))
    assert np.all(result[:3] >= exact)
    # The documented conservative roundoff padding is O(1e-12), not a physics slack.
    np.testing.assert_allclose(result[:3], exact, rtol=2e-10, atol=0)
    assert result[-1] == 0


@pytest.mark.parametrize("empty", [False, True])
def test_no_dropped_source_has_exactly_zero_bound(empty):
    table = _table()
    rows = list(_boundary_rows(table))
    if empty:
        rows[:-1] = [value[:0] for value in rows[:-1]]
    else:
        rows[3] = np.ones_like(rows[3])
    result = cell_envelope(stage_bremslib_table(table, array_module=np), *rows)
    np.testing.assert_array_equal(result, np.zeros_like(rows[-1]))


@pytest.mark.parametrize(
    ("column", "value"),
    [(0, np.nan), (0, 0.5), (0, 1001.0), (1, np.nan), (2, -1.0), (2, np.inf), (4, -1.0)],
)
def test_invalid_dropped_source_is_not_certified(column, value):
    table = _table()
    rows = list(_boundary_rows(table))
    rows[column][0] = value
    result = cell_envelope(stage_bremslib_table(table, array_module=np), *rows)
    assert np.isinf(result).all()


def test_invalid_retained_source_does_not_enter_the_omission_bound():
    table = _table()
    rows = list(_boundary_rows(table))
    staged = stage_bremslib_table(table, array_module=np)
    expected = cell_envelope(staged, *rows)
    rows[0][rows[3]] = np.nan
    rows[1][rows[3]] = np.nan
    rows[2][rows[3]] = np.inf
    rows[4][rows[3]] = np.nan
    result = cell_envelope(staged, *rows)
    np.testing.assert_array_equal(result, expected)


def test_deep_piece_keeps_a_positive_conservative_bound_after_exp_underflow():
    table = _table(constant=1.0)
    staged = stage_bremslib_table(table, array_module=np)
    result = cell_envelope(
        staged,
        np.array([100.0]),
        np.array([0.0]),
        np.array([1.0]),
        np.array([False]),
        np.array([1000.0]),
        np.array([1000.0]),
    )
    assert np.isfinite(result[0]) and result[0] > 0
    assert result[0] >= np.exp(-700.0)


@pytest.mark.parametrize(
    "depth",
    [
        0.0,
        1.0,
        np.nextafter(np.log(2.0), 0),
        np.log(2.0),
        np.nextafter(np.log(2.0), np.inf),
        np.nextafter(1008 * np.log(2.0), 0),
        1008 * np.log(2.0),
        np.nextafter(1008 * np.log(2.0), np.inf),
        19.0,
        700.0,
        1000.0,
    ],
)
def test_transmission_upper_encloses_high_precision_exponential(depth):
    got = float(_transmission_upper(np.array([depth]))[0])
    assert np.isfinite(got) and got > 0
    with localcontext() as context:
        context.prec = 100
        # Construct directly from floats to preserve their exact binary values.
        exact = (-Decimal(float(depth))).exp()
        assert Decimal(got) >= exact
        if depth <= 700.0:
            # Covers range-reduction rounding and the predeclared Taylor remainder.
            assert Decimal(got) <= exact * (1 + Decimal("5e-12"))


def test_tiny_normalized_bound_rounds_outwards_instead_of_to_zero():
    table = _table(constant=1.0, atomic_number=6)
    grid = np.array([1000.0])
    length, density, depth, Ne = 1e-200, 1e-150, 19.0, 5
    out = np.zeros_like(grid)
    result = cell_envelope(
        stage_bremslib_table(table, array_module=np),
        np.array([100.0]),
        np.array([0.0]),
        np.array([length]),
        np.array([False]),
        np.array([depth]),
        grid,
        _scale=_normalization_scale(density, 6, Ne),
        _out=out,
    )
    assert result is out
    assert 0 < result[0] < np.finfo(float).tiny
    with localcontext() as context:
        context.prec = 100
        exact = (
            Decimal(length)
            * (-Decimal(depth)).exp()
            * Decimal(density)
            * 36
            * Decimal("1e-11")
            / Ne
            / 1000
        )
        assert exact > 0 and Decimal(float(result[0])) >= exact


def test_negative_staged_source_cannot_be_certified():
    table = _table()
    values = table.scaled_ddcs_mb_sr.copy()
    values[0, 0, 0] = -1.0
    table = replace(table, scaled_ddcs_mb_sr=values)
    try:
        result = cell_envelope(stage_bremslib_table(table, array_module=np), *_boundary_rows(table))
    except CertificateRefused:
        return
    assert np.isinf(result).all()


def test_short_staged_inner_axis_is_refused_before_indexing():
    table = _table()
    staged = stage_bremslib_table(table, array_module=np)
    broken = replace(staged, inner_reduced_energy=staged.inner_reduced_energy[:-1])
    with pytest.raises(CertificateRefused, match="axes"):
        cell_envelope(broken, *_boundary_rows(table))


@pytest.mark.parametrize(
    ("field", "values"),
    [
        ("inner_reduced_energy", np.linspace(0.9, 0.1, 16)),
        ("top_reduced_energy", np.full(34, 0.5)),
        ("top_reduced_energy", np.full(34, 1.01)),
        ("top_reduced_energy", np.full(34, np.nan)),
    ],
)
def test_invalid_staged_axis_values_cannot_produce_a_finite_bound(field, values):
    table = _table()
    staged = stage_bremslib_table(table, array_module=np)
    broken = replace(staged, **{field: values})
    result = cell_envelope(broken, *_boundary_rows(table))
    assert np.isinf(result).all()


def test_incident_energy_below_the_scorer_denominator_floor_is_refused():
    table = replace(_table(constant=1.0), incident_energy_keV=np.geomspace(1e-36, 1e-34, 34))
    staged = stage_bremslib_table(table, array_module=np)
    energy, cosine, grid = np.array([5e-35]), np.array([0.0]), np.array([1e-31])
    # The scorer's 1e-30 eV denominator floor permits this photon despite k>T.
    state = bremslib_segment_state(staged, energy, cosine)
    assert evaluate_bremslib(staged, state, grid)[0, 0] > 0
    result = cell_envelope(
        staged, energy, cosine, np.ones(1), np.array([False]), np.array([19.0]), grid
    )
    assert np.isinf(result).all()


def test_covered_incident_energy_with_subnormal_reciprocal_is_refused():
    table = replace(_table(constant=1.0), incident_energy_keV=np.geomspace(1e304, 1e305, 34))
    staged = stage_bremslib_table(table, array_module=np)
    energy = np.array([7.5e304])
    assert table.incident_energy_keV[0] < energy[0] < table.incident_energy_keV[-1]
    assert 0 < 1.0 / (energy[0] * 1000.0) < np.finfo(float).tiny
    # Reduced-energy reciprocal multiplication loses its relative-error bound
    # in this range, even though the incident energy lies inside the table.
    result = cell_envelope(
        staged,
        energy,
        np.array([0.0]),
        np.ones(1),
        np.array([False]),
        np.array([19.0]),
        np.array([1e307]),
    )
    assert np.isinf(result).all()


def test_replacing_the_staged_snapshot_invalidates_the_cached_envelope():
    from pyrite._device_constants import case_constants_scope

    table = _table(constant=2.0)
    rows = _boundary_rows(table)
    staged = stage_bremslib_table(table, array_module=np)
    with case_constants_scope():
        original = cell_envelope(staged, *rows)
        replay = cell_envelope(staged, *rows)
        # Keep the same host provenance; the exact staged values own the bound.
        changed = replace(staged, scaled_ddcs_mb_sr=4.0 * staged.scaled_ddcs_mb_sr)
        replacement = cell_envelope(changed, *rows)
    np.testing.assert_array_equal(replay, original)
    np.testing.assert_allclose(replacement, 4.0 * original, rtol=2e-14, atol=0)


@pytest.mark.parametrize("layer_count", [1, 3])
def test_cuda_or_rocm_bound_matches_portable_and_dominates_actual_source(
    cupy_dispatch, layer_count
):
    cp = cupy_dispatch
    table = _table()
    rows = list(_boundary_rows(table))
    rng = np.random.default_rng(19392)
    rows[0] = rng.uniform(5, 995, rows[0].size)
    rows[1] = rng.uniform(-0.99, 0.99, rows[1].size)
    expected = cell_envelope(
        stage_bremslib_table(table, array_module=np), *rows, layer_count=layer_count
    )
    result = cell_envelope(
        stage_bremslib_table(table, array_module=cp),
        *(cp.asarray(value) for value in rows),
        layer_count=layer_count,
        xp=cp,
    )
    assert isinstance(result, cp.ndarray)
    actual = cp.asnumpy(result)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=0)
    assert np.all(actual >= _exact_depth_weighted(table, *rows))


def test_cuda_or_rocm_boundary_rows_preserve_the_source_bound(cupy_dispatch):
    cp = cupy_dispatch
    table = _table()
    rows = _boundary_rows(table)
    result = cell_envelope(
        stage_bremslib_table(table, array_module=cp),
        *(cp.asarray(value) for value in rows),
        xp=cp,
    )
    actual = cp.asnumpy(result)
    assert np.all(np.isfinite(actual))
    # Device log/acos may choose the adjacent cell at a boundary. Both cells
    # enclose their interpolants, but their maxima need not be identical.
    assert np.all(actual >= _exact_depth_weighted(table, *rows))


def test_cuda_or_rocm_refuses_negative_staged_tip_axis(cupy_dispatch):
    cp = cupy_dispatch
    table = _table()
    staged = stage_bremslib_table(table, array_module=cp)
    broken = replace(staged, top_reduced_energy=-cp.ones_like(staged.top_reduced_energy))
    result = cell_envelope(broken, *(cp.asarray(value) for value in _boundary_rows(table)), xp=cp)
    assert bool(cp.isinf(result).all())


def test_cuda_or_rocm_fuses_physical_normalization_and_accumulates_elements(cupy_dispatch):
    cp = cupy_dispatch
    rows = (
        np.array([50.0, 100.0, 300.0]),
        np.array([-1.0, 0.0, 1.0]),
        np.array([3.0, 7.0, 11.0]),
        np.array([False, False, True]),
        np.array([19.0, 34.0, 0.0]),
        np.array([100.0, 1000.0, 2e6]),
    )
    host_out = np.zeros_like(rows[-1])
    device_out = cp.zeros(rows[-1].size, dtype=cp.float64)
    device_rows = tuple(cp.asarray(value) for value in rows)
    for density, z, value in [(0.1, 6, 2.0), (0.04, 14, 3.0)]:
        table = _table(constant=value, atomic_number=z)
        scale = _normalization_scale(density, z, 5)
        cell_envelope(
            stage_bremslib_table(table, array_module=np),
            *rows,
            _scale=scale,
            _out=host_out,
        )
        result = cell_envelope(
            stage_bremslib_table(table, array_module=cp),
            *device_rows,
            xp=cp,
            _scale=scale,
            _out=device_out,
        )
        assert result is device_out
    actual = cp.asnumpy(device_out)
    np.testing.assert_allclose(actual, host_out, rtol=2e-12, atol=0)
    expected = np.zeros_like(actual)
    source = 0.1 * 6**2 * 2.0 + 0.04 * 14**2 * 3.0
    expected[:2] = (3 * np.exp(-19.0) + 7 * np.exp(-34.0)) * source * 1e-11 / (5 * rows[-1][:2])
    assert np.all(actual >= expected)
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=0)


def _scoring_fixture(monkeypatch):
    from pyrite.montecarlo.spectrum import brem

    # Horizontal tracks observed towards -z have a constant escape distance.
    segments = {
        "r_mid": np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 30.0], [0.0, 0.0, 50.0]]),
        "v_hat": np.tile([1.0, 0.0, 0.0], (3, 1)),
        "L_ang": np.array([2.0, 3.0, 7.0]),
        "E_keV": np.full(3, 100.0),
        "elec_id": np.arange(3),
        "layer": np.zeros(3, dtype=int),
        "Ne": 5,
        "thickness_ang": 1000.0,
    }
    table = _table(constant=3.0, atomic_number=6)
    grid = np.array([100.0, 200.0, 4000.0, 5000.0])

    def attenuation(_composition, energy):
        return np.where(energy < 3000, 1.0, 1e-4)

    monkeypatch.setattr(brem, "_mu_total_inv_ang", attenuation)
    options = dict(
        composition=[("C", 0.1)],
        cross_section_model="bremslib",
        n_hat=np.array([0.0, 0.0, -1.0]),
        bremslib_tables={"C": table},
    )
    return brem, segments, grid, options


@pytest.mark.parametrize("plasma_eV", [0.0, 30.0])
def test_scoring_certificate_has_the_original_grid_and_primary_normalization(
    monkeypatch, plasma_eV
):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    options["dielectric_plasma_eV"] = plasma_eV
    analog = brem.mc_brem_spectrum(segments, grid, **options)
    with escape_pruning_override(1e-8, photon_block=2):
        uncertified = brem.mc_brem_spectrum(segments, grid, **options)
    with brem_certificate_scope() as certificate, escape_pruning_override(1e-8, photon_block=2):
        pruned = brem.mc_brem_spectrum(segments, grid, **options)
        bound = certificate.spectrum(grid)
    np.testing.assert_array_equal(pruned, uncertified)
    np.testing.assert_array_equal(certificate.spectrum(grid), bound)
    expected = np.zeros_like(grid)
    expected[:2] = (
        3.0
        * (3.0 * np.exp(-30.0) + 7.0 * np.exp(-50.0))
        * (0.1 * 6**2 * 1e-11 / segments["Ne"])
        / grid[:2]
    )
    assert np.all(bound >= expected)
    np.testing.assert_allclose(bound, expected, rtol=2e-10, atol=0)
    # A-P has cancellation roundoff; compare that separately from the bound itself.
    assert np.all(analog - pruned <= bound + 16 * np.finfo(float).eps * np.abs(analog))
    with pytest.raises(CertificateRefused):
        certificate.spectrum(grid + 1)


def test_missing_capture_is_refused_and_new_scopes_do_not_reuse_an_old_bound(monkeypatch):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    with brem_certificate_scope() as first, escape_pruning_override(1e-8, photon_block=2):
        brem.mc_brem_spectrum(segments, grid, **options)
    assert first.spectrum(grid).max() > 0
    with brem_certificate_scope() as second:
        brem.mc_brem_spectrum(segments, grid, **options)
    with pytest.raises(CertificateRefused):
        second.spectrum(grid)


@pytest.mark.parametrize("indices", [[0, 0], [1, 0]])
def test_one_complete_population_cannot_hide_malformed_photon_block(monkeypatch, indices):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    with brem_certificate_scope() as certificate, escape_pruning_override(1e-8, photon_block=2):
        brem.mc_brem_spectrum(segments, grid, **options)
        # The first population covers every node. A mismatched second block
        # must still be refused before advanced indexing can overwrite a bound.
        brem.mc_brem_spectrum(segments, grid[indices], **options)
    with pytest.raises(CertificateRefused, match="photon axis"):
        certificate.spectrum(grid)


def test_later_unpruned_call_on_the_same_axis_invalidates_partial_capture(monkeypatch):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    with brem_certificate_scope() as certificate:
        with escape_pruning_override(1e-8, photon_block=2):
            brem.mc_brem_spectrum(segments, grid, **options)
        assert certificate.spectrum(grid).max() > 0
        brem.mc_brem_spectrum(segments, grid, **options)
        with pytest.raises(CertificateRefused, match="missing"):
            certificate.spectrum(grid)


def test_caught_scoring_exception_does_not_leave_a_valid_partial_certificate(monkeypatch):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)

    def broken_attenuation(_composition, _energy):
        raise RuntimeError("injected attenuation failure")

    with brem_certificate_scope() as certificate, escape_pruning_override(1e-8, photon_block=2):
        brem.mc_brem_spectrum(segments, grid, **options)
        monkeypatch.setattr(brem, "_mu_total_inv_ang", broken_attenuation)
        with pytest.raises(RuntimeError, match="injected attenuation failure"):
            brem.mc_brem_spectrum(segments, grid, **options)
        with pytest.raises(CertificateRefused, match="missing"):
            certificate.spectrum(grid)


def test_all_retained_call_has_zero_omission_bound(monkeypatch):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    with brem_certificate_scope() as certificate, escape_pruning_override(1e-8):
        brem.mc_brem_spectrum(segments, grid, **options)
    # This single block includes a penetrating hard node, so no piece is dropped.
    np.testing.assert_array_equal(certificate.spectrum(grid), np.zeros_like(grid))


@pytest.mark.parametrize("refusal", ["model", "primary_band", "float32"])
def test_unsupported_scoring_calls_fail_closed(monkeypatch, refusal):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    if refusal == "model":
        options["cross_section_model"] = "bethe-heitler"
    elif refusal == "primary_band":
        options["electron_band_weights"] = np.ones_like(grid)
    else:
        monkeypatch.setattr(brem, "REAL", np.float32)
    with (
        brem_certificate_scope(),
        escape_pruning_override(1e-8, photon_block=2),
        pytest.raises(CertificateRefused),
    ):
        brem.mc_brem_spectrum(segments, grid, **options)


@pytest.mark.parametrize("adapter", ["scorer", "runner"])
def test_cone_split_is_refused_before_outer_metadata_can_be_stripped(monkeypatch, adapter):
    from pyrite.montecarlo.runner.emission import _brem_wide_from_segments

    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    segments["cone_split"] = {}

    def score():
        if adapter == "scorer":
            return brem.mc_brem_spectrum(segments, grid, **options)
        return _brem_wide_from_segments(segments, grid, {}, options["n_hat"], None)

    with brem_certificate_scope(), pytest.raises(CertificateRefused, match="cone splitting"):
        score()


def test_coupled_expected_value_continuum_uses_the_same_matched_history_bound(monkeypatch):
    from pyrite.montecarlo.spectrum.brem_events import mc_coupled_brem_spectrum

    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    with brem_certificate_scope() as direct, escape_pruning_override(1e-8, photon_block=2):
        expected = brem.mc_brem_spectrum(segments, grid, **options)
    tables = options.pop("bremslib_tables")
    options.pop("cross_section_model")
    segments["radiative"] = {
        "model": "bremslib-soft-hard",
        "cutoff_eV": 1000.0,
        "bremslib_tables": tuple(
            (element, table.atomic_number, table.key, table.digest)
            for element, table in tables.items()
        ),
    }
    with brem_certificate_scope() as coupled, escape_pruning_override(1e-8, photon_block=2):
        actual = mc_coupled_brem_spectrum(
            segments, grid, cutoff_eV=1000.0, bremslib_tables=tables, **options
        )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(coupled.spectrum(grid), direct.spectrum(grid))
    assert segments["radiative"]["model"] == "bremslib-soft-hard"
    assert "_brem_certificate_partition" not in segments


@pytest.mark.parametrize("kind", ["soft", "hard"])
def test_soft_and_hard_partition_refusal_precedes_early_zero_returns(monkeypatch, kind):
    from pyrite.montecarlo.spectrum.brem_events import (
        mc_hard_brem_event_spectrum,
        mc_soft_brem_spectrum,
    )

    _brem, segments, grid, options = _scoring_fixture(monkeypatch)
    options.pop("cross_section_model")
    segments.update(
        event_kind=np.zeros(3, dtype=np.int32),
        hard_radiative_k_eV=np.zeros(3),
        hard_radiative_Z=np.zeros(3, dtype=np.int16),
        E_end_keV=segments["E_keV"].copy(),
    )
    score = mc_soft_brem_spectrum if kind == "soft" else mc_hard_brem_event_spectrum
    # No soft bin at this cutoff; no sampled event for the hard estimator.
    np.testing.assert_array_equal(score(segments, grid, cutoff_eV=1.0, **options), 0.0)
    with brem_certificate_scope(), pytest.raises(CertificateRefused):
        score(segments, grid, cutoff_eV=1.0, **options)


def test_compound_bound_sums_sources_and_every_crossed_absorber(monkeypatch):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    comp = [("C", 0.1), ("Si", 0.05)]
    options["composition"] = comp
    options["bremslib_tables"]["Si"] = _table(constant=5.0, atomic_number=14)
    options["layers"] = [(0.0, 20.0, [("O", 0.1)]), (20.0, 1000.0, comp)]
    segments["r_mid"][:, 2] = [22.0, 50.0, 70.0]
    segments["layer"] = np.ones(3, dtype=int)
    segments["n_layers"] = 2

    def attenuation(composition, energy):
        soft = 0.2 if composition[0][0] == "O" else 1.0
        return np.where(energy < 3000, soft, soft * 1e-4)

    monkeypatch.setattr(brem, "_mu_total_inv_ang", attenuation)
    analog = brem.mc_brem_spectrum(segments, grid, **options)
    with brem_certificate_scope() as certificate, escape_pruning_override(1e-8, photon_block=2):
        pruned = brem.mc_brem_spectrum(segments, grid, **options)
    bound = certificate.spectrum(grid)
    # Backward escape crosses 20 Å of oxygen, then z-20 Å of the source layer.
    weighted_length = 3.0 * np.exp(-34.0) + 7.0 * np.exp(-54.0)
    source = 0.1 * 6**2 * 3.0 + 0.05 * 14**2 * 5.0
    expected = np.zeros_like(grid)
    expected[:2] = weighted_length * source * 1e-11 / (segments["Ne"] * grid[:2])
    assert np.all(bound >= expected)
    np.testing.assert_allclose(bound, expected, rtol=2e-10, atol=0)
    assert np.all(analog - pruned <= bound + 16 * np.finfo(float).eps * np.abs(analog))


def test_cached_certificate_keeps_each_blocks_own_mask_and_rebuilds_after_sweep(monkeypatch):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)

    def score():
        with brem_certificate_scope() as capture, escape_pruning_override(1e-9, photon_block=2):
            values = brem.mc_brem_spectrum(segments, grid, **options)
            return values, capture.spectrum(grid)

    baseline = score()
    with brem_setup_override(reuse_certificate=True) as stats:
        first = score()
        np.testing.assert_array_equal(first, baseline)
        assert stats.hits["certificate_pieces"] == stats.hits["certificate_brackets:C"] == 1
        assert stats.blocks == [(2, 3, 3, 1), (2, 3, 3, 3)]
        # A new sweep with the same number of rows may have different lengths.
        segments["L_ang"] *= 2
        second = score()
    np.testing.assert_array_equal(second, score())
    assert second[1][0] > first[1][0] > 0
    assert stats.calls["certificate_pieces"] == stats.calls["certificate_brackets:C"] == 2


def test_cached_certificate_brackets_follow_each_elements_knots(monkeypatch):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    options["composition"].append(("Si", 0.05))
    table = _table(atomic_number=14)
    options["bremslib_tables"]["Si"] = replace(
        table, incident_energy_keV=np.geomspace(2.0, 3000.0, 34)
    )

    def score():
        with (
            brem_certificate_scope(coarsen=(2, 2)) as capture,
            escape_pruning_override(1e-9, photon_block=1),
        ):
            values = brem.mc_brem_spectrum(segments, grid, **options)
            return values, capture.spectrum(grid)

    baseline = score()
    with brem_setup_override(reuse_certificate=True) as stats:
        np.testing.assert_array_equal(score(), baseline)
    assert stats.hits["certificate_brackets:C"] == stats.hits["certificate_brackets:Si"] == 3


def test_cached_certificate_rebuilds_after_partial_failure(monkeypatch):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    lookup = brem._mu_total_inv_ang

    def interrupt_second_block(comp, energy):
        if energy[0] == grid[2]:
            raise RuntimeError("interrupted")
        return lookup(comp, energy)

    def score():
        with brem_certificate_scope() as capture, escape_pruning_override(1e-9, photon_block=2):
            brem.mc_brem_spectrum(segments, grid, **options)
            return capture.spectrum(grid)

    original = score()
    with brem_setup_override(reuse_certificate=True) as stats:
        monkeypatch.setattr(brem, "_mu_total_inv_ang", interrupt_second_block)
        with pytest.raises(RuntimeError, match="interrupted"):
            score()
        monkeypatch.setattr(brem, "_mu_total_inv_ang", lookup)
        segments["L_ang"] *= 2
        retried = score()
    np.testing.assert_array_equal(retried, score())
    assert retried[0] > original[0] > 0
    assert stats.calls["certificate_pieces"] == stats.calls["certificate_brackets:C"] == 2


def test_trial_partition_covers_axis_once_and_matches_independent_blocks(monkeypatch):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    stops = (1, 3, 4)
    with (
        brem_setup_override(photon_stops=stops, reuse_certificate=True) as stats,
        brem_certificate_scope() as capture,
        escape_pruning_override(1e-9, photon_block=2),
    ):
        actual = brem.mc_brem_spectrum(segments, grid, **options)
        bound = capture.spectrum(grid)
    assert stats.blocks == [(1, 3, 3, 1), (2, 3, 3, 3), (1, 3, 3, 3)]
    assert stats.hits["certificate_pieces"] == 2
    expected, bounds = [], []
    for nodes in np.split(grid, stops[:-1]):
        with brem_certificate_scope() as part, escape_pruning_override(1e-9):
            expected.append(brem.mc_brem_spectrum(segments, nodes, **options))
            bounds.append(part.spectrum(nodes))
    np.testing.assert_array_equal(actual, np.concatenate(expected))
    np.testing.assert_array_equal(bound, np.concatenate(bounds))
    # The second block straddles the absorption edge. Its penetrating
    # last node forces the whole block to retain the corresponding rows.
    assert bound[0] > 0 and np.all(bound[1:] == 0)


@pytest.mark.parametrize("stops", [(), (0, 2, 4), (2, 2, 4), (1, 3), (3, 4), (True, 2, 4)])
def test_trial_partition_cannot_skip_nodes_or_exceed_memory_block(monkeypatch, stops):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    with (
        pytest.raises(ValueError, match="photon partition"),
        brem_setup_override(photon_stops=stops),
        escape_pruning_override(1e-9, photon_block=2),
    ):
        brem.mc_brem_spectrum(segments, grid, **options)


def test_trial_partition_never_reaches_unpruned_or_primary_band_score(monkeypatch):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    options["photon_block"] = 2
    band = np.ones_like(grid)
    analog = brem.mc_brem_spectrum(segments, grid, **options)
    expected = brem.mc_brem_spectrum(segments, grid, electron_band_weights=band, **options)
    # Invalid for the scored grid. Only an actual pruning sweep would read it.
    with brem_setup_override(photon_stops=(1, 3), reuse_certificate=True):
        np.testing.assert_array_equal(brem.mc_brem_spectrum(segments, grid, **options), analog)
        with escape_pruning_override(1e-9, photon_block=2):
            actual = brem.mc_brem_spectrum(segments, grid, electron_band_weights=band, **options)
        np.testing.assert_array_equal(actual, expected)


def test_audited_partition_checks_each_populations_node_order(monkeypatch):
    brem, segments, grid, options = _scoring_fixture(monkeypatch)
    with brem_certificate_scope() as capture, escape_pruning_override(1e-9, photon_block=2):
        for _ in range(2):
            brem.mc_brem_spectrum(segments, grid, **options)
    np.testing.assert_array_equal(
        capture.spectrum(grid), capture.spectrum(grid, partition_stops=(2, 4))
    )
    for stops in [(), (2,), (0, 2, 4), (1, 2, 4), (1, 4), (3, 4)]:
        with pytest.raises(CertificateRefused, match="partition"):
            capture.spectrum(grid, partition_stops=stops)
    # A complete axis over all calls would miss a swapped pair of slices.
    capture._parts[1], capture._parts[2] = capture._parts[2], capture._parts[1]
    with pytest.raises(CertificateRefused, match="partition"):
        capture.spectrum(grid, partition_stops=(2, 4))
