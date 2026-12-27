"""BremsLib direction-resolved bremsstrahlung: staging, interpolation, spectrum.

Validation: bremslib-angular-model
"""

import warnings

import numpy as np
import pytest

from pyrite._backend import REAL, xp
from pyrite.montecarlo.spectrum import brem
from pyrite.montecarlo.spectrum.brem_bremslib import (
    bremslib_segment_state,
    evaluate_bremslib,
    prepare_bremslib_table,
    solid_angle_integral,
    stage_bremslib_table,
    top_reduced_energy,
)
from tests.helpers import scaled_rtol, to_host
from tests.helpers.bremslib import (
    SYNTHETIC_T1_MEV,
    faint_tip_bremslib_arrays,
    synthetic_bremslib_arrays,
    synthetic_scaled_sdcs,
    synthetic_shape,
)


def _zero_mu(_composition, energy):
    return xp.zeros_like(xp.asarray(energy, dtype=REAL))


#: Library ``k/T1`` columns among the staged ones (the rest are sub-nodes).
LIBRARY_COLUMNS = np.r_[0, 6:18]


@pytest.fixture
def carbon_table():
    # Electron-nucleus only: these tests check fidelity to the library nodes.
    return prepare_bremslib_table(
        synthetic_bremslib_arrays(), atomic_number=6, key="k", digest="d", electron_electron=False
    )


def _evaluate(table, T_keV, photon_eV, cos_theta=None):
    staged = stage_bremslib_table(table)
    T = np.atleast_1d(np.asarray(T_keV, dtype=float))
    cos = None if cos_theta is None else np.atleast_1d(np.asarray(cos_theta, dtype=float))
    state = bremslib_segment_state(staged, T, cos)
    return to_host(evaluate_bremslib(staged, state, np.asarray(photon_eV, dtype=float)))


def _segments(T_keV, v_hat, length_ang=100.0):
    v = np.atleast_2d(np.asarray(v_hat, dtype=float))
    n = v.shape[0]
    return {
        "r_mid": np.tile([0.0, 0.0, 0.5 * length_ang], (n, 1)),
        "v_hat": v,
        "L_ang": np.full(n, length_ang),
        "E_keV": np.full(n, float(T_keV)),
        "elec_id": np.zeros(n, dtype=int),
        "Ne": 1,
        "thickness_ang": length_ang,
    }


def test_top_reduced_energy_follows_the_manual():
    np.testing.assert_allclose(
        top_reduced_energy([1.0e-3, 5.0e-3, 1.0e-2, 0.5, 0.6, 30.0]),
        [0.99, 0.99, 1.0 - 50.0e-6 / 1.0e-2, 1.0 - 50.0e-6 / 0.5, 0.9999, 0.9999],
    )


def test_sparse_staging_keeps_dense_layout_separate(carbon_table):
    from pyrite._device_constants import case_constants_scope

    with case_constants_scope():
        view = stage_bremslib_table(carbon_table, array_module=np, sparse=True)
        dense = stage_bremslib_table(carbon_table, array_module=np)
        assert np.shares_memory(view.scaled_ddcs_mb_sr, carbon_table.scaled_ddcs_mb_sr)
        assert dense.scaled_ddcs_mb_sr.flags.c_contiguous
        np.testing.assert_array_equal(view.scaled_ddcs_mb_sr, dense.scaled_ddcs_mb_sr)


def test_cuda_ddcs_transpose_respects_headroom_and_retries_on_pool_oom(monkeypatch):
    from types import SimpleNamespace

    from pyrite.montecarlo.runner import electron_blocks
    from pyrite.montecarlo.spectrum.brem_bremslib import _stage_ddcs

    data = np.arange(120, dtype=np.float64).reshape(3, 5, 8)
    expected = data.swapaxes(1, 2).astype(np.float32)
    uploads = []

    def upload(values, dtype):
        uploads.append(values.shape)
        return np.asarray(values, dtype=dtype, order="C")

    cuda = SimpleNamespace(
        memory=SimpleNamespace(OutOfMemoryError=MemoryError), runtime=SimpleNamespace(is_hip=False)
    )
    module = SimpleNamespace(
        __name__="cupy", cuda=cuda, asarray=upload, ascontiguousarray=np.ascontiguousarray
    )

    def check(room, shapes):
        monkeypatch.setattr(electron_blocks, "device_headroom_bytes", lambda: room)
        uploads.clear()
        staged = _stage_ddcs(data, module, np.float32, False)
        assert uploads == shapes and staged.flags.c_contiguous
        np.testing.assert_array_equal(staged, expected, strict=True)

    check(expected.nbytes, [expected.shape])
    check(8 * expected.nbytes, [data.shape])

    def fragmented(values):
        if not values.flags.c_contiguous:
            raise MemoryError
        return values

    module.ascontiguousarray = fragmented
    check(8 * expected.nbytes, [data.shape, expected.shape])


def test_single_energy_cells_match_full_angular_rows(carbon_table):
    """Shared and different axes, sub-mrad angles, top holds, cutoffs and empty rows."""
    from dataclasses import replace

    from pyrite.montecarlo.spectrum._brem_single_energy import single_energy_evaluator

    other = prepare_bremslib_table(
        synthetic_bremslib_arrays(SYNTHETIC_T1_MEV[1:], theta_step_deg=2.0),
        atomic_number=14,
        electron_electron=False,
    )
    tables = {
        "C": carbon_table,
        "S": replace(
            carbon_table, atomic_number=16, scaled_ddcs_mb_sr=carbon_table.scaled_ddcs_mb_sr * 2
        ),
        "Si": other,
    }
    sparse = {el: stage_bremslib_table(t, sparse=True) for el, t in tables.items()}
    dense = {el: stage_bremslib_table(t) for el, t in tables.items()}
    rng = np.random.default_rng(1166)
    energy = np.r_[carbon_table.incident_energy_keV, rng.uniform(8, 220, 257), 0, 5, 50, 100, 250]
    cosine = rng.uniform(-1, 1, energy.size)
    cosine[-5:] = [1.01, -1.01, np.cos(1.0e-4), 0.0, -1.0]
    for k in (0.0, 10000.0, 49975.0, 50000.0, 50001.0, None):
        T = xp.asarray(energy if k is not None else energy[:0])
        cos = xp.asarray(cosine[: T.size])
        photon = xp.asarray([k if k is not None else 10000.0])
        evaluate = single_energy_evaluator(sparse, T, cos, photon)
        for el, table in dense.items():
            state, expected = brem._bremslib_cells(table, T, cos, photon, 0.0, 1.0)
            available, cells = evaluate(sparse[el])
            np.testing.assert_array_equal(to_host(available), to_host(state.available), strict=True)
            np.testing.assert_array_equal(to_host(cells), to_host(expected), strict=True)


def test_forward_angle_survives_float32_table_staging(monkeypatch, carbon_table):
    """A 0.1 mrad ray must not become exactly forward on FP32 backends."""
    from pyrite.montecarlo.spectrum import brem_bremslib as module

    # Exercise accelerator table precision without requiring accelerator hardware.
    monkeypatch.setattr(module, "xp", np)
    monkeypatch.setattr(module, "REAL", np.float32)
    staged = module.stage_bremslib_table(carbon_table)
    theta = 1.0e-4
    assert np.float32(np.cos(theta)) == 1.0
    state = module.bremslib_segment_state(staged, [100.0], [np.cos(theta)])
    row = int(state.lower_row[0])
    left, right = staged.scaled_ddcs_mb_sr[row, :2]
    expected = left + np.float32(theta / staged.theta_rad[1]) * (right - left)
    np.testing.assert_allclose(state.lower_values[0], expected, rtol=2 * np.finfo(np.float32).eps)
    assert np.all(state.lower_values[0] > left)


def test_float32_tip_cells_stay_normal_in_millibarn_units(monkeypatch):
    """#979: backward cells near a 30 MeV tip underflow FP32 in cm², not in mb."""
    from pyrite.montecarlo.spectrum import brem_bremslib as module

    table = prepare_bremslib_table(
        faint_tip_bremslib_arrays(), atomic_number=6, key="k", digest="d", electron_electron=False
    )
    photon_eV = np.linspace(29.15e6, 29.96e6, 12)
    T_keV, cos_theta = [29999.0], [-1.0]
    reference_table = module.stage_bremslib_table(table, array_module=np)
    reference = module.evaluate_bremslib(
        reference_table,
        module.bremslib_segment_state(reference_table, T_keV, cos_theta),
        photon_eV,
    )
    assert np.all(reference < np.finfo(np.float32).tiny)
    # Exercise accelerator table precision without requiring accelerator hardware.
    monkeypatch.setattr(module, "xp", np)
    monkeypatch.setattr(module, "REAL", np.float32)
    staged = module.stage_bremslib_table(table)
    state = module.bremslib_segment_state(staged, np.float32(T_keV), cos_theta)
    unit = module._FP32_CELL_UNIT_CM2
    cells = module.evaluate_bremslib(staged, state, photon_eV, unit_cm2=unit)
    assert cells.dtype == np.float32 and np.all(cells >= np.finfo(np.float32).tiny)
    np.testing.assert_allclose(cells.astype(np.float64) * unit, reference, rtol=1.0e-5)
    subnormal = module.evaluate_bremslib(staged, state, photon_eV)
    assert np.max(abs(subnormal / reference - 1.0)) > 1.0e-3


def test_forward_track_spectrum_retains_sub_milliradian_angle(monkeypatch, carbon_table):
    """Check the complete direction staging path, including the CUDA scorer."""
    monkeypatch.setattr(brem, "_mu_total_inv_ang", _zero_mu)
    theta = 1.0e-4
    values = []
    for angle in (0.0, theta):
        segments = _segments(100.0, [np.sin(angle), 0.0, np.cos(angle)])
        value = brem.mc_brem_spectrum(
            segments,
            [10000.0],
            composition=[("C", 0.1)],
            n_hat=[0.0, 0.0, 1.0],
            cross_section_model="bremslib",
            bremslib_tables={"C": carbon_table},
        )
        values.append(float(to_host(value)[0]))
    # The synthetic shape is independent of photon energy. Its first angular
    # cell gives an independent ratio; all path/density/unit factors cancel.
    row = np.argmin(abs(carbon_table.incident_energy_keV - 100.0))
    left, right = carbon_table.scaled_ddcs_mb_sr[row, 0, :2]
    expected = 1 + (theta / carbon_table.theta_rad[1]) * (right / left - 1)
    assert values[1] / values[0] == pytest.approx(expected, rel=2e-6)


def test_every_staged_node_integrates_to_its_sdcs(carbon_table):
    integral = solid_angle_integral(carbon_table.theta_rad, carbon_table.scaled_ddcs_mb_sr)
    np.testing.assert_allclose(integral, carbon_table.scaled_sdcs_mb, rtol=1.0e-12)


def test_refinement_keeps_library_nodes_and_inserts_geometric_sub_nodes(carbon_table):
    arrays = synthetic_bremslib_arrays()
    theta = carbon_table.theta_rad
    raw = arrays["ddcs_mb_sr"].astype(float).reshape(SYNTHETIC_T1_MEV.size, 13, theta.size)
    shape = raw / solid_angle_integral(theta, raw)[..., None]

    library = carbon_table.scaled_ddcs_mb_sr[:, LIBRARY_COLUMNS]
    np.testing.assert_allclose(carbon_table.incident_energy_keV[::4], SYNTHETIC_T1_MEV * 1.0e3)
    np.testing.assert_allclose(library[::4], shape * arrays["sdcs_mb"][..., None], rtol=1e-12)
    # The midpoint sub-node of the first interval: geometric mean, renormalized.
    midpoint = np.sqrt(shape[0] * shape[1])
    midpoint /= solid_angle_integral(theta, midpoint)[..., None]
    chi = np.sqrt(arrays["sdcs_mb"][0] * arrays["sdcs_mb"][1])
    np.testing.assert_allclose(carbon_table.incident_energy_keV[2], np.sqrt(10.0 * 20.0))
    np.testing.assert_allclose(library[2], midpoint * chi[:, None], rtol=1e-12)


def test_reduced_energy_sub_nodes_follow_the_library_scheme_at_library_rows(carbon_table):
    # The synthetic SDCS is linear in k/T1, which the library's spline fit
    # reproduces, so at each library T1 the sub-nodes lie on that line and
    # the DDCS sub-nodes are that SDCS times the (k-independent) shape.
    x = carbon_table.nominal_reduced_energy
    np.testing.assert_array_equal(x[LIBRARY_COLUMNS], [0, *np.arange(1, 10) / 10, 0.95, 0.975, 1])
    t1 = carbon_table.incident_energy_keV[::4, None] / 1.0e3
    sdcs = carbon_table.scaled_sdcs_mb[::4]
    np.testing.assert_allclose(sdcs[:, 1:6], synthetic_scaled_sdcs(t1, x[1:6]), rtol=1e-12)
    ddcs = carbon_table.scaled_ddcs_mb_sr[::4]
    shape = ddcs[:, :1] / sdcs[:, :1, None]
    # Library DDCS are float32, so node shapes agree to about 1e-7.
    np.testing.assert_allclose(ddcs[:, 1:6], shape * sdcs[:, 1:6, None], rtol=1e-6)


def test_electron_electron_multiplies_every_node_by_one_plus_eta_over_z(carbon_table):
    from pyrite._bremslib_electron import electron_electron_factor

    full = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=6)
    reduced = np.broadcast_to(full.nominal_reduced_energy, full.scaled_sdcs_mb.shape).copy()
    reduced[:, -1] = full.top_reduced_energy
    factor = electron_electron_factor(6, full.incident_energy_keV / 1e3, reduced)
    np.testing.assert_allclose(
        full.scaled_sdcs_mb, carbon_table.scaled_sdcs_mb * factor, rtol=1e-14
    )
    np.testing.assert_allclose(
        full.scaled_ddcs_mb_sr, carbon_table.scaled_ddcs_mb_sr * factor[..., None], rtol=1e-14
    )
    integral = solid_angle_integral(full.theta_rad, full.scaled_ddcs_mb_sr)
    np.testing.assert_allclose(integral, full.scaled_sdcs_mb, rtol=1.0e-12)


def test_evaluation_reproduces_a_library_node(carbon_table):
    T_keV, reduced, theta_deg = 50.0, 0.4, 30.0
    k_eV = reduced * T_keV * 1.0e3
    got = _evaluate(carbon_table, T_keV, [k_eV], np.cos(np.radians(theta_deg)))[0, 0]

    theta = carbon_table.theta_rad
    shape = synthetic_shape(0.05, theta)
    expected_scaled = (
        synthetic_scaled_sdcs(0.05, reduced)
        * np.interp(np.radians(theta_deg), theta, shape)
        / solid_angle_integral(theta, shape)
    )
    expected = expected_scaled * 1.0e-27 * 36.0 / k_eV
    # The stored DDCS is float32, as in a released table.
    np.testing.assert_allclose(got, expected, rtol=1.0e-6)


def test_solid_angle_integral_of_ddcs_recovers_sdcs_off_grid(carbon_table):
    # Evaluated on the table's own theta grid the interpolant is piecewise
    # linear with its breakpoints there, so the exact linear-interpolant
    # integral is the whole integral.
    T_keV = np.array([13.7, 71.0, 188.0])
    k_eV = np.array([0.5e3, 3.3e3, 9.0e3, 12.9e3])
    sdcs = _evaluate(carbon_table, T_keV, k_eV)
    theta = carbon_table.theta_rad
    ddcs = np.stack(
        [_evaluate(carbon_table, T_keV, k_eV, np.full(T_keV.size, np.cos(t))) for t in theta],
        axis=-1,
    )
    integral = solid_angle_integral(theta, ddcs)
    positive = sdcs > 0.0
    assert positive.sum() > 6
    np.testing.assert_allclose(
        integral[positive], sdcs[positive], rtol=scaled_rtol(1.0e-10, eps_multiple=4096.0)
    )
    np.testing.assert_array_equal(integral[~positive], 0.0)


def test_cross_section_vanishes_above_the_kinematic_tip(carbon_table):
    got = _evaluate(carbon_table, 20.0, [19.99e3, 20.0e3, 20.01e3, 25.0e3])[0]
    assert got[0] > 0.0 and got[1] > 0.0
    np.testing.assert_array_equal(got[2:], 0.0)


def test_prepare_rejects_an_incomplete_node_grid():
    arrays = synthetic_bremslib_arrays()
    arrays["node_k_index"] = arrays["node_k_index"][::-1].copy()
    with pytest.raises(ValueError, match="every"):
        prepare_bremslib_table(arrays, atomic_number=6)


def test_mc_brem_weights_each_segment_by_its_emission_angle(monkeypatch, carbon_table):
    monkeypatch.setattr(brem, "_mu_total_inv_ang", _zero_mu)
    photon_eV = np.array([2.0e3, 20.0e3, 45.0e3])
    theta_obs = np.radians(119.0)
    density, length, T_keV = 0.1, 100.0, 60.0
    spectrum = brem.mc_brem_spectrum(
        _segments(T_keV, [0.0, 0.0, 1.0], length),
        photon_eV,
        composition=[("C", density)],
        theta_obs_rad=theta_obs,
        cross_section_model="bremslib",
        bremslib_tables={"C": carbon_table},
    )
    ddcs = _evaluate(carbon_table, T_keV, photon_eV, np.cos(theta_obs))[0]
    expected = density * 1.0e24 * length * 1.0e-8 * ddcs
    np.testing.assert_allclose(spectrum, expected, rtol=scaled_rtol(1.0e-12, eps_multiple=64.0))


def test_direction_average_matches_the_isotropic_sdcs_yield(monkeypatch, carbon_table):
    """Averaging the directional estimate over electron directions gives SDCS/(4 pi)."""
    monkeypatch.setattr(brem, "_mu_total_inv_ang", _zero_mu)
    photon_eV = np.array([2.0e3, 20.0e3, 45.0e3])
    n_dirs = 4000
    mu = -1.0 + (np.arange(n_dirs) + 0.5) * (2.0 / n_dirs)  # equal solid-angle cells
    v_hat = np.stack([np.sqrt(1.0 - mu**2), np.zeros(n_dirs), mu], axis=1)
    segments = _segments(60.0, v_hat)
    segments["Ne"] = n_dirs
    segments["elec_id"] = np.arange(n_dirs)
    spectrum = brem.mc_brem_spectrum(
        segments,
        photon_eV,
        composition=[("C", 0.1)],
        theta_obs_rad=0.0,
        cross_section_model="bremslib",
        bremslib_tables={"C": carbon_table},
    )
    sdcs = _evaluate(carbon_table, 60.0, photon_eV)[0]
    isotropic = 0.1 * 1.0e24 * 100.0 * 1.0e-8 * sdcs / (4.0 * np.pi)
    np.testing.assert_allclose(
        spectrum, isotropic, rtol=max(2.0e-5, 1.0e3 * float(np.finfo(REAL).eps))
    )


def test_forward_emission_exceeds_backward_at_high_energy(monkeypatch, carbon_table):
    monkeypatch.setattr(brem, "_mu_total_inv_ang", _zero_mu)
    photon_eV = np.array([50.0e3])

    def toward(v):
        return brem.mc_brem_spectrum(
            _segments(180.0, v),
            photon_eV,
            composition=[("C", 0.1)],
            n_hat=[0.0, 0.0, 1.0],
            cross_section_model="bremslib",
            bremslib_tables={"C": carbon_table},
        )[0]

    forward, backward = np.radians(30.0), np.radians(150.0)
    assert toward([np.sin(forward), 0.0, np.cos(forward)]) > 5.0 * toward(
        [np.sin(backward), 0.0, np.cos(backward)]
    )


def test_bremslib_requires_tables():
    with pytest.raises(ValueError, match="bremslib_tables"):
        brem.mc_brem_spectrum(
            _segments(60.0, [0.0, 0.0, 1.0]),
            np.array([1.0e3]),
            composition=[("C", 0.1)],
            cross_section_model="bremslib",
        )


def test_bremslib_requires_segment_directions(carbon_table):
    segments = _segments(60.0, [0.0, 0.0, 1.0])
    del segments["v_hat"]
    with pytest.raises(ValueError, match="v_hat"):
        brem.mc_brem_spectrum(
            segments,
            np.array([1.0e3]),
            composition=[("C", 0.1)],
            cross_section_model="bremslib",
            bremslib_tables={"C": carbon_table},
        )


def test_element_without_table_warns_and_emits_isotropic_eedl(monkeypatch):
    monkeypatch.setattr(brem, "_mu_total_inv_ang", _zero_mu)
    photon_eV = np.array([2.0e3, 20.0e3])
    segments = _segments(60.0, [0.0, 0.0, 1.0])
    with pytest.warns(RuntimeWarning, match="no BremsLib table supplied for C"):
        got = brem.mc_brem_spectrum(
            segments,
            photon_eV,
            composition=[("C", 0.1)],
            cross_section_model="bremslib",
            bremslib_tables={},
        )
    expected = brem.mc_brem_spectrum(
        segments, photon_eV, composition=[("C", 0.1)], cross_section_model="eedl"
    )
    np.testing.assert_allclose(got, expected, rtol=scaled_rtol(1.0e-12, eps_multiple=8.0))


def test_segments_outside_the_table_warn_and_emit_isotropic_eedl(monkeypatch, carbon_table):
    monkeypatch.setattr(brem, "_mu_total_inv_ang", _zero_mu)
    photon_eV = np.array([2.0e3, 20.0e3])
    inside = _segments(60.0, [0.0, 0.0, 1.0])
    outside = _segments(400.0, [0.0, 0.0, 1.0])  # the synthetic table stops at 200 keV
    both = {
        key: np.concatenate([inside[key], outside[key]])
        for key in ("r_mid", "v_hat", "L_ang", "E_keV")
    }
    both.update(elec_id=np.zeros(2, dtype=int), Ne=1, thickness_ang=100.0)

    kwargs = dict(composition=[("C", 0.1)], cross_section_model="bremslib")
    tables = {"C": carbon_table}
    with pytest.warns(RuntimeWarning, match="outside the BremsLib range"):
        got = brem.mc_brem_spectrum(both, photon_eV, bremslib_tables=tables, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        directional = brem.mc_brem_spectrum(inside, photon_eV, bremslib_tables=tables, **kwargs)
    isotropic = brem.mc_brem_spectrum(
        outside, photon_eV, composition=[("C", 0.1)], cross_section_model="eedl"
    )
    np.testing.assert_allclose(
        got, directional + isotropic, rtol=scaled_rtol(1.0e-12, eps_multiple=16.0)
    )


@pytest.mark.parametrize("nonuniform", [False, True])
def test_bremslib_spectrum_is_chunk_invariant(monkeypatch, carbon_table, nonuniform):
    monkeypatch.setattr(brem, "_mu_total_inv_ang", _zero_mu)
    rng = np.random.default_rng(87)
    n = 37
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    segments = _segments(60.0, v)
    segments["E_keV"] = rng.uniform(12.0, 190.0, n)
    photon_eV = np.linspace(0.5e3, 150.0e3, 23)
    if nonuniform:
        # Resolve the adopted policy, including segment endpoints inside the band.
        from pyrite._continuum_grid import automatic_continuum_grid

        photon_eV = automatic_continuum_grid("hopg", 190.0e3)
    kwargs = dict(
        composition=[("C", 0.1)],
        cross_section_model="bremslib",
        bremslib_tables={"C": carbon_table},
    )
    whole = brem.mc_brem_spectrum(segments, photon_eV, **kwargs)
    pieces = brem.mc_brem_spectrum(segments, photon_eV, chunk=5, **kwargs)
    np.testing.assert_allclose(pieces, whole, rtol=scaled_rtol(1.0e-12, eps_multiple=64.0))


def test_bremslib_spectrum_adds_over_electron_blocks(monkeypatch, carbon_table):
    """Streamed blocks sum to the joined population within summation order (#1305).

    On CUDA the cells are FP32; an FP32 per-thread segment sum made the joined
    call and the block sum differ by ~1e-6 of peak at this size (2.4e-5 at the
    47M segments of hopg 300 keV), far above the FP64 accumulation tolerance.
    """
    monkeypatch.setattr(brem, "_mu_total_inv_ang", _zero_mu)
    rng = np.random.default_rng(1305)
    n_electrons, per_electron = 20_000, 4
    n = n_electrons * per_electron
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    segments = _segments(60.0, v)
    segments["E_keV"] = rng.uniform(12.0, 190.0, n)
    segments["L_ang"] = rng.uniform(10.0, 200.0, n)
    segments["elec_id"] = np.repeat(np.arange(n_electrons), per_electron)
    segments["Ne"] = n_electrons
    photon_eV = np.linspace(0.5e3, 150.0e3, 23)
    kwargs = dict(
        composition=[("C", 0.1)],
        cross_section_model="bremslib",
        bremslib_tables={"C": carbon_table},
        electron_limit=n_electrons,
    )
    whole = to_host(brem.mc_brem_spectrum(segments, photon_eV, **kwargs))
    blocks = np.zeros_like(whole)
    for first, stop in ((0, 7), (7, 3_000), (3_000, 12_345), (12_345, n_electrons)):
        rows = slice(first * per_electron, stop * per_electron)
        block = {key: value[rows] if key in _ROW_KEYS else value for key, value in segments.items()}
        blocks += to_host(brem.mc_brem_spectrum(block, photon_eV, **kwargs))
    assert whole.dtype == np.float64
    np.testing.assert_allclose(blocks, whole, rtol=0.0, atol=1.0e-10 * np.abs(whole).max())


_ROW_KEYS = ("r_mid", "v_hat", "L_ang", "E_keV", "elec_id")


def test_angle_integrated_selector_returns_the_bremslib_sdcs(carbon_table):
    T_keV = np.array([30.0, 150.0])
    photon_eV = np.array([1.0e3, 25.0e3])
    got = to_host(
        brem._bremsstrahlung_dsigma_dk(
            "C",
            T_keV,
            photon_eV,
            cross_section_model="bremslib",
            bremslib_tables={"C": carbon_table},
        )
    )
    np.testing.assert_allclose(got, _evaluate(carbon_table, T_keV, photon_eV), rtol=1e-12)


def test_nominal_reduced_energy_is_staged_once_not_uploaded_per_evaluation(
    carbon_table, monkeypatch
):
    # #832: the interpolation read the nominal nodes through ``xp.asarray`` on
    # every chunk; they are staged with the table, so evaluation uploads nothing.
    staged = stage_bremslib_table(carbon_table)
    np.testing.assert_array_equal(
        to_host(staged.nominal_reduced_energy), carbon_table.nominal_reduced_energy.astype(REAL)
    )
    assert staged.nominal_reduced_energy.dtype == staged.inner_reduced_energy.dtype
    energy = np.array([20.0, 50.0])
    state = bremslib_segment_state(staged, energy)
    grid = np.linspace(1.0e3, 1.9e4, 7)
    expected = to_host(evaluate_bremslib(staged, state, grid))
    uploads = []
    real_asarray = xp.asarray
    monkeypatch.setattr(
        xp, "asarray", lambda a, *args, **kw: uploads.append(a) or real_asarray(a, *args, **kw)
    )
    np.testing.assert_array_equal(to_host(evaluate_bremslib(staged, state, grid)), expected)
    assert not any(a is carbon_table.nominal_reduced_energy for a in uploads)
