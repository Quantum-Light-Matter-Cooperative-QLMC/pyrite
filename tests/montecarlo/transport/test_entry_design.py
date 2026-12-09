"""Independent source-law and fixed-prefix checks for the #1898 pilot."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from math import cos, erf, erfc, exp, log, pi, radians, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from pyrite.montecarlo.runner.block_transport import transport_electron_blocks
from pyrite.montecarlo.transport.api import _simulate_trajectories
from pyrite.montecarlo.transport.beam_entry import initial_beam_positions, initial_energies_keV
from pyrite.montecarlo.transport.entry_design import (
    EntryDesign,
    condition_rectangular_positions,
    make_entry_design,
)
from pyrite.montecarlo.transverse import TransverseDistribution, resolve_transverse_distribution


@pytest.mark.parametrize("method", ["iid", "stratified", "sobol", "halton"])
def test_fixed_source_prefix(method):
    design = make_entry_design(method, 128, 729, 3)
    replay = make_entry_design(method, 128, 729, 3)
    for start, stop in [(96, 128), (0, 27), (27, 96), (27, 96)]:
        np.testing.assert_array_equal(design.rows(start, stop - start), replay.points[start:stop])
    assert np.all((design.points > 0) & (design.points < 1))
    assert not np.array_equal(design.points, make_entry_design(method, 128, 729, 4).points)
    assert design.continuation_seed(1) != design.continuation_seed(0)
    assert design.provenance()["prefix"] == [0, 128]
    if method in {"stratified", "sobol"}:
        expected = np.broadcast_to(np.arange(128)[:, None], (128, 6))
        np.testing.assert_array_equal(np.sort((design.points * 128).astype(int), axis=0), expected)
    with pytest.raises(ValueError, match="outside"):
        design.rows(127, 2)


def test_grazing_hit_probability_and_conditional_twiss_law():
    tilt = radians(85)
    sigma_mm = 1 / (2 * sqrt(2 * log(2)))
    beam = resolve_transverse_distribution(
        TransverseDistribution(
            normalized_emittance_x_mm_mrad=sigma_mm**2 * 0.34766,
            beta_twiss_x_m=1,
            alpha_twiss_x=-1.2,
        ),
        energy_keV=30,
    )
    # Use the actual resolved width for the physical comparison.
    sigma_mm = beam.x.sigma_position_mm
    limits = (0.5 * cos(tilt) / sigma_mm, 0.5 / sigma_mm)
    probability = erf(limits[0] / sqrt(2)) * erf(limits[1] / sqrt(2))
    n = 2**14
    design = make_entry_design("sobol", n, 729, 3)
    conditioned, weight = condition_rectangular_positions(design, limits)
    assert weight == pytest.approx(probability, abs=1e-15)

    def sample(source):
        return initial_beam_positions(
            0,
            n,
            transverse_distribution=asdict(beam),
            beam_fwhm_mm=None,
            beam_fwhm_y_mm=None,
            tilt_polar_rad=tilt,
            tilt_azim_rad=0.0,
            groove=None,
            entry_design=source,
        )

    positions, _, _ = sample(design)
    hits = np.all(np.abs(positions[:, :2]) <= 5e6, axis=1)
    # An aligned rectangle cuts contiguous intervals in the first Sobol plane.
    assert np.mean(hits) == pytest.approx(probability, abs=8 / n)
    positions, slopes, _ = sample(conditioned)
    assert np.all(np.abs(positions[:, :2]) <= 5e6)
    x_mm, y_mm = (positions[:, :2] * np.array([cos(tilt), 1]) / 1e7).T
    # Integration by parts of z² times the Gaussian density on [-limit, limit].
    for position, limit in zip((x_mm, y_mm), limits, strict=True):
        density = exp(-(limit**2) / 2) / sqrt(2 * pi)
        second_moment = 1 - 2 * limit * density / erf(limit / sqrt(2))
        assert np.mean((position / sigma_mm) ** 2) == pytest.approx(second_moment, rel=0.001)
    residual = slopes[0] * beam.x.beta_twiss_mm_per_rad + beam.x.alpha_twiss * x_mm
    residual /= sigma_mm
    assert np.std(residual) == pytest.approx(1, abs=0.002)
    assert np.corrcoef(x_mm, residual)[0, 1] == pytest.approx(0, abs=0.002)
    # The same conditioned position drives the correlated part of the slope.
    assert np.cov(x_mm, slopes[0], ddof=0)[0, 1] == pytest.approx(
        -beam.x.alpha_twiss * np.var(x_mm) / beam.x.beta_twiss_mm_per_rad, rel=0.03
    )


def test_energy_clamp_retains_endpoint_mass():
    tail_mass = erfc(6 / sqrt(2)) / 2
    tail_edge, interior_edge = tail_mass * np.array([0.99, 1.01])
    probabilities = [
        0,
        tail_edge,
        interior_edge,
        ndtr(-5.9),
        ndtr(5.9),
        1 - interior_edge,
        1 - tail_edge,
        1,
    ]
    points = np.full((len(probabilities), 6), 0.5)
    points[:, 4] = probabilities
    design = EntryDesign("probe", 0, 0, points)
    energies = initial_energies_keV(30, len(points), 0, 0.01, entry_design=design)
    low, high = 30 * (1 + 0.01 * np.array([-6, 6]))
    np.testing.assert_array_equal(energies[[0, 1, 6, 7]], [low, low, high, high])
    np.testing.assert_allclose(energies[[3, 4]], 30 * (1 + 0.01 * np.array([-5.9, 5.9])), atol=1e-7)
    assert low < energies[2] < energies[3] < energies[4] < energies[5] < high


@pytest.mark.parametrize("limits", [(1e-12, 1.0), (1e-20, 1e-15), (12.0, 12.0)])
def test_conditional_position_quantiles_against_integrated_density(limits):
    probabilities = np.array([2.0**-53, 1e-5, 0.25, 0.5, 0.75, 1 - 1e-5, 1 - 2.0**-53])
    points = np.full((len(probabilities), 6), 0.5)
    points[:, :2] = probabilities[:, None]
    conditioned, weight = condition_rectangular_positions(
        EntryDesign("probe", 0, 0, points), limits
    )
    positions, _, _ = initial_beam_positions(
        0,
        len(points),
        transverse_distribution=None,
        beam_fwhm_mm=2 * sqrt(2 * log(2)),
        beam_fwhm_y_mm=None,
        tilt_polar_rad=0,
        tilt_azim_rad=0,
        groove=None,
        entry_design=conditioned,
    )

    # Integrate in units of the half-width so tiny windows retain resolution.
    def density(t, width):
        return exp(-0.5 * (width * t) ** 2)

    normalization = 1.0
    for axis, limit in enumerate(limits):
        options = {"args": (limit,), "epsabs": 1e-13, "epsrel": 1e-13}
        mass, _ = quad(density, -1, 1, **options)
        normalization *= limit * mass / sqrt(2 * pi)
        scaled = positions[:, axis] / 1e7 / limit
        assert np.all(np.abs(scaled) < 1)
        assert np.all(np.diff(scaled) > 0)
        actual = [quad(density, -1, z, **options)[0] / mass for z in scaled]
        np.testing.assert_allclose(actual, probabilities, atol=2e-14, rtol=0)
    assert weight == pytest.approx(normalization, rel=2e-14, abs=0)


@pytest.mark.parametrize(
    ("limits", "error"),
    [((0.0, 1.0), "positive"), ((1e-200, 1e-200), "below probability resolution")],
)
def test_conditioned_design_refuses_empty_or_unrepresentable_overlap(limits, error):
    design = make_entry_design("iid", 1, 729, 3)
    with pytest.raises(ValueError, match=error):
        condition_rectangular_positions(design, limits)


def test_hit_conditioned_iid_joint_source_matches_rejection():
    energy, spread = 30.0, 0.02
    tilt = radians(60)
    beam = resolve_transverse_distribution(
        TransverseDistribution(
            normalized_emittance_x_mm_mrad=0.08,
            beta_twiss_x_m=1.0,
            alpha_twiss_x=-1.2,
            normalized_emittance_y_mm_mrad=0.14,
            beta_twiss_y_m=0.7,
            alpha_twiss_y=0.7,
        ),
        energy_keV=energy,
    )
    sigma = np.array([beam.x.sigma_position_mm, beam.y.sigma_position_mm])
    beta = np.array([beam.x.beta_twiss_mm_per_rad, beam.y.beta_twiss_mm_per_rad])
    alpha = np.array([beam.x.alpha_twiss, beam.y.alpha_twiss])
    half_width_mm = np.array([0.8, 0.45])
    projection = np.array([cos(tilt), 1])
    limits = half_width_mm * projection / sigma

    n = 2**15
    design = make_entry_design("iid", n, 21, 9)
    conditioned, weight = condition_rectangular_positions(design, tuple(limits))
    positions, slopes, _ = initial_beam_positions(
        0,
        n,
        transverse_distribution=asdict(beam),
        beam_fwhm_mm=None,
        beam_fwhm_y_mm=None,
        tilt_polar_rad=tilt,
        tilt_azim_rad=0.0,
        groove=None,
        entry_design=conditioned,
    )
    assert np.all(np.abs(positions[:, :2]) <= half_width_mm * 1e7)
    energies = initial_energies_keV(energy, n, 0, spread, entry_design=conditioned)
    observed = np.column_stack(
        (
            positions[:, :2] * projection / (1e7 * sigma),
            np.stack(slopes, axis=1) * beta / sigma,
            (energies / energy - 1) / spread,
        )
    )

    # Independently draw the full Gaussian phase space and reject projected misses.
    gaussian = np.random.default_rng(462).standard_normal((2**17, 5))
    projected_mm = gaussian[:, :2] * sigma / projection
    hit = np.all(np.abs(projected_mm) <= half_width_mm, axis=1)
    reference = gaussian[hit]
    reference[:, 2:4] -= alpha * reference[:, :2]
    reference[:, 4] = np.clip(reference[:, 4], -6, 6)
    assert abs(hit.mean() - weight) < 6 * sqrt(weight * (1 - weight) / len(hit))

    # Compare marginal means, variances and cross moments, including both
    # Twiss correlations and energy independence, within six sampling errors.
    left, right = np.triu_indices(5)
    observed = np.column_stack((observed, observed[:, left] * observed[:, right]))
    reference = np.column_stack((reference, reference[:, left] * reference[:, right]))
    standard_error = np.sqrt(
        observed.var(axis=0, ddof=1) / len(observed)
        + reference.var(axis=0, ddof=1) / len(reference)
    )
    np.testing.assert_array_less(
        np.abs(observed.mean(axis=0) - reference.mean(axis=0)), 6 * standard_error
    )


@pytest.mark.slow
@pytest.mark.parametrize("conditioned", [False, True])
def test_transport_block_and_retry_keep_global_primary_addresses(conditioned):
    size = 64
    tilt = radians(85)
    sigma_mm = 1 / (2 * sqrt(2 * log(2)))
    limits = (0.5 * cos(tilt) / sigma_mm, 0.5 / sigma_mm)

    def source():
        design = make_entry_design("sobol", size, 729, 3)
        return condition_rectangular_positions(design, limits)[0] if conditioned else design

    design = source()
    kw = dict(
        E0_keV=30,
        thickness_ang=500,
        element="Si",
        n_atoms_per_ang3=0.05,
        elastic_model="sr",
        radiative_model="uncoupled",
        crystal_width_mm=1,
        crystal_height_mm=1,
        beam_fwhm_mm=1,
        energy_spread_frac=0.01,
        tilt_polar_rad=tilt,
        seed=design.continuation_seed(0),
        transport_core="per-electron",
        _entry_design=design,
    )

    def simulate(start, stop):
        return _simulate_trajectories(Ne=stop - start, _electron_start=start, **kw)

    whole = simulate(0, size)
    if conditioned:
        assert whole["n_missed"] == 0
    else:
        assert 0 < whole["n_missed"] < size
    kw["_entry_design"] = source()
    resumed = simulate(13, 24)
    np.testing.assert_array_equal(resumed["initial_r_ang"], whole["initial_r_ang"][13:24])
    for block_size in (11, 32):
        split = transport_electron_blocks(simulate, size, block_size, seed=kw["seed"], bunch={})
        assert split["n_missed"] == whole["n_missed"]
        assert split["beam_entry"] == whole["beam_entry"]
        for name in ("initial_r_ang", "initial_E_keV", "E_keV", "L_ang", "electron_id"):
            np.testing.assert_array_equal(split[name], whole[name], err_msg=name)

    # Independent workers receive only the serialized source/stream record.
    metadata = json.loads(json.dumps(whole["beam_entry"]["entry_design"]))

    def on_worker(bounds):
        start, stop = bounds
        regenerated = make_entry_design(
            metadata["generator"], metadata["prefix"][1], metadata["seed"], metadata["scramble"]
        )
        if metadata["position_limits_sigma"] is not None:
            regenerated, _ = condition_rectangular_positions(
                regenerated, tuple(metadata["position_limits_sigma"])
            )
        return _simulate_trajectories(
            Ne=stop - start,
            _electron_start=start,
            **(kw | {"_entry_design": regenerated, "seed": metadata["transport_seed"]}),
        )

    ranges = [(44, 64), (0, 13), (24, 44), (13, 24), (13, 24)]
    with ThreadPoolExecutor(2) as pool:
        for (start, stop), part in zip(ranges, pool.map(on_worker, ranges), strict=True):
            selected = (whole["electron_id"] >= start) & (whole["electron_id"] < stop)
            np.testing.assert_array_equal(part["initial_r_ang"], whole["initial_r_ang"][start:stop])
            np.testing.assert_array_equal(part["L_ang"], whole["L_ang"][selected])

    kw["seed"] = design.continuation_seed(1)
    independent = simulate(0, size)
    np.testing.assert_array_equal(independent["initial_r_ang"], whole["initial_r_ang"])
    np.testing.assert_array_equal(independent["initial_E_keV"], whole["initial_E_keV"])
    assert not np.array_equal(independent["L_ang"], whole["L_ang"])
