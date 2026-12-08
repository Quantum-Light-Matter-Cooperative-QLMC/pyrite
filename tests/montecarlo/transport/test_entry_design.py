"""Independent source-law and fixed-prefix checks for the #1898 pilot."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from math import cos, erf, log, radians, sqrt

import numpy as np
import pytest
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


@pytest.mark.parametrize("method", ["iid", "stratified", "sobol"])
def test_fixed_source_prefix(method):
    design = make_entry_design(method, 128, 729, 3)
    replay = make_entry_design(method, 128, 729, 3)
    for start, stop in [(96, 128), (0, 27), (27, 96), (27, 96)]:
        np.testing.assert_array_equal(design.rows(start, stop - start), replay.points[start:stop])
    assert np.all((design.points > 0) & (design.points < 1))
    assert not np.array_equal(design.points, make_entry_design(method, 128, 729, 4).points)
    assert design.continuation_seed(1) != design.continuation_seed(0)
    assert design.provenance()["prefix"] == [0, 128]
    if method != "iid":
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
    x_mm = positions[:, 0] * cos(tilt) / 1e7
    residual = slopes[0] * beam.x.beta_twiss_mm_per_rad + beam.x.alpha_twiss * x_mm
    residual /= sigma_mm
    assert np.std(residual) == pytest.approx(1, abs=0.002)
    assert np.corrcoef(x_mm, residual)[0, 1] == pytest.approx(0, abs=0.002)


def test_energy_clamp_retains_endpoint_mass():
    points = np.full((4, 6), 0.5)
    points[:, 4] = [0, ndtr(-5.9), ndtr(5.9), 1]
    design = EntryDesign("probe", 0, 0, points)
    energies = initial_energies_keV(30, 4, 0, 0.01, entry_design=design)
    np.testing.assert_allclose(energies, 30 * (1 + 0.01 * np.array([-6, -5.9, 5.9, 6])), atol=1e-7)


@pytest.mark.slow
def test_transport_block_and_retry_keep_global_primary_addresses():
    size = 64
    design = make_entry_design("sobol", size, 729, 3)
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
        tilt_polar_rad=radians(85),
        seed=design.continuation_seed(0),
        transport_core="per-electron",
        _entry_design=design,
    )

    def simulate(start, stop):
        return _simulate_trajectories(Ne=stop - start, _electron_start=start, **kw)

    whole = simulate(0, size)
    assert 0 < whole["n_missed"] < size
    replay = make_entry_design("sobol", size, 729, 3)
    kw["_entry_design"] = replay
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
