"""Cached Rayleigh rejection envelope equals per-event construction bit for bit (#1877)."""

import numpy as np
import pytest

from pyrite.materials.crystal import HC_EV_ANG
from pyrite.materials.photon_differential import coherent_form_factor_table
from pyrite.montecarlo.transport import photon_scattering as ps
from pyrite.montecarlo.transport.photon_sampling import (
    MAX_REJECTIONS,
    UniformDraws,
    clipped_factor_table,
    cumulative_weights,
    incident_ray,
    scatter_direction,
    select_interval,
)

RAY = np.array([0.0, 0.0, 1.0])


def reference_rayleigh(table, energy_eV, uniforms):
    """The pre-#1877 sampler: clipped table and cumulative weights rebuilt per event."""
    ray = incident_ray(energy_eV, RAY)
    draws = UniformDraws(uniforms)
    limit = energy_eV / HC_EV_ANG
    grid, factor = clipped_factor_table(table, limit)
    low, high = grid[:-1], grid[1:]
    square_width = (high - low) * (high + low)
    ceiling = np.maximum(factor[:-1], factor[1:]) ** 2
    cumulative = cumulative_weights(square_width * ceiling)
    for _ in range(MAX_REJECTIONS):
        slot = select_interval(cumulative, next(draws))
        x = np.sqrt(low[slot] ** 2 + next(draws) * square_width[slot])
        delta = float(np.clip(2 * (x / limit) ** 2, 0, 2))
        acceptance = (np.interp(x, grid, factor) ** 2 / ceiling[slot]) * (1 + (1 - delta) ** 2) / 2
        if next(draws) < acceptance:
            outgoing, _ = scatter_direction(ray, delta, 2 * np.pi * next(draws))
            return outgoing, delta, draws.count
    raise RuntimeError


def assert_same(element, table, energies, uniforms):
    for energy in energies:
        for stream in uniforms:
            got = ps.sample_rayleigh(element, float(energy), RAY, iter(stream))
            ref = reference_rayleigh(table, float(energy), iter(stream))
            assert got.photon_direction.tobytes() == ref[0].tobytes()
            assert (got.one_minus_cosine, got.draws_used) == ref[1:]


def knot_energies(knots, picks):
    """Energies whose limit lands on, just below and just above chosen knots."""
    out = []
    for x in knots[picks]:
        energy = x * HC_EV_ANG
        out += [energy, np.nextafter(energy, 0.0), np.nextafter(energy, np.inf), energy * 1.0001]
    return [e for e in out if 100.0 <= e <= 1e8 and e / HC_EV_ANG > knots[1]]


@pytest.mark.parametrize("element", ["C", "Si", "W"])
def test_cached_envelope_matches_reference_at_knot_prefixes(element):
    table = coherent_form_factor_table(element)
    knots = table[0]
    energies = knot_energies(knots, [2, 3, len(knots) // 3, len(knots) // 2]) + [8e3, 6e4, 1e5]
    rng = np.random.default_rng(17)
    streams = [rng.random(64) for _ in range(24)]
    # The last representable draw exercises the clipped threshold of the final slot.
    streams.append(np.r_[np.nextafter(1.0, 0.0), rng.random(63)])
    assert_same(element, table, energies, streams)


def test_cached_envelope_skips_zero_mass_intervals(monkeypatch):
    knots = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    factors = np.array([2.0, 0.0, 0.0, 1.5, 0.0, 0.0])
    table = (knots, factors)
    monkeypatch.setattr(ps, "coherent_form_factor_table", lambda _element: table)
    try:
        energies = [k * HC_EV_ANG for k in (0.75, 1.0, 1.25, 1.75, 2.0, 2.5)]
        rng = np.random.default_rng(3)
        streams = [rng.random(256) for _ in range(32)]
        streams.append(np.r_[np.nextafter(1.0, 0.0), rng.random(255)])
        assert_same("synthetic", table, energies, streams)
    finally:
        ps._RAYLEIGH_PREFIXES.clear()
