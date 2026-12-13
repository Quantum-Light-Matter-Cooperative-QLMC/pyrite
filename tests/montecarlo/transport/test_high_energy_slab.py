"""FP64 reference histories. Validation: high-energy-slab"""

import numpy as np
import pytest

from pyrite._seltzer_berger_table import SeltzerBergerTable
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from pyrite.montecarlo.transport.scattering import pack_elsepa_tables
from pyrite.validation.high_energy_slab import Slab, join_elastic, track
from tests.helpers.bremslib import synthetic_bremslib_arrays


def elastic(energies, mu, sigma=1e-40):
    return dict(
        energy_eV=np.array(energies),
        total_elastic_cm2=np.full(len(energies), sigma),
        mu=np.array(mu),
        dcs_cm2_sr=np.tile(2 - np.array(mu), (len(energies), 1)),
    )


def test_join_preserves_linear_angular_law():
    low = elastic([1e4, 1e8], [0.0, 0.4, 1.0])
    high = elastic([3e8, 1e9], [0.0, 1e-12, 0.5, 1.0])
    merged = join_elastic(low, high)
    np.testing.assert_array_equal(merged["energy_eV"], [1e4, 1e8, 3e8, 1e9])
    np.testing.assert_array_equal(merged["mu"], [0.0, 1e-12, 0.4, 0.5, 1.0])
    for row in merged["dcs_cm2_sr"]:
        np.testing.assert_allclose(row, 2 - merged["mu"])
    with pytest.raises(ValueError, match="100 MeV"):
        join_elastic(low, low)


def slab(chi=1e-30, sigma=1e-40):
    arrays = synthetic_bremslib_arrays(np.array([0.01, 1.0, 100.0]))
    arrays["sdcs_mb"] *= 1e-30
    brem = prepare_bremslib_table(arrays, atomic_number=6)
    sb = SeltzerBergerTable(
        np.array([100.0, 10000.0]), np.array([0.0, 1.0]), np.full((6, 2, 2), chi)
    )
    packed = pack_elsepa_tables([[elastic([1e4, 1e10], [0.0, 0.5, 1.0], sigma)]], [[1e23]])
    return Slab(packed[3:], np.array([1e4, 1e10]), np.array([1.0, 1.0]), brem, sb, 0.1, 0.0, None)


def test_slab_exact_loss_handoff_and_stop():
    material = slab()
    for thickness, fate, terminal in [(0.0, 0, 1.01e8), (2e6, 0, 9.9e7), (3e4, 2, 1e4)]:
        start = 1.01e8 if fate == 0 else 3e4
        result = track(material, start, thickness, np.random.default_rng(440), fraction=0.2)
        assert result.fate == fate
        assert result.terminal_eV == pytest.approx(terminal, abs=1e-6)
        assert result.path_ang == pytest.approx(start - terminal, abs=1e-6)
        assert result.elastic_count == 0 and not result.photons
    with pytest.raises(ValueError, match="coverage"):
        track(material, 1.01e10, 1.0, np.random.default_rng(1))


def test_first_hard_clock_and_continuous_loss_units():
    # Constant chi gives an analytic hard hazard. Bracket the first event
    # by moving the exit face, using the same exponential deviate.
    material = slab(3000.0)
    start = 1e9
    beta2 = 1 - (1 + start / 510998.95) ** -2
    scale = 1e23 * 1e-8 * 1e-27 * 6**2 * 3000 / beta2
    distance = np.random.default_rng(440).exponential() / (scale * np.log(start / 1000.0))
    before = track(material, start, distance - 1, np.random.default_rng(440))
    after = track(material, start, distance + 1, np.random.default_rng(440))
    assert not before.photons
    assert len(after.photons) == 1
    assert after.photons[0][0] == pytest.approx(start - distance * (1 + scale * 1000), abs=1e-6)


def test_coupled_energy_and_path_closure():
    hist = np.zeros(1000)
    material = slab(3000.0, 1e-20)
    result = track(material, 1e9, 1e6, np.random.default_rng(440), track_um=hist)
    assert result == track(material, 1e9, 1e6, np.random.default_rng(440))
    assert result.fate == 1 and result.cos_exit < 0
    assert result.elastic_count and result.photons
    # Multiple elastic collisions precede the first hard event for this seed.
    straight = track(slab(3000.0), 1e9, 1e6, np.random.default_rng(440))
    assert result.photons[0][0] == pytest.approx(straight.photons[0][0], abs=1e-6)
    assert hist.sum() == pytest.approx(result.path_ang * 1e-4, rel=1e-12)
    total = result.terminal_eV + result.continuous_eV
    for t, k, cosine in result.photons:
        assert 1e3 <= k <= t and -1 <= cosine <= 1
        total += k
    assert total == pytest.approx(1e9, abs=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize(("element", "thickness"), [("Si", 1e7), ("W", 1e6)])
def test_real_slab(element, thickness):
    import os

    from pyrite.validation.high_energy_slab import benchmark_slab

    if os.environ.get("PYRITE_EXTERN_CODES_TESTS") != "1":
        pytest.skip("requires installed reference tables and Fortran generators")
    material = benchmark_slab(element, 1e10)
    for energy in (3e8, 1e9, 1e10):
        # Seed 443 exercises hard emission for both elements.
        result = track(material, energy, thickness, np.random.default_rng(443))
        assert result.elastic_count and result.photons
        assert result.path_ang >= thickness and result.fate == 0
        photons = sum(k for _, k, _ in result.photons)
        assert abs(result.terminal_eV + result.continuous_eV + photons - energy) < 1e-4


def test_side_exit_before_collision():
    from pyrite.validation.high_energy_slab import _advance

    pos = np.array([0.0, 0.0, 1.0])
    d = np.array([1.0, 0.0, 0.0])
    result = _advance(
        pos, d, 1e6, 6e7, 1e9, 1.0, slab().elastic, np.random.default_rng(440), np.zeros(1), 1e9
    )
    assert result == (5e7, 0, 3)
    np.testing.assert_array_equal(pos, [5e7, 0, 1])
