"""Electron energy-only partition above 100 MeV. Validation: seltzer-berger-partition"""

import numpy as np
import pytest

from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from pyrite.montecarlo.transport.hard_radiative import (
    build_radiative_partition,
    sample_hard_radiative_photon,
)
from pyrite.validation.brem_sources import SeltzerBergerTable
from tests.helpers.bremslib import synthetic_bremslib_arrays


@pytest.fixture
def tables():
    # The geometric midpoint (1 GeV) has chi = 4 mb for C and 1 mb elsewhere.
    chi = np.ones((6, 3, 2))
    chi[5] = [2.0, 8.0]
    sb = SeltzerBergerTable(np.array([100.0, 10000.0]), np.array([0.0, 0.25, 1.0]), chi)
    return prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=6), sb


@pytest.mark.parametrize("plasma", [0.0, 31.05])
def test_constant_spectrum_has_analytic_moments_and_quantiles(tables, plasma):
    low, sb = tables
    energy, cutoff = 1e9, 1234.5
    p = build_radiative_partition(low, energy, cutoff, seltzer_berger=sb, plasma_energy_eV=plasma)
    gamma = 1 + energy / 510998.95
    scale = 4e-27 * 6**2 / (1 - gamma**-2)
    a = gamma * plasma
    soft, total = cutoff, energy
    if a:
        soft -= a * np.arctan(cutoff / a)
        total -= a * np.arctan(energy / a)
    ratio = (energy**2 + a**2) / (cutoff**2 + a**2)
    np.testing.assert_allclose(p.soft_stopping_cs_eV_cm2, scale * soft, rtol=1e-11)
    np.testing.assert_allclose(p.hard_stopping_cs_eV_cm2, scale * (total - soft), rtol=1e-12)
    np.testing.assert_allclose(p.hard_rate_cs_cm2, scale * np.log(ratio) / 2, rtol=1e-12)
    for u in (0.0, 0.1, 0.5, 0.999):
        expected = np.sqrt((cutoff**2 + a**2) * ratio**u - a**2)
        np.testing.assert_allclose(p.sample_photon_energy(u), expected, rtol=1e-10)
    with pytest.raises(ValueError, match="angular"):
        sample_hard_radiative_photon(p, np.array([0.0, 0.0, 1.0]), 0.1, 0.2, 0.3)


def test_source_boundaries_do_not_extrapolate(tables):
    low, sb = tables
    # A short BremsLib table must still fail at exactly the 100 MeV handoff.
    with pytest.raises(ValueError, match="BremsLib"):
        build_radiative_partition(low, 1e8, 1e3, seltzer_berger=sb)
    with pytest.raises(ValueError, match="BremsLib"):
        build_radiative_partition(low, 3e8, 1e3)
    with pytest.raises(ValueError, match="Seltzer-Berger"):
        build_radiative_partition(low, np.nextafter(1e10, np.inf), 1e3, seltzer_berger=sb)
    for energy in (np.nextafter(1e8, np.inf), 3e8, 1e10):
        p = build_radiative_partition(low, energy, energy, seltzer_berger=sb)
        assert p.soft_stopping_cs_eV_cm2 == p.total_stopping_cs_eV_cm2 > 0
        assert p.hard_rate_cs_cm2 == 0
        with pytest.raises(ValueError, match="no hard photons"):
            p.sample_photon_energy(0.5)


@pytest.mark.parametrize(
    ("symbol", "mass", "estar"),
    [("Si", 28.0855, (12.98, 44.59, 135.5, 454.4)), ("W", 183.84, (42.54, 145.2, 439.8, 1472.0))],
)
def test_installed_spectrum_handoff_and_partition(symbol, mass, estar):
    """Use the same ESTAR RLOSS points and 1% gate as test_brem_source_comparison."""
    from pyrite.validation.brem_sources import SeltzerBergerUnavailableError, load_seltzer_berger
    from pyrite.xsgen._errors import TableNotFoundError
    from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables

    try:
        sb = load_seltzer_berger()
        low = load_bremsstrahlung_tables([symbol])[symbol]
    except (TableNotFoundError, SeltzerBergerUnavailableError) as exc:
        pytest.skip(str(exc))

    limit = build_radiative_partition(low, 1e8, 1e3)
    at = build_radiative_partition(low, 1e8, 1e3, seltzer_berger=sb)
    above = build_radiative_partition(low, np.nextafter(1e8, np.inf), 1e3, seltzer_berger=sb)
    np.testing.assert_array_equal(at.hard_cell_cs_cm2, limit.hard_cell_cs_cm2)
    # Preserve the #439 BremsLib / Seltzer-Berger first moment tolerance.
    assert abs(at.total_stopping_cs_eV_cm2 / above.total_stopping_cs_eV_cm2 - 1) < 0.06
    for energy, reference in zip((3e8, 1e9, 3e9, 1e10), estar, strict=True):
        for cutoff in (1e3, 0.25 * energy, 0.937 * energy):
            p = build_radiative_partition(low, energy, cutoff, seltzer_berger=sb)
            loss = p.soft_stopping_cs_eV_cm2 + p.hard_stopping_cs_eV_cm2
            np.testing.assert_allclose(loss * 6.02214076e23 / mass / 1e6, reference, rtol=0.01)
            assert np.all(p.hard_cell_cs_cm2 >= 0)
            assert cutoff <= p.sample_photon_energy(0.5) <= energy


def test_lpm_hard_rate_and_energy_sampling_share_one_spectrum(tables):
    low, sb = tables
    # A short X0 makes the suppressed region appreciable. No plasma here,
    # so the small-k spectrum is proportional to 1/sqrt(k).
    options = dict(seltzer_berger=sb, radiation_length_ang=3.504e7)
    energy = 1e10
    reference = build_radiative_partition(low, energy, 1e3, seltzer_berger=sb)
    p = build_radiative_partition(low, energy, 1e3, **options)
    assert p.hard_rate_cs_cm2 < reference.hard_rate_cs_cm2
    assert p.soft_stopping_cs_eV_cm2 < reference.soft_stopping_cs_eV_cm2
    assert p.total_stopping_cs_eV_cm2 < reference.total_stopping_cs_eV_cm2
    for u in (0.03, 0.5, 0.95):
        photon = p.sample_photon_energy(u)
        upper = build_radiative_partition(low, energy, photon, **options)
        np.testing.assert_allclose(upper.hard_rate_cs_cm2, (1 - u) * p.hard_rate_cs_cm2, rtol=1e-11)
        np.testing.assert_allclose(
            upper.total_stopping_cs_eV_cm2, p.total_stopping_cs_eV_cm2, rtol=1e-12
        )


def test_lpm_dielectric_overlap_in_partition(tables):
    from pyrite.montecarlo.transport.lpm import _LPM_EV_PER_ANG, _lpm_factor

    low, sb = tables
    energy, plasma, length, cutoff = 1e10, 80.3, 3.504e7, 1e6
    p = build_radiative_partition(
        low, energy, cutoff, seltzer_berger=sb, radiation_length_ang=length, plasma_energy_eV=plasma
    )
    # Integrate independently on a fine log-k grid. For this constant chi,
    # d sigma/d log k is proportional to the combined suppression factor.
    total = energy + 510998.95
    gamma = total / 510998.95
    scale = 6**2 * 8e-27 / (1 - gamma**-2)
    k = np.geomspace(cutoff, energy, 40001)
    suppression = _lpm_factor(k, total, 6, length * _LPM_EV_PER_ANG, plasma)
    spectrum = suppression / (1 + (gamma * plasma / k) ** 2)
    # 128 nodes per decade give a fractional step ~0.018 and O(step²)
    # linear interpolation error. Require 0.01% on both moments.
    np.testing.assert_allclose(
        p.hard_rate_cs_cm2, scale * np.trapezoid(spectrum, np.log(k)), rtol=1e-4
    )
    np.testing.assert_allclose(
        p.hard_stopping_cs_eV_cm2, scale * np.trapezoid(spectrum, k), rtol=1e-4
    )
    with pytest.raises(ValueError, match="LPM requires"):
        build_radiative_partition(
            low, 60000.0, 1000.0, radiation_length_ang=length, seltzer_berger=sb
        )


def test_bulk_tungsten_suppresses_photon_counts_more_than_energy():
    from pyrite.materials.radiation_length import radiation_length_ang
    from pyrite.validation.brem_sources import SeltzerBergerUnavailableError, load_seltzer_berger
    from pyrite.xsgen._errors import TableNotFoundError
    from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables

    try:
        sb = load_seltzer_berger()
        tungsten = load_bremsstrahlung_tables(["W"])["W"]
    except (TableNotFoundError, SeltzerBergerUnavailableError) as exc:
        pytest.skip(str(exc))

    # W, 19.3 g/cm³. This pins the model, not an experimental uncertainty.
    x0 = radiation_length_ang([("W", 19.3 * 0.602214076 / 183.84)])
    plasma = 28.816 * np.sqrt(19.3 * 74 / 183.84)
    options = dict(seltzer_berger=sb, plasma_energy_eV=plasma)
    base = build_radiative_partition(tungsten, 1e10, 1e3, **options)
    joint = build_radiative_partition(tungsten, 1e10, 1e3, radiation_length_ang=x0, **options)
    # Same numerical budget as the independent log-grid moment test.
    assert joint.hard_rate_cs_cm2 / base.hard_rate_cs_cm2 == pytest.approx(0.91470, rel=1e-4)
    assert joint.total_stopping_cs_eV_cm2 / base.total_stopping_cs_eV_cm2 == pytest.approx(
        0.99894, rel=1e-4
    )


@pytest.mark.parametrize(
    ("symbol", "plasma", "length"), [("Si", 31.05, 9.37e8), ("W", 80.3, 3.504e7)]
)
@pytest.mark.parametrize(
    "device", [False, pytest.param(True, marks=(pytest.mark.hardware, pytest.mark.slow), id="cuda")]
)
def test_upper_branch_kernel_panels(symbol, plasma, length, device):
    from pyrite.montecarlo.transport._jit_radiative import (
        radiative_moments_scalar,
        sample_hard_photon_energy_scalar,
    )
    from pyrite.validation.brem_sources import SeltzerBergerUnavailableError, load_seltzer_berger
    from pyrite.validation.high_energy_radiative import upper_branch_panels
    from pyrite.xsgen._errors import TableNotFoundError
    from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables

    try:
        sb = load_seltzer_berger()
        low = load_bremsstrahlung_tables([symbol])[symbol]
    except (TableNotFoundError, SeltzerBergerUnavailableError) as exc:
        pytest.skip(str(exc))
    # Bracket each held-out T by +/- 0.025 decade. Reserve 0.5% of the
    # full-track budget for the incident and reduced-energy interpolation.
    energies = np.array([3e8, 1e9])
    nodes = np.sort(np.r_[energies * 10**-0.025, energies * 10**0.025])
    packed = upper_branch_panels(low, sb, nodes, plasma, length)
    for energy in energies:
        cutoff = 1e4
        direct = build_radiative_partition(
            low,
            energy,
            cutoff,
            seltzer_berger=sb,
            plasma_energy_eV=plasma,
            radiation_length_ang=length,
        )
        args = (*packed, low.atomic_number, energy, cutoff)
        moments = radiative_moments_scalar(*args, plasma)
        np.testing.assert_allclose(
            moments,
            [
                direct.soft_stopping_cs_eV_cm2,
                direct.hard_rate_cs_cm2,
                direct.hard_stopping_cs_eV_cm2,
            ],
            rtol=0.005,
            atol=0,
        )
        quantiles = (0.02, 0.5, 0.98)
        if device:
            from tests.montecarlo.cascades.test_dielectric_radiative_cuda import _run_atom_cases

            cuda_rows = _run_atom_cases(
                packed, low.atomic_number, [(energy, cutoff, plasma, u) for u in quantiles]
            )
        for i, u in enumerate(quantiles):
            sampled = sample_hard_photon_energy_scalar(*args, u, plasma)
            np.testing.assert_allclose(sampled, direct.sample_photon_energy(u), rtol=0.005, atol=0)
            if device:
                np.testing.assert_allclose(
                    cuda_rows[i], [moments[0], moments[1], sampled], rtol=3e-7, atol=0
                )


def test_mixed_layer_cascade_kernel_switch_and_element_selection():
    from pyrite._seltzer_berger_table import SeltzerBergerTable
    from pyrite.montecarlo.transport._jit_radiative import (
        _sample_hard_photon,
        radiative_layer_moments_scalar,
    )
    from pyrite.validation.high_energy_radiative import prepare_electron_layer

    composition = [("Si", 0.04), ("W", 0.015)]
    arrays = synthetic_bremslib_arrays(np.array([1.0, 10.0, 100.0]))
    anchors = {
        symbol: prepare_bremslib_table(arrays, atomic_number=z)
        for symbol, z in [("Si", 14), ("W", 74)]
    }
    chi = np.ones((74, 3, 2))
    chi[73] *= np.array([1.0, 1.5, 2.0])[:, None]
    source = SeltzerBergerTable(np.array([100.0, 1000.0]), np.array([0.0, 0.25, 1.0]), chi)
    # Synthetic material with specified X0, for element selection and units.
    length = 1e8
    layer = prepare_electron_layer(composition, anchors, source, 1e6, [1e8, 3e8, 1e9], length)
    for energy in (np.nextafter(1e8, 0), 1e8, np.nextafter(1e8, np.inf), 3e8, 1e9):
        bank = layer.bank(energy, projectile="electron")
        cutoff = 1e4
        rates = np.empty(2)
        soft, rate = radiative_layer_moments_scalar(*bank[:-1], 0, energy, cutoff, rates, bank[-1])
        expected_soft = 0.0
        for i, (symbol, density) in enumerate(composition):
            direct = build_radiative_partition(
                anchors[symbol],
                energy,
                cutoff,
                seltzer_berger=source,
                plasma_energy_eV=bank[-1][0],
                radiation_length_ang=length if energy > 1e8 else None,
            )
            expected_soft += direct.soft_stopping_cs_eV_cm2 * density * 1e16
            np.testing.assert_allclose(
                rates[i], direct.hard_rate_cs_cm2 * density * 1e16, rtol=0.005, atol=0
            )
            target = rates[:i].sum() + rates[i] / 2
            k, z = _sample_hard_photon(
                target, 0.5, 0, *bank[:3], *bank[4:8], energy, cutoff, rates, bank[-1]
            )
            assert z == anchors[symbol].atomic_number
            np.testing.assert_allclose(k, direct.sample_photon_energy(0.5), rtol=0.005, atol=0)
        np.testing.assert_allclose(soft, expected_soft, rtol=0.005, atol=0)
        assert rate == pytest.approx(rates.sum(), abs=0)
    with pytest.raises(ValueError, match="outside"):
        layer.bank(np.nextafter(1e9, np.inf), projectile="electron")
    with pytest.raises(ValueError, match="requires an electron"):
        layer.bank(3e8, projectile="positron")


def test_candidate_panels_require_bulk_radiation_length(tables):
    from pyrite.validation.high_energy_radiative import upper_branch_panels

    low, sb = tables
    with pytest.raises(ValueError, match="radiation length"):
        upper_branch_panels(low, sb, [1e8, 1e9], 31.05, None)
