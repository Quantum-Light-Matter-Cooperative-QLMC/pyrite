"""Conservative common-grid sums and explicit support/acceptance contracts."""

import numpy as np
import pytest

from pyrite.results import CxrSpectra, Result, SpectralDensity, TotalSpectrum
from pyrite.units import Q_


def _result(*, coherent=True):
    return Result(
        cxr=CxrSpectra(
            SpectralDensity([100.0, 300.0], [2.0, 4.0]),
            SpectralDensity([100.0, 300.0], [10.0, 10.0]) if coherent else None,
        ),
        brem=SpectralDensity([200.0, 400.0, 800.0], [1.0, 1.0, 1.0]),
        characteristic=SpectralDensity(
            [100.0, 300.0],
            [3.0, 5.0],
            sampling="bin-mean",
            bin_edges_eV=[50.0, 200.0, 350.0],
        ),
        channeling=SpectralDensity([100.0, 300.0], [0.5, 0.5]),
        transition=SpectralDensity([100.0, 300.0], [0.25, 0.25]),
        case={"domega_sr": 0.1},
        provenance={},
    )


def test_mixed_native_sampling_common_grid_and_mass_conservation():
    result = _result()
    # [200,250] and [250,300] are supported by all five families.
    total = result.total_spectrum([200.0, 250.0, 300.0])
    assert isinstance(total, TotalSpectrum)
    assert set(total.components) == {"cxr", "brem", "characteristic", "channeling", "transition"}
    assert total.normalization == "source"
    assert total.mode == "incoherent"
    # CXR mean 3.25,3.75; brem 1; characteristic 5; CR .5; TR .25.
    expected = np.array([10.0, 10.5])
    np.testing.assert_allclose(total.mean_density, expected)
    np.testing.assert_allclose(total.mass, 50.0 * expected)
    np.testing.assert_array_equal(total.fully_supported, [True, True])
    np.testing.assert_allclose(total.photon_energy_eV, [225.0, 275.0])
    assert total.total == pytest.approx(2550.0)
    assert total.total == pytest.approx(result.integrated_yield()["total"].total)
    window = result.integrated_yield((200.0, 300.0))["total"]
    assert total.mass.sum() == pytest.approx(window.inside)
    assert total.below == pytest.approx(window.below)
    assert total.above == pytest.approx(window.above)
    np.testing.assert_allclose(total.represented_density, total.mean_density)


def test_clipped_support_does_not_invent_zero_emission():
    result = _result()
    edges = [0.0, 50.0, 100.0, 200.0, 250.0, 300.0, 400.0, 800.0, 900.0]
    with pytest.raises(ValueError, match="beyond the declared"):
        result.total_spectrum(edges)
    total = result.total_spectrum(edges, boundary="clip")
    np.testing.assert_array_equal(
        total.fully_supported, [False, False, False, True, True, False, False, False]
    )
    # At [50,100] only characteristic is supported; at [400,800] only brem.
    np.testing.assert_allclose(total.represented_density[[1, 6]], [3.0, 1.0])
    assert np.isnan(total.mean_density[1])
    assert np.isnan(total.mean_density[6])
    assert np.isnan(total.represented_density[[0, 7]]).all()
    np.testing.assert_allclose(total.components["brem"].supported_width_eV[:3], 0)
    assert total.mass.sum() == pytest.approx(total.total)
    assert total.total == pytest.approx(result.integrated_yield()["total"].total)
    assert total.below == pytest.approx(0)
    assert total.above == pytest.approx(0)
    np.testing.assert_allclose(total.quantify().density.magnitude, total.mean_density)
    np.testing.assert_allclose(
        total.quantify(represented=True).density.magnitude, total.represented_density
    )


def test_modes_are_alternatives_and_optional_families_can_be_absent():
    result = _result()
    incoherent = result.total_spectrum([200, 300])
    coherent = result.total_spectrum([200, 300], mode="coherent")
    assert coherent.mass[0] - incoherent.mass[0] == pytest.approx(650.0)
    assert coherent.mode == "coherent"
    with pytest.raises(ValueError, match="coherent spectrum is not available"):
        _result(coherent=False).total_spectrum([200, 300], mode="coherent")
    simple = Result(cxr=result.cxr, brem=result.brem, case=result.case, provenance={})
    assert set(simple.total_spectrum([200, 300]).components) == {"cxr", "brem"}


def test_quantity_edges_and_explicit_acceptance_current_energy():
    result = _result()
    edges = Q_(np.array([0.2, 0.25, 0.3]), "keV")
    total = result.total_spectrum(edges)
    view = total.quantify().to_energy("keV")
    np.testing.assert_allclose(view.photon_energy_edges.magnitude, [0.2, 0.25, 0.3])
    np.testing.assert_allclose(view.density.magnitude, total.mean_density * 1000)
    assert view.sampling == "bin-mean"
    assert not view.acceptance_applied
    with pytest.raises(ValueError, match="assume_uniform=True"):
        result.accepted_total_spectrum(edges)
    accepted = result.accepted_total_spectrum(edges, assume_uniform=True)
    assert accepted.acceptance_applied
    assert accepted.accepted_solid_angle_sr == 0.1
    assert accepted.normalization == "source"
    assert accepted.measure == "per_energy"
    np.testing.assert_allclose(accepted.density.magnitude, total.mean_density * 0.1)
    rate = accepted.rate(current=Q_(1, "nA")).to_energy("keV")
    expected = total.mean_density * 0.1 * 1000 * 1e-9 / 1.602176634e-19
    np.testing.assert_allclose(rate.density.magnitude, expected)
    assert rate.count_basis == "photons_per_second"
    with pytest.raises(ValueError, match="expected energy"):
        result.total_spectrum(Q_(np.array([1, 2]), "mm"))


@pytest.mark.parametrize("edges", [[200], [200, 200], [300, 200], [200, np.nan]])
def test_invalid_target_edges_refuse(edges):
    with pytest.raises(ValueError, match="target edges"):
        _result().total_spectrum(edges)


def test_total_is_detached_from_native_spectra_and_component_mapping():
    result = _result()
    total = result.total_spectrum([200, 300])
    mass = total.mass.copy()
    result.cxr.incoherent.density[:] = 0.0
    np.testing.assert_array_equal(total.mass, mass)
    assert not total.edges_eV.flags.writeable
    with pytest.raises(TypeError):
        total.components["other"] = total.components["cxr"]
