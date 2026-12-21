"""Offline synthetic anchors. No PXR/CBS source or experimental photon yields."""

import numpy as np
import pytest

from checks import cxr_detector_2080 as study


def _material(monkeypatch, photo, rayleigh, compton):
    def rates(energy):
        return {
            name: np.full_like(energy, rate, dtype=float)
            for name, rate in zip(
                study.foil.CHANNELS, (photo, rayleigh, compton, 0, 0), strict=True
            )
        }

    monkeypatch.setattr(study.foil, "carbon_epdl_coefficients_inv_mm", rates)
    monkeypatch.setattr(study, "coherent_form_factor", lambda _, x: np.ones_like(x))
    monkeypatch.setattr(study, "incoherent_scattering_function", lambda _, x: np.ones_like(x))
    monkeypatch.setattr(study, "_lines", lambda energy: [(282.0, 0.25)])


@pytest.mark.parametrize("conditional", [True, False])
def test_vacuum_and_disabled_are_exclusive(conditional):
    vacuum = study.score("vacuum", 1, 4096, 411, conditional=conditional)
    disabled = study.score("disabled", 1, 4096, 411, conditional=conditional)
    np.testing.assert_array_equal(vacuum, disabled)
    assert not vacuum[:, 1:].any()
    assert not vacuum[:, :, 0].any()
    if conditional:
        # Independent solid angle ratio of two cones. No normalization by hits.
        fraction = (1 - 20 / np.hypot(20, 2.922)) / (1 - 1 / np.hypot(1, 0.35))
        np.testing.assert_allclose(vacuum[:, 0, 1:], fraction / 4, rtol=1e-13)


def test_pure_absorber_no_second_direct_or_invented_line(monkeypatch):
    _material(monkeypatch, 2000, 0, 0)
    monkeypatch.setattr(study, "_lines", lambda energy: [])
    monkeypatch.setattr(study, "_source", lambda *args: (np.ones(1), np.ones(1), np.ones(1)))
    score = study.score("plate", 1, 1024, 2080, conditional=True)
    assert not score[:, 1:].any()
    np.testing.assert_allclose(score[:, 0, 1:], np.exp(-1) / 4, rtol=1e-12)


@pytest.mark.parametrize("control", ["plate", "off", "weak"])
def test_ordinary_hits_match_conditional_by_channel(monkeypatch, control):
    _material(monkeypatch, 700, 500, 300)
    # Paired errors include misses and all correlations within a primary.
    hits, hybrid = [study.score(control, 2, 32768, 2080, conditional=c) for c in (False, True)]
    assert np.all(hybrid[:, 1:].sum(axis=(0, 2)) > 0)
    assert not hybrid[:, 1:3, 0].any()
    assert not hybrid[:, 3, 1:].any()
    if control == "off":
        assert not hits[:, 0].any() and not hybrid[:, 0].any()
    # Six standard errors for simultaneous fixed-seed channel/bin comparisons.
    delta = hits - hybrid
    assert np.all(np.abs(delta.mean(axis=0)) <= 6 * delta.std(axis=0, ddof=1) / np.sqrt(len(delta)))


def test_isotropic_line_yield_and_escape(monkeypatch):
    # Pure absorption, unit incident optical depth, line optical depth two.
    _material(monkeypatch, 2000, 0, 0)
    original = study.foil.carbon_epdl_coefficients_inv_mm

    def rates(energy):
        rates = original(energy)
        rates["photoelectric"][energy == 282] *= 2
        return rates

    monkeypatch.setattr(study.foil, "carbon_epdl_coefficients_inv_mm", rates)
    monkeypatch.setattr(study, "_source", lambda *args: (np.ones(1), np.ones(1), np.ones(1)))
    # Integrate the axial depth fraction and isotropic outgoing cosine directly.
    node, weight = np.polynomial.legendre.leggauss(16)
    u = (1 + node[:, None]) / 2
    dz = 10.00025 - 0.0005 * u
    low = dz / np.hypot(dz, 2.922)
    cosine = low + (1 - low) * (1 + node) / 2
    integral = np.exp(-u - 2 * (1 - u) / cosine) * (1 - low)
    expected = 0.25 * (weight @ integral @ weight) / 8  # two interval maps and uniform cosine
    for conditional in (True, False):
        line = study.score("plate", 1, 32768, 2080, conditional=conditional)[:, 3, 0]
        assert abs(line.mean() - expected) < 6 * study._error(line)
