"""Exit contract for the #344 detector diagnostic, without transport."""

import numpy as np
import pytest

from checks import detector_solid_angle_check as probe
from pyrite.detectors import eaglexo_response as eagle


@pytest.mark.parametrize(
    ("side", "chip_mm", "dist_mm", "omega", "center", "rms", "span", "intervals"),
    [
        (1, 20.0, 30.0, 0.066, 1000.0, 5.0, 10, 1),
        (5, 20.0, 30.0, 0.066, 1005.778573530057, 41.616672145887, 129, 5),
        (5, 14.0, 400.0, 9.5e-4, 1000.017580782104, 5.490081681159, 12, 1),
    ],
)
def test_integrated_doppler_line_has_the_predicted_moments(
    monkeypatch, side, chip_mm, dist_mm, omega, center, rms, span, intervals
):
    """Independent square-face Gaussian mixture, derived in checks/README.md.

    Replace only the single-ray source. This exercises the real projection,
    angular integration and statistics without assuming a HOPG line shape.
    """
    from pyrite.montecarlo.spectrum.cxr import _spectrum

    def line(_segments, energy, _crystal, _hkls, *, n_hat, **kwargs):
        peak = 1000.0 * (1 - 0.3 * np.cos(np.deg2rad(119.0))) / (1 - 0.3 * n_hat[2])
        return np.exp(-0.5 * ((energy - peak) / 5.0) ** 2)

    monkeypatch.setattr(_spectrum, "mc_cxr_spectrum", line)
    rays, weights = probe.detector_directions(
        probe.THETA, n_side=side, chip_mm=chip_mm, dist_mm=dist_mm, domega_sr=omega
    )
    energy = probe.E_GRID
    spectrum = probe.mc_cxr_spectrum_solid_angle(
        {}, energy, "hopg", probe.HKL, n_hats=rays, weights=weights
    )
    area = np.trapezoid(spectrum, energy)
    actual = probe._centroid(energy, spectrum)
    width = np.sqrt(np.trapezoid((energy - actual) ** 2 * spectrum, energy) / area)
    assert area == pytest.approx(omega * 5 * np.sqrt(2 * np.pi), rel=1e-12, abs=0)
    np.testing.assert_allclose((actual, width), (center, rms), atol=1e-9, rtol=0)
    assert probe._half_height(energy, spectrum) == (span, intervals)


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "width",
        "double-omega",
        "wide",
        "small",
        "wide-angle",
        "small-angle",
        "wide-weight",
        "small-weight",
        "wrong-centroid",
        "wrong-span",
        "wrong-intervals",
        "shared-shift",
        "shared-width",
    ],
)
def test_detector_verdict_covers_both_mapped_claims_and_tilings(monkeypatch, fault):
    # A Gaussian source with an angle-dependent centre. The reference shift
    # is 60 times the change in projected-area-weighted mean cosine.
    monkeypatch.setattr(probe, "CENTRAL_HALF_HEIGHT", (10.0, 1))
    monkeypatch.setattr(
        probe, "CHIP_REFERENCE", {"wide": (0.933741224, 32.0, 1), "small": (0.002849822, 11.0, 1)}
    )

    def line(*args, n_hat=None, **kwargs):
        cosine = np.cos(probe.THETA) if n_hat is None else n_hat[2]
        # A shared single-ray error survives the two quadratures unchanged.
        # Keep both discrete spans and interval counts intact for the shift fault.
        off_axis = abs(cosine - np.cos(probe.THETA)) > 1e-3
        offset = -0.02 if fault == "shared-shift" and off_axis else 0
        sigma = 7 if fault == "shared-width" else 5
        return np.exp(-0.5 * ((probe.E_GRID - 900 - 60 * cosine - offset) / sigma) ** 2)

    def integrated(*args, n_hats, weights, **kwargs):
        result = sum(w * line(n_hat=n) for n, w in zip(n_hats, weights, strict=True))
        if len(weights) > 1 and fault == ("wide" if weights.sum() > 0.01 else "small"):
            return np.roll(result, 3)
        return result

    def tracks(*args, seed, radiative_model, **kwargs):
        assert (seed, radiative_model) == (7, "uncoupled")
        return {}

    directions = probe.detector_directions

    def faulty_chip(*args, **kwargs):
        face = "wide" if kwargs["domega_sr"] > 0.01 else "small"
        if kwargs["n_side"] > 1 and fault == f"{face}-angle":
            kwargs["dist_mm"] *= 2
        rays, weights = directions(*args, **kwargs)
        if fault == f"{face}-weight":
            weights = np.full_like(weights, kwargs["domega_sr"] / len(weights))
        return rays, weights

    monkeypatch.setattr(probe, "detector_directions", faulty_chip)
    monkeypatch.setattr(probe, "simulate_trajectories", tracks)
    monkeypatch.setattr(probe, "mc_cxr_spectrum", line)
    monkeypatch.setattr(probe, "mc_cxr_spectrum_solid_angle", integrated)
    if fault == "width":
        monkeypatch.setattr(probe, "aperture_fwhm_eV", lambda *args: 0.0)
    elif fault == "double-omega":
        apply = eagle.EagleResponse.apply
        monkeypatch.setattr(eagle.EagleResponse, "apply", lambda self, y: 0.004 * apply(self, y))
    elif fault == "wrong-centroid":
        monkeypatch.setattr(probe, "_centroid", lambda grid, y: 900.0)
    elif fault == "wrong-span":
        monkeypatch.setattr(probe, "_half_height", lambda grid, y: (0.0, 1))
    elif fault == "wrong-intervals":
        original = probe._half_height
        monkeypatch.setattr(probe, "_half_height", lambda grid, y: (original(grid, y)[0], 2))

    if fault is None:
        probe.main()
    else:
        with pytest.raises(SystemExit, match=r"^1$"):
            probe.main()


@pytest.mark.parametrize("sign", [-1, 1])
def test_half_height_tie_can_change_the_outermost_bin_within_roundoff(sign):
    reference = np.zeros_like(probe.E_GRID)
    reference[[0, 40, 101]] = [1.0, 0.7, 0.5]
    spectrum = reference.copy()
    spectrum[101] += sign * 0.9 * probe.PEAK_TOL
    assert probe._half_height(probe.E_GRID, spectrum) == ((101, 3) if sign > 0 else (40, 2))
    assert probe._check_profile(reference, spectrum)
    spectrum[101] += sign * 0.2 * probe.PEAK_TOL
    assert not probe._check_profile(reference, spectrum)


def test_disconnected_half_height_intervals_are_visible_in_the_report(capsys):
    spectrum = np.zeros_like(probe.E_GRID)
    spectrum[[0, 1, 2, 90, -1]] = [1.0, 0.75, 0.5, 0.5, 0.7]
    assert probe._half_height(probe.E_GRID, spectrum) == (499, 3)
    assert probe._check_profile(spectrum, spectrum)
    assert "outer half-height span [499, 499] eV, intervals=3" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1e-14])
def test_invalid_face_bins_fail_even_if_both_inputs_agree(bad):
    spectrum = np.ones_like(probe.E_GRID)
    spectrum[123] = bad
    assert not probe._check_profile(spectrum, spectrum)
