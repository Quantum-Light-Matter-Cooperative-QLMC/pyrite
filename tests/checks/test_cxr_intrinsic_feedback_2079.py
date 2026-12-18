"""Locality and ledger identities behind the #2079 decision. No event is sampled."""

import numpy as np
import pytest

from checks.cxr_intrinsic_feedback_2079 import energy_ledger, retarded_number, spectrum_of


def _kinked_track():
    rng = np.random.default_rng(2079)
    time = rng.uniform(5.0, 40.0, 6)
    doppler = rng.uniform(0.8, 1.2, 6)
    amplitude = rng.uniform(0.5, 1.5, 6) * np.exp(2j * np.pi * rng.random(6))
    return time, amplitude, doppler


def test_number_is_local_and_blind_to_flight_phases():
    time, amplitude, doppler = _kinked_track()
    step = 0.01
    omega = np.arange(-100, 100, step)
    expected = retarded_number(time, amplitude, doppler)
    spectra = [spectrum_of(time, a, doppler, omega) for a in (amplitude, np.abs(amplitude))]
    for spectrum in spectra:
        # Edge tails beyond the frequency window fall off as its inverse.
        assert spectrum.sum() * step / (2 * np.pi) == pytest.approx(expected, rel=2e-3)
    # Same number, different energies. The spectrum depends on the phases.
    assert np.abs(spectra[0] - spectra[1]).max() > 0.1 * spectra[1].max()


def test_splitting_a_flight_keeps_number_but_not_the_peak():
    one = np.array([60.0]), np.array([1.0]), np.array([1.1])
    time, amplitude, doppler = (np.repeat(v, 4) for v in one)
    parts = time / 4, amplitude, doppler
    assert retarded_number(*parts) == pytest.approx(retarded_number(*one))
    peak = np.array([0.0])
    coherent = spectrum_of(*parts, peak)[0]
    independent = sum(spectrum_of(*(v[i : i + 1] for v in parts), peak)[0] for i in range(4))
    assert coherent == pytest.approx(spectrum_of(*one, peak)[0])
    assert independent == pytest.approx(coherent / 4)


def test_ledger_closes_and_names_the_double_debit():
    incident, collision, radiative, share = 20_000.0, 2_772.0, 0.72, 0.002
    for escaped, absorbed in ((0.0, 0.0), (855.0, 0.0), (0.0, 855.0)):
        out = energy_ledger(incident, collision, radiative, share, escaped, absorbed)
        assert sum(out.values()) == pytest.approx(incident, abs=1e-9)
        # The electron residual does not depend on the fate of the photon.
        naive = energy_ledger(incident, collision, radiative, 0.0, escaped, absorbed)
        assert out["residual"] - naive["residual"] == pytest.approx(share, abs=1e-9)
    # Without any lattice channel the tabulated transport is unchanged.
    bare = energy_ledger(incident, collision, radiative, 0.0, 0.0, 0.0)
    assert bare["residual"] == pytest.approx(incident - collision - radiative)
    with pytest.raises(ValueError, match="share"):
        energy_ledger(incident, collision, radiative, 1.0, 0.0, 0.0)
