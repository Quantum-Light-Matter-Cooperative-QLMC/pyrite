"""Factored analytic screened-Rutherford rate in the CPU cores (#1877).

``E^2 alpha (1 + alpha) = J (E + J)`` with ``alpha = J/E``, so the production
rate stages ``numer/J`` per element and the energy factor once per step. It is
physics-equivalent to the retained reference :func:`_scatter_rates_sr_scalar`
and differs only in rounding; these tests bound that difference across the
supported energy range and its effect on cumulative element selection.
"""

import numpy as np
import pytest

from pyrite.montecarlo.transport.scattering import (
    _rate_sr_staged_scalar,
    _scatter_rates_sr_scalar,
    _sr_energy_factor_scalar,
    _sr_stage_rate_over_joy,
)

ENERGIES_KEV = np.geomspace(1e-2, 1e5, 513)


def sr_numerators(Z, n_cm3=6.0e22):
    """The layer-table numerators from ``layer_tables.py`` for element ``Z``."""
    return 5.21e-21 * Z * Z * 4.0 * np.pi * n_cm3, 3.4e-3 * Z**0.67


def rates(Zs, E_keV):
    numer = np.array([sr_numerators(Z)[0] for Z in Zs])
    joy = np.array([sr_numerators(Z)[1] for Z in Zs])
    staged = _sr_stage_rate_over_joy([numer], [joy])[0]
    factor = _sr_energy_factor_scalar(E_keV)
    ref = np.array([_scatter_rates_sr_scalar(E_keV, a, b) for a, b in zip(numer, joy, strict=True)])
    new = np.array(
        [_rate_sr_staged_scalar(E_keV, factor, staged[i], joy[i]) for i in range(len(Zs))]
    )
    return ref, new


@pytest.mark.parametrize("Z", [1.0, 6.0, 13.0, 29.0, 47.0, 74.0, 92.0])
def test_factored_sr_rate_matches_reference_to_rounding(Z):
    for E_keV in ENERGIES_KEV:
        ref, new = rates([Z], float(E_keV))
        assert new[0] == pytest.approx(ref[0], rel=4e-15, abs=0.0)


@pytest.mark.parametrize(
    "Zs", [(8.0, 13.0), (8.0, 14.0, 13.0), (1.0, 6.0), (16.0, 74.0), (3.0, 92.0)]
)
def test_factored_sr_selection_probabilities_match_reference(Zs):
    for E_keV in ENERGIES_KEV:
        ref, new = rates(Zs, float(E_keV))
        cdf_ref = np.cumsum(ref) / ref.sum()
        cdf_new = np.cumsum(new) / new.sum()
        np.testing.assert_allclose(cdf_new, cdf_ref, rtol=0.0, atol=2e-15)


def test_staging_zeroes_padding_rows():
    numer = np.array([[2.0, 3.0, 0.0], [5.0, 0.0, 0.0]])
    joy = np.array([[0.5, 1.5, 0.0], [2.5, 0.0, 0.0]])
    np.testing.assert_array_equal(
        _sr_stage_rate_over_joy(numer, joy), [[4.0, 2.0, 0.0], [2.0, 0.0, 0.0]]
    )
