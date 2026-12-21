"""Positron ELSEPA elastic tables through the shared angular sampler (#276).

Validation: elsepa-positron-elastic-sampling
"""

import numpy as np
import pytest

from pyrite.montecarlo.transport.scattering import (
    _sample_cos_theta_elsepa,
    elsepa_angular_pdf,
    pack_elsepa_tables,
)
from tests.helpers.positron_tables import require_positron_elsepa_tables


@pytest.mark.slow
@pytest.mark.parametrize("projectile", ["electron", "positron"])
def test_hopg_transport_uses_released_muffin_tin_table(projectile):
    """Exercise both sets of HOPG tables below the muffin-tin crossover (#1502)."""
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.transport import _simulate_trajectories
    from pyrite.xsgen.elsepa.catalog import resolve_layer_tables
    from pyrite.xsgen.elsepa.release import load_release_index
    from pyrite.xsgen.sbethe.catalog import resolve_catalog_table
    from tests.helpers.positron_tables import require_positron_tables

    if projectile == "positron":
        require_positron_tables()
    composition = CATALOG.crystal("hopg").composition
    index = load_release_index(projectile=projectile)
    assert index is not None
    pins = {entry.label: entry.key for entry in index.tables}
    (elastic,) = resolve_layer_tables(composition, projectile=projectile)
    assert [table.key for table in elastic.tables] == [pins["Z=6"], pins["hopg"]]

    # Primary transport resolves electron tables by default. Supply positron
    # tables explicitly, as the secondary cascade does for charged daughters.
    result = _simulate_trajectories(
        30.0,
        4,
        1000.0,
        seed=1502,
        composition=composition,
        transport_core="lockstep",
        radiative_model="uncoupled",
        stopping_tables=[resolve_catalog_table("hopg", projectile=projectile).arrays()],
        elastic_tables=None if projectile == "electron" else [[elastic.arrays]],
    )
    assert np.unique(result["electron_id"]).size == 4
    assert np.isfinite(result["E_end_keV"]).all()


def _arrays(element, projectile):
    from pyrite.xsgen.elsepa.catalog import resolve_layer_tables

    if projectile == "positron":
        require_positron_elsepa_tables()
    try:
        return resolve_layer_tables([(element, 1.0)], projectile=projectile)[0].arrays
    except Exception as error:  # pragma: no cover - depends on fetched tables
        pytest.skip(f"{projectile} ELSEPA tables are not installed: {error}")


def _node(arrays, energy_eV):
    index = int(np.argmin(np.abs(np.log(arrays["energy_eV"] / energy_eV))))
    return index, float(arrays["energy_eV"][index])


def _sampled_mu(arrays, energy_eV, xi):
    _, start, length, logE, _, cdf, pdf, mu, guide = pack_elsepa_tables(
        [[arrays]], [np.array([1.0])]
    )
    return np.array(
        [
            0.5
            * (
                1.0
                - _sample_cos_theta_elsepa(
                    energy_eV * 1e-3, x, logE, cdf, pdf, mu, guide, start[0, 0], length[0, 0]
                )
            )
            for x in xi
        ]
    )


@pytest.mark.parametrize("element", ["Si", "W"])
@pytest.mark.parametrize("energy_eV", [1.0e3, 1.0e5, 1.0e7])
def test_sampled_positron_angles_follow_the_elsepa_positron_dcs(element, energy_eV):
    """KS distance at a node below the 99% critical value.

    The exact first moment of the sampled piecewise-linear density reproduces
    ELSEPA's positron ``sigma_1/sigma`` within 1% (the electron tolerance of
    ``elsepa-elastic-sampling``; the 10 MeV forward peak sets it).
    """
    arrays = _arrays(element, "positron")
    index, node_eV = _node(arrays, energy_eV)
    pdf, cdf = elsepa_angular_pdf(arrays["mu"], arrays["dcs_cm2_sr"][index : index + 1])
    draws = _sampled_mu(arrays, node_eV, np.random.default_rng(276).random(50_000))
    empirical = np.searchsorted(np.sort(draws), arrays["mu"], side="right") / draws.size
    assert np.max(np.abs(empirical - cdf[0])) < 1.63 / np.sqrt(draws.size)
    moment = np.trapezoid(2.0 * arrays["mu"] * pdf[0], arrays["mu"])
    expected = arrays["transport1_cm2"][index] / arrays["total_elastic_cm2"][index]
    assert moment == pytest.approx(expected, rel=1e-2)


def test_positrons_scatter_less_than_electrons_off_heavy_nuclei_at_low_energy():
    """Nuclear repulsion: positron sigma_1 < electron sigma_1 for W at 1 keV."""
    positron, electron = _arrays("W", "positron"), _arrays("W", "electron")
    index, _ = _node(positron, 1.0e3)
    assert positron["energy_eV"][index] == electron["energy_eV"][index]
    assert positron["transport1_cm2"][index] < 0.8 * electron["transport1_cm2"][index]
