"""Angle-integrated source B: independent bin, normalization and transport anchors."""

import numpy as np
import pytest
from scipy.integrate import quad

from pyrite.montecarlo.spectrum._brem_source_4pi import score_source_4pi
from pyrite.montecarlo.spectrum.brem_bremslib import (
    bremslib_segment_state,
    evaluate_bremslib,
    prepare_bremslib_table,
    stage_bremslib_table,
)
from pyrite.montecarlo.transport._jit_radiative import (
    radiative_moments_scalar,
    sample_hard_photon_energy_scalar,
)
from tests.helpers.bremslib import synthetic_bremslib_arrays


def _table(z):
    return prepare_bremslib_table(
        synthetic_bremslib_arrays(),
        atomic_number=z,
        key=f"z{z}",
        digest=f"d{z}",
        electron_electron=False,
    )


def _segments(tables, energies, *, cutoff=1000.0, plasma=None):
    result = dict(
        Ne=3,
        elec_id=np.array([0, 0, 2]),
        L_ang=np.array([2.0, 3.0, 7.0]),
        E_repr_keV=np.asarray(energies),
        radiative=dict(
            model="bremslib-soft-hard",
            cutoff_eV=cutoff,
            bremslib_tables=tuple(
                sorted((name, t.atomic_number, t.key, t.digest) for name, t in tables.items())
            ),
        ),
    )
    if plasma is not None:
        result["radiative"].update(
            dielectric_model="ter-mikaelian-v1", plasma_energy_eV_by_layer=(plasma,)
        )
    return result


def _oracle(table, t, lo, hi, plasma):
    """Adaptive FP64 quadrature in log energy, independently of B's panels."""
    hi = min(hi, t * 1e3)
    if hi <= lo:
        return 0.0, 0.0
    staged = stage_bremslib_table(table, array_module=np)
    state = bremslib_segment_state(staged, [t])
    row = int(state.lower_row[0])
    points = (
        t * 1e3 * np.r_[table.nominal_reduced_energy[:-1], table.top_reduced_energy[row : row + 2]]
    )
    points = np.unique(points[(points > lo) & (points < hi)])
    scale = (1.0 + t * 1e3 / 510998.95) * plasma

    def integrand(u, power):
        k = min(np.exp(u), t * 1e3)
        sdcs = evaluate_bremslib(staged, state, [k])[0, 0]
        return sdcs / 1e-27 * k ** (power + 1) * (k / np.hypot(k, scale)) ** 2

    return tuple(
        1e-27
        * quad(
            integrand,
            np.log(lo),
            np.log(hi),
            args=(power,),
            points=np.log(points),
            epsabs=1e-12,
            epsrel=1e-11,
        )[0]
        for power in (0, 1)
    )


@pytest.mark.parametrize("name,z,density", [("C", 6, 0.1), ("Si", 14, 0.05), ("W", 74, 0.063)])
@pytest.mark.parametrize("suppressed", [False, True])
def test_source_bins_against_refined_oracle(name, z, density, suppressed):
    from pyrite.materials import MediumSpec
    from pyrite.materials.attenuation import plasma_energy_eV

    table = _table(z)
    composition = [(name, density)]
    plasma = plasma_energy_eV(MediumSpec("test", tuple(composition))) if suppressed else 0.0
    tables = {name: table}
    energies = [11.0, 37.2, 199.0]
    rows = _segments(tables, energies, plasma=plasma if suppressed else None)
    edges = np.array([0.01, 0.1, 20.0, 800.0, 1200.0, 10999.0, 37000.0, 199000.0, 220000.0])
    expected = np.zeros((2, 3, len(edges) - 1))
    for t, primary, length in zip(energies, rows["elec_id"], rows["L_ang"], strict=True):
        for j, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            expected[:, primary, j] += (
                density * length * 1e16 * np.array(_oracle(table, t, max(lo, 0.05), hi, plasma))
            )
    timing = {}
    got = score_source_4pi(
        rows, composition, tables, 1000.0, edges, score_floor_eV=0.05, chunk=1, timing=timing
    )
    refined = score_source_4pi(
        rows, composition, tables, 1000.0, edges, score_floor_eV=0.05, chunk=100, order=24
    )
    for key, target in zip(("source_photons", "source_energy_eV"), expected, strict=True):
        np.testing.assert_allclose(got[key], target, rtol=2e-9, atol=0)
        np.testing.assert_allclose(got[key], refined[key], rtol=2e-9, atol=0)
        assert not np.any(got[key][1])
    # A row's panels do not depend on which rows share its tile.
    tiled = score_source_4pi(rows, composition, tables, 1000.0, edges, score_floor_eV=0.05)
    for key, value in tiled.items():
        np.testing.assert_allclose(got[key], value, rtol=1e-15, atol=0)
    assert set(timing) == {
        "transfer_s",
        "row_preparation_s",
        "table_staging_s",
        "bin_integration_s",
        "reduction_s",
    }
    assert all(v >= 0 for v in timing.values())


def test_angle_integral_normalization():
    table = _table(14)
    staged = stage_bremslib_table(table, array_module=np)
    # Independently integrate the linear-in-theta DDCS on each angular panel.
    x, w = np.polynomial.legendre.leggauss(6)
    theta = table.theta_rad
    a, b = theta[:-1], theta[1:]
    nodes = (a[:, None] + (b - a)[:, None] * (x + 1.0) / 2.0).ravel()
    weights = (np.pi * (b - a)[:, None] * w * np.sin(nodes.reshape(-1, len(x)))).ravel()
    t = 37.2
    photons = np.array([0.1, 1000.0, 37200.0 * 0.99999])
    ddcs = evaluate_bremslib(
        staged, bremslib_segment_state(staged, np.full(nodes.size, t), np.cos(nodes)), photons
    )
    sdcs = evaluate_bremslib(staged, bremslib_segment_state(staged, [t]), photons)[0]
    np.testing.assert_allclose(weights @ ddcs, sdcs, rtol=2e-10)


@pytest.mark.slow
@pytest.mark.parametrize("plasma", [0.0, 40.0])
def test_hard_moments_and_native_sampler(plasma, monkeypatch):
    from pyrite.montecarlo.spectrum import _brem_source_4pi as source

    table = _table(6)
    t = 37.2
    cutoff = 1000.0
    edges = [cutoff, 3000.0, 20000.0, t * 1000.0]
    rows = _segments({"C": table}, [t] * 3)
    # Fixed plasma state is prescribed for this microscopic test only; the
    # composition-based suppression path is tested above without patching.
    monkeypatch.setattr(source, "_scoring_plasma_eV", lambda *_: plasma)
    scores = score_source_4pi(rows, [("C", 0.1)], {"C": table}, cutoff, edges)
    column = 0.1 * 5.0 * 1e16
    counts = scores["source_photons"][0] / column
    first = scores["source_energy_eV"][0] / column
    args = (
        table.incident_energy_keV,
        table.nominal_reduced_energy,
        table.top_reduced_energy,
        table.scaled_sdcs_mb,
        table.atomic_number,
        t * 1e3,
        cutoff,
    )
    _, hard, hard_first = radiative_moments_scalar(*args, plasma)
    np.testing.assert_allclose(counts.sum(), hard, rtol=2e-9)
    np.testing.assert_allclose(first.sum(), hard_first, rtol=2e-9)
    n = 1024
    sample = np.array(
        [sample_hard_photon_energy_scalar(*args, (i + 0.5) / n, plasma) for i in range(n)]
    )
    observed = np.histogram(sample, bins=edges)[0] / n
    np.testing.assert_allclose(observed, counts / hard, atol=1.0 / n, rtol=0)
    # Mid-quantile quadrature of the monotone quantile is bounded by its range/n.
    assert abs(sample.mean() - hard_first / hard) <= (edges[-1] - cutoff) / n


def test_source_refuses_uncovered_and_mismatched_rows():
    table = _table(6)
    tables = {"C": table}
    rows = _segments(tables, [20.0, 40.0, 300.0])
    with pytest.raises(ValueError, match="fall back"):
        score_source_4pi(rows, [("C", 0.1)], tables, 1000.0, [1.0, 1e5])
    with pytest.raises(ValueError, match="cutoff must match"):
        score_source_4pi(rows, [("C", 0.1)], tables, 2000.0, [1.0, 1e5])
    with pytest.raises(ValueError, match="tables must match"):
        score_source_4pi(rows, [("C", 0.1)], {"C": _table(14)}, 1000.0, [1.0, 1e5])
    missing = dict(rows)
    del missing["E_repr_keV"]
    with pytest.raises(ValueError, match="E_repr_keV"):
        score_source_4pi(missing, [("C", 0.1)], tables, 1000.0, [1.0, 1e5])


@pytest.mark.parametrize("explicit", [False, True])
def test_source_photon_floor_at_evaluator_limit(explicit):
    tables = {"C": _table(6)}
    rows = _segments(tables, [11.0, 37.2, 199.0])
    minimum = 1e-30

    def score(floor):
        edges = [1e-31 if explicit else floor, 1.0]
        return score_source_4pi(
            rows, [("C", 0.1)], tables, 1000.0, edges, score_floor_eV=floor if explicit else None
        )

    assert score(minimum)["source_photons"][0, 0] > 0.0
    with pytest.raises(ValueError, match="photon score floor >= 1e-30 eV"):
        score(np.nextafter(minimum, 0.0))


def test_source_panel_one_ulp_below_tip_stays_in_its_bin():
    tables = {"C": _table(6)}
    rows = _segments(tables, [16.0, 16.0, 16.0])
    tip = 16_000.0
    edges = [np.nextafter(tip, 0.0), tip, tip + 1.0]
    scores = score_source_4pi(rows, [("C", 0.1)], tables, 1000.0, edges)
    for moment in scores.values():
        assert np.all(moment[[0, 2], 0] > 0.0)
        np.testing.assert_array_equal(moment[:, 1], 0.0)


@pytest.mark.parametrize(
    "extra,match",
    [
        (dict(n_layers=2), "single-layer"),
        (dict(secondary_tracks={}), "primary-only"),
        (dict(generation=np.zeros(3)), "primary-only"),
        (dict(cone_split={}), "cone-split"),
        (dict(channeling_flux=np.full((3, 1), 2.0)), "flux weights"),
    ],
)
def test_source_refuses_rows_it_has_no_model_for(extra, match):
    table = _table(6)
    rows = _segments({"C": table}, [20.0, 40.0, 30.0]) | extra
    with pytest.raises(ValueError, match=match):
        score_source_4pi(rows, [("C", 0.1)], {"C": table}, 1000.0, [1.0, 1e5])


def test_source_refuses_raw_coupled_cone_split_copies():
    from pyrite.montecarlo.transport import _simulate_trajectories
    from pyrite.montecarlo.transport.cone_split import ConeSplit

    tables = {"C": _table(6)}
    composition = [("C", 0.1)]
    cutoff = 1000.0
    transport = dict(
        E0_keV=60.0,
        Ne=16,
        thickness_ang=4000.0,
        composition=composition,
        E_cut_keV=11.0,
        seed=42,
        energy_model="midpoint",
        elastic_model="elsepa",
        transport_core="per-electron",
        radiative_model="bremslib-soft-hard",
        radiative_cutoff_eV=cutoff,
        bremslib_tables=tables,
    )
    split = _simulate_trajectories(**transport, _cone_split=ConeSplit((0.0, 0.0, 1.0), 1.0, 0.125))
    copies = split["cone_split"]["copies"]
    assert copies is not None and copies["L_ang"].size > 0
    assert copies["radiative"]["model"] == "bremslib-soft-hard"
    scoring = (composition, tables, cutoff, [cutoff, 60e3])
    ordinary = score_source_4pi(_simulate_trajectories(**transport), *scoring)
    assert ordinary["source_photons"].shape == (16, 1)
    assert ordinary["source_photons"].sum() > 0
    for result in (split, copies):
        with pytest.raises(ValueError, match="cone-split"):
            score_source_4pi(result, *scoring)
