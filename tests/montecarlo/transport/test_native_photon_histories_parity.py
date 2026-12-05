"""End-to-end CPU photon queue parity using synthetic EPDL and EADL tables."""

from dataclasses import fields

import numpy as np
import pytest

from pyrite.materials import photon_cross_sections as xs
from pyrite.materials import photon_differential as differential
from pyrite.montecarlo.eadl_relaxation import EADLRelaxation, EADLSubshellRelaxation
from pyrite.montecarlo.transport import photon_scattering
from pyrite.montecarlo.transport.compton_profiles import ComptonShells
from pyrite.montecarlo.transport.pair_production import PAIR_THRESHOLD_EV
from pyrite.montecarlo.transport.photon_histories import (
    POSITRON,
    RELAXATION_CHANNEL,
    PhotonAperture,
    ledger_residual_eV,
    track_photon_histories,
)
from pyrite.montecarlo.transport.photon_navigation import PHOTON_CHANNEL_ORDER, PhotonBox
from tests.helpers.native_parity import assert_same_bits


def _section(x, y):
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def _shell(designator, binding, radiative=(), auger=()):
    return EADLSubshellRelaxation(
        designator,
        binding,
        2.0,
        np.array([row[0] for row in radiative], dtype=np.int64),
        np.array([row[1] for row in radiative]),
        np.array([row[2] for row in radiative]),
        np.array([row[0] for row in auger], dtype=np.int64),
        np.array([row[1] for row in auger], dtype=np.int64),
        np.array([row[2] for row in auger]),
        np.array([row[3] for row in auger]),
    )


@pytest.fixture
def materials(monkeypatch):
    """Put edges and all five channels in reach without fetching pinned tables."""
    sections = (
        _section([1, 300, 300, 3e3, 5e4, 8e4, 1e11], [0, 0, 0.055, 0.04, 0.003, 0, 0]),
        _section([1, 300, 300, 3e3, 5e4, 1e11], [0.06, 0.03, 0, 0.001, 0, 0]),
        _section([1, 5e4, 8e4, 4e5, PAIR_THRESHOLD_EV, 1e11], [0, 0, 0.08, 0.08, 0, 0]),
        _section([PAIR_THRESHOLD_EV, 2e6, 1e7, 1e11], [0, 0.08, 0.06, 0.06]),
        _section([2 * PAIR_THRESHOLD_EV, 3e6, 1e7, 1e11], [0, 0.04, 0.07, 0.07]),
    )
    tables = {
        z: {
            mt: (x, scale * y)
            for mt, (x, y) in zip(xs.PHOTON_CHANNELS.values(), sections, strict=True)
        }
        for z, scale in ((6, 0.65), (29, 1.0), (74, 1.5))
    }
    monkeypatch.setattr(xs, "_table", lambda: tables)
    shells = (
        _shell(1, 900.0, [(2, 784.25, 0.55)], [(2, 3, 765.0, 0.45)]),
        _shell(2, 120.0, [(3, 108.125, 0.5)], [(3, 3, 95.75, 0.5)]),
        _shell(3, 12.0),
    )
    scatter = ComptonShells(
        np.array([1, 2, 3]), np.array([2.0, 2.0, 2.0]),
        np.array([900.0, 120.0, 12.0]), np.array([0.045, 0.22, 0.55]),
    )  # fmt: skip
    monkeypatch.setattr(photon_scattering, "compton_shells", lambda _: scatter)
    form = _section([0, 0.05, 0.5, 2, 8], [8, 7.5, 6, 2, 0.2])
    incoherent = _section([0, 0.5, 1, 2, 5, 10], [0, 0.8, 2, 4.5, 7, 8])
    subshells = tuple(
        differential.PhotoionizationSubshell(
            shell.shell_designator,
            shell.binding_energy_eV,
            *_section([shell.binding_energy_eV, 3e3, 1e11], [rate, 0.8 * rate, 0.01 * rate]),
        )
        for shell, rate in zip(shells, (8.0, 2.0, 0.75), strict=True)
    )
    monkeypatch.setattr(
        differential,
        "_table",
        lambda: {z: differential._ElementTables(subshells, form, incoherent) for z in tables},
    )

    def relaxation(element, *, enabled=True):
        active = (
            shells
            if enabled
            else tuple(_shell(s.shell_designator, s.binding_energy_eV) for s in shells)
        )
        return EADLRelaxation(xs._atomic_number(element), active)

    return relaxation


def _compare(monkeypatch, batch, layers, **kwargs):
    options = {"seed": 341, "photon_cutoff_eV": 20.0, "electron_cutoff_eV": 40.0} | kwargs
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = track_photon_histories(*batch, layers, **options)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = track_photon_histories(*batch, layers, **options)
    for field in fields(expected):
        got, want = getattr(actual, field.name), getattr(expected, field.name)
        assert list(got) == list(want)
        for name, values in want.items():
            assert got[name].dtype == values.dtype, (field.name, name)
            try:
                if values.dtype.kind == "f":
                    assert_same_bits(got[name], values)
                else:
                    np.testing.assert_array_equal(got[name], values)
            except AssertionError as error:
                raise AssertionError(f"{field.name}.{name}: {error}") from error
    return actual


def _batch(energies, seed):
    energy = np.asarray(energies, dtype=float)
    n = energy.size
    rng = np.random.default_rng(seed)
    position = np.column_stack((rng.uniform(-14, 14, (n, 2)), np.full(n, -2.0)))
    direction = np.column_stack((rng.uniform(-0.25, 0.25, (n, 2)), np.ones(n)))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    labels = rng.permutation(n)
    return position, direction, energy, np.geomspace(0.01, 10, n), labels % 13, labels


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("multi", [False, True])
def test_material_queue_matches_all_columns(monkeypatch, materials, enabled, multi):
    energies = np.tile([150.0, 300.0, 4e3, 1.5e5, 5e5, 2.5e6, 2e7], 28)
    batch = _batch(energies, seed=453 + multi)
    boxes = ()
    footprint = {}
    layers = [(0.0, 90.0, [("Cu", 0.75), ("C", 0.25)])]
    if multi:
        layers = [
            (0.0, 14.0, [("Cu", 0.55), ("C", 0.18)]),
            (17.0, 41.0, [("W", 0.8), ("Cu", 0.15)]),
        ]
        boxes = (PhotonBox((0., 0., 60.), ((0.8, 0.6, 0.), (-0.6, 0.8, 0.), (0., 0., 1.)),
                           (15., 15., 8.), (("W", 0.6), ("C", 0.36))),)  # fmt: skip
        footprint = {"width_ang": 18.0, "height_ang": 18.0}
    aperture = PhotonAperture((0, 0, 110), (0.8, 0.6, 0), (-0.6, 0.8, 0), 30, 26)
    history = _compare(
        monkeypatch,
        batch,
        layers,
        boxes=boxes,
        aperture=aperture,
        relaxation=lambda element: materials(element, enabled=enabled),
        max_generations=6,
        source_kind=np.arange(energies.size) % 3 - 1,
        **footprint,
    )
    assert set(history.interactions["channel"]) == set(range(len(PHOTON_CHANNEL_ORDER)))
    assert (history.charged["species"] == POSITRON).any()
    assert (history.interactions["generation"] >= 2).any()
    assert (history.charged["channel"] == RELAXATION_CHANNEL).any() == enabled
    assert history.exits["detected"].any()
    if multi:
        assert set(history.interactions["layer"]) == {0, 1, 2}
    assert np.all(
        np.abs(ledger_residual_eV(history.ledger)) <= 2e-15 * history.ledger["incident_eV"]
    )


def test_cutoffs_and_explicit_lineage(monkeypatch, materials):
    batch = _batch(np.tile([4e3, 9e4, 3e6, 2e7], 32), seed=629)
    keys = np.arange(batch[2].size, dtype=np.uint64) ^ np.uint64(2**64 - 1)
    result = _compare(
        monkeypatch,
        batch,
        [(0.0, 100.0, [("Cu", 1.0)])],
        relaxation=materials,
        photon_cutoff_eV=800.0,
        electron_cutoff_eV=2e6,
        stream_key=keys,
        source_kind=np.resize(np.array([1, 2**63], dtype=np.uint64), keys.shape),
        max_generations=3,
    )
    assert (result.ledger["deposited_eV"] > 0).any()
    assert (result.ledger["terminal_binding_eV"] > 0).any()
    assert (result.ledger["unresolved_eV"] > 0).any()
    electrons = result.charged["species"] != POSITRON
    assert np.all(result.charged["kinetic_eV"][electrons] > 2e6)


@pytest.mark.parametrize("count", [0, 1, 29, 128])
def test_tilted_aperture_and_empty_tables(monkeypatch, count):
    batch = _batch(np.full(count, 2e3), seed=343)
    aperture = PhotonAperture((0, 0, 40), (0.8, 0.0, -0.6), (0.0, 1.0, 0.0), 18, 19)
    result = _compare(monkeypatch, [column[::-1] for column in batch], [], aperture=aperture)
    assert result.interactions["position_ang"].shape == (0, 3)
    if count > 1:
        assert 0 < np.count_nonzero(result.exits["detected"]) < count


def test_unused_relaxation_error_does_not_preempt_coherent_flights(monkeypatch, materials):
    def missing(element):
        raise FileNotFoundError(element)

    layers = [(0.0, 1000.0, [("Cu", 1.0)])]
    result = _compare(
        monkeypatch,
        _batch([150.0] * 10, seed=211),
        layers,
        relaxation=missing,
        max_generations=2,
    )
    assert (result.interactions["channel"] == PHOTON_CHANNEL_ORDER.index("coherent")).all()
    for backend in ("numba", "rust"):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        with pytest.raises(FileNotFoundError, match="Cu"):
            track_photon_histories(
                *_batch([4e3] * 10, seed=211),
                layers,
                seed=341,
                photon_cutoff_eV=20.0,
                electron_cutoff_eV=40.0,
                relaxation=missing,
            )


def test_ledger_sums_small_terms_in_source_order(monkeypatch):
    batch = list(_batch([2.0] * 4, seed=51))
    batch[3] = np.array([2.0**59, 50.0, 25.0, 25.0])
    batch[4] = np.full(4, 91)
    result = _compare(monkeypatch, batch, [], photon_cutoff_eV=1.0)
    rounded = np.nextafter(2.0**60, np.inf)
    assert_same_bits(result.ledger["incident_eV"], [rounded])
    assert_same_bits(result.ledger["escaped_eV"], [rounded])
    batch[3] = np.full(4, 3e307)
    for backend in ("numba", "rust"):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        with pytest.raises(OverflowError, match="intermediate overflow in fsum"):
            track_photon_histories(
                *batch, [], seed=341, photon_cutoff_eV=1.0, electron_cutoff_eV=40.0
            )
