"""Track-integrated Cherenkov source against a slowing Geant4 electron (#692).

``checks/cherenkov_geant4`` case ``silica_e_stop``: 1 MeV electrons stop in
fused silica (2.20 g/cm^3, Malitson index), secondaries killed, and Geant4
11.4.2 ``G4Cerenkov`` records every primary step's pre/post beta, length and
photon count. The prediction applies ``row_cherenkov_yield`` to exactly those
steps, kinetic energy linear in path between the pre and post points, with
the same linearly interpolated index, so the comparison isolates the track
integration (changing speed, dispersive threshold crossing inside steps,
normalization) from tracking. Geant4 counts are Poisson in every bin.

Validation: cherenkov-track-integration
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pyrite.montecarlo.spectrum.cherenkov_tracks import row_cherenkov_yield

REFERENCE = Path(__file__).resolve().parents[3] / "checks" / "cherenkov_geant4" / "reference"
CASE = REFERENCE / "silica_e_stop.npz"
#: Quadrature midpoints per Geant4 energy bin.
_SUB = 4
_CHUNK = 1 << 14


def _kinetic_eV(beta, rest_eV):
    return rest_eV * (1.0 / np.sqrt(1.0 - np.asarray(beta, dtype=float) ** 2) - 1.0)


@pytest.fixture(scope="module")
def reference():
    if not CASE.exists():
        pytest.skip("silica_e_stop Geant4 reference not present")
    with np.load(CASE) as data:
        ref = {key: data[key] for key in data.files}
    ref["meta"] = json.loads(str(ref["meta"]))
    lo, hi, n = ref["energy_edges"]
    edges = np.linspace(lo, hi, int(n) + 1)
    width = (edges[1] - edges[0]) / _SUB
    energy = edges[0] + width * (np.arange(_SUB * (edges.size - 1)) + 0.5)
    index = np.interp(energy, ref["rindex_energy_eV"], ref["rindex_n"])
    rest = ref["meta"]["rest_energy_MeV"] * 1e6
    t_pre = _kinetic_eV(ref["beta_pre"], rest)
    t_post = _kinetic_eV(ref["beta_post"], rest)
    length = ref["length_mm"].astype(float) * 1e-3
    spectrum = np.zeros(energy.size)
    per_step = np.zeros(t_pre.size)
    for start in range(0, t_pre.size, _CHUNK):
        part = slice(start, start + _CHUNK)
        rows = (
            row_cherenkov_yield(
                t_pre[part],
                t_post[part],
                length[part],
                -np.ones(length[part].size),
                index,
                rest_energy_eV=rest,
            )
            * width
        )
        spectrum += rows.sum(axis=0)
        per_step[part] = rows.sum(axis=1)
    ref["expected_counts"] = spectrum.reshape(-1, _SUB).sum(axis=1)
    ref["expected_per_step"] = per_step
    return ref


def test_reference_is_self_consistent(reference):
    meta = reference["meta"]
    assert (
        int(reference["photons"].sum()) == meta["photons"] == int(reference["energy_counts"].sum())
    )
    assert meta["particle"] == "e-" and meta["density_g_cm3"] == pytest.approx(2.20)


def test_total_photons_agree_within_poisson(reference):
    expected = reference["expected_counts"].sum()
    observed = reference["meta"]["photons"]
    assert abs(observed - expected) < 5.0 * np.sqrt(expected)
    assert observed / expected == pytest.approx(1.0, abs=5e-3)


def test_energy_spectrum_shape(reference):
    expected, observed = reference["expected_counts"], reference["energy_counts"]
    keep = expected >= 10.0
    chi2 = np.sum((observed[keep] - expected[keep]) ** 2 / expected[keep]) / keep.sum()
    assert chi2 < 1.5
    assert not observed[expected == 0.0].any()


def test_threshold_region_steps_agree(reference):
    """Steps whose speed range straddles the in-band threshold, pooled."""
    lo, hi = 1.0 / reference["rindex_n"].max(), 1.0 / reference["rindex_n"].min()
    beta_pre, beta_post = reference["beta_pre"], reference["beta_post"]
    near = (beta_post < hi) & (beta_pre > lo)
    expected = reference["expected_per_step"][near].sum()
    observed = int(reference["photons"][near].sum())
    assert expected > 100.0
    assert abs(observed - expected) < 5.0 * np.sqrt(expected)
