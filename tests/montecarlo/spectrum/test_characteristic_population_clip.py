"""Background-population selection inside the characteristic clip (#1958).

The clip is row-local, so selecting ``elec_id < limit`` inside its gather must
equal clipping every row and filtering afterwards, and leave spectra bitwise.
"""

import numpy as np
import pytest

from pyrite.montecarlo.spectrum import characteristic
from pyrite.montecarlo.spectrum.cxr import _clip_segments_to_cutoff, _packed_rows
from pyrite.montecarlo.spectrum.cxr._kernels import _SEG_ARRAYS
from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories
from tests.helpers import to_host

CARBON = [("C", 0.1136)]
LAYERS = [(0.0, 4000.0, CARBON), (4000.0, 8000.0, CARBON)]
NE = 24


@pytest.fixture(scope="module", params=["frozen", "midpoint"])
def transported(request):
    return simulate_trajectories(
        E0_keV=40.0,
        Ne=NE,
        thickness_ang=8000.0,
        layers=LAYERS,
        seed=1958,
        transport_core="lockstep",
        energy_model=request.param,
    )


def _rows(segments, index, *, elec_id=None):
    n = segments["L_ang"].shape[0]
    out = {
        key: value[index] if isinstance(value, np.ndarray) and value.shape[:1] == (n,) else value
        for key, value in segments.items()
    }
    if elec_id is not None:
        out["elec_id"] = elec_id
    return out


def _layouts(segments):
    """Sorted, interleaved, repeated, shard-offset and missing-primary rows."""
    n = segments["L_ang"].shape[0]
    rng = np.random.default_rng(7)
    ids = np.asarray(segments["elec_id"])
    yield "sorted", segments
    yield "interleaved", _rows(segments, rng.permutation(n))
    yield "repeated", _rows(segments, np.sort(rng.integers(0, n, n + n // 3)))
    yield "shard", _rows(segments, np.arange(n), elec_id=ids + 5)
    yield "missing", _rows(segments, np.flatnonzero(ids % 3 != 1))
    yield "empty", _rows(segments, np.flatnonzero(ids >= NE // 2), elec_id=ids[ids >= NE // 2])
    # A streamed transport block: global ids past the limit, block-local Ne.
    yield "streamed", {**_rows(segments, np.arange(n), elec_id=ids + NE + 9), "Ne": 4}


def _snapshot(segments):
    return {k: np.array(v, copy=True) for k, v in segments.items() if isinstance(v, np.ndarray)}


@pytest.mark.parametrize("limit", [1, 7, NE // 2, NE, NE + 9])
@pytest.mark.parametrize("cutoff_keV", [1.0, 25.0, 39.0, 40.0, 41.0])
def test_population_limit_equals_clip_then_filter(transported, limit, cutoff_keV):
    for name, segments in _layouts(transported):
        before = _snapshot(segments)
        full = _clip_segments_to_cutoff(segments, cutoff_keV, CARBON, LAYERS)
        masked = _clip_segments_to_cutoff(
            segments, cutoff_keV, CARBON, LAYERS, population_limit=limit
        )
        rows = np.flatnonzero(to_host(full["elec_id"]) < limit)
        assert set(masked) == set(full), name
        for key, value in full.items():
            if key in _SEG_ARRAYS:
                np.testing.assert_array_equal(
                    to_host(masked[key]), to_host(value)[rows], err_msg=f"{name}:{key}"
                )
            elif key in before:
                np.testing.assert_array_equal(masked[key], value, err_msg=f"{name}:{key}")
            else:
                assert masked[key] is value, f"{name}:{key}"
        for key, value in before.items():
            np.testing.assert_array_equal(segments[key], value, err_msg=f"{name}:{key} mutated")


def _unmasked_clip(monkeypatch):
    calls = []
    original = characteristic._clip_segments_to_cutoff

    def clip(*args, population_limit=None, **kwargs):
        calls.append(population_limit)
        return original(*args, **kwargs)

    monkeypatch.setattr(characteristic, "_clip_segments_to_cutoff", clip)
    return calls


@pytest.mark.parametrize("limit", [1, 5, NE, None])
@pytest.mark.parametrize("band", [False, True])
def test_spectrum_is_bitwise_with_and_without_population_clip(
    transported, monkeypatch, limit, band
):
    energy = np.linspace(200.0, 400.0, 64)
    options = dict(composition=CARBON, layers=LAYERS, electron_limit=limit, chunk=97)
    if band:
        options["_electron_band_eV"] = (270.0, 290.0)
    for name, segments in _layouts(transported):
        selected = characteristic.mc_characteristic_spectrum(segments, energy, **options)
        with monkeypatch.context() as patch:
            calls = _unmasked_clip(patch)
            reference = characteristic.mc_characteristic_spectrum(segments, energy, **options)
        expected = limit
        assert calls == [expected], name
        np.testing.assert_array_equal(selected, reference, err_msg=name)
        if name == "sorted":
            assert reference.max() > 0.0


@pytest.mark.parametrize("band", [False, True])
def test_characteristic_consumes_packed_bounds_after_clipping(transported, monkeypatch, band):
    """The packed full-population shortcut must still score the clipped rows."""
    grid = np.linspace(200.0, 400.0, 64)
    options = dict(composition=CARBON, layers=LAYERS, electron_limit=NE, E_cut_keV=25.0)
    if band:
        options["_electron_band_eV"] = (270.0, 290.0)
    reference = characteristic.mc_characteristic_spectrum(transported, grid, **options)
    assert reference.max() > 0.0
    proofs = []
    full_population = _packed_rows.full_population

    def clip(*args, **kwargs):
        rows = _clip_segments_to_cutoff(*args, **kwargs)
        ids = rows["elec_id"]
        rows["_packed_row_facts"] = _packed_rows._RowFacts(
            rows["E_keV"], ids, ids, None, 25.0, int(to_host(ids).max()), False
        )
        return rows

    def record(rows, limit):
        accepted = full_population(rows, limit)
        proofs.append(accepted)
        return accepted

    monkeypatch.setattr(characteristic, "_clip_segments_to_cutoff", clip)
    monkeypatch.setattr(_packed_rows, "full_population", record)
    actual = characteristic.mc_characteristic_spectrum(transported, grid, **options)
    assert proofs == [True]
    np.testing.assert_array_equal(actual, reference)


def _unmasked_brem_clip(patch, brem):
    calls = []
    original = brem._clip_segments_to_cutoff

    def clip(*args, population_limit=None, **kwargs):
        calls.append(population_limit)
        return original(*args, **kwargs)

    patch.setattr(brem, "_clip_segments_to_cutoff", clip)
    return calls


@pytest.mark.parametrize("model", ["bethe-heitler", "eedl"])
@pytest.mark.parametrize("limit", [1, 5, NE, None])
@pytest.mark.parametrize("variant", ["plain", "band", "photon-block"])
def test_uncoupled_brem_is_bitwise_with_and_without_population_clip(
    transported, monkeypatch, model, limit, variant
):
    """The uncoupled continuum clip selects the same background rows (#1958)."""
    pytest.importorskip("endf_parserpy")
    from pyrite.montecarlo.spectrum import brem
    from pyrite.montecarlo.spectrum._brem_block_setup import brem_setup_override

    grid = np.linspace(2.0e3, 3.0e4, 24)
    options = dict(
        composition=CARBON, layers=LAYERS, electron_limit=limit, E_cut_keV=25.0,
        cross_section_model=model, chunk=97,
    )  # fmt: skip
    if variant == "band":
        options["electron_band_weights"] = np.where(grid < 1.0e4, 1.0, 0.0)
    if variant == "photon-block":
        options["photon_block"] = 7

    def score(segments):
        if variant != "photon-block":
            return brem.mc_brem_spectrum(segments, grid, **options)
        with brem_setup_override():
            return brem.mc_brem_spectrum(segments, grid, **options)

    for name, segments in _layouts(transported):
        selected = score(segments)
        with monkeypatch.context() as patch:
            calls = _unmasked_brem_clip(patch, brem)
            reference = score(segments)
        expected = limit
        assert calls and set(calls) == {expected}, name
        np.testing.assert_array_equal(selected, reference, err_msg=name)
        if name == "sorted":
            assert np.max(reference) > 0.0
