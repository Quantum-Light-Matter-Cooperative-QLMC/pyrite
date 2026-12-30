"""Final CuPy continuum interpolation, with host checks of the actual planner."""

from types import SimpleNamespace

import numpy as np
import pytest

from pyrite._math_mode import math_mode_scope
from pyrite.montecarlo.runner.absorption_pruning import RECORD_KEY, final_continuum_pruning
from pyrite.montecarlo.spectrum import _brem_fast_grid as fast
from pyrite.montecarlo.spectrum import _brem_fp64_fused as fused
from pyrite.montecarlo.spectrum import _fast_scoring

_DEVICE = SimpleNamespace(
    __name__="cupy", asarray=np.asarray, asnumpy=np.asarray, searchsorted=np.searchsorted
)


def _inputs():
    grid = np.arange(4097.0) + 1000.0
    kinetic = np.repeat([2.117, 3.00125, 4.981], 6000)
    mu = np.ones_like(grid)
    mu[863:] = 3.0
    return kinetic, (grid, mu, ())


def test_cutoff_including_equality_and_opacity_edges_use_direct_cells():
    # With kY affine on every interval and a fixed set of contributing
    # electrons, the reconstruction is exact up to FP64 rounding.
    kinetic, photons = _inputs()
    grid = photons[0]
    tips = np.unique(kinetic) * 1000.0
    assert tips[0] == 2117.0 and tips[-1] == 4981.0
    samples = []

    def score(nodes):
        k, opacity, _ = nodes
        samples.extend(k)
        n = (k <= tips[:, None]).sum(axis=0)
        return n * np.exp(-opacity) * (1.5 / k + 1e-5)

    trial = fast.try_device_spectrum(_DEVICE, kinetic, photons, score)
    assert len(set(samples)) == len(samples) < grid.size // 2
    indices = np.searchsorted(grid, tips, side="right")
    for i in [*indices, 863]:
        assert grid[i - 1] in samples and grid[i] in samples
    np.testing.assert_allclose(trial, score(photons), rtol=1e-15, atol=0)
    assert trial[3981] > 0
    assert not np.any(trial[3982:])


def test_plan_clips_out_of_range_tips_and_handles_bounded_tiles(monkeypatch):
    _, photons = _inputs()
    grid = photons[0]
    sizes = []

    def bracket(nodes, tips, *, side):
        sizes.append(tips.size)
        assert tips.dtype == nodes.dtype == np.float64
        return np.searchsorted(nodes, tips, side=side)

    monkeypatch.setattr(_DEVICE, "searchsorted", bracket)
    kinetic = np.r_[np.full(1 << 18, 15.0), 0.1, 2.398]
    _, ids = fast._device_plan(_DEVICE, kinetic, photons)
    assert sizes == [1 << 18, 2]
    assert ids[0] == 0 and ids[-1] == grid.size - 1
    assert 1398 in ids and 1399 in ids


def test_large_changes_in_slope_and_flat_peak_rescore_whole_intervals():
    energy = np.arange(97.0) + 1000.0
    ids = np.arange(0, energy.size, 8)
    values = np.maximum(energy[ids] - 1040.0, 0.0) / energy[ids] + 1 / energy[ids]
    extra = fast._refine(energy, ids, values)
    assert not set(extra).intersection(ids)
    for start in (32, 40, 88):
        assert set(range(start + 1, start + 8)).issubset(extra)
    assert 20 not in extra
    flat = fast._refine(energy, ids, np.ones_like(values))
    np.testing.assert_array_equal(np.sort(np.r_[ids, flat]), np.arange(energy.size))


def test_small_irregular_layered_and_crowded_axes_stay_direct():
    kinetic, (grid, mu, _) = _inputs()

    def refused(beam=kinetic, axis=grid, opacity=mu, layers=()):
        def forbidden(_):
            pytest.fail("an ineligible call started sampling")

        assert fast.try_device_spectrum(_DEVICE, beam, (axis, opacity, layers), forbidden) is None

    refused(beam=kinetic[:100])
    refused(beam=np.repeat(grid * 0.001, 5))
    refused(layers=(mu,))
    refused(opacity=None)
    refused(opacity=np.resize([0.0, 1.0], grid.size))
    refused(axis=grid[:2047], opacity=mu[:2047], beam=np.tile(kinetic, 2))
    refused(axis=grid[:, None], opacity=mu[:, None])
    for bad in (
        grid[::-1],
        np.r_[0.0, grid[1:]],
        np.r_[grid[1], grid[1:]],
        np.r_[grid[0] - 0.2, grid[1:]],
        np.r_[grid[:-1], np.nan],
        grid + 1e11,
    ):
        refused(axis=bad)


@pytest.mark.parametrize("invalid", [-1.0, np.nan, np.inf])
@pytest.mark.parametrize("failed_call", [1, 2])
def test_invalid_samples_leave_the_full_evaluator_available(invalid, failed_call):
    kinetic, photons = _inputs()
    calls = []

    def score(nodes):
        calls.append(nodes[0].size)
        out = 1.0 / nodes[0]
        if len(calls) == failed_call:
            out[-1] = invalid
        return out

    assert fast.try_device_spectrum(_DEVICE, kinetic, photons, score) is None
    assert len(calls) == failed_call


def test_final_device_permission_excludes_pruning_trials_selection_and_forced_fp64(monkeypatch):
    monkeypatch.setattr(_fast_scoring, "xp", _DEVICE)
    monkeypatch.setattr(_fast_scoring, "REAL", np.float64)
    monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", "auto")
    monkeypatch.setattr(fused, "_score", lambda *_: "full")
    monkeypatch.setattr(fused, "_try_share_pair", lambda *_: None)
    monkeypatch.setattr(fast, "try_device_spectrum", lambda *_: "sampled")

    def run(batch=None):
        return fused._spectrum(_DEVICE, (), {}, {}, (None,), (), (), {}, batch)

    assert run() == "full"
    with math_mode_scope("reproducible"), final_continuum_pruning({}, None):
        assert run() == "full"
    with math_mode_scope("fast"):
        assert run() == "full"
        with final_continuum_pruning({RECORD_KEY: {"threshold": 1e-8}}, None):
            assert run() == "full"
        with final_continuum_pruning({}, None):
            assert run() == "sampled"
            assert run(batch=object()) == "full"
            with fused.fp64_fused_trial():
                assert run() == "full"
            monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", "fp64")
            assert run() == "full"
        monkeypatch.setattr(_fast_scoring, "REAL", np.float32)
        with final_continuum_pruning({}, None):
            assert not _fast_scoring.enabled("continuum")
