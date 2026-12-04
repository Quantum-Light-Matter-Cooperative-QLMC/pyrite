"""Production-policy dispatch, independent of GPU availability."""

from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.montecarlo.spectrum._brem_fp64_fused import (
    _band_weights,
    _early_dispatch_refusal,
    _production_limits,
    _production_stats,
    fp64_fused_observe,
    fp64_fused_trial,
)


@pytest.mark.parametrize(
    ("hip", "band", "expected"),
    [
        (False, False, (0, 250_000)),
        (True, False, (0, 250_000)),
        (False, True, (1024, 1_000_000)),
        (True, True, (256, 1_000_000)),
    ],
)
def test_production_thresholds(hip, band, expected):
    assert _production_limits(hip=hip, band=band) == expected


@pytest.mark.parametrize("hip", [False, True])
def test_small_band_refusal_before_device_work(hip):
    xp = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=hip)))
    floor, cells = _production_limits(hip=hip, band=True)
    grid = SimpleNamespace(size=cells)
    stats = {"min_cells": 0}
    band = object()  # no array conversion or device access is permitted here

    def ids():
        raise AssertionError("must not stage row IDs")

    rows = (SimpleNamespace(size=floor - 1),)
    assert _early_dispatch_refusal(rows, grid, band, ids, stats, xp, production=True) == (
        "below_min_rows"
    )
    rows = (SimpleNamespace(size=floor),)
    assert _early_dispatch_refusal(rows, grid, band, ids, stats, xp, production=True) is None
    assert stats["min_cells"] == cells


def test_environment_and_observer(monkeypatch):
    monkeypatch.delenv("PYRITE_BREM_FP64_FUSED", raising=False)
    with fp64_fused_observe() as stats:
        assert _production_stats() is stats
        monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", "auto")
        assert _production_stats() is stats
        with fp64_fused_trial(min_cells=0) as trial:
            assert trial["min_cells"] == 0
        monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", "portable")
        assert _production_stats() is None
        monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", "invalid")
        with pytest.raises(ValueError, match="must be one of"):
            _production_stats()
    assert stats["launches"] == 0
    assert stats["p0_attenuation_nodes"] == 0
    monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", "fp64")
    stats = _production_stats()
    assert not stats["p0_attenuation"] and not stats["p0_optional"]


def test_auto_sets_fp32_depth_admission(monkeypatch):
    """#1634: the default ``auto`` adds optional depth-32 FP32 attenuation."""
    from pyrite.montecarlo.spectrum._brem_cuda_p0 import active

    monkeypatch.delenv("PYRITE_BREM_FP64_FUSED", raising=False)
    stats = _production_stats()
    assert stats["p0_attenuation"] and stats["p0_optional"]
    assert stats["p0_depth_limit"] == 32.0
    assert not stats["p0_inv_t"] and not stats["p0_control"]
    with fp64_fused_observe():
        assert _production_stats()["p0_attenuation"]
        monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", "fp64")
        opted_out = _production_stats()
        assert not opted_out["p0_attenuation"] and not opted_out["p0_optional"]
        assert opted_out["p0_depth_limit"] == 16.0
    hip = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=True)))
    cuda = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=False)))
    assert active(cuda, stats) and not active(hip, stats)
    with fp64_fused_trial(p0_attenuation=True) as trial:
        # Explicit trials stay mandatory: HIP raises in prepare_element.
        assert active(hip, trial)


def test_gpu_weight_inputs():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("GPU required")
    expected = np.arange(20, dtype=np.float64)[::2]
    grid = cp.ones(expected.shape)
    for band in (expected, cp.asarray(expected), cp.arange(20, dtype=cp.float64)[::2]):
        got = _band_weights(cp, band, grid)
        assert got.flags.c_contiguous
        np.testing.assert_array_equal(cp.asnumpy(got), expected)
