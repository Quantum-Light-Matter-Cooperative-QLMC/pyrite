"""Calibration and fallback for build-dependent native rounding."""

import os
import platform
import subprocess
import sys
from dataclasses import fields
from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _native
from pyrite._math_mode import math_mode_scope
from pyrite._util import native_reference
from pyrite._util.kernel_backend import native_rounding_verified
from pyrite.montecarlo.spectrum.cxr._node_window import NodeTail, accumulate_sincsq_windowed
from pyrite.montecarlo.transport.photon_histories import PhotonAperture, track_photon_histories
from tests.helpers.native_parity import assert_same_bits

_SITES = dict(_native.reference_sites())
_ARM64_MAC = platform.system() == "Darwin" and platform.machine() == "arm64"


#: Sites whose library rounds without contraction on macOS arm64: SciPy's
#: `_ppoly.evaluate` and OpenBLAS's three-node Cholesky solve.
_PLAIN_ON_ARM64_MAC = frozenset({"scipy_ppoly", "blas_spline_cholesky"})


@pytest.mark.skipif(not _ARM64_MAC, reason="Legacy mask was verified on macOS arm64")
def test_legacy_mask():
    assert native_reference.calibrate() == _SITES.keys()
    fused = sum(bit for name, bit in _SITES.items() if name not in _PLAIN_ON_ARM64_MAC)
    assert _native.reference_mask() == fused


@pytest.mark.skipif(not _ARM64_MAC, reason="Check the discriminators on their discovery build")
@pytest.mark.parametrize("site", _SITES)
def test_probe_discriminates(site):
    expected, rust = native_reference.SITE_PROBES[site](_native)
    expected = np.asarray(expected).tobytes()
    mask = _native.reference_mask()
    assert np.asarray(rust()).tobytes() == expected
    try:
        _native.reference_set_mask(mask ^ _SITES[site])
        assert np.asarray(rust()).tobytes() != expected
    finally:
        _native.reference_set_mask(mask)


def test_calibration_is_lazy_per_site_and_cached(monkeypatch):
    monkeypatch.setattr(native_reference, "_verified", None)
    monkeypatch.setattr(native_reference, "_checked", frozenset())
    calibration = Mock(side_effect=lambda names: frozenset(names) - {"scipy"})
    monkeypatch.setattr(native_reference, "_calibrate", calibration)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    assert not native_rounding_verified("numpy_interp")
    calibration.assert_not_called()

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    assert native_rounding_verified("numpy_interp")
    assert native_rounding_verified("numpy_interp")
    calibration.assert_called_once_with(frozenset({"numpy_interp"}))
    assert not native_rounding_verified("scipy")
    assert not native_rounding_verified()
    assert not native_rounding_verified()
    assert [call.args[0] for call in calibration.call_args_list] == [
        frozenset({"numpy_interp"}),
        frozenset({"scipy"}),
        frozenset(_SITES) - {"numpy_interp", "scipy"},
    ]


def test_scene_construction_under_rust_does_not_import_numba():
    # Only the sites a call site reaches are probed: the crystal routines a
    # scene uses must not pull in the Numba fast-math probe.
    script = (
        "import sys\n"
        "import pyrite as pr\n"
        "import pyrite.beams, pyrite.geometry\n"
        "pr.Scene(pr.Beam(energy_keV=30.0, transverse=pr.beams.Spot(),"
        " longitudinal=pr.beams.PointBunch()),"
        " pr.geometry.Slab('hopg', footprint=pr.geometry.Footprint(1.0, 1.0)), pr.Detector())\n"
        "assert 'numba' not in sys.modules\n"
    )
    env = {**os.environ, "PYRITE_KERNEL_BACKEND": "rust"}
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False, env=env
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "site", ["blas_dot", "blas_gemv", "blas_gemm", "numpy_interp", "numpy_signed_zero"]
)
def test_photon_queue_falls_back(monkeypatch, site):
    aperture = PhotonAperture((0, 0, 4), (0.8, 0.0, -0.6), (0.0, 1.0, 0.0), 2, 3)
    batch = (
        np.array([[0.25, 0.5, -1.0]]),
        np.array([[0.0, 0.0, 1.0]]),
        np.array([2000.0]),
        np.array([1.0]),
        np.array([0]),
        np.array([0]),
    )
    spy = Mock(wraps=_native.photon_track_histories)
    monkeypatch.setattr(_native, "photon_track_histories", spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = track_photon_histories(
        *batch, [], seed=104, photon_cutoff_eV=20.0, electron_cutoff_eV=40.0, aperture=aperture
    )
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(native_reference, "_verified", frozenset(_SITES) - {site})
    actual = track_photon_histories(
        *batch, [], seed=104, photon_cutoff_eV=20.0, electron_cutoff_eV=40.0, aperture=aperture
    )
    spy.assert_not_called()
    for field in fields(expected):
        a, b = getattr(actual, field.name), getattr(expected, field.name)
        assert a.keys() == b.keys()
        for key in a:
            assert a[key].dtype == b[key].dtype
            assert a[key].tobytes() == b[key].tobytes()


def test_fast_window_falls_back(monkeypatch):
    grid = np.arange(10.0, 20.0)

    def score():
        target = np.zeros_like(grid)
        tail = NodeTail(grid, 1, 100.0)
        accumulate_sincsq_windowed(
            np.array([11.75, 14.4]),
            np.array([1.2, 1.7]),
            [np.array([0.7, -1.3])],
            grid,
            [target],
            tail,
            [0],
        )
        return target

    spy = Mock(wraps=_native.spectrum_sincsq_window_reduce_fast)
    monkeypatch.setattr(_native, "spectrum_sincsq_window_reduce_fast", spy)
    with math_mode_scope("fast"):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
        expected = score()
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
        monkeypatch.setattr(native_reference, "_verified", frozenset(_SITES) - {"numba_fastmath"})
        assert_same_bits(score(), expected)
    spy.assert_not_called()
