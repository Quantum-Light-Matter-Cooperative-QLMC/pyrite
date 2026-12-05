"""Compare the native Faddeeva function with the installed SciPy build."""

import platform

import numpy as np
import pytest
import scipy
from scipy.special import wofz

from pyrite import _native
from pyrite._util import kernel_backend
from pyrite.montecarlo.channeling import emission
from tests.helpers.native_parity import assert_same_bits

# The pinned arm64 macOS SciPy build shares the Rust port's exact associations
# and libm results. Allow four representable steps per component on other builds
# for differences in their arithmetic and elementary functions.
_MAX_ULPS = (
    0
    if (platform.system(), platform.machine(), scipy.__version__) == ("Darwin", "arm64", "1.18.1")
    else 4
)


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)


def _grid(x, y):
    x, y = np.broadcast_arrays(np.asarray(x)[None, :], np.asarray(y)[:, None])
    z = np.empty(x.shape, dtype=np.complex128)
    z.real, z.imag = x, y
    return z


def _signed(values):
    return np.concatenate((-values, values))


def _neighbors(values):
    values = np.asarray(values)
    return np.stack((np.nextafter(values, -np.inf), values, np.nextafter(values, np.inf))).ravel()


def _line_inputs(n_energy=2400, n_modes=32):
    # Match the planar demo's 0.1–100 keV window and the spectrum's broadcast
    # over modes, with spread proportional to the line centre.
    energies = np.linspace(100.0, 100_000.0, n_energy)
    centre = np.linspace(2400.0, 70_000.0, n_modes)
    detuning = energies[:, None] - centre
    hwhm = np.geomspace(0.4, 200.0, n_modes)
    sigma = 1.5e-3 * centre
    return detuning, hwhm, sigma


def _region_inputs(region):
    smallest = np.finfo(float).smallest_subnormal
    log_wide = np.geomspace(1e-300, 1e300, 1201)
    if region == "real-axis":
        # Axis lookup boundaries, asymptotic switches and exp(-x^2) underflow.
        underflow = np.sqrt(-np.log(smallest) + np.log(2.0))
        breaks = np.r_[100.0 / np.arange(3, 100) - 1, 45.0, 5e7, underflow]
        axis = np.r_[0.0, smallest, log_wide, np.linspace(0, 51, 8193), _neighbors(breaks)]
        return _grid(_signed(axis), [-0.0, 0.0])
    if region == "imaginary-axis":
        breaks = np.r_[400.0 / np.arange(7, 100) - 4, 6.1, 26.7, 50.0, 5e7]
        axis = np.r_[0.0, smallest, log_wide, np.linspace(0, 53, 8193), _neighbors(breaks)]
        return _grid([-0.0, 0.0], _signed(axis))
    if region == "916-tiny-x":
        x = np.r_[smallest, np.geomspace(1e-300, 5e-4, 301, endpoint=False)]
        y = np.r_[np.geomspace(smallest, 1.0, 181), np.linspace(1, 7, 223)]
        return _grid(_signed(x), _signed(y))
    if region == "916-direct":
        return np.concatenate(
            [
                _grid(_signed(np.linspace(5e-4, 6.0, 231)), np.linspace(-7.0, 7.0, 258)).ravel(),
                _grid(_signed(np.linspace(6, 8, 137)), np.linspace(-0.1, 0.1, 128)).ravel(),
                _grid(_signed(np.linspace(8, 10, 111, endpoint=False)), [-1e-10, 1e-10]).ravel(),
            ]
        )
    if region == "916-near-real-axis":
        x = np.linspace(10.0, 28.0, 289)
        y = np.geomspace(smallest, 1e-10, 337)
        return _grid(_signed(x), _signed(y))
    if region == "continued-fraction":
        x = np.r_[1e-300, np.linspace(0.1, 110.0, 351), np.geomspace(111, 3990, 83)]
        y = np.r_[np.geomspace(1e-300, 7.0, 101), np.linspace(7.01, 30, 197)]
        z = _grid(_signed(x), _signed(y))
        ax, ay = np.abs(z.real), np.abs(z.imag)
        cf = (ay > 7) | (ax > 28) | ((ax > 6) & (ay > 0.1)) | ((ax > 8) & (ay > 1e-10))
        return z[cf & (ax + ay <= 4000)]
    if region == "two-term":
        x = np.r_[1e-300, np.geomspace(1, 4e6, 223)]
        y = np.r_[1e-300, np.geomspace(4000, 5e6, 211)]
        z = _grid(_signed(x), _signed(y))
        return z[np.abs(z.real) + np.abs(z.imag) > 4000]
    if region == "one-term":
        x = np.r_[1e-300, np.geomspace(1e-290, 1e300, 321), np.finfo(float).max]
        y = np.r_[smallest, 1e-300, np.geomspace(1e7, 1e300, 153), np.finfo(float).max]
        z = _grid(_signed(x), _signed(y))
        with np.errstate(over="ignore"):
            return z[np.abs(z.real) + np.abs(z.imag) > 1e7]
    if region == "boundaries":
        local = _grid(
            _signed(_neighbors([5e-4, 6.0, 8.0, 10.0, 28.0])),
            _signed(_neighbors([1e-10, 0.1, 5.0, 6.0, 7.0])),
        )
        crossings = [
            _grid(_signed(_neighbors([limit - y])), [-y, y]).ravel()
            for limit in (4000.0, 1e7)
            for y in (0.125, 10.0, limit / 2, limit - 1.0)
        ]
        return np.concatenate([local.ravel(), *crossings])
    if region == "overflow-underflow":
        # Cross the exp overflow and underflow boundaries at multiple phases.
        x = _signed(np.geomspace(smallest, 1e152, 303))
        y = -np.sqrt(x[None, :] ** 2 + np.linspace(708, 747, 181)[:, None])
        overflow = x + 1j * y
        x = _signed(np.geomspace(32, 1e152, 203))
        y = -np.sqrt(x[None, :] ** 2 - np.linspace(708, 747, 181)[:, None])
        underflow = x + 1j * y
        near_diagonal = _grid(
            _signed(_neighbors([1e153, 1e154, 1e155, 1e200, 1e300])),
            -_neighbors([1e153, 1e154, 1e155, 1e200, 1e300]),
        )
        phase_overflow = _grid(
            _signed(np.array([smallest, 1e-100, 1.0, 1e109, 1e150])), [-1e200, -1e300]
        )
        return np.concatenate(
            (overflow.ravel(), underflow.ravel(), near_diagonal.ravel(), phase_overflow.ravel())
        )
    if region == "nonfinite":
        values = [-np.inf, -1e300, -7.0, -0.0, 0.0, 7.0, 1e300, np.inf, np.nan]
        return _grid(values, values)
    assert region == "production"
    x, h, sigma = _line_inputs()
    return (x + 1j * h) / (np.sqrt(2.0) * sigma)


def _component_ulps(actual, expected, z):
    maxima = []
    points = []
    for a, e in ((actual.real, expected.real), (actual.imag, expected.imag)):
        np.testing.assert_array_equal(np.isnan(a), np.isnan(e))
        np.testing.assert_array_equal(np.isposinf(a), np.isposinf(e))
        np.testing.assert_array_equal(np.isneginf(a), np.isneginf(e))
        finite = np.isfinite(e)
        both_zero = (a == 0.0) & (e == 0.0)
        assert_same_bits(a[both_zero], e[both_zero])
        # Order IEEE-754 binary64 bits monotonically across negative doubles
        # and positive doubles, mapping both signed zeros to the same rank.
        sign = np.uint64(1 << 63)
        a_bits, e_bits = a[finite].view(np.uint64), e[finite].view(np.uint64)
        aa = np.where(a_bits & sign, sign - (a_bits & ~sign), sign + a_bits)
        ee = np.where(e_bits & sign, sign - (e_bits & ~sign), sign + e_bits)
        distances = np.maximum(aa, ee) - np.minimum(aa, ee)
        maxima.append(int(distances.max(initial=0)))
        if distances.size:
            worst = distances.argmax()
            points.append((z[finite][worst], a[finite][worst], e[finite][worst]))
    return tuple(maxima), points


@pytest.mark.parametrize(
    "region",
    [
        "real-axis",
        "imaginary-axis",
        "916-tiny-x",
        "916-direct",
        "916-near-real-axis",
        "continued-fraction",
        "two-term",
        "one-term",
        "boundaries",
        "overflow-underflow",
        "nonfinite",
        "production",
    ],
)
def test_wofz_regions(region):
    z = np.ascontiguousarray(_region_inputs(region))
    actual = _native.special_wofz(z)
    expected = wofz(z)
    maxima, points = _component_ulps(actual, expected, z)
    print(f"{region}: {z.size:,} points, worst real/imaginary ULPs {maxima}, at {points}")
    assert max(maxima) <= _MAX_ULPS


def test_planar_catalog_wofz(monkeypatch):
    from dataclasses import replace

    from pyrite.materials.channeling import planar_profile
    from pyrite.montecarlo.channeling.density import DensityMatrixSolver
    from pyrite.montecarlo.channeling.operators import electronic_kernel, tds_kernel

    kinetic = 5e6
    profile = planar_profile("silicon", (1, 1, 0), 293.15)
    # Use the planar demo's Bloch cell count and broaden the catalog at
    # nonzero beam spread so kind_spectra supplies actual Gaussian modes.
    grid = {"n_cells": 8, "max_order": 12}
    kernel = tds_kernel(profile, kinetic, **grid) + electronic_kernel(profile, kinetic, **grid)
    lines = emission.emission_lines(DensityMatrixSolver(profile, kinetic, kernel))
    group = max(lines.groups, key=lambda group: group.eigenvalues.size)
    lines = replace(lines, groups=(group,))
    energies = np.linspace(100.0, 100_000.0, 1200)
    profiles = []
    reference_profile = emission._complex_profile

    def compare(detuning, hwhm, sigma):
        assert np.all(sigma > 0)
        z = (detuning + 1j * hwhm) / (np.sqrt(2.0) * sigma)
        maxima, points = _component_ulps(_native.special_wofz(z), wofz(z), z)
        print(f"planar-catalog: {z.size:,} points, worst real/imaginary ULPs {maxima}, at {points}")
        assert max(maxima) <= _MAX_ULPS
        profiles.append(z.shape)
        return reference_profile(detuning, hwhm, sigma)

    monkeypatch.setattr(emission, "_complex_profile", compare)
    lines.kind_spectra(energies, np.ones(lines.size), 0.0, 1.5e-3)
    assert profiles == [(energies.size, group.eigenvalues.size)]


@pytest.mark.parametrize("shape", [(), (0, 3, 4), (2, 3, 4)])
def test_wofz_array_shape(shape):
    z = np.full(shape, 1.25 + 0.5j, dtype=np.complex128)
    actual = _native.special_wofz(z)
    assert isinstance(actual, np.ndarray)
    assert actual.shape == shape
    assert actual.dtype == np.complex128
    np.testing.assert_array_equal(z, np.full_like(z, 1.25 + 0.5j))
    maxima, _ = _component_ulps(actual, wofz(z), z)
    assert max(maxima) <= _MAX_ULPS


@pytest.mark.parametrize("scalar", [complex, np.complex128])
def test_wofz_scalar(scalar):
    z = scalar(1.25 + 0.5j)
    actual = _native.special_wofz(z)
    assert isinstance(actual, complex)
    maxima, _ = _component_ulps(np.asarray(actual), wofz(z), np.asarray(z))
    assert max(maxima) <= _MAX_ULPS


def test_wofz_array_storage():
    z = np.array([[1.5 + 2j, 4 - 3j], [2 + 1j, -3j]])
    unaligned = np.ndarray(z.shape, dtype=z.dtype, buffer=bytearray(z.nbytes + 1), offset=1)
    unaligned[...] = z
    assert unaligned.flags.c_contiguous and not unaligned.flags.aligned
    for array in (z.astype(z.dtype.newbyteorder("S")), unaligned):
        actual = _native.special_wofz(array)
        assert actual.shape == array.shape and actual.dtype == np.complex128
        maxima, _ = _component_ulps(actual, wofz(z), z)
        assert max(maxima) <= _MAX_ULPS


@pytest.mark.parametrize(
    "z",
    [
        np.ones((2, 3), dtype=np.complex128).T,
        np.ones(6, dtype=np.complex128)[::2],
        np.ones(2, dtype=np.complex64),
    ],
)
def test_wofz_rejects_unsupported_arrays(z):
    with pytest.raises(ValueError, match="C-contiguous|complex128"):
        _native.special_wofz(z)


@pytest.mark.parametrize(
    ("backend", "verified"), [("numba", True), ("rust", False), ("rust", True)]
)
def test_complex_profile_selector(monkeypatch, backend, verified):
    x, h, sigma = _line_inputs(512, 16)
    sigma[0] = 0.0  # Include the Lorentzian branch.
    x = np.asfortranarray(x)
    expected = emission._complex_profile(x, h, sigma)
    native_wofz = _native.special_wofz
    calls = []

    def spy(z):
        assert z.flags.c_contiguous
        calls.append(z.shape)
        return native_wofz(z)

    monkeypatch.setattr(_native, "special_wofz", spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)

    def rounding_verified(site):
        assert site == "scipy"
        return verified

    monkeypatch.setattr(kernel_backend, "native_rounding_verified", rounding_verified)
    actual = emission._complex_profile(x, h, sigma)
    assert calls == ([x.shape] if backend == "rust" and verified else [])
    maxima, _ = _component_ulps(actual, expected, x)
    # The Gaussian normalization division can round by one further step.
    assert max(maxima) <= (_MAX_ULPS + 1 if _MAX_ULPS else 0)
