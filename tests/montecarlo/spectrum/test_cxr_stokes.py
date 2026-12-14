"""Analytic limits for intrinsic CXR polarization."""

import os
import subprocess
import sys

import numpy as np
import pytest

from pyrite._backend import REAL
from pyrite.montecarlo.spectrum import mc_cxr_spectrum
from pyrite.montecarlo.spectrum.cxr._stokes import lab_basis, lab_fields, stokes_fields
from tests.helpers.backend import cupy_device_backend
from tests.montecarlo.coherent.test_coherent_emission import _segments, _straight_flight_segments


@pytest.mark.parametrize("n_hat", ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.6, 0.0, -0.8]))
def test_lab_basis_is_transverse_and_right_handed(n_hat):
    x, y = lab_basis(n_hat)
    np.testing.assert_allclose(np.cross(x, y), n_hat, atol=1e-15)
    np.testing.assert_allclose(np.stack((x, y)) @ n_hat, 0.0, atol=1e-15)


def test_circular_sign_and_common_phase():
    np.testing.assert_array_equal(stokes_fields(1.0 + 0.0j, 1.0j), [2.0, 0.0, 0.0, 2.0])
    np.testing.assert_array_equal(stokes_fields(1.0 + 0.0j, -1.0j), [2.0, 0.0, 0.0, -2.0])
    np.testing.assert_array_equal(stokes_fields(1.0 + 2.0j, 2.0 + 4.0j), [25, -15, 20, 0])


def test_azimuthal_average_cancels_linear_stokes_on_axis():
    angles = np.arange(8) * np.pi / 4
    sigma = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(8)))
    n_hat = np.array([0.0, 0.0, 1.0])
    pi = np.cross(sigma, n_hat)
    x, y = lab_fields(lab_basis(n_hat), sigma, pi, 1.0j, 2.0j)
    np.testing.assert_allclose(np.sum(stokes_fields(x, y), axis=1), [40, 0, 0, 0], atol=2e-14)


def test_shchagin_kinematic_pxr_equal_offsets():
    # Eq. (20): E_perp/E_parallel = -1/cos(2 phi) at equal offsets.
    # At a 30-degree Bragg angle this is -2. The analyzer axes here are
    # +x in the diffraction plane and +y perpendicular to it.
    n_hat = np.array([0.0, 0.0, 1.0])
    x, y = lab_fields(lab_basis(n_hat), np.array([0, 1, 0]), np.array([1, 0, 0]), -2.0j, 1.0j)
    i, q, u, v = stokes_fields(x, y)
    assert q / i == pytest.approx(-0.6)
    assert u / i == pytest.approx(-0.8)
    assert np.hypot(q, u) / i == pytest.approx(1.0)
    assert v == 0


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"coherent": True},
        {"coherent": True, "physical_electrons": 1},
        {"line_quadrature": "bin-mean"},
    ],
)
def test_stokes_planar_line_preserves_scalar_intensity_bitwise(options):
    grid = np.arange(700.0, 1500.0, 5.0)
    kwargs = dict(crystal="hopg", hkl_list=[(0, 0, 2)], B_ang2=0.8, n_hat=[0.8, 0.0, 0.6])
    segments = _segments()
    intensity = mc_cxr_spectrum(segments, grid, **kwargs, **options)
    stokes = mc_cxr_spectrum(segments, grid, **kwargs, **options, stokes=True)
    peak = intensity.max()
    assert peak > 0.0
    np.testing.assert_array_equal(stokes[:, 0], intensity)
    tolerance = max(1e-10, 500 * np.finfo(REAL).eps)
    np.testing.assert_allclose(stokes[:, 1], intensity, rtol=tolerance, atol=peak * tolerance)
    np.testing.assert_allclose(stokes[:, 2:], 0.0, atol=peak * tolerance)


def test_grouped_stokes_forms_fields_before_power():
    grid = np.arange(700.0, 1500.0, 5.0)
    kwargs = dict(
        crystal="hopg",
        hkl_list=[(0, 0, 2)],
        B_ang2=0.8,
        n_hat=[1, 0, 0.1],
        node_support_cutoff=None,
    )
    grouped = _straight_flight_segments(split=True)
    grouped["flight_id"] = np.zeros(2, dtype=np.int64)
    incoherent = mc_cxr_spectrum(grouped, grid, **kwargs, stokes=True)
    coherent = mc_cxr_spectrum(grouped, grid, **kwargs, stokes=True, coherent=True)
    peak = coherent[:, 0].max()
    assert peak > 0
    tolerance = max(1e-10, 500 * np.finfo(REAL).eps)
    np.testing.assert_allclose(incoherent, coherent, rtol=tolerance, atol=peak * tolerance)


def test_windowed_flight_uses_one_support_for_all_stokes():
    grid = np.arange(700.0, 1500.0, 0.5)
    kwargs = dict(crystal="hopg", hkl_list=[(0, 0, 2)], B_ang2=0.8, n_hat=[1, 0, 0.1])
    grouped = _straight_flight_segments(split=True, length=1500.0)
    grouped.update(flight_id=np.zeros(2, dtype=np.int64), thickness_ang=1600.0)
    full = mc_cxr_spectrum(grouped, grid, **kwargs, node_support_cutoff=None)
    windowed = mc_cxr_spectrum(grouped, grid, **kwargs, node_support_cutoff=10.0, stokes=True)
    peak = windowed[:, 0].max()
    assert np.max(np.abs(full - windowed[:, 0])) > 1e-6 * peak
    tolerance = max(2e-10, 500 * np.finfo(REAL).eps)
    np.testing.assert_allclose(
        windowed[:, 1], windowed[:, 0], rtol=tolerance, atol=peak * tolerance
    )
    np.testing.assert_allclose(windowed[:, 2:], 0.0, atol=peak * tolerance)


def test_pxr_production_near_bragg_matches_shchagin(monkeypatch):
    from pyrite.montecarlo.spectrum.cxr import _setup

    # Drop the dielectric correction to compare the vacuum kinematic angular
    # ratio. The finite offset dominates the residual recoil and 1/gamma² terms.
    monkeypatch.setattr(
        _setup, "refractive_index", lambda crystal, energies, *args: np.ones_like(energies)
    )
    phi = np.pi / 6
    c, s = np.cos(2 * phi), np.sin(2 * phi)
    n_hat = np.array([s, 0.0, c]) + 0.004 * np.array([c, 1.0, -s])
    segments = _segments()
    segments["E_keV"][:] = 100_000.0
    stokes = mc_cxr_spectrum(
        segments,
        np.arange(3400.0, 3950.0, 2.0),
        crystal="hopg",
        hkl_list=[(0, 0, 2)],
        B_ang2=0.8,
        recip_miscut_rad=(np.pi / 2 - phi, np.pi),
        n_hat=n_hat,
        stokes="pxr",
    )
    i, q, u, v = stokes[np.argmax(stokes[:, 0])]
    assert i > 0
    # Eq. (20) is first order in the angular offsets. Allow percent-level
    # corrections to the signed analyzer ratios at this finite offset.
    np.testing.assert_allclose([q / i, u / i], [-0.6, -0.8], atol=0.025)
    assert np.hypot(q, u) / i == pytest.approx(1.0, abs=2e-12)
    assert abs(v / i) < 2e-12


def test_cbs_diagonal_matches_legacy_power():
    grid = np.arange(700.0, 1500.0, 5.0)
    kwargs = dict(crystal="hopg", hkl_list=[(0, 0, 2)], B_ang2=0.8, n_hat=[1, 0, 0.1])
    segments = _segments()
    _, _, diagonal = mc_cxr_spectrum(segments, grid, **kwargs, components=True)
    stokes = mc_cxr_spectrum(segments, grid, **kwargs, stokes="cbs")
    assert diagonal.max() > 0
    tolerance = max(1e-10, 500 * np.finfo(REAL).eps)
    np.testing.assert_allclose(
        stokes[:, 0], diagonal, rtol=tolerance, atol=tolerance * diagonal.max()
    )
    np.testing.assert_allclose(stokes[:, 1], stokes[:, 0], rtol=tolerance)
    np.testing.assert_allclose(stokes[:, 2:], 0.0, atol=tolerance * diagonal.max())


def _parity_spectra(backend):
    from pyrite._backend import BACKEND

    assert BACKEND.name == backend
    assert np.dtype(REAL) == np.dtype(np.float64)
    segments = {
        "r_mid": np.array([[0, 0, 5], [2, 1, 15], [1, 2, 8], [3, 5, 22]], dtype=float),
        "v_hat": np.array([[0, 0.6, 0.8], [0.6, 0, 0.8], [0.6, 0.8, 0], [0, -0.6, 0.8]]),
        "L_ang": np.full(4, 10.0),
        "E_keV": np.full(4, 30.0),
        "t_ang": np.array([0.0, 30.0, 0.0, 30.0]),
        "t0_ang": np.zeros(4),
        "elec_id": np.array([0, 0, 1, 1]),
        "layer": np.zeros(4, dtype=int),
        "Ne": 2,
        "thickness_ang": 50.0,
    }
    kwargs = dict(
        crystal="hopg",
        hkl_list=[(0, 0, 2), (1, 0, 1)],
        B_ang2=0.8,
        n_hat=[0.8, 0.0, 0.6],
        node_support_cutoff=None,
    )
    grid = np.arange(500.0, 1900.0, 4.0)
    output = []
    for coherent in (False, True):
        intensity = mc_cxr_spectrum(segments, grid, **kwargs, coherent=coherent)
        stokes = mc_cxr_spectrum(segments, grid, **kwargs, coherent=coherent, stokes=True)
        np.testing.assert_array_equal(stokes[:, 0], intensity)
        assert np.max(np.abs(stokes), axis=0).min() > 0.0
        output.append(stokes)
    return np.stack(output)


def _assert_fp64_parity(cpu, cuda):
    # Incoherent I comes from the existing scalar scorer, which the worker
    # checks bitwise on each backend. Use the scheduled CUDA FP64 bounds
    # (checks/scheduled_cuda_parity.py) for that cross-backend comparison.
    cpu_i, cuda_i = cpu[0, :, 0], cuda[0, :, 0]
    np.testing.assert_allclose(cuda_i, cpu_i, rtol=0.0, atol=cpu_i.max() * 1e-5)
    np.testing.assert_allclose(cuda_i.sum(), cpu_i.sum(), rtol=1e-5, atol=0.0)
    # Compare the signed densities against their own peaks so a weak U or V
    # signal cannot pass just because total intensity is much stronger.
    for mode, columns in ((0, range(1, 4)), (1, range(4))):
        for column in columns:
            reference = cpu[mode, :, column]
            peak = np.max(np.abs(reference))
            assert peak > 0.0
            np.testing.assert_allclose(cuda[mode, :, column], reference, rtol=0.0, atol=peak * 1e-8)


def test_cxr_stokes_cpu_cuda_fp64_parity(tmp_path):
    if cupy_device_backend() != "cuda":
        pytest.skip("CUDA device and CuPy required")
    arrays = {}
    for backend in ("cpu", "cuda"):
        path = tmp_path / f"{backend}.npy"
        env = {**os.environ, "PYRITE_MC_BACKEND": backend, "PYRITE_FP64": "1"}
        subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-c",
                "import sys, numpy as np; "
                "from tests.montecarlo.spectrum.test_cxr_stokes import _parity_spectra; "
                "np.save(sys.argv[2], _parity_spectra(sys.argv[1]))",
                backend,
                str(path),
            ],
            env=env,
            check=True,
            timeout=45,
        )
        arrays[backend] = np.load(path)
    _assert_fp64_parity(arrays["cpu"], arrays["cuda"])
