"""The ``rust`` twin of the two-beam Laue mode grid (``spectrum_host_laue_modes``).

Under ``PYRITE_KERNEL_BACKEND=rust`` the ``(depth, energy)`` grid of
:func:`~pyrite.montecarlo.spectrum.diffracted_brem.laue_mode_intensities`
must return the NumPy reference's bits, for any thread count, and keep NumPy
wherever the twin does not model the arguments.

Validation: diffracted-bremsstrahlung, diffracted-characteristic-radiation
"""

import numba
import numpy as np
import pytest

from pyrite import _native
from pyrite._util.kernel_backend import native_rounding_verified
from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.spectrum import diffracted_brem as db
from tests.helpers.native_parity import assert_same_bits

S_HAT = np.array([0.0, 0.0, 1.0])
N_HAT = np.array([np.sin(np.pi / 4), 0.0, np.cos(np.pi / 4)])
G = np.array([-2.4, 0.0, 0.35])  # asymmetric Laue: Q_hat.s != n.s
E_B = -HBARC_EV_ANG * (G @ G) / (2.0 * N_HAT @ G)
CHI_G, CHI_0 = 3e-5, complex(-2e-5, 4e-7)


def _grid(n_depth, n_energy):
    """Energies across the line and depths from the surface (``x = 0``),
    through the small-``x`` branch, to deep in the crystal."""
    energy = E_B + np.linspace(-40.0, 40.0, n_energy)
    if n_depth == 1:
        return energy, np.array([5000.0])
    return energy, np.r_[0.0, 1e-3, np.geomspace(1.0, 2e5, n_depth - 2)]


def _spy(monkeypatch):
    """Record each native grid call's result."""
    results = []
    binding = _native.spectrum_host_laue_modes

    def spy(*args, **kwargs):
        results.append(binding(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(_native, "spectrum_host_laue_modes", spy)
    return results


def _both(monkeypatch, call):
    """``(rust, numba)`` results of ``call`` and the native calls' results."""
    with monkeypatch.context() as patch:
        patch.setenv("PYRITE_KERNEL_BACKEND", "numba")
        reference = call()
    with monkeypatch.context() as patch:
        patch.setenv("PYRITE_KERNEL_BACKEND", "rust")
        if not native_rounding_verified(*db._LAUE_SITES):
            pytest.skip("the Laue rounding sites are not reproducible on this build")
        results = _spy(patch)
        native = call()
    return native, reference, results


def _assert_same(native, reference):
    assert type(native) is type(reference)
    if isinstance(reference, tuple):
        assert len(native) == len(reference)
        for got, want in zip(native, reference, strict=True):
            _assert_same(got, want)
        return
    assert native.dtype == reference.dtype
    assert native.shape == reference.shape
    # The outputs own their buffers, as NumPy's do (NumPy elides only those).
    assert native.flags.owndata and native.flags.c_contiguous
    assert_same_bits(native.view(np.float64), reference.view(np.float64))


# Below and above NumPy's 16384-element elision threshold, which swaps the
# transmitted product's operands, and one depth row above it, which also
# swaps the cross term's.
@pytest.mark.parametrize("n_depth, n_energy", [(3, 4), (8, 300), (64, 300), (1, 20000)])
@pytest.mark.parametrize("cross", [False, True])
def test_mode_grid_matches_numpy_bits(monkeypatch, n_depth, n_energy, cross):
    energy, depth = _grid(n_depth, n_energy)

    def call():
        return db.laue_mode_intensities(energy, N_HAT, G, S_HAT, CHI_G, CHI_0, depth, cross=cross)

    native, reference, results = _both(monkeypatch, call)
    assert results == [True]
    _assert_same(native, reference)


def test_diffracted_intensity_matches_numpy_bits(monkeypatch):
    energy, depth = _grid(64, 300)

    def call():
        return db.laue_diffracted_intensity(energy, N_HAT, G, S_HAT, CHI_G, CHI_0, depth)

    native, reference, results = _both(monkeypatch, call)
    assert results == [True]
    _assert_same(native, reference)
    full = db.laue_mode_intensities(energy, N_HAT, G, S_HAT, CHI_G, CHI_0, depth)
    assert_same_bits(native, full[1])


def test_thread_count_does_not_change_bits(monkeypatch):
    energy, depth = _grid(16, 2000)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    if not native_rounding_verified(*db._LAUE_SITES):
        pytest.skip("the Laue rounding sites are not reproducible on this build")
    grids = []
    for threads in (1, 3, 8):
        monkeypatch.setattr(numba, "get_num_threads", lambda threads=threads: threads)
        grids.append(
            db.laue_mode_intensities(energy, N_HAT, G, S_HAT, CHI_G, CHI_0, depth, cross=True)
        )
    for grid in grids[1:]:
        _assert_same(grid, grids[0])


def test_unmodeled_exp_arguments_keep_numpy(monkeypatch):
    # A gaining medium (Im chi_0 < 0) grows the phase past libm's scaled range.
    energy, depth = _grid(6, 50)
    depth = depth * 1e3

    def call():
        with np.errstate(over="ignore", invalid="ignore"):
            return db.laue_mode_intensities(
                energy, N_HAT, G, S_HAT, CHI_G, complex(-2e-5, -1e-4), depth, cross=True
            )

    native, reference, results = _both(monkeypatch, call)
    assert results == [False]
    assert not np.isfinite(reference[0]).all()
    _assert_same(native, reference)


def test_real_chi0_keeps_numpy(monkeypatch):
    energy, depth = _grid(4, 20)

    def call():
        return db.laue_mode_intensities(energy, N_HAT, G, S_HAT, CHI_G, 0.0, depth, cross=True)

    native, reference, results = _both(monkeypatch, call)
    assert results == []
    _assert_same(native, reference)


def test_binding_checks_shapes():
    depth = np.array([0.0, 10.0])
    terms = np.zeros((2, 3, 10))
    d2 = np.empty((2, 3))
    assert _native.spectrum_host_laue_modes(depth, terms, d2)
    with pytest.raises(ValueError, match="terms must have shape"):
        _native.spectrum_host_laue_modes(depth, np.zeros((2, 3, 9)), d2)
    with pytest.raises(ValueError, match="d2 does not match"):
        _native.spectrum_host_laue_modes(depth, terms, np.empty((3, 2)))
    with pytest.raises(ValueError, match="x does not match"):
        _native.spectrum_host_laue_modes(depth, terms, d2, np.empty((2, 3)), np.empty((2, 2, 2)))
