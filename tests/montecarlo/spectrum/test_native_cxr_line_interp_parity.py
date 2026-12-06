"""Port of Ferrite's CXR interpolation parity fixtures at 061da137324ce077e2d108e1075ac501777c3e58."""

import numpy as np
import pytest

from pyrite import _native_cpu
from pyrite._backend import REAL
from pyrite.montecarlo import mc_cxr_spectrum
from pyrite.montecarlo.spectrum.cxr import _pair_mask
from pyrite.montecarlo.spectrum.cxr._kernels import (
    _interp_gather_cxr_tables,
    _interp_index,
    _log_interp_fraction,
)
from tests.montecarlo.spectrum.test_layered_batched_route import (
    HKLS,
    LAYERS,
    TILTED_N_HAT,
    _segments,
)


@pytest.fixture
def native():
    extension = pytest.importorskip("_pyrite_ferrite")
    assert callable(getattr(extension, "line_gather", None)), "Rebuild the Ferrite wheel"
    return extension


def test_force_cxr_checks_kernel_capability(monkeypatch):
    def probe_only(*, force):
        assert force
        return object()

    monkeypatch.setattr(_native_cpu, "load_native_cpu", probe_only)
    monkeypatch.delenv("PYRITE_FERRITE_CXR", raising=False)
    assert _native_cpu.load_cxr_cpu() is None
    monkeypatch.setenv("PYRITE_FERRITE_CXR", "1")
    with pytest.raises(RuntimeError, match="wheel with CXR kernels"):
        _native_cpu.load_cxr_cpu()


@pytest.mark.parametrize("shape", [(29,), (6, 8), (1, 17)])
@pytest.mark.parametrize("elements", [1, 9])
def test_line_bracket_and_gather(native, shape, elements):
    rng = np.random.default_rng(703)
    grid = np.unique(np.r_[np.linspace(1e3, 8e3, 89), 8e3 + 1e-9, 8.049e3, 1.2e5])
    x = rng.uniform(grid[0], grid[-1], shape)
    x.flat[:11] = [
        -np.inf,
        -0.0,
        0.0,
        grid[0],
        np.nextafter(grid[0], np.inf),
        grid[11],
        np.nextafter(grid[11], -np.inf),
        grid[-1],
        np.nextafter(grid[-1], -np.inf),
        np.inf,
        np.nan,
    ]
    rows = rng.integers(0, 4, shape[-1], dtype=np.int32)
    couplings = tuple(rng.normal(size=(4, grid.size)) for _ in range(4))
    log_mu = rng.normal(-8, 2, (elements, grid.size))

    idx, frac, below, above = _interp_index(x, grid)
    log_frac = _log_interp_fraction(x, grid, idx)
    bracket = native.line_bracket(x, grid)
    for got, want in zip(bracket, (idx, frac, log_frac, below, above), strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
    for i, want in ((0, idx), (1, frac), (3, below), (4, above)):
        np.testing.assert_array_equal(bracket[i], want)
    # log1p differs by platform libm. Allow a few rounding steps around the division.
    np.testing.assert_allclose(bracket[2], log_frac, rtol=8 * np.finfo(float).eps, atol=0)

    want = _interp_gather_cxr_tables(idx, frac, log_frac, below, above, *couplings, log_mu, rows)
    got = native.line_gather(*bracket, *couplings, log_mu, rows)
    for actual, expected in zip(got, want, strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
    for actual, expected in zip(got[:4], want[:4], strict=True):
        np.testing.assert_array_equal(actual, expected)
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(
            actual[finite].view(np.uint64), expected[finite].view(np.uint64)
        )
    # Propagate log-fraction error through blend and exp, then sum positive terms.
    np.testing.assert_allclose(got[4], want[4], rtol=64 * np.finfo(float).eps, atol=0)


def test_empty_line_gather(native):
    grid = np.array([1.0, 2.0])
    table = grid[None, :]
    bracket = native.line_bracket(np.empty((3, 0)), grid)
    out = native.line_gather(*bracket, table, table, table, table, table, np.empty(0, np.int32))
    assert all(x.shape == (3, 0) for x in out)


def test_bindings_reject_bad_inputs(native):
    grid = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="at least two"):
        native.line_bracket(grid, grid[:1])
    with pytest.raises(ValueError, match=r"energy.*C-contiguous"):
        native.line_bracket(grid[::2], grid)
    with pytest.raises(ValueError, match=r"energy.*1-D or 2-D"):
        native.line_bracket(grid[None, None, :], grid)
    with pytest.raises(TypeError, match="energy"):
        native.line_bracket(grid.astype(np.float32), grid)

    bracket = native.line_bracket(grid, grid)
    idx, frac, log_frac, below, above = bracket
    table = np.ones((2, 3))
    rows = np.array([0, 1, 0], dtype=np.int32)
    tables = (table,) * 5
    with pytest.raises(ValueError, match="table_row"):
        native.line_gather(*bracket, *tables, rows + 2)
    with pytest.raises(ValueError, match="bracket index"):
        native.line_gather(idx + 3, frac, log_frac, below, above, *tables, rows)
    with pytest.raises(ValueError, match="same shape"):
        native.line_gather(idx, frac[None, :], log_frac, below, above, *tables, rows)
    with pytest.raises(ValueError, match="table shape"):
        native.line_gather(*bracket, *tables[:4], np.ones((3, 2)), rows)


@pytest.mark.parametrize("shape", [(20,), (4, 5), (3, 0)])
@pytest.mark.parametrize("grid", [[10.0, 20.0, 50.0], [10.0, 10.0, 20.0, 20.0, 50.0, 50.0]])
def test_line_bracket_spans_matches_dense_bytes(native, shape, grid):
    grid = np.array(grid)
    x = np.array(
        [
            -np.inf,
            -0.0,
            0.0,
            np.nextafter(10.0, -np.inf),
            10.0,
            np.nextafter(10.0, np.inf),
            15.0,
            np.nextafter(20.0, -np.inf),
            20.0,
            np.nextafter(20.0, np.inf),
            30.0,
            np.nextafter(50.0, -np.inf),
            50.0,
            np.nextafter(50.0, np.inf),
            100.0,
            np.inf,
            np.nan,
            -np.nan,
            12.0,
            21.0,
        ]
    )[: np.prod(shape)].reshape(shape)
    dense = native.line_bracket(x, grid)
    spans = native.line_bracket_spans(x, grid)
    for actual, expected in zip(spans, dense, strict=True):
        assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype)
        assert actual.tobytes() == expected.tobytes()


@pytest.mark.skipif(
    not _pair_mask.numpy_backend() or REAL != np.float64, reason="FP64 NumPy scorer only"
)
def test_line_bracket_spans_preserves_layered_spectra_and_audit(native, monkeypatch):
    grid = np.arange(500.0, 4000.0, 8.0)
    hkls = HKLS + [tuple(-axis for axis in hkl) for hkl in HKLS]
    segments = _segments()

    def score():
        audit = {"start_eV": grid[0], "stop_eV": grid[-1], "n_electrons": 4}
        with np.errstate(over="ignore"):
            spectra = mc_cxr_spectrum(
                segments,
                grid,
                crystal="hopg",
                hkl_list=hkls,
                n_hat=TILTED_N_HAT,
                layers=LAYERS,
                components=True,
                truncation_audit=audit,
                B_ang2=0.8,
            )
        return spectra, {key: np.asarray(value).tobytes() for key, value in audit.items()}

    monkeypatch.setenv("PYRITE_FERRITE_CXR", "1")
    monkeypatch.delenv("PYRITE_FERRITE_CXR_SPANS", raising=False)
    dense, dense_audit = score()

    span_bracket = native.line_bracket_spans
    invoked = []

    def observe(*args):
        invoked.append(args[0].shape)
        return span_bracket(*args)

    monkeypatch.setattr(native, "line_bracket_spans", observe)
    monkeypatch.setenv("PYRITE_FERRITE_CXR_SPANS", "1")
    spans, spans_audit = score()
    assert invoked
    assert "electron_mass" in dense_audit
    assert spans_audit == dense_audit
    for actual, expected in zip(spans, dense, strict=True):
        assert actual.tobytes() == expected.tobytes()
