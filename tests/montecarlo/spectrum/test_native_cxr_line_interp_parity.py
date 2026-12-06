"""Port of Ferrite's CXR interpolation parity fixtures at 061da137324ce077e2d108e1075ac501777c3e58."""

import numpy as np
import pytest

from pyrite import _native_cpu
from pyrite._backend import REAL
from pyrite.montecarlo import mc_cxr_spectrum
from pyrite.montecarlo.spectrum.cxr import _batched, _pair_mask
from pyrite.montecarlo.spectrum.cxr._kernels import (
    _interp_gather_cxr_tables,
    _interp_index,
    _log_interp_fraction,
)
from pyrite.montecarlo.spectrum.cxr._line_interp import _gather_line_tables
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


def test_packed_line_gather_matches_dense_at_table_edges(native):
    grid = np.array([10.0, 20.0, 20.0, 50.0])
    energies = np.array(
        [
            [np.nextafter(10.0, -np.inf), 10.0, np.nextafter(20.0, -np.inf), np.nan],
            [np.nextafter(20.0, np.inf), 20.0, 50.0, np.nextafter(50.0, np.inf)],
            [15.0, 19.0, 35.0, np.nextafter(50.0, -np.inf)],
        ]
    )
    keep = np.array(
        [[True, True, True, False], [True, True, False, True], [False, False, False, True]]
    )
    rows = np.array([1, 0, 1, 2], dtype=np.int32)
    table = np.arange(12.0).reshape(3, 4) / 10.0
    tables = tuple(table + offset for offset in (1.0, -2.0, 3.0, -4.0, -8.0))
    bracket = native.line_bracket(energies, grid)
    dense = native.line_gather(*bracket, *tables, rows)
    packed = _gather_line_tables(
        native,
        tuple(a[keep, None] for a in bracket),
        np.broadcast_to(rows, keep.shape)[keep, None],
        *tables,
    )
    for actual, reference in zip(packed, dense, strict=True):
        assert actual.shape == (np.count_nonzero(keep), 1)
        assert actual.tobytes() == reference[keep].tobytes()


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
@pytest.mark.parametrize(
    ("spans", "mask_edge"),
    [
        (True, None),
        (False, "natural"),
        (True, "natural"),
        (False, "empty"),
        (True, "empty"),
        (False, "full"),
        (True, "full"),
    ],
)
def test_ferrite_arms_preserve_layered_spectra_and_audit(native, monkeypatch, spans, mask_edge):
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

    original_tables = _batched._batched_tables
    original_slope_keep = _batched.block_slope_keep
    masks = []
    calls = []
    units = []

    def small_units(st):
        tables = original_tables(st)
        assert tables.escape_mu is not None
        tables.seg_block = 7
        return tables

    def slope_keep(*args):
        slope, keep = original_slope_keep(*args)
        if mask_edge in ("empty", "full"):
            keep = np.full_like(keep, mask_edge == "full")
        masks.append(keep)
        return slope, keep

    gather = native.line_gather

    def observe_gather(*args):
        calls.append(args)
        return gather(*args)

    reduce = _batched.accumulate_sincsq_windowed

    def observe_unit(energy, width, weights, *args):
        units.append(tuple(a.tobytes() for a in (energy, width, *weights)))
        return reduce(energy, width, weights, *args)

    monkeypatch.setattr(_batched, "_batched_tables", small_units)
    monkeypatch.setattr(_batched, "block_slope_keep", slope_keep)
    monkeypatch.setattr(_batched, "accumulate_sincsq_windowed", observe_unit)
    monkeypatch.setattr(native, "line_gather", observe_gather)
    monkeypatch.setenv("PYRITE_FERRITE_CXR", "1")
    monkeypatch.delenv("PYRITE_FERRITE_CXR_SPANS", raising=False)
    monkeypatch.delenv("PYRITE_FERRITE_CXR_MASK", raising=False)
    dense, dense_audit = score()
    reference = list(zip(masks, calls, strict=True))
    dense_units = units.copy()
    assert len(reference) > 1
    masks.clear()
    calls.clear()
    units.clear()

    span_bracket = native.line_bracket_spans
    invoked = []

    def observe_spans(*args):
        invoked.append(args[0].shape)
        return span_bracket(*args)

    monkeypatch.setattr(native, "line_bracket_spans", observe_spans)
    if spans:
        monkeypatch.setenv("PYRITE_FERRITE_CXR_SPANS", "1")
    if mask_edge is not None:
        monkeypatch.setenv("PYRITE_FERRITE_CXR_MASK", "1")
    candidate, candidate_audit = score()

    assert bool(invoked) == spans
    if mask_edge == "natural":
        assert sum(call[0].ndim == 1 for call in calls) > 1
    expected = []
    for keep, dense_args in reference:
        survivors = np.count_nonzero(keep)
        if mask_edge is not None and survivors == 0:
            continue
        if mask_edge is not None and survivors <= _pair_mask.MAX_KEEP_FRACTION * keep.size:
            rows = np.broadcast_to(dense_args[-1], keep.shape)[keep]
            assert np.unique(rows).size < rows.size
            expected.append(tuple(a[keep] for a in dense_args[:5]) + (rows,))
        else:
            expected.append((*dense_args[:5], dense_args[-1]))
    for call, want in zip(calls, expected, strict=True):
        for actual, ref in zip((*call[:5], call[-1]), want, strict=True):
            assert (actual.shape, actual.dtype) == (ref.shape, ref.dtype)
            assert actual.tobytes() == ref.tobytes()

    assert bool(dense_units) == (mask_edge != "empty")
    assert len(dense_units) > 1 or mask_edge == "empty"
    assert units == dense_units
    assert ("electron_mass" in dense_audit) == (mask_edge != "empty")
    assert candidate_audit == dense_audit
    for actual, expected_spectrum in zip(candidate, dense, strict=True):
        assert actual.tobytes() == expected_spectrum.tobytes()
