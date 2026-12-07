"""The opt-in Rayon gather preserves serial Ferrite CXR output and order."""

import numba
import numpy as np
import pytest

from pyrite._backend import REAL
from pyrite.montecarlo import mc_cxr_spectrum
from pyrite.montecarlo.spectrum.cxr import _batched, _line_interp, _pair_mask
from tests.montecarlo.spectrum.test_layered_batched_route import (
    HKLS,
    LAYERS,
    TILTED_N_HAT,
    _segments,
)


@pytest.fixture
def native():
    native = pytest.importorskip("_pyrite_ferrite")
    assert callable(getattr(native, "line_gather_parallel", None)), "Rebuild the Ferrite wheel"
    return native


@pytest.mark.parametrize("shape", [(3, 0), (1,), (2, 3), (257, 12), (3091,)])
def test_rayon_gather_matches_serial(native, shape):
    rng = np.random.default_rng(1814)
    grid = np.array([10.0, 20.0, 20.0, 50.0])
    x = rng.uniform(10.0, 50.0, shape)
    x.flat[: min(x.size, 5)] = [-np.inf, 20.0, 50.0, np.inf, np.nan][: min(x.size, 5)]
    args = (
        *native.line_bracket(x, grid),
        *(rng.normal(size=(3, grid.size)) for _ in range(4)),
        rng.normal(size=(9, grid.size)),
        rng.integers(0, 3, shape[-1], dtype=np.int32),
    )
    expected = tuple(a.tobytes() for a in native.line_gather(*args))
    for threads in (1, 2, 3):
        got = native.line_gather_parallel(*args, threads=threads)
        assert all(a.shape == shape and a.dtype == np.float64 for a in got)
        assert tuple(a.tobytes() for a in got) == expected
    with pytest.raises(ValueError, match="threads must be positive"):
        native.line_gather_parallel(*args, threads=0)
    if x.size:
        with pytest.raises(ValueError, match="table_row"):
            native.line_gather_parallel(*args[:-1], args[-1] + 3, threads=3)
        with pytest.raises(ValueError, match="bracket index"):
            native.line_gather_parallel(args[0] + grid.size, *args[1:], threads=3)


def test_forced_rayon_requires_binding_only_for_native_fp64(monkeypatch):
    class SerialWheel:
        line_gather = staticmethod(lambda *args: ())

    monkeypatch.setenv("PYRITE_FERRITE_CXR_RAYON", "1")
    monkeypatch.setattr(_line_interp, "REAL", np.float64, raising=False)
    rows = np.array([0], dtype=np.int32)
    with pytest.raises(RuntimeError, match="requires a Ferrite wheel with parallel CXR gather"):
        _line_interp._gather_line_tables(SerialWheel(), (), rows)

    monkeypatch.setattr(_line_interp, "REAL", np.float32, raising=False)
    assert _line_interp._gather_line_tables(SerialWheel(), (), rows) == ()


@pytest.mark.skipif(
    not _pair_mask.numpy_backend() or REAL != np.float64, reason="FP64 NumPy scorer only"
)
@pytest.mark.parametrize("packed", [False, True])
def test_layered_cxr_rayon_preserves_spectra_selection_and_audit(native, monkeypatch, packed):
    grid = np.arange(500.0, 4000.0, 8.0)
    hkls = HKLS + [tuple(-axis for axis in hkl) for hkl in HKLS]
    segments = _segments()
    selections = []
    invocations = []
    original_tables = _batched._batched_tables
    parallel = native.line_gather_parallel

    def capture_tables(st):
        tables = original_tables(st)
        tables.seg_block = 7
        selections.append((tuple(st.request.hkl_list), tables.ROW_TABLE.tobytes()))
        return tables

    def observe_gather(idx, *args, threads):
        invocations.append((idx.ndim, threads))
        return parallel(idx, *args, threads=threads)

    def score():
        selections.clear()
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
        assert selections
        return (
            tuple(a.tobytes() for a in spectra),
            tuple(selections),
            {key: np.asarray(value).tobytes() for key, value in audit.items()},
        )

    monkeypatch.setattr(_batched, "_batched_tables", capture_tables)
    monkeypatch.setattr(native, "line_gather_parallel", observe_gather)
    monkeypatch.setenv("PYRITE_FERRITE_CXR_MASK", str(int(packed)))
    monkeypatch.delenv("PYRITE_FERRITE_CXR_SPANS", raising=False)
    monkeypatch.delenv("PYRITE_FERRITE_CXR", raising=False)
    monkeypatch.setenv("PYRITE_FERRITE_CXR_RAYON", "1")
    score()
    assert not invocations
    monkeypatch.setenv("PYRITE_FERRITE_CXR", "1")
    monkeypatch.delenv("PYRITE_FERRITE_CXR_RAYON")
    baseline = score()
    assert not invocations

    monkeypatch.setenv("PYRITE_FERRITE_CXR_RAYON", "1")
    for budget in (1, 3):
        invocations.clear()
        monkeypatch.setattr(numba, "get_num_threads", lambda budget=budget: budget)
        assert score() == baseline
        assert {threads for _, threads in invocations} == {budget}
        assert (1 in {ndim for ndim, _ in invocations}) == packed
