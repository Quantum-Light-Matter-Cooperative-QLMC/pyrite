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
    monkeypatch.setattr(_pair_mask, "BRACKET_SURVIVORS", False)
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
    monkeypatch.setattr(_pair_mask, "BRACKET_SURVIVORS", True)
    assert score() == baseline


@pytest.mark.skipif(
    not _pair_mask.numpy_backend() or REAL != np.float64, reason="FP64 NumPy scorer only"
)
@pytest.mark.parametrize(
    ("kept", "queries"), [(0, []), (11, [11]), (12, [12]), (13, [20]), (20, [20])]
)
def test_survivor_bracketing_preserves_order_and_dense_fallback(native, monkeypatch, kept, queries):
    segments = _segments(count=20)
    segments["v_hat"][:] = [0.0, 0.0, -1.0]
    accepted = np.random.default_rng(1856).permutation(20)[:kept]
    segments["v_hat"][accepted, 2] = 1.0
    segments["E_keV"][:] = np.linspace(24.0, 26.0, 20)
    grid = np.linspace(10.0, 20_000.0, 400)
    bracket_queries, gathers = [], []
    bracket, gather = native.line_bracket, native.line_gather_parallel

    def observe_bracket(energies, table):
        bracket_queries.append(energies.size)
        return bracket(energies, table)

    def observe_gather(*args, **kwargs):
        gathers.append(tuple(array.tobytes() for array in args[:5] + args[-1:]))
        return gather(*args, **kwargs)

    def score():
        bracket_queries.clear()
        gathers.clear()
        spectrum = mc_cxr_spectrum(
            segments,
            grid,
            crystal="hopg",
            hkl_list=[(0, 0, 2)],
            n_hat=TILTED_N_HAT,
            B_ang2=0.8,
        )
        return spectrum.tobytes(), gathers.copy()

    monkeypatch.setattr(native, "line_bracket", observe_bracket)
    monkeypatch.setattr(native, "line_gather_parallel", observe_gather)
    for suffix in ("", "_MASK", "_RAYON"):
        monkeypatch.setenv(f"PYRITE_FERRITE_CXR{suffix}", "1")
    for suffix in ("_SPANS", "_BUCKETS", "_FUSED_KINEMATICS"):
        monkeypatch.delenv(f"PYRITE_FERRITE_CXR{suffix}", raising=False)
    with monkeypatch.context() as old_route:
        old_route.setattr(_pair_mask, "BRACKET_SURVIVORS", False)
        baseline = score()
        assert bracket_queries == [20]
    assert score() == baseline
    assert bracket_queries == queries

    monkeypatch.delenv("PYRITE_FERRITE_CXR_RAYON")
    assert score()[0] == baseline[0]
    assert bracket_queries == [20]


@pytest.mark.parametrize("binding", ["line_bracket", "line_bracket_spans", "line_bracket_bucketed"])
def test_survivor_brackets_match_dense_energy_endpoints(native, binding):
    grid = np.array([11.0, 20.0, 50.0])
    energy = np.array([[0.0, 11.0, 49.0], [10.5, 25.0, 50.0], [20.0, 51.0, 80.0]])
    keep = np.array([[False, True, False], [True, False, True], [True, True, False]])
    bracket = getattr(native, binding)
    expected = tuple(array[keep, None].tobytes() for array in bracket(energy, grid))
    assert tuple(array.tobytes() for array in bracket(energy[keep, None], grid)) == expected
