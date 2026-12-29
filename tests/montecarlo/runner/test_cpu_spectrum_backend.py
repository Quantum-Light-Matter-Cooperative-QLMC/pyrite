"""CPU recovery must switch leaf staging and restore driver device bindings."""

import numpy as np
import pytest

from pyrite.montecarlo.runner.chunking import _cpu_spectrum_backend
from pyrite.montecarlo.spectrum import _brem_primary_bands, _brem_source_4pi, _fast_scoring
from pyrite.montecarlo.spectrum.cxr import (
    _history_batch,
    _history_geometry_gpu,
    _history_tuning,
    _kernels,
    _line_interp,
    _position_twins,
)


def test_cpu_context_switches_leaf_staging_and_restores_on_error(monkeypatch):
    from types import SimpleNamespace

    device = object()
    backend = SimpleNamespace(name="cuda")
    monkeypatch.setattr(_kernels, "xp", device)
    monkeypatch.setattr(_position_twins, "xp", device)
    monkeypatch.setattr(_history_batch, "xp", device)
    monkeypatch.setattr(_line_interp, "xp", device)
    monkeypatch.setattr(_history_geometry_gpu, "BACKEND", backend)
    monkeypatch.setattr(_history_tuning, "BACKEND", backend)
    monkeypatch.setattr(_brem_primary_bands, "xp", device)
    monkeypatch.setattr(_brem_primary_bands, "REAL", np.float32)
    monkeypatch.setattr(_brem_source_4pi, "BACKEND", backend)
    monkeypatch.setattr(_fast_scoring, "xp", device)
    monkeypatch.setattr(_fast_scoring, "REAL", np.float32)
    monkeypatch.setenv("PYRITE_FUSED_HISTORY_GEOMETRY", "1")
    monkeypatch.setenv("PYRITE_HISTORY_GPU_STAGE", "batch")
    monkeypatch.setenv("PYRITE_HISTORY_MANY_BANDS", "1")
    assert _history_geometry_gpu.history_stage_route() == "cuda-fused-batch-v1"
    row = np.arange(9, dtype=np.float64).reshape(3, 3)
    with pytest.raises(RuntimeError, match="restore"), _cpu_spectrum_backend():  # noqa: PT012 - the raise exercises the context manager's exit path
        assert _history_batch.xp is np
        assert _line_interp.xp is np
        assert _history_tuning.history_execution_identity() == "reference"
        assert _brem_primary_bands.xp is np
        assert _brem_primary_bands.REAL is np.float64
        assert _brem_source_4pi.BACKEND.name == "cpu"
        assert _fast_scoring.xp is np
        assert _fast_scoring.REAL is np.float64
        with _kernels._RowStager() as stage:
            np.testing.assert_array_equal(stage(row), row)
            np.testing.assert_array_equal(_position_twins.stage_row("r_mid_f64", row, stage), row)
        raise RuntimeError("restore")
    assert _kernels.xp is device
    assert _position_twins.xp is device
    assert _history_batch.xp is device
    assert _line_interp.xp is device
    assert _history_geometry_gpu.BACKEND is backend
    assert _history_tuning.BACKEND is backend
    assert _brem_primary_bands.xp is device
    assert _brem_primary_bands.REAL is np.float32
    assert _brem_source_4pi.BACKEND is backend
    assert _fast_scoring.xp is device
    assert _fast_scoring.REAL is np.float32


@pytest.mark.parametrize("slab_mu", [False, True])
def test_cpu_recovery_bypasses_cached_cuda_gathers(monkeypatch, slab_mu):
    """An imported CUDA kernel survives the temporary switch to NumPy."""

    def device_kernel(*args, **kwargs):
        pytest.fail("CPU recovery called a device interpolation kernel")

    for cache in (_kernels._INTERP_GATHER_CXR_TABLES, _line_interp._COUPLING_GATHER):
        monkeypatch.setitem(cache, np.dtype(np.float64), device_kernel)
    idx = np.ones((1, 2), dtype=np.int32)
    frac = np.array([[0.25, 0.75]])
    outside = np.zeros_like(idx, dtype=bool)
    bracket = idx, frac, frac if slab_mu else None, outside, outside
    rows = np.array([1, 0], dtype=np.int32)
    table = np.array([[1.0, 3.0], [5.0, 7.0]])
    with _cpu_spectrum_backend():
        *couplings, mu = _line_interp._gather_line_tables(
            None, bracket, rows, table, table, table, table, np.zeros((1, 2))
        )
    for values in couplings:
        np.testing.assert_array_equal(values, [[5.5, 2.5]])
    if slab_mu:
        np.testing.assert_array_equal(mu, np.ones_like(frac))
    else:
        assert mu is None


def test_backend_binding_inventory_and_module_scope():
    import ast
    from pathlib import Path

    from pyrite.montecarlo import spectrum
    from pyrite.montecarlo.runner.chunking import _SPECTRUM_BACKEND_MODULES

    root = Path(spectrum.__file__).parent
    found = set()
    assert {name: spectrum._EXPORT_MODULES[name] for name in ("xp", "REAL")} == {
        "xp": "..._backend",
        "REAL": "..._backend",
    }
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for default in (*node.args.defaults, *node.args.kw_defaults):
                    if default is not None:
                        assert not any(
                            isinstance(name, ast.Name) and name.id in {"xp", "REAL", "BACKEND"}
                            for name in ast.walk(default)
                        ), f"resolve backend defaults at call time: {path}:{node.name}"
            if not isinstance(node, ast.ImportFrom) or not (node.module or "").endswith("_backend"):
                continue
            bindings = [a for a in node.names if a.name in {"xp", "REAL", "BACKEND"}]
            if bindings:
                # The lazy facade has type-only imports; runtime bindings are
                # resolved through _EXPORT_MODULES and switched separately.
                if path == root / "__init__.py" and any(
                    isinstance(item, ast.If)
                    and isinstance(item.test, ast.Name)
                    and item.test.id == "TYPE_CHECKING"
                    and node in item.body
                    for item in tree.body
                ):
                    continue
                assert node in tree.body, f"move backend binding to module scope: {path}"
                assert all(a.asname is None for a in bindings), path
                found.add(
                    ".".join(path.relative_to(root).with_suffix("").parts).removesuffix(".__init__")
                )
    assert found == set(_SPECTRUM_BACKEND_MODULES)


def test_marked_case_scopes_cpu_scoring_and_restores_backend(monkeypatch):
    from pyrite.montecarlo import runner, spectrum
    from pyrite.montecarlo.realization import TransportRealization
    from pyrite.montecarlo.runner import case_driver
    from pyrite.montecarlo.runner.chunking import _RESOURCE_POLICY

    device = object()
    monkeypatch.setattr(spectrum, "xp", device)
    monkeypatch.setattr(_RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(runner, "_transport_case", lambda *args, **kwargs: {})

    def score(case, transport, record_timing):
        assert spectrum.xp is np
        assert not _RESOURCE_POLICY.gpu
        return {"spec": np.array([1.0])}

    monkeypatch.setattr(case_driver, "_spectrum_with_recovery", score)
    result = runner.run_case({"transport_realization": TransportRealization()})
    np.testing.assert_array_equal(result["spec"], [1.0])
    assert spectrum.xp is device
    assert _RESOURCE_POLICY.gpu


@pytest.mark.hardware
@pytest.mark.slow
def test_cuda_oom_recovers_without_device_allocations(monkeypatch, tmp_path, pytestconfig):
    import os
    import pickle
    import subprocess
    import sys

    from pyrite._backend import BACKEND
    from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
    from pyrite.montecarlo import runner

    if BACKEND.name != "cuda":
        pytest.skip("requires CUDA backend")
    import cupy as cp

    # conftest deliberately clears the ambient workspace. This hardware test
    # uses the pinned datasets/tables shipped to its isolated checkout, and
    # gives the independent NumPy subprocess the same data root.
    monkeypatch.setenv("PYRITE_HOME", str(pytestconfig.rootpath))
    case = build_cases(
        Sweep(
            material="hopg",
            thickness_ang=5000,
            beam=BeamSpec(energy_keV=30),
            tilt_deg=45,
            n_electrons=16,
            n_electrons_brem=16,
        )
    )[0]
    tp = runner._transport_case(case, transport_core="cuda", keep_segments_on_device=False)
    payload, expected = tmp_path / "input.pkl", tmp_path / "expected.pkl"
    payload.write_bytes(pickle.dumps((case, tp)))
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import pickle,sys; from pyrite.montecarlo import runner; "
            "case,tp=pickle.load(open(sys.argv[1],'rb')); "
            "pickle.dump(runner._spectrum_case(case,tp),open(sys.argv[2],'wb'))",
            str(payload),
            str(expected),
        ],
        check=True,
        env={**os.environ, "PYRITE_MC_BACKEND": "cpu"},
    )
    reference = pickle.loads(expected.read_bytes())

    def oom(*args, **kwargs):
        raise cp.cuda.memory.OutOfMemoryError(1024, 1024)

    monkeypatch.setenv("PYRITE_MC_BACKEND", "auto")
    monkeypatch.setattr(runner, "_spectrum_case_retry", oom)
    # The allocator hook detects even allocations freed before pool.used_bytes().
    allocations = []
    pool = cp.get_default_memory_pool()

    def allocate(size):
        allocations.append(size)
        return pool.malloc(size)

    used = pool.used_bytes()
    with cp.cuda.using_allocator(allocate), pytest.warns(RuntimeWarning, match="CPU NumPy"):
        actual = runner._spectrum_with_recovery(case, tp, engine="auto")
    assert allocations == []
    assert pool.used_bytes() == used
    assert actual["_recovery_path"] == "cpu_spectrum"
    for key in ("spec", "brem_wide"):
        np.testing.assert_allclose(actual[key], reference[key], rtol=1e-12, atol=0)
