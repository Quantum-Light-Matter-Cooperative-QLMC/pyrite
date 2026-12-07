"""Exercise the opt-in scorer's binary admission and native JIT fallback."""

import hashlib
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from pyrite.montecarlo.spectrum import _brem_fp64_fused as fused
from pyrite.montecarlo.spectrum import _brem_rocm_aot as aot


@pytest.mark.skipif(sys.platform != "linux", reason="Linux ROCm pilot")
@pytest.mark.parametrize(
    "case",
    ["matched", "missing", "arch", "runtime", "source", "corrupt", "driver", "variant", "cuda"],
)
def test_production_kernel_admission(tmp_path, monkeypatch, case):
    class DriverError(RuntimeError):
        pass

    driver = ModuleType("cupy_backends.cuda.api.driver")
    driver.CUDADriverError = DriverError
    monkeypatch.setitem(sys.modules, driver.__name__, driver)
    monkeypatch.setenv(aot.ARTIFACT_ENV, str(tmp_path))

    aot_kernel, jit_kernel = object(), object()

    def function(_name):
        if case == "driver":
            raise DriverError("invalid code object")
        return aot_kernel

    runtime = SimpleNamespace(
        is_hip=case != "cuda",
        getDevice=lambda: 0,
        getDeviceProperties=lambda _device: {"gcnArchName": b"gfx1151"},
        runtimeGetVersion=lambda: 71400000,
        CUDARuntimeError=RuntimeError,
    )
    calls = []

    def raw_module(*, path):
        calls.append(path)
        return SimpleNamespace(get_function=function)

    class FakeCupy:
        __version__ = "14.2.0"
        cuda = SimpleNamespace(runtime=runtime)
        RawModule = staticmethod(raw_module)
        RawKernel = staticmethod(lambda *_args, **_kwargs: jit_kernel)

    binary = b"code object"
    identity = aot.artifact_identity(fused._SOURCE, "gfx1151", 71400000, "14.2.0")
    identity["binary_sha256"] = hashlib.sha256(binary).hexdigest()
    overrides = {
        "arch": {"arch": "gfx1100"},
        "runtime": {"hip_runtime": 70100000},
        "source": {"source_sha256": "old"},
    }
    identity.update(overrides.get(case, {}))
    if case != "missing":
        (tmp_path / aot.MANIFEST_NAME).write_text(json.dumps(identity))
        (tmp_path / aot.BINARY_NAME).write_bytes(b"corrupt" if case == "corrupt" else binary)
    xp = FakeCupy()
    kernel = fused._kernel(xp, "fp64_band", reciprocal=True, mixed_cells=case == "variant")
    assert kernel is (aot_kernel if case == "matched" else jit_kernel)
    assert bool(calls) is (case in {"driver", "matched"})
