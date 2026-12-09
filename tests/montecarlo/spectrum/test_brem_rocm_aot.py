"""Exercise the opt-in scorer's binary admission and native JIT fallback."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from pyrite.montecarlo.spectrum import _brem_fp64_fused as fused
from pyrite.montecarlo.spectrum import _brem_rocm_aot as aot


@pytest.mark.skipif(sys.platform != "linux", reason="Linux ROCm pilot")
@pytest.mark.parametrize("escape", ["general", "single"])
@pytest.mark.parametrize(
    "case",
    ["matched", "missing", "arch", "runtime", "source", "corrupt", "driver", "variant", "cuda"],
)
def test_production_kernel_admission(tmp_path, monkeypatch, case, escape):
    class DriverError(RuntimeError):
        pass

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
        cuda = SimpleNamespace(runtime=runtime, driver=SimpleNamespace(CUDADriverError=DriverError))
        RawModule = staticmethod(raw_module)
        RawKernel = staticmethod(lambda *_args, **_kwargs: jit_kernel)

    binary = b"code object"
    flags = aot.VARIANT_FLAGS + fused.ESCAPE_FLAGS[escape]
    identity = aot.artifact_identity(fused._SOURCE, "gfx1151", 71400000, "14.2.0", flags)
    identity["binary_sha256"] = hashlib.sha256(binary).hexdigest()
    overrides = {
        "arch": {"arch": "gfx1100"},
        "runtime": {"hip_runtime": 70100000},
        "source": {"source_sha256": "old"},
    }
    identity.update(overrides.get(case, {}))
    artifacts = tmp_path / ("single" if escape == "single" else "")
    artifacts.mkdir(exist_ok=True)
    if case != "missing":
        (artifacts / aot.MANIFEST_NAME).write_text(json.dumps(identity))
        (artifacts / aot.BINARY_NAME).write_bytes(b"corrupt" if case == "corrupt" else binary)
    xp = FakeCupy()
    kernel = fused._kernel(
        xp, "fp64_band", reciprocal=True, mixed_cells=case == "variant", escape=escape
    )
    assert kernel is (aot_kernel if case == "matched" else jit_kernel)
    assert bool(calls) is (case in {"driver", "matched"})
