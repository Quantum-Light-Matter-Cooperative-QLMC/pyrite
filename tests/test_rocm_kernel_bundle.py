"""Admission and fallback for a read-only HIPRTC cache bundle."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from pyrite import _rocm_kernel_bundle as bundle


@pytest.mark.skipif(sys.platform != "linux", reason="Linux ROCm bundle")
@pytest.mark.parametrize("case", ["hit", "cold-entry", "missing", "corrupt", "wrong-runtime"])
def test_bundle_preserves_native_cache(tmp_path, monkeypatch, case):
    name = "b" * 40 + ".hsaco"
    payload = b"\x7fELF compiled code"
    native_data = {name: b"local hit"} if case == "hit" else {}
    native = SimpleNamespace(
        load=native_data.get,
        save=lambda name, binary, _source: native_data.__setitem__(name, binary),
    )
    compiler = SimpleNamespace(_kernel_cache_backend=native)
    compiler._set_kernel_cache_backend = lambda cache: setattr(
        compiler, "_kernel_cache_backend", cache
    )
    runtime = SimpleNamespace(runtimeGetVersion=lambda: 71460850, CUDARuntimeError=RuntimeError)
    xp = SimpleNamespace(
        __version__="14.2.0", cuda=SimpleNamespace(runtime=runtime, compiler=compiler)
    )
    props = {"gcnArchName": b"gfx1151"}
    identity = bundle.bundle_identity(runtime, xp.__version__, props)
    if case == "wrong-runtime":
        identity["hip_runtime"] -= 1
    encoded = hashlib.sha1(payload, usedforsecurity=False).hexdigest().encode() + payload
    manifest = {"identity": identity, "entries": {name: hashlib.sha256(encoded).hexdigest()}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    if case != "missing":
        (tmp_path / name).write_bytes(encoded + b"damage" if case == "corrupt" else encoded)
    monkeypatch.setenv(bundle.BUNDLE_ENV, str(tmp_path))
    bundle.install_bundle(xp, props)
    cache = compiler._kernel_cache_backend
    if case == "hit":
        assert cache.load(name) == b"local hit"
    elif case == "cold-entry":
        assert cache.load(name) == payload
    else:
        assert cache.load(name) is None
    miss = "a" * 40 + ".hsaco"
    assert cache.load(miss) is None
    cache.save(miss, b"JIT bytes", "source")
    assert native_data[miss] == b"JIT bytes"
    assert not (tmp_path / miss).exists()
