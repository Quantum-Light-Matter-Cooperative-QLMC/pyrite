"""Admission and fallback for a read-only CuPy GPU cache bundle."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pyrite import _gpu_kernel_bundle as bundle


@pytest.mark.skipif(sys.platform != "linux", reason="Linux GPU bundle")
@pytest.mark.parametrize("case", ["hit", "cold-entry", "missing", "corrupt", "wrong-runtime"])
@pytest.mark.parametrize("hip", [True, False])
def test_bundle_preserves_native_cache(tmp_path, monkeypatch, case, hip):
    suffix = ".hsaco" if hip else ".cubin"
    name = "b" * 40 + suffix
    payload = b"\x7fELF compiled code" if hip else b"wrapped CUDA cache entry"
    native_data = {name: b"local hit"} if case == "hit" else {}
    native = SimpleNamespace(
        load=native_data.get,
        save=lambda name, binary, _source: native_data.__setitem__(name, binary),
    )
    compiler = SimpleNamespace(_kernel_cache_backend=native)
    compiler._set_kernel_cache_backend = lambda cache: setattr(
        compiler, "_kernel_cache_backend", cache
    )
    runtime = SimpleNamespace(
        is_hip=hip,
        runtimeGetVersion=lambda: 71460850 if hip else 13020,
        driverGetVersion=lambda: 13020,
        CUDARuntimeError=RuntimeError,
    )
    cuda = SimpleNamespace(
        runtime=runtime, compiler=compiler, nvrtc=SimpleNamespace(getVersion=lambda: (13, 2))
    )
    xp = SimpleNamespace(__version__="14.2.0", cuda=cuda)
    props = {"gcnArchName": b"gfx1151"} if hip else {"major": 12, "minor": 0}
    identity = bundle.bundle_identity(xp, props)
    if case == "wrong-runtime":
        identity["hip_runtime" if hip else "cuda_runtime"] -= 1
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
    miss = "a" * 40 + suffix
    assert cache.load(miss) is None
    cache.save(miss, b"JIT bytes", "source")
    assert native_data[miss] == b"JIT bytes"
    assert not (tmp_path / miss).exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux GPU bundle")
@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("managed", b"managed"),
        ("explicit", b"explicit"),
        ("off", None),
        ("ordinary", None),
        ("wrong-prefix", None),
        ("relocated", None),
        ("missing", None),
    ],
)
def test_managed_bundle_default(tmp_path, monkeypatch, mode, expected):
    monkeypatch.delenv(bundle.BUNDLE_ENV, raising=False)
    monkeypatch.delenv(bundle.ROCM_BUNDLE_ENV, raising=False)
    monkeypatch.delenv(bundle.PACK_PREFIX_ENV, raising=False)
    prefix = tmp_path / "project"
    (prefix / "env").mkdir(parents=True)
    monkeypatch.setattr(sys, "prefix", str(prefix / "env"))
    name = "c" * 40 + ".cubin"
    identity = {
        "schema": 1,
        "cupy": "14.2.0",
        "arch": "sm_75",
        "cuda_runtime": 13040,
        "cuda_driver": 13050,
        "nvrtc": [13, 5],
    }
    monkeypatch.setattr(bundle, "bundle_identity", lambda *_: identity)
    if mode != "ordinary":
        managed = tmp_path / "other" if mode == "wrong-prefix" else prefix
        monkeypatch.setenv(bundle.PACK_PREFIX_ENV, str(managed))
    key = {"stack": identity, "dependency_prefix": str(Path(sys.base_prefix).resolve())}
    check_dir = prefix / "gpu-kernel-bundles" / bundle.canonical_json_digest(key)

    def populate(directory, payload):
        directory.mkdir(parents=True)
        content = hashlib.sha1(payload, usedforsecurity=False).hexdigest().encode() + payload
        (directory / name).write_bytes(content)
        manifest = {"identity": identity, "entries": {name: hashlib.sha256(content).hexdigest()}}
        (directory / "manifest.json").write_text(json.dumps(manifest))

    if mode != "missing":
        populate(check_dir, b"managed")
    if mode == "relocated":
        monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "relocated"))
    if mode == "explicit":
        explicit = tmp_path / "explicit"
        populate(explicit, b"explicit")
        monkeypatch.setenv(bundle.BUNDLE_ENV, str(explicit))
    elif mode == "off":
        monkeypatch.setenv(bundle.BUNDLE_ENV, "off")
    native = SimpleNamespace(load=lambda _: None)
    compiler = SimpleNamespace(_kernel_cache_backend=native)
    compiler._set_kernel_cache_backend = lambda cache: setattr(
        compiler, "_kernel_cache_backend", cache
    )
    runtime = SimpleNamespace(is_hip=False, CUDARuntimeError=RuntimeError)
    xp = SimpleNamespace(cuda=SimpleNamespace(runtime=runtime, compiler=compiler))
    report = tmp_path / "gpu-kernel-bundle"
    monkeypatch.setenv(bundle._REPORT_ENV, str(report))
    bundle.install_bundle(xp, {})
    bundle.install_bundle(xp, {})
    assert compiler._kernel_cache_backend.load(name) == expected
    if mode != "ordinary":
        assert len((tmp_path / "log").read_text().splitlines()) == 1
