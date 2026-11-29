"""Persistent shell table round trips and fail-safe publication."""

from dataclasses import fields

import numpy as np
import pytest

from pyrite.montecarlo.transport import _prepared_shell_cache as disk
from pyrite.montecarlo.transport.shell_transport import HardChannel, ShellInelasticTables


def _table():
    vector = np.array([1, 2], dtype=np.int32)
    grid = np.array([[0.0, 1.0]])
    channel = HardChannel(0, 14, "K", "close", 1.0, 2.0, True)
    return ShellInelasticTables(
        50.0,
        ("silicon",),
        ((grid[0].copy(), grid[0].copy()),),
        vector,
        grid,
        grid.copy(),
        grid.copy(),
        vector.copy(),
        grid[None, :, :],
        grid.copy(),
        grid.copy(),
        grid.astype(np.int64),
        grid.astype(np.int16),
        ((channel,),),
        "electron",
    )


def _equal(left, right):
    for field in fields(left):
        a, b = getattr(left, field.name), getattr(right, field.name)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype
            assert a.shape == b.shape
            assert a.tobytes() == b.tobytes()
            assert b.flags.writeable
        elif field.name == "soft_stopping_tables":
            for aa, bb in zip(a, b, strict=True):
                for x, y in zip(aa, bb, strict=True):
                    assert x.tobytes() == y.tobytes()
        else:
            assert a == b


@pytest.mark.skipif(disk.os.name != "posix", reason="POSIX cache pilot")
def test_persistent_roundtrip_and_corruption(tmp_path, monkeypatch):
    identity = {"materials": ["silicon"], "cutoff_eV": 50.0, "projectile": "electron"}
    monkeypatch.setattr(disk, "_identity", lambda _request, _root: identity)
    table = _table()
    calls = []

    def build():
        calls.append(1)
        return table

    _equal(table, disk.prepare_cached(str(tmp_path), (), build))
    _equal(table, disk.prepare_cached(str(tmp_path), (), build))
    assert len(calls) == 1
    entry = tmp_path / disk._entry_key(identity)
    (entry / "table.npz").write_bytes(b"corrupt")
    _equal(table, disk.prepare_cached(str(tmp_path), (), build))
    assert len(calls) == 2


@pytest.mark.skipif(disk.os.name != "posix", reason="POSIX cache pilot")
def test_scientific_warning_never_published(tmp_path, monkeypatch):
    import warnings

    identity = {"materials": ["silicon"], "cutoff_eV": 50.0, "projectile": "electron"}
    monkeypatch.setattr(disk, "_identity", lambda _request, _root: identity)

    def build():
        warnings.warn("scientific fallback", RuntimeWarning, stacklevel=2)
        return _table()

    with pytest.warns(RuntimeWarning, match="scientific fallback"):
        disk.prepare_cached(str(tmp_path), (), build)
    assert not (tmp_path / disk._entry_key(identity)).exists()


def test_implementation_index_reuses_unchanged_files(tmp_path, monkeypatch):
    package = tmp_path / "package"
    package.mkdir()
    first = package / "first.py"
    second = package / "second.py"
    first.write_bytes(b"x = 0")
    second.write_bytes(b"y = 0")
    index = tmp_path / "index.json"
    original = disk._implementation_source_digest(package, index)
    before = first.stat()
    first.write_bytes(b"x = 1")
    disk.os.utime(first, ns=(before.st_atime_ns, before.st_mtime_ns))
    hashed = []
    sha256 = disk.file_sha256

    def count(path):
        hashed.append(path)
        return sha256(path)

    monkeypatch.setattr(disk, "file_sha256", count)
    changed = disk._implementation_source_digest(package, index)
    assert changed != original
    assert hashed == [first]
    assert disk._implementation_source_digest(package, index) == changed
    assert hashed == [first]


def test_eedl_reuses_verification_until_tape_changes(tmp_path, monkeypatch):
    from pyrite.montecarlo import eedl_ionization as eedl

    tape = tmp_path / "eedl.dat"
    tape.write_bytes(b"original")
    monkeypatch.setattr(eedl, "require_dataset", lambda _name: tape)
    monkeypatch.setattr(eedl, "EEDL_SHA256", disk.file_sha256(tape))
    hashed = []

    def count(path):
        hashed.append(path)
        return disk.file_sha256(path)

    monkeypatch.setattr(eedl, "file_sha256", count)
    assert eedl.eedl_path() == eedl.eedl_path() == tape
    assert hashed == [tape]
    before = tape.stat()
    tape.write_bytes(b"modified")
    disk.os.utime(tape, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(eedl.DatasetMismatchError, match="checksum mismatch"):
        eedl.eedl_path()
    assert hashed == [tape, tape]
