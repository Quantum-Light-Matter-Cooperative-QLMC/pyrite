"""Immutable prepared BremsLib cache pilot regression checks."""

import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from pyrite._bremslib_table import BremsLibBremsstrahlungTable
from pyrite._physics_fallback import PhysicsFallbackWarning
from pyrite.xsgen.bremslib._prepared_cache import prepare_cached

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX prepared cache pilot")


def _table():
    return BremsLibBremsstrahlungTable(
        6,
        "test-key",
        "test-digest",
        np.array([1.0, 2.0]),
        np.array([0.0, 1.0]),
        np.array([0.99, 0.99]),
        np.ones((2, 2)),
        np.array([0.0, 3.0]),
        np.ones((2, 2, 2)),
    )


def test_cache_hits_are_read_only_and_exact(tmp_path: Path):
    source = tmp_path / "raw.npz"
    source.write_bytes(b"raw data")
    root = tmp_path / "prepared"
    calls = []

    def build():
        calls.append(1)
        return _table()

    first = prepare_cached(root, "test-key", "test-digest", source, 6, build)
    second = prepare_cached(root, "test-key", "test-digest", source, 6, build)
    assert len(calls) == 1
    assert isinstance(first.scaled_ddcs_mb_sr, np.memmap)
    assert not second.scaled_ddcs_mb_sr.flags.writeable
    np.testing.assert_array_equal(second.scaled_ddcs_mb_sr, _table().scaled_ddcs_mb_sr)
    source.write_bytes(b"changed raw data")
    prepare_cached(root, "test-key", "test-digest", source, 6, build)
    assert len(calls) == 2


def test_corrupt_cache_is_not_reused(tmp_path: Path):
    source = tmp_path / "raw.npz"
    source.write_bytes(b"source")
    root = tmp_path / "prepared"
    prepare_cached(root, "test-key", "test-digest", source, 6, _table)
    payload = next(root.glob("*/scaled_sdcs_mb.npy"))
    payload.write_bytes(b"invalid")
    result = prepare_cached(root, "test-key", "test-digest", source, 6, _table)
    np.testing.assert_array_equal(result.scaled_sdcs_mb, _table().scaled_sdcs_mb)
    assert not isinstance(result.scaled_sdcs_mb, np.memmap)


def test_warning_bearing_build_is_not_published(tmp_path: Path):
    source = tmp_path / "raw.npz"
    source.write_bytes(b"source")
    root = tmp_path / "prepared"

    def build():
        warnings.warn("physical fallback", PhysicsFallbackWarning, stacklevel=2)
        return _table()

    with pytest.warns(PhysicsFallbackWarning, match="physical fallback"):
        prepare_cached(root, "test-key", "test-digest", source, 6, build)
    assert not list(root.glob("*/manifest.json"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", PhysicsFallbackWarning)
        with pytest.raises(PhysicsFallbackWarning, match="physical fallback"):
            prepare_cached(root, "test-key", "test-digest", source, 6, build)


def test_loader_defaults_to_managed_cache_and_honors_empty_override(tmp_path, monkeypatch):
    from pyrite.xsgen.bremslib import tables
    from pyrite.xsgen.store import StoredTable

    source = tmp_path / "raw.npz"
    np.savez(source, sample=np.array([1.0]))
    stored = StoredTable("test-key", source, {"manifest_sha256": "test-digest"}, "user")
    monkeypatch.setattr(tables, "resolve_element_table", lambda *_args, **_kwargs: stored)
    monkeypatch.setattr(tables, "prepare_bremslib_table", lambda *_args, **_kwargs: _table())
    monkeypatch.setenv("PYRITE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("PYRITE_PREPARED_BREMSLIB_CACHE", raising=False)

    cached = tables.load_bremsstrahlung_tables(["C"])["C"]
    assert isinstance(cached.scaled_ddcs_mb_sr, np.memmap)
    root = tmp_path / "prepared-tables" / "bremslib"
    assert list(root.glob("*/manifest.json"))

    monkeypatch.setenv("PYRITE_PREPARED_BREMSLIB_CACHE", "")
    uncached = tables.load_bremsstrahlung_tables(["C"])["C"]
    assert not isinstance(uncached.scaled_ddcs_mb_sr, np.memmap)
    np.testing.assert_array_equal(cached.scaled_ddcs_mb_sr, uncached.scaled_ddcs_mb_sr)
