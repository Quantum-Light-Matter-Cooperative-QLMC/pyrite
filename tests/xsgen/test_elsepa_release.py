"""Released ELSEPA elastic tables: the maintainer build and the user-side fetch.

Stand-in tables are stored under the real production request keys, so the
round trip -- build, pin, install, resolve -- runs without compiling or
running ELSEPA and without the network.
"""

import shutil
import zipfile
from dataclasses import replace

import numpy as np
import pytest

from pyrite.materials import CATALOG
from pyrite.materials._transport_data import TRANSPORT_ELEMENTS
from pyrite.xsgen import DataFetchError, TableNotFoundError
from pyrite.xsgen.elsepa.catalog import (
    PRODUCTION_ENERGIES_EV,
    _muffin_tin_energies,
    elemental_solid,
    resolve_layer_tables,
)
from pyrite.xsgen.elsepa.generate import element_request, muffin_tin_request
from pyrite.xsgen.elsepa.release import build_release, elementary_crystals, release_tables
from pyrite.xsgen.fetch import fetch_elsepa
from pyrite.xsgen.store import resolve, store, user_table_dir


def _arrays(energies, scale=1.0):
    energies = np.asarray(energies, dtype=float)
    mu = np.linspace(0.0, 1.0, 5)
    total = scale * np.geomspace(1e-16, 1e-18, energies.size)
    return {
        "energy_eV": energies,
        "mu": mu,
        "dcs_cm2_sr": np.ones((energies.size, mu.size)),
        "total_elastic_cm2": total,
        "transport1_cm2": total / 10.0,
    }


def _store_all(root, scale=1.0):
    for z in sorted(int(row["Z"]) for row in TRANSPORT_ELEMENTS.values()):
        request, _ = element_request(z, PRODUCTION_ENERGIES_EV)
        store(request, _arrays(PRODUCTION_ENERGIES_EV, scale), root=root)
    for key in elementary_crystals():
        solid = elemental_solid(key)
        request, _ = muffin_tin_request(
            key,
            solid.z,
            _muffin_tin_energies(),
            radius_cm=solid.radius_cm,
            density_g_cm3=solid.density_g_cm3,
        )
        store(request, _arrays(_muffin_tin_energies(), scale), root=root)


@pytest.fixture
def release(tmp_path, isolated_dirs, packaged_dir, monkeypatch):
    """Build a release from maintainer-side tables, then empty the user store."""
    # These use production keys: never let a missed directory patch select a
    # real workspace. The root is explicitly owned by this test's tmp_path.
    monkeypatch.setenv("PYRITE_HOME", str(tmp_path / "workspace"))
    _store_all(user_table_dir())
    archive, index = build_release(tmp_path / "out")
    shutil.rmtree(user_table_dir())
    index_path = tmp_path / "out" / "elsepa-tables.json"
    monkeypatch.setattr(
        "pyrite.xsgen.elsepa.release.release_index_path", lambda **kwargs: index_path
    )
    return archive, index


def test_release_covers_every_transport_element_and_elementary_crystal(release):
    _, index = release
    labels = [entry.label for entry in index.tables]

    zs = sorted(int(row["Z"]) for row in TRANSPORT_ELEMENTS.values())
    assert labels[: len(zs)] == [f"Z={z}" for z in zs]
    assert labels[len(zs) :] == sorted(
        {
            "silicon",
            "diamond",
            "hopg",
            "black_phosphorus",
            "tungsten",
            "al",
            "cu",
            "ge",
            "au",
            "alpha_fe",
            "ni",
            "pb",
            "alpha_ti",
        }
    )
    assert all(len(CATALOG.crystal(key).info.composition) == 1 for key in labels[len(zs) :])


def test_rebuilding_from_fetched_tables_gives_the_same_archive(release, tmp_path):
    archive, index = release
    fetch_elsepa(archive)

    again, rebuilt = build_release(tmp_path / "again")

    assert rebuilt.archive_sha256 == index.archive_sha256
    assert again.read_bytes() == archive.read_bytes()


def test_fetch_installs_tables_that_the_default_model_then_resolves(release):
    archive, index = release

    result = fetch_elsepa(archive)

    assert result.installed is True
    assert result.file_count == len(index.tables)
    silicon = resolve_layer_tables(CATALOG.crystal("silicon").info.composition)
    assert [table.key for table in silicon[0].tables] == [
        entry.key for entry in index.tables if entry.label in {"Z=14", "silicon"}
    ]
    assert fetch_elsepa().installed is False


def test_a_locally_generated_table_under_a_released_key_counts_as_installed(release, tmp_path):
    archive, index = release
    _store_all(tmp_path / "workspace" / "xsgen" / "tables", scale=2.0)

    result = fetch_elsepa(archive)

    assert result.installed is False
    kept = resolve(index.tables[0].key)
    assert kept.digest != index.tables[0].manifest_sha256


def test_synthetic_production_keys_never_follow_an_ambient_workspace(tmp_path, monkeypatch):
    # Before 9127c99e, isolated_dirs patched platformdirs but PYRITE_HOME won.
    # The explicit fixture destination must remain safe even under that setup.
    workspace = tmp_path / "fake-user-workspace"
    real_store = workspace / "xsgen" / "tables"
    real_store.mkdir(parents=True)
    sentinel = real_store / "production.npz"
    sentinel.write_bytes(b"verified production payload")
    monkeypatch.setenv("PYRITE_HOME", str(workspace))
    isolated = tmp_path / "fixture-store"

    _store_all(isolated)

    assert list(real_store.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"verified production payload"
    assert any(isolated.glob("*.npz"))


def test_an_unpublished_release_names_the_local_archive_route(release):
    with pytest.raises(DataFetchError, match="fetch elsepa --archive PATH"):
        fetch_elsepa()


def test_an_index_disagreeing_with_its_archive_installs_nothing(release):
    archive, index = release
    first = index.tables[0]
    tampered = replace(index, tables=(replace(first, manifest_sha256="0" * 64), *index.tables[1:]))

    with pytest.raises(DataFetchError, match=f"ELSEPA table manifest for {first.label}"):
        fetch_elsepa(archive, index=tampered)
    assert not any(user_table_dir().glob("*.npz"))


def test_a_wrong_archive_installs_nothing(release, tmp_path):
    impostor = tmp_path / "impostor.zip"
    with zipfile.ZipFile(impostor, "w") as bundle:
        bundle.writestr("tables/x.json", "{}")

    with pytest.raises(DataFetchError, match="SHA-256 mismatch"):
        fetch_elsepa(impostor)
    assert not any(user_table_dir().glob("*.npz"))


def test_missing_tables_name_the_fetch_command(release):
    with pytest.raises(TableNotFoundError, match="pyrite tables fetch elsepa"):
        resolve_layer_tables([("Si", 0.03)])


def test_building_without_every_table_names_the_generation_route(isolated_dirs, tmp_path):
    with pytest.raises(TableNotFoundError, match="generation enabled"):
        release_tables()


@pytest.mark.parametrize("projectile", ["electron", "positron"])
def test_the_shipped_index_pins_every_production_table(projectile):
    from pyrite.xsgen.elsepa.release import load_release_index

    index = load_release_index(projectile=projectile)

    assert index is not None
    expected = [f"Z={z}" for z in sorted(int(r["Z"]) for r in TRANSPORT_ELEMENTS.values())]
    assert [e.label for e in index.tables] == [*expected, *elementary_crystals()]
    for entry in index.tables[: len(expected)]:
        z = int(entry.label.removeprefix("Z="))
        assert entry.key == element_request(z, PRODUCTION_ENERGIES_EV, projectile=projectile)[0].key
    for entry in index.tables[len(expected) :]:
        solid = elemental_solid(entry.label)
        assert solid is not None, entry.label
        request, _ = muffin_tin_request(
            entry.label,
            solid.z,
            _muffin_tin_energies(),
            radius_cm=solid.radius_cm,
            density_g_cm3=solid.density_g_cm3,
            projectile=projectile,
        )
        assert entry.key == request.key, entry.label
