"""Table keying, provenance, and two-tier resolution.

The key is the invalidation rule: change the code, the deck, or the material
and the key changes, so a table generated under the old inputs is *not found*
rather than silently served. These tests freeze that, and freeze that a
shipped table and a user-generated one are indistinguishable to a consumer.
"""

import json
import os
from dataclasses import replace
from zipfile import ZipFile

import numpy as np
import pytest

from pyrite.xsgen._errors import TableCorruptError, TableNotFoundError
from pyrite.xsgen.store import (
    MODIFICATIONS_NOTE,
    ElementTarget,
    MaterialTarget,
    TableRequest,
    arrays_digest,
    iter_stored,
    material_identity,
    require,
    resolve,
    store,
    user_table_dir,
)

pytestmark = pytest.mark.usefixtures("isolated_dirs")


def _request(**overrides) -> TableRequest:
    payload = {
        "code": "elsepa",
        "code_version": "a" * 64,
        "target": ElementTarget(z=29),
        "quantity": "elastic_dcs",
        "model": {"muffin": 1, "mabs": 2},
    }
    payload.update(overrides)
    return TableRequest(**payload)


def _arrays() -> dict[str, np.ndarray]:
    return {
        "theta_deg": np.linspace(0.0, 180.0, 5),
        "dcs_cm2_sr": np.geomspace(1.0e-16, 1.0e-20, 5),
    }


# --- keying ---------------------------------------------------------------


def test_the_same_request_keys_the_same_table():
    assert _request().key == _request().key


def test_a_changed_deck_parameter_changes_the_key():
    """The case D5 calls the highest-risk one.

    ``MABS 2`` and ``MABS 0`` are different absorption models producing
    different numbers. If they shared a key, regenerating would serve
    checkpoints computed from the other one.
    """
    assert (
        _request(model={"muffin": 1, "mabs": 2}).key != _request(model={"muffin": 1, "mabs": 0}).key
    )


def test_a_patched_fortran_source_changes_the_key():
    assert _request().key != _request(code_version="b" * 64).key


def test_each_output_of_one_program_keys_separately():
    assert _request(quantity="elastic_dcs").key != _request(quantity="transport_xs").key


def test_a_different_element_keys_separately():
    assert _request().key != _request(target=ElementTarget(z=30)).key


def test_deck_hash_isolates_the_model_parameters():
    shared_deck = {"muffin": 1, "mabs": 2}
    elsepa = _request(model=shared_deck)
    other_code = _request(code="sbethe", model=shared_deck)
    assert elsepa.deck_hash == other_code.deck_hash
    assert elsepa.key != other_code.key


# --- material identity (finding F1) ---------------------------------------


def test_material_identity_is_independent_of_stoichiometry_spelling():
    """``MoS2`` written as counts and as fractions is one material."""
    counts = material_identity(composition={42: 1, 16: 2}, density_g_cm3=5.06)
    fractions = material_identity(composition={42: 1 / 3, 16: 2 / 3}, density_g_cm3=5.06)
    assert counts == fractions


def test_material_identity_tracks_composition_density_and_excitation():
    base = {"composition": {42: 1, 16: 2}, "density_g_cm3": 5.06}
    reference = material_identity(**base)
    assert material_identity(composition={42: 1, 16: 3}, density_g_cm3=5.06) != reference
    assert material_identity(**{**base, "density_g_cm3": 5.07}) != reference
    assert material_identity(**base, mean_excitation_eV=180.0) != reference


def test_material_identity_tracks_code_specific_material_scalars():
    """``RMUF`` and the band gap change what the generated table describes."""
    base = {"composition": {14: 1}, "density_g_cm3": 2.329}
    assert material_identity(**base, extra={"rmuf_a": 2.35}) != material_identity(
        **base, extra={"rmuf_a": 2.40}
    )


def test_a_material_target_keys_on_composition_not_on_its_catalogue_name():
    """Renaming a catalogue entry must not re-key its tables, and editing the
    composition behind an unchanged name must."""
    identity = material_identity(composition={42: 1, 16: 2}, density_g_cm3=5.06)
    renamed = _request(target=MaterialTarget(key="mos2_2h", identity=identity))
    original = _request(target=MaterialTarget(key="mos2", identity=identity))
    assert renamed.key == original.key

    edited = material_identity(composition={42: 1, 16: 2}, density_g_cm3=5.10)
    assert _request(target=MaterialTarget(key="mos2", identity=edited)).key != original.key


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"composition": {}, "density_g_cm3": 1.0}, "composition is empty"),
        ({"composition": {14: 0.0}, "density_g_cm3": 1.0}, "non-positive atom fraction"),
        ({"composition": {14: 1.0}, "density_g_cm3": 0.0}, "density must be positive"),
    ],
)
def test_material_identity_rejects_unphysical_records(kwargs, message):
    with pytest.raises(ValueError, match=message):
        material_identity(**kwargs)


# --- storage and resolution ----------------------------------------------


def test_stored_table_round_trips_its_arrays():
    request = _request()
    expected = _arrays()
    store(request, expected)

    found = resolve(request.key)
    assert found is not None
    loaded = found.arrays()
    assert set(loaded) == set(expected)
    for name, values in expected.items():
        np.testing.assert_array_equal(loaded[name], values)


@pytest.mark.parametrize("damage", ["stub", "same-shape", "truncated", "compressed-data"])
def test_payload_damage_with_an_intact_manifest_fails_closed(damage, packaged_dir):
    request = _request()
    store(request, _arrays(), root=packaged_dir)  # a good lower tier must not mask damage
    table = store(request, _arrays())
    manifest_bytes = table.path.with_suffix(".json").read_bytes()
    if damage == "truncated":
        table.path.write_bytes(b"PK\x03\x04broken")
    elif damage == "compressed-data":
        with ZipFile(table.path) as archive:
            entry = archive.infolist()[0]
        payload = bytearray(table.path.read_bytes())
        # Damage the deflate stream while retaining the ZIP container/header.
        offset = entry.header_offset + 30 + len(entry.filename.encode())
        extra_size = int.from_bytes(
            payload[entry.header_offset + 28 : entry.header_offset + 30], "little"
        )
        payload[offset + extra_size] = 0xFF
        table.path.write_bytes(payload)
    else:
        values = {"mu": np.linspace(0.0, 1.0, 5)} if damage == "stub" else _arrays()
        values[next(iter(values))] *= 0.5
        np.savez_compressed(table.path, **values)

    with pytest.raises(TableCorruptError) as error:
        require(request.key).arrays()
    message = str(error.value)
    assert request.key in message and str(table.path) in message
    assert "pyrite tables fetch" in message and "pyrite tables generate" in message
    assert table.path.with_suffix(".json").read_bytes() == manifest_bytes


def test_verified_arrays_digest_skips_loading_an_unchanged_payload(monkeypatch):
    table = store(_request(), _arrays())
    table.arrays()
    expected = table.manifest["arrays_sha256"]

    def unexpected(*args, **kwargs):
        pytest.fail("unchanged verified payload was loaded again")

    with monkeypatch.context() as patch:
        patch.setattr(np, "load", unexpected)
        assert table._verified_arrays_digest() == expected

    table.path.write_bytes(b"broken")
    with pytest.raises(TableCorruptError):
        table._verified_arrays_digest()


def test_payload_digest_is_cached_but_arrays_are_fresh(monkeypatch):
    table = store(_request(), _arrays())
    calls = []

    def digest(arrays):
        calls.append(True)
        return arrays_digest(arrays)

    monkeypatch.setattr("pyrite.xsgen.store.arrays_digest", digest)
    first = table.arrays()
    first["theta_deg"][:] = -1.0
    np.testing.assert_array_equal(require(table.key).arrays()["theta_deg"], _arrays()["theta_deg"])
    assert len(calls) == 1
    # A different expected digest must be checked even on a cache hit.
    impostor = replace(table, manifest={**table.manifest, "arrays_sha256": "0" * 64})
    with pytest.raises(TableCorruptError, match="arrays_sha256 mismatch"):
        impostor.arrays()


def test_transport_table_reuse_is_verified_and_returns_independent_arrays(monkeypatch):
    table = store(_request(), _arrays())
    loads = []
    load = np.load

    def counted(*args, **kwargs):
        loads.append(1)
        return load(*args, **kwargs)

    monkeypatch.setattr(np, "load", counted)
    first = table._transport_arrays()
    first["theta_deg"][:] = -1.0
    again = require(table.key)._transport_arrays()
    np.testing.assert_array_equal(again["theta_deg"], _arrays()["theta_deg"])
    assert again["theta_deg"].flags.writeable
    assert loads == [1]
    impostor = replace(table, manifest={**table.manifest, "arrays_sha256": "0" * 64})
    with pytest.raises(TableCorruptError, match="arrays_sha256 mismatch"):
        impostor._transport_arrays()
    before = table.path.stat()
    # A rewritten payload with identical size and mtime must miss the cache.
    _await_new_ctime(table.path, table.path.with_suffix(".probe"))
    table.path.write_bytes(b"x" * before.st_size)
    os.utime(table.path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(TableCorruptError):
        table._transport_arrays()


def test_transport_payload_cache_is_bounded(monkeypatch):
    from collections import OrderedDict

    cache = OrderedDict()
    monkeypatch.setattr("pyrite.xsgen.store._TRANSPORT_PAYLOADS", cache)
    tables = [store(_request(model={"z": i}), _arrays()) for i in range(9)]
    for table in tables:
        table._transport_arrays()
    assert len(cache) == 8
    assert all(not value.flags.writeable for row in cache.values() for value in row.values())
    before = tuple(cache)
    large = store(_request(), {"large": np.ones(300_000, dtype=np.float64)})
    large._transport_arrays()
    assert tuple(cache) == before


@pytest.mark.parametrize("change", ["mtime", "size", "replace"])
def test_cached_digest_is_invalidated_by_file_changes(change, monkeypatch):
    table = store(_request(), _arrays())
    table.arrays()
    before = table.path.stat()
    if change == "mtime":
        os.utime(table.path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        calls = []

        def digest(arrays):
            calls.append(True)
            return arrays_digest(arrays)

        monkeypatch.setattr("pyrite.xsgen.store.arrays_digest", digest)
        table.arrays()
        assert len(calls) == 1
        return
    replacement = table.path.with_name("replacement.npz")
    np.savez_compressed(replacement, mu=np.linspace(0.0, 1.0, 5))
    if change == "replace":
        # Preserve size and mtime: inode/ctime must invalidate the old digest.
        with replacement.open("ab") as stream:
            stream.write(b"\0" * (before.st_size - replacement.stat().st_size))
        assert replacement.stat().st_size == before.st_size
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    replacement.replace(table.path)
    with pytest.raises(TableCorruptError, match="arrays_sha256 mismatch"):
        require(table.key).arrays()


def _during_read(monkeypatch, action):
    """Run ``action`` after the payload is opened and stamped, before it is read."""
    load = getattr(np.load, "real", np.load)

    def racing_load(*args, **kwargs):
        action()
        return load(*args, **kwargs)

    racing_load.real = load
    monkeypatch.setattr(np, "load", racing_load)


def _await_new_ctime(path, probe):
    """Wait until a further change to ``path`` is sure to move its coarse ctime."""
    ctime = path.stat().st_ctime_ns
    probe.write_bytes(b"x")
    while probe.stat().st_ctime_ns <= ctime:
        probe.write_bytes(b"x")


@pytest.mark.parametrize("cached", [False, True])
def test_hard_link_changes_during_a_read_are_not_corruption(cached, monkeypatch, tmp_path):
    table = store(_request(), _arrays())
    if cached:
        table.arrays()
    link = tmp_path / "pinned.npz"
    ctime = table.path.stat().st_ctime_ns

    def add_link():
        _await_new_ctime(table.path, tmp_path / "probe")
        os.link(table.path, link)

    def remove_link():
        _await_new_ctime(table.path, tmp_path / "probe")
        link.unlink()

    _during_read(monkeypatch, add_link)
    loaded = table.arrays()
    assert link.exists() and table.path.stat().st_ctime_ns != ctime
    np.testing.assert_array_equal(loaded["theta_deg"], _arrays()["theta_deg"])

    _during_read(monkeypatch, remove_link)
    np.testing.assert_array_equal(table.arrays()["theta_deg"], _arrays()["theta_deg"])
    assert not link.exists()


def test_an_in_place_rewrite_during_a_read_is_still_corruption(monkeypatch):
    table = store(_request(), _arrays())

    def append():
        with table.path.open("ab") as stream:
            stream.write(b"\0")

    _during_read(monkeypatch, append)
    with pytest.raises(TableCorruptError, match="file changed while reading"):
        table.arrays()


def test_a_restored_mtime_rewrite_during_a_cached_read_is_rehashed(monkeypatch, tmp_path):
    table = store(_request(), _arrays())
    table.arrays()
    before = table.path.stat()
    other = tmp_path / "other.npz"
    np.savez_compressed(other, mu=np.linspace(0.0, 1.0, 5))
    payload = other.read_bytes().ljust(before.st_size, b"\0")
    assert len(payload) == before.st_size

    def rewrite():
        _await_new_ctime(table.path, tmp_path / "probe")
        table.path.write_bytes(payload)
        os.utime(table.path, ns=(before.st_atime_ns, before.st_mtime_ns))

    _during_read(monkeypatch, rewrite)
    with pytest.raises(TableCorruptError, match="arrays_sha256 mismatch"):
        table.arrays()


def test_a_missing_payload_digest_fails_closed():
    table = store(_request(), _arrays())
    manifest = dict(table.manifest)
    del manifest["arrays_sha256"]
    with pytest.raises(TableCorruptError, match="arrays_sha256"):
        replace(table, manifest=manifest).arrays()


def test_the_manifest_records_how_the_table_was_made():
    request = _request()
    stored = store(request, _arrays(), compiler="GNU Fortran 15.2.0", source_origin="vendored")
    manifest = json.loads((user_table_dir() / f"{request.key}.json").read_text(encoding="utf-8"))

    assert manifest["key"] == request.key
    assert manifest["code"] == "elsepa"
    assert manifest["code_version"] == request.code_version
    assert manifest["deck_hash"] == request.deck_hash
    assert manifest["compiler"] == "GNU Fortran 15.2.0"
    assert manifest["model"] == {"muffin": 1, "mabs": 2}
    assert manifest["arrays"]["theta_deg"]["shape"] == [5]
    assert manifest["manifest_sha256"] == stored.digest


def test_every_manifest_marks_the_table_as_an_adaptation():
    """CC BY, on all three codes, requires derived material to say so."""
    request = _request()
    store(request, _arrays())
    assert resolve(request.key).manifest["modifications"] == MODIFICATIONS_NOTE


def test_two_tables_differing_only_in_deck_do_not_overwrite_each_other():
    first = _request(model={"mabs": 0})
    second = _request(model={"mabs": 2})
    store(first, {"x": np.array([1.0])})
    store(second, {"x": np.array([2.0])})

    np.testing.assert_array_equal(resolve(first.key).arrays()["x"], [1.0])
    np.testing.assert_array_equal(resolve(second.key).arrays()["x"], [2.0])


def test_storing_over_an_existing_key_needs_an_explicit_overwrite():
    request = _request()
    store(request, _arrays())
    with pytest.raises(FileExistsError):
        store(request, _arrays())
    store(request, {"x": np.array([9.0])}, overwrite=True)
    np.testing.assert_array_equal(resolve(request.key).arrays()["x"], [9.0])


def test_an_empty_table_is_refused():
    with pytest.raises(ValueError, match="no arrays"):
        store(_request(), {})


def test_an_unknown_key_resolves_to_none():
    assert resolve("f" * 64) is None


def test_require_names_both_tiers_and_the_generate_command():
    with pytest.raises(TableNotFoundError) as excinfo:
        require("f" * 64)
    message = str(excinfo.value)
    assert str(user_table_dir()) in message
    assert "pyrite tables generate" in message


# --- two-tier resolution (D3) --------------------------------------------


def test_a_packaged_table_resolves_when_the_user_has_none(packaged_dir):
    request = _request()
    store(request, {"x": np.array([7.0])}, root=packaged_dir)

    found = resolve(request.key)
    assert found is not None
    assert found.tier == "packaged"
    np.testing.assert_array_equal(found.arrays()["x"], [7.0])


def test_a_user_table_overrides_a_shipped_one_without_deleting_it(packaged_dir):
    """A locally regenerated table wins, and the shipped bytes stay put."""
    request = _request()
    store(request, {"x": np.array([7.0])}, root=packaged_dir)
    store(request, {"x": np.array([8.0])})

    found = resolve(request.key)
    assert found.tier == "user"
    np.testing.assert_array_equal(found.arrays()["x"], [8.0])
    assert (packaged_dir / f"{request.key}.npz").is_file()


def test_iter_stored_lists_each_key_once_across_tiers(packaged_dir):
    shared = _request()
    packaged_only = _request(quantity="transport_xs")
    store(shared, {"x": np.array([7.0])}, root=packaged_dir)
    store(packaged_only, {"x": np.array([6.0])}, root=packaged_dir)
    store(shared, {"x": np.array([8.0])})

    listed = {table.key: table.tier for table in iter_stored()}
    assert listed == {shared.key: "user", packaged_only.key: "packaged"}


def test_a_table_without_its_manifest_is_not_served():
    """Half a table is not a table: provenance is what makes it usable."""
    request = _request()
    store(request, _arrays())
    (user_table_dir() / f"{request.key}.json").unlink()
    assert resolve(request.key) is None
    assert all(table.key != request.key for table in iter_stored())


# --- the manifest covers the payload, not just the recipe -----------------


def test_the_manifest_digest_tracks_the_stored_numbers():
    """Two tables with the same recipe but different numbers must differ.

    Same code, deck, shapes and dtypes, written within the same second: every
    "how it was made" field agrees and the timestamp has one-second
    resolution, so without hashing the payload the two manifests collide --
    and that digest is what invalidates checkpoints.
    """
    request = _request()
    first = store(request, {"dcs": np.array([1.0, 2.0])})
    first_digest = first.digest
    second = store(request, {"dcs": np.array([3.0, 4.0])}, overwrite=True)

    assert second.key == first.key
    assert second.digest != first_digest


def test_the_content_digest_ignores_how_the_arrays_were_spelled():
    """Equal arrays digest equally, or nothing would ever resume."""
    values = np.linspace(0.0, 1.0, 8)
    assert arrays_digest({"dcs": values}) == arrays_digest({"dcs": values.copy()})
    assert arrays_digest({"dcs": values}) != arrays_digest({"dcs": values + 1.0e-12})


def test_the_content_digest_separates_shape_from_contents():
    flat = np.arange(6.0)
    assert arrays_digest({"x": flat}) != arrays_digest({"x": flat.reshape(2, 3)})
    assert arrays_digest({"x": flat}) != arrays_digest({"y": flat})
