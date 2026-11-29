"""Read-only catalog listing: fast path and editable-path compatibility."""

import pytest

from pyrite._catalog_layout import bundled_catalog, read_text
from pyrite.cli import _catalog_io
from pyrite.cli.commands import beam, detector, profile
from tests.helpers.cli import invoke

_COMMANDS = (profile.command, beam.command, detector.command)
_FILES = {
    "catalog.toml": "schema_version = 1\n",
    "profiles/standard.toml": (
        'materials = ["hopg"]\nbeam = "b"\ndetectors = {side = "d"}\n'
        "cxr_histories = {values = [100]}\n"
        "[overrides.hopg]\nthickness_ang = {values = [3000.0]}\n"
        '[energy_grid_refs]\nhopg = "abc"\n'
    ),
    "profiles/z_last.toml": 'beam = "b"\ndetector = "d"\n',
    "beams/b.toml": 'label = "A labelled beam"\nrep_rate_hz = 1.0\n',
    "beams/z_unused.toml": "rep_rate_hz = 2.0\n",
    "detectors/d.toml": 'label = "Side detector"\nobservation_angle_deg = 100.0\n',
    "materials/hopg.toml": 'crystal = "x"\n',
}


def _write_catalog(root):
    for relative, text in _FILES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


@pytest.fixture(params=("directory", "file"))
def catalog(request, tmp_path, monkeypatch):
    path = _write_catalog(tmp_path / "catalog")
    if request.param == "file":
        flat = tmp_path / "catalog.toml"
        flat.write_text(read_text(path), encoding="utf-8")
        path = flat
    monkeypatch.setattr(_catalog_io, "_CATALOG_PATH", path)
    return path


def _compare(command, args, monkeypatch, *, require_fast=False):
    with monkeypatch.context() as patch:
        patch.setattr(_catalog_io, "catalog_listing", _catalog_io._editable_listing)
        expected = invoke(command, args)
    with monkeypatch.context() as patch:
        if require_fast:
            patch.setattr(
                _catalog_io,
                "_editable_listing",
                lambda *_: pytest.fail("unexpected editable catalog fallback"),
            )
        actual = invoke(command, args)
    assert (actual.exit_code, actual.stdout, actual.stderr) == (
        expected.exit_code,
        expected.stdout,
        expected.stderr,
    )
    return actual


@pytest.mark.parametrize("command", _COMMANDS)
@pytest.mark.parametrize("args", [("list",), ("list", "-o", "json")])
def test_listing_matches_editor_without_using_it(catalog, command, args, monkeypatch):
    assert catalog.exists()
    assert _compare(command, args, monkeypatch, require_fast=True).exit_code == 0


@pytest.mark.parametrize("command", _COMMANDS)
def test_layered_listing_matches_editor(_isolate_user_catalog, command, monkeypatch):
    monkeypatch.setattr(_catalog_io, "_CATALOG_PATH", bundled_catalog())
    assert _compare(command, ("list", "-o", "json"), monkeypatch).exit_code == 0


@pytest.mark.parametrize("extra", ["cxr_trials = 1\n", "not valid TOML\n"])
def test_unrelated_object_errors_match_editor(tmp_path, monkeypatch, extra):
    root = _write_catalog(tmp_path / "catalog")
    (root / "materials/hopg.toml").write_text(extra, encoding="utf-8")
    monkeypatch.setattr(_catalog_io, "_CATALOG_PATH", root)
    assert _compare(profile.command, ("list", "-o", "json"), monkeypatch).exit_code == 1


def test_vocabulary_sensitive_names_use_editor(tmp_path, monkeypatch):
    root = _write_catalog(tmp_path / "catalog")
    (root / "profiles/standard.toml").write_text(
        'energy_grid_refs = {cxr_histories = "digest"}\n', encoding="utf-8"
    )
    monkeypatch.setattr(_catalog_io, "_CATALOG_PATH", root)
    calls = []
    original = _catalog_io._editable_listing

    def record(table):
        calls.append(table)
        return original(table)

    monkeypatch.setattr(_catalog_io, "_editable_listing", record)
    result = invoke(profile.command, ("list", "-o", "json"))
    assert result.exit_code == 0
    assert calls == ["profiles"]


@pytest.mark.parametrize("key", ["E_grid_line", "E_grid_line_by_energy"])
@pytest.mark.parametrize("command", _COMMANDS)
def test_historical_grid_names_do_not_force_fallback(tmp_path, monkeypatch, key, command):
    root = _write_catalog(tmp_path / "catalog")
    profile_path = root / "profiles/z_last.toml"
    profile_path.write_text(
        f'beam = "b"\ndetector = "d"\n{key} = {{values = [1.0, 2.0]}}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(_catalog_io, "_CATALOG_PATH", root)
    assert _compare(command, ("list", "-o", "json"), monkeypatch, require_fast=True).exit_code == 0


@pytest.mark.parametrize(
    ("canonical", "historical"),
    [("E_grid_cxr", "E_grid_line"), ("E_grid_cxr_by_energy", "E_grid_line_by_energy")],
)
def test_conflicting_grid_aliases_keep_editor_diagnostic(
    tmp_path, monkeypatch, canonical, historical
):
    root = _write_catalog(tmp_path / "catalog")
    (root / "profiles/z_last.toml").write_text(
        f"{canonical} = {{values = [1.0]}}\n{historical} = {{values = [2.0]}}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(_catalog_io, "_CATALOG_PATH", root)
    assert _compare(profile.command, ("list", "-o", "json"), monkeypatch).exit_code == 1


@pytest.mark.parametrize("command", _COMMANDS)
def test_bundled_listing_uses_fast_path(monkeypatch, command):
    from pyrite._catalog_layout import bundled_profile_writes

    monkeypatch.setattr(_catalog_io, "_CATALOG_PATH", bundled_catalog())
    with bundled_profile_writes():
        result = _compare(command, ("list", "-o", "json"), monkeypatch, require_fast=True)
    assert result.exit_code == 0
