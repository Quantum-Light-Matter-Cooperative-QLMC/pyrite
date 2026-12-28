"""Synthetic instrument records exercise the layered and complete catalog CLIs."""

import json
import shutil
import tomllib

import pytest

from pyrite import _catalog_layout as layout
from pyrite.cli import command
from tests.helpers.cli import assert_clean_result, assert_row, assert_table_row, invoke

_GRATING = """\
groove_density_per_mm = 1200
order = -1
order_convention = "sum"
description = "Toy grating"
[mount]
r_mm = 350.0
alpha_deg = 85.0
"""

_CURVE = """\
# source = "synthetic"
# quantity = "efficiency"
# confidential = true
# digitization = "test"
# revision = "A"
wavelength [nm], value
10, 0.34567
20, 0.87654
"""


@pytest.fixture
def layer(_isolate_user_catalog):
    root = _isolate_user_catalog
    for table in ("gratings", "curves", "detectors"):
        (root / table).mkdir(exist_ok=True)
    (root / "gratings" / "lab.toml").write_text('efficiency_curve = "eff"\n' + _GRATING)
    (root / "gratings" / "plain.toml").write_text(_GRATING)
    (root / "curves" / "eff.csv").write_text(_CURVE)
    (root / "curves" / "spare.csv").write_text(_CURVE)
    (root / "curves" / "qe.csv").write_text(_CURVE.replace("efficiency", "quantum_efficiency"))
    (root / "detectors" / "ccd.toml").write_text("""\
distance_mm = 500.0
shape = [2048, 512]
pitch_mm = [0.0135, 0.0135]
[response]
kind = "alexs"
sensor_format = [2048, 512]
sensor_code = "test"
readout_rate_hz = "1 MHz"
gain_mode = "high-capacity"
qe_curve = "qe"
""")
    return root


def _ok(*args):
    result = invoke(command, args)
    assert result.exit_code == 0, result.output
    assert_clean_result(result)
    return result.stdout


def _json(*args):
    text = _ok(*args, "-o", "json")
    assert text.count("\n") == 1
    data = json.loads(text)
    assert data["ok"] and data["schema_version"] == 1
    return data["payload"]


def test_user_instrument_list_and_show(layer):
    gratings = _ok("grating", "list")
    assert_row(gratings, "lab", "user", "1200", "-1", "eff", "Toy grating")
    curves = _ok("curve", "list")
    assert_row(curves, "eff", "user", "efficiency", "10–20 nm", "2", "true", "gratings.lab")
    assert "detectors.ccd" in curves
    assert "spare" in curves
    grating = _ok("grating", "show", "lab", "-o", "wide")
    assert_table_row(grating, "mount.r_mm", "350")
    assert "efficiency, 10–20 nm, 2 points, confidential=true" in grating
    curve = _ok("curve", "show", "eff")
    assert_table_row(curve, "source", "synthetic")
    assert_table_row(curve, "revision", "A")
    for text in (gratings, curves, grating, curve, _ok("curve", "show", "spare", "-o", "wide")):
        assert "0.34567" not in text and "0.87654" not in text
    values = _ok("curve", "show", "eff", "--values")
    assert values.index("0.87654") < values.index("0.34567")


def test_complete_catalog_json(tmp_path, layer):
    path = tmp_path / "external"
    shutil.copytree(layout.bundled_catalog(), path)
    for table in ("gratings", "curves"):
        shutil.copytree(layer / table, path / table)
    prefix = ("--catalog", str(path))
    assert _json(*prefix, "grating", "list")["gratings"][0]["source"] == "catalog"
    assert _json(*prefix, "grating", "show", "plain")["curve"] is None
    record = _json(*prefix, "grating", "show", "lab")
    assert record["origin"] == "catalog"
    assert record["definition"]["mount"] == {"r_mm": 350, "alpha_deg": 85}
    assert record["curve"] == {
        "quantity": "efficiency",
        "abscissa": "wavelength",
        "abscissa_unit": "nm",
        "abscissa_range": [10, 20],
        "confidential": True,
        "points": 2,
    }
    rows = _json(*prefix, "curve", "list")["curves"]
    assert rows[0] == {
        "name": "eff",
        "source": "catalog",
        "used_by": ["gratings.lab"],
        **record["curve"],
    }
    assert all(not row["used_by"] for row in rows[1:])
    detail = _json(*prefix, "curve", "show", "eff")
    assert detail["origin"] == "catalog" and detail["source"] == "synthetic"
    assert detail["value"] == [0.87654, 0.34567]
    assert detail["energy_eV"][0] < detail["energy_eV"][1]


@pytest.mark.parametrize("kind", ["curve", "grating"])
def test_unknown_instrument(kind):
    result = invoke(command, [kind, "show", "missing"])
    assert result.exit_code == 1 and not result.stdout
    assert f"unknown {kind} 'missing'" in result.stderr
    machine = invoke(command, [kind, "show", "missing", "-o", "json"])
    assert_clean_result(machine, exit_code=1)
    data = json.loads(machine.stdout)
    assert data["schema"] == f"cxr.{kind}.show" and not data["ok"]
    assert f"unknown {kind}" in data["errors"][0]["message"]


def test_invalid_samples_are_not_echoed(layer):
    (layer / "curves" / "eff.csv").write_text(_CURVE.replace("0.34567", "2.34567"))
    result = invoke(command, ["curve", "list"])
    assert result.exit_code == 1 and not result.stdout
    assert "must lie in [0, 1]" in result.stderr
    assert "2.34567" not in result.stderr


def test_grating_create_and_set_in_user_layer(_isolate_user_catalog):
    path = _isolate_user_catalog / "gratings" / "lab.toml"
    create = (
        "grating",
        "create",
        "lab",
        "--groove-density-per-mm",
        "1200",
        "--order",
        "-1",
        "--order-convention",
        "sum",
        "--r-mm",
        "35 cm",
        "--alpha-deg",
        "85",
        "--blank-mm",
        "10",
        "30",
        "--beta-h-deg",
        "-120",
    )
    diff = _json(*create, "--dry-run")["diff"]
    assert "+[gratings.lab]" in diff and "E_grid" not in diff
    assert not path.exists()
    _ok(*create)
    before = path.read_bytes()
    row = tomllib.loads(before.decode())
    assert row["blank_mm"] == [10, 30]
    assert row["mount"] == {"r_mm": 350, "alpha_deg": 85, "beta_H_deg": -120}
    edit = ("grating", "set", "lab", "--r-mm", "400", "--coating", "Au")
    assert "+r_mm = 400" in _ok(*edit, "--dry-run")
    for args in (("--order", "0"), ("--efficiency-curve", "missing")):
        result = invoke(command, ["grating", "set", "lab", *args])
        assert result.exit_code == 1 and result.stderr
    assert path.read_bytes() == before
    _ok(*edit)
    row = tomllib.loads(path.read_text())
    assert row["mount"]["r_mm"] == 400 and row["coating"] == "Au"


def test_complete_catalog_clone_rename_delete(tmp_path, layer):
    path = tmp_path / "complete"
    shutil.copytree(layout.bundled_catalog(), path)
    for table in ("gratings", "curves"):
        shutil.copytree(layer / table, path / table)
    prefix = ("--catalog", str(path), "grating")
    clone = path / "gratings" / "copy.toml"
    _ok(*prefix, "create", "copy", "--from", "lab")
    assert tomllib.loads(clone.read_text()) == tomllib.loads(
        (layer / "gratings" / "lab.toml").read_text()
    )
    assert not (layer / "gratings" / "copy.toml").exists()
    _ok(*prefix, "set", "copy", "--efficiency-curve", "none")
    assert "efficiency_curve" not in tomllib.loads(clone.read_text())
    before = clone.read_bytes()
    rename = (*prefix, "rename", "copy", "renamed")
    _ok(*rename, "--dry-run")
    renamed = clone.with_name("renamed.toml")
    assert clone.read_bytes() == before and not renamed.exists()
    _ok(*rename)
    assert not clone.exists()
    assert tomllib.loads(renamed.read_text()) == tomllib.loads(before.decode())
    delete = (*prefix, "delete", "renamed")
    _ok(*delete, "--dry-run")
    assert "preview only" in _ok(*delete)
    assert renamed.exists()
    _ok(*delete, "--yes")
    assert not renamed.exists() and (path / "curves" / "eff.csv").is_file()


def test_bundled_grating_read_only(tmp_path, monkeypatch, _isolate_user_catalog):
    bundle = tmp_path / "bundle"
    shutil.copytree(layout.bundled_catalog(), bundle)
    (bundle / "gratings").mkdir()
    path = bundle / "gratings" / "fixed.toml"
    path.write_text(_GRATING)
    monkeypatch.setattr(layout, "bundled_catalog", lambda: bundle)
    from pyrite.cli import _catalog_io

    monkeypatch.setattr(_catalog_io, "active_catalog_path", lambda: bundle)
    assert _json("grating", "show", "fixed")["origin"] == "bundled"
    for args in (
        ("set", "fixed", "--order", "2"),
        ("rename", "fixed", "other"),
        ("delete", "fixed", "--yes"),
    ):
        result = invoke(command, ["grating", *args])
        assert result.exit_code == 1 and "read-only" in result.stderr
    _ok("grating", "create", "copy", "--from", "fixed")
    assert path.read_text() == _GRATING
    assert (_isolate_user_catalog / "gratings" / "copy.toml").exists()


@pytest.mark.parametrize("args", [("rename", "lab", "other"), ("delete", "lab", "--yes")])
def test_refuse_referenced_grating(args, layer):
    (layer / "profiles" / "use.toml").write_text('grating = "lab"\n')
    path = layer / "gratings" / "lab.toml"
    before = path.read_bytes()
    result = invoke(command, ["grating", *args])
    assert result.exit_code == 1 and "referenced grating" in result.stderr
    assert "profiles.use" in result.stderr
    assert path.read_bytes() == before


def test_grating_guards_and_machine_edit(layer):
    path = layer / "gratings" / "lab.toml"
    before = path.read_bytes()
    duplicate = invoke(command, ["grating", "create", "LAB", "--from", "plain"])
    assert duplicate.exit_code == 1 and "already exists" in duplicate.stderr
    delete = invoke(command, ["grating", "delete", "lab", "-o", "json"])
    assert delete.exit_code == 2 and "--yes" in delete.stderr
    invalid = invoke(command, ["grating", "set", "lab", "--order", "0", "-o", "json"])
    assert_clean_result(invalid, exit_code=1)
    assert "nonzero" in json.loads(invalid.stdout)["errors"][0]["message"]
    assert path.read_bytes() == before
    result = _json("grating", "set", "lab", "--groove-density-per-mm", "12500 / cm")
    assert result == {"name": "lab", "dry_run": False}
    assert tomllib.loads(path.read_text())["groove_density_per_mm"] == pytest.approx(1250)


def test_set_repairs_missing_mount_and_rejects_malformed_table(layer):
    path = layer / "gratings" / "unfinished.toml"
    partial = _GRATING.split("[mount]")[0]
    path.write_text(partial + "mount = false\n")
    edit = ("grating", "set", "unfinished", "--r-mm", "40", "--alpha-deg", "80")
    invalid = invoke(command, [*edit, "-o", "json"])
    assert_clean_result(invalid, exit_code=1)
    assert "mount must be a table" in json.loads(invalid.stdout)["errors"][0]["message"]
    assert path.read_text() == partial + "mount = false\n"
    path.write_text(partial)
    _json(*edit)
    assert tomllib.loads(path.read_text())["mount"] == {"r_mm": 40, "alpha_deg": 80}
