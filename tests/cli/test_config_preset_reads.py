"""Read-only preset display contracts for both registered command groups (#1531)."""

import json

import pytest

from tests.cli.test_physics_preset import ok, snapshot


@pytest.mark.parametrize("kind", ["physics", "numerics"])
def test_preset_reads_preserve_catalog_and_output_contracts(_isolate_user_catalog, kind):
    name = "read-contract"
    description = "A read-only display test"
    ok(kind, "create", name, "--description", description)
    before = snapshot(_isolate_user_catalog)

    shown = ok(kind, "show", name).stdout
    listed = ok(kind, "list").stdout
    payload = json.loads(ok(kind, "show", name, "-o", "json").stdout)["payload"]
    inventory = json.loads(ok(kind, "list", "-o", "json").stdout)["payload"]["presets"]

    assert f"[{kind} preset {name}]" in shown
    assert description in shown
    assert name in listed and description in listed
    assert payload["description"] == description and payload["source"] == "user"
    assert any(row["name"] == name and row["source"] == "user" for row in inventory)
    assert snapshot(_isolate_user_catalog) == before
