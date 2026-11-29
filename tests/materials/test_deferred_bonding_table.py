"""Bonding-charge projection remains exact when first use is deferred."""

from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType

import pytest

from pyrite.materials import CATALOG, crystal


@pytest.mark.parametrize("name", ["silicon", "diamond"])
def test_projection_defers_and_matches_eager_table(monkeypatch, name):
    spec = CATALOG.crystals[name]
    original = crystal._bonding_table
    expected = dict(original(spec))
    calls = []

    def record(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(crystal, "_bonding_table", record)
    registry = crystal.load_crystals(CATALOG)
    table = registry[name]["bonding_dF"]
    assert isinstance(table, MappingProxyType)
    assert not calls
    assert not registry["hopg"]["bonding_dF"]
    assert not calls
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: dict(table), range(4)))
    assert all(result == expected for result in results)
    assert len(calls) == 1 and calls[0] is spec
    assert table.copy() == expected
    assert list(reversed(table)) == list(reversed(expected))
    assert table | {} == expected
    with pytest.raises(TypeError, match="item assignment"):
        table[(1, 1, 1)] = 0j
    # A separately constructed registry has independent derived state.
    next_table = crystal.load_crystals(CATALOG)[name]["bonding_dF"]
    assert len(calls) == 1
    assert dict(next_table) == expected
    assert len(calls) == 2


def test_transport_atomic_numbers_match_xraydb():
    import xraydb

    from pyrite.materials._transport_data import TRANSPORT_ELEMENTS
    from pyrite.materials.atomic import Z_TABLE

    for element in TRANSPORT_ELEMENTS:
        assert Z_TABLE[element] == xraydb.atomic_number(element)
    # Outside the transport element set, retain the general database lookup.
    assert Z_TABLE["Ne"] == xraydb.atomic_number("Ne")


def test_identity_marker_does_not_compute_bonding_tables(monkeypatch):
    expected = crystal.structure_factor_marker(["silicon", "diamond"])
    monkeypatch.setattr(crystal, "CRYSTALS", crystal.load_crystals(CATALOG))
    monkeypatch.setattr(
        crystal, "_bonding_table", lambda *_: pytest.fail("unexpected bonding calculation")
    )
    assert crystal.structure_factor_marker(["silicon", "diamond"]) == expected
