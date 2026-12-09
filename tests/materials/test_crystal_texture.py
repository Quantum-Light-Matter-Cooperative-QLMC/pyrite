"""Fiber texture or a surface-axis B scope restricts candidates before thermal
factors and shell selection."""

from dataclasses import replace

import numpy as np
import pytest

from pyrite.materials import CATALOG
from pyrite.materials.crystal import CRYSTALS, dominant_reflections, reciprocal_g_vector
from pyrite.montecarlo.runner.reflection_cutoff import iter_reflection_shells, reflection_shells


@pytest.mark.parametrize("crystal", ["hopg", "hbn"])
def test_basal_shells_begin_with_the_retired_pins(crystal):
    spec = CATALOG.crystal(crystal)
    assert spec.reflection_axis_hkl == (0, 0, 1)
    assert not spec.hkl_list
    shells = list(iter_reflection_shells(crystal, spec.B_ang2, 12.0))
    assert shells[:2] == [(2.0, [(0, 0, -2), (0, 0, 2)]), (4.0, [(0, 0, -4), (0, 0, 4)])]
    hkls = [h for _, members in shells for h in members]
    assert all(h == k == 0 and order % 2 == 0 for h, k, order in hkls)
    assert (0, 0, 6) in hkls and (0, 0, 8) in hkls
    assert shells == reflection_shells(crystal, spec.B_ang2, 12.0)
    assert list(iter_reflection_shells(crystal, spec.B_ang2, 0.1)) == []


def test_fiber_axis_is_a_reciprocal_direction_in_a_nonorthogonal_cell(monkeypatch):
    info = dict(CRYSTALS["hopg"], texture="fiber", texture_axis_hkl=(2, 2, 0))
    monkeypatch.setitem(CRYSTALS, "test-fiber", info)
    members = dominant_reflections("test-fiber", n_families=10**9, g_max_invang=12.0)
    assert members
    axis, _ = reciprocal_g_vector((1, 1, 0), info["lattice"])
    for hkl in members:
        g, _ = reciprocal_g_vector(hkl, info["lattice"])
        np.testing.assert_allclose(np.cross(g, axis), 0.0, atol=1e-12)


def test_single_crystal_enumeration_keeps_in_plane_families():
    spec = CATALOG.crystal("mos2")
    assert spec.texture == "single-crystal"
    members = dominant_reflections("mos2", n_families=10**9, B_ang2=spec.B_ang2)
    assert any(h or k for h, k, _ in members)


def test_crystal_texture_validates_direct_construction():
    spec = CATALOG.crystal("hopg")
    with pytest.raises(ValueError, match="texture"):
        replace(spec, texture="powder")
    with pytest.raises(ValueError, match="surface_hkl"):
        replace(spec, surface_hkl=None, beam_uvw=(0, 0, 1))
    with pytest.raises(ValueError, match="nonzero surface_hkl"):
        replace(spec, surface_hkl=(0, 0, 0))
    with pytest.raises(ValueError, match="parallel"):
        replace(spec, hkl_families=((1, 0, 0),))


def test_hbn_is_one_oriented_single_crystal_with_basal_candidates():
    """#1498: catalog h-BN is one HPHT flake, not a fiber; B33 keeps (00l)."""
    spec = CATALOG.crystal("hbn")
    assert spec.texture == "single-crystal"
    assert spec.B_scope == "surface-axis"
    assert spec.mosaic_fwhm_deg is None
    assert CRYSTALS["hbn"]["texture_axis_hkl"] is None
    assert CRYSTALS["hbn"]["reflection_axis_hkl"] == (0, 0, 1)
    members = dominant_reflections("hbn", n_families=10**9, B_ang2=spec.B_ang2)
    assert members and all(h == k == 0 for h, k, _ in members)


def test_isotropic_b_scope_enumerates_the_full_lattice(monkeypatch):
    info = dict(CRYSTALS["hbn"], reflection_axis_hkl=None)
    monkeypatch.setitem(CRYSTALS, "test-hbn-full", info)
    members = dominant_reflections("test-hbn-full", n_families=10**9, g_max_invang=6.0)
    assert any(h or k for h, k, _ in members)


def test_b_scope_validates_direct_construction():
    spec = CATALOG.crystal("hbn")
    with pytest.raises(ValueError, match="B_scope"):
        replace(spec, B_scope="basal")
    with pytest.raises(ValueError, match="already restricts"):
        replace(spec, texture="fiber")
    with pytest.raises(ValueError, match="surface_hkl"):
        replace(spec, surface_hkl=None, beam_uvw=(0, 0, 1))
    with pytest.raises(ValueError, match="parallel"):
        replace(spec, hkl_families=((1, 0, 0),))


def test_selected_set_record_names_the_surface_axis_only_for_single_crystals():
    """Fiber and isotropic records keep their historical payload (#1498)."""
    from types import SimpleNamespace

    from pyrite.montecarlo.runner.reflection_cutoff import _selected_set_record

    outcome = SimpleNamespace(hkl_list=[(0, 0, 2), (0, 0, -2)])
    hbn = _selected_set_record({"crystal": "hbn"}, outcome)
    hopg = _selected_set_record({"crystal": "hopg"}, outcome)
    mos2 = _selected_set_record({"crystal": "mos2"}, outcome)
    assert hbn["texture"] == "single-crystal" and hbn["reflection_axis_hkl"] == [0, 0, 1]
    assert "reflection_axis_hkl" not in hopg and "reflection_axis_hkl" not in mos2
    assert (
        len({hbn["selected_set_sha256"], hopg["selected_set_sha256"], mos2["selected_set_sha256"]})
        == 3
    )
