"""Paired rectangular study controls without the remote Maxwell sweep."""

import json

import numpy as np
import pytest

from checks import cherenkov_rectangle_692 as study
from pyrite.materials.optical_media import fused_silica_cherenkov_medium


def test_signed_flux_is_never_clipped():
    grid = np.linspace(1.5, 3, 17)
    flux = np.ones((len(grid), 2))
    flux[1, 0] = -1
    result = study._record(grid, flux)
    assert result["photons_per_eV"][1][0] == -1
    assert result["bands"][17]["detector"] is None
    assert result["bands"][17]["photons"] == [1.3125, 1.5]
    assert result["bands"][9]["photons"] == [1.5, 1.5]
    flux[1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        study._record(grid, flux)


def test_same_silica_and_speed_on_every_grid(monkeypatch):
    medium = fused_silica_cherenkov_medium((1.5, 3))

    def disk(*, energy_eV, index, beta, radius_um, cells_per_um, padding_um):
        assert index == np.sqrt(medium.response.epsilon(energy_eV))
        assert beta == study._BETA
        return [energy_eV, 2 * energy_eV]

    def joint(material, energy, nodes, padding):
        assert material.digest == medium.digest
        return [energy, 2 * energy]

    monkeypatch.setattr(study, "_propagating", joint)
    monkeypatch.setattr(study, "_disk_rectangle", disk)
    header, *rows = list(study.study())
    json.dumps([header, *rows], allow_nan=False)
    assert header["medium_digest"] == medium.digest
    assert header["bounds_um"] == (0.25, 2.25, -2, 2)
    assert header["distances_um"] == (1, 2)
    assert len(rows) == 15
    assert {(r["nodes"], r["fft_padding"]) for r in rows[:3]} == {(128, 2), (128, 4), (256, 4)}
    assert {(r["radius_um"], r["cells_per_um"], r["padding_um"]) for r in rows[3:]} == {
        (radius, cells, pad)
        for radius in (None, 2, 4)
        for cells, pad in ((64, 1), (64, 2), (96, 1), (128, 1))
    }
    for r in rows:
        counts = {9, 17} if r.get("cells_per_um", 128) < 128 else {9, 17, 33}
        assert r["bands"].keys() == counts
        for n in counts:
            assert r["bands"][n]["photons"] == [3.375, 6.75]
            assert r["bands"][n]["detector"] == rows[0]["bands"][n]["detector"]


def test_compare_preserves_sign_and_matches_grids(tmp_path, monkeypatch):
    # Full spectrum is linear. Radius 2 raises the reference by 25%,
    # so the prediction relative to this disk is 20% low at both planes.
    def disk(*, energy_eV, radius_um, **kwargs):
        scale = 1.25 if radius_um == 2 else 1
        return [scale, scale * energy_eV]

    monkeypatch.setattr(study, "_disk_rectangle", disk)
    monkeypatch.setattr(study, "_propagating", lambda m, e, n, p: [1, e])
    rows = list(study.study())

    def replay(records):
        path = tmp_path / "study.out"
        path.write_text(study._REVISION + "\n" + "\n".join(map(json.dumps, records)))
        return study.compare(path)

    report = replay(rows)
    small = report["maxwell"]["disk_2um"]
    assert [r["energies"] for r in small["prediction_over_reference"]] == [9, 17, 33]
    for row in small["prediction_over_reference"]:
        np.testing.assert_allclose(row["band_percent"], [-20, -20])
        np.testing.assert_allclose(row["absorbed_percent"]["triangle"], [-20, -20])
    np.testing.assert_allclose(small["reference_over_film"]["band_percent"], [25, 25])
    assert small["mesh_96_over_128"]["band_percent"] == [0, 0]
    with pytest.raises(ValueError, match="complete"):
        replay(rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        replay([*rows[:-1], rows[2]])
    with pytest.raises(ValueError, match="silica"):
        replay([dict(rows[0], medium_digest="other"), *rows[1:]])
    with pytest.raises(ValueError, match="optical index"):
        replay([dict(rows[0], n=rows[0]["n"][::-1]), *rows[1:]])
    with pytest.raises(ValueError, match="positive spectra"):
        replay([*rows[:-1], dict(rows[-1], photons_per_eV=[[0, 1]] * 33)])
    with pytest.raises(ValueError, match="energy grid"):
        replay([*rows[:-1], dict(rows[-1], energy_eV=rows[-1]["energy_eV"][::-1])])
    rows[-1]["bands"][33]["detector"]["ramp"]["absorbed_J"][0] *= 2
    with pytest.raises(ValueError, match="pulse"):
        replay(rows)
    rows[-1]["bands"][33]["photons"][0] *= 2
    with pytest.raises(ValueError, match="integral"):
        replay(rows)


def test_refinement_keeps_shared_samples_and_resolves_interleaved_energies(monkeypatch):
    def disk(*, energy_eV, index, cells_per_um, radius_um, **kwargs):
        # Depend on the energy, dispersion and the mesh to catch mismatched strides.
        return [energy_eV * index.real, (radius_um or 1) * energy_eV**2 / cells_per_um]

    monkeypatch.setattr(study, "_disk_rectangle", disk)
    monkeypatch.setattr(study, "_propagating", lambda m, e, n, p: [e, e**2])
    original = list(study.study())
    header, fft, *rows = list(study.study(refine=True))
    assert header["energy_eV"] == np.linspace(1.5, 3, 65).tolist()
    for key in ("energy_eV", "n", "kappa"):
        assert header[key][::2] == original[0][key]
    assert (fft["nodes"], fft["fft_padding"]) == (256, 4)
    assert fft["photons_per_eV"][::2] == original[3]["photons_per_eV"]
    assert len(rows) == 6
    assert {(row["radius_um"], row["cells_per_um"], row["padding_um"]) for row in rows} == {
        (r, c, 1) for r in (None, 2, 4) for c in (128, 160)
    }
    for row in rows:
        assert row["energy_eV"] == header["energy_eV"]
        assert row["bands"].keys() == {9, 17, 33, 65}
        if row["cells_per_um"] == 128:
            old = next(r for r in original[-3:] if r["radius_um"] == row["radius_um"])
            assert row["photons_per_eV"][::2] == old["photons_per_eV"]
            for n, band in old["bands"].items():
                assert row["bands"][n] == band
        # Odd nodes must affect the 65-point integral of a quadratic.
        assert row["bands"][65]["photons"][1] < row["bands"][33]["photons"][1]


def test_refinement_joins_only_matching_samples_and_separates_errors(tmp_path, monkeypatch):
    def disk(*, energy_eV, radius_um, cells_per_um, **kwargs):
        # The common mesh factor cancels in disk/film. The 160-cell
        # disk has an extra two percentage points on one plane.
        shift = 0.02 if cells_per_um == 160 and radius_um == 2 else 0
        extra = energy_eV**2 if radius_um == 4 else 0
        return [cells_per_um * (1 + shift), cells_per_um * (1 + extra)]

    monkeypatch.setattr(study, "_disk_rectangle", disk)
    monkeypatch.setattr(study, "_propagating", lambda m, e, n, p: [128, 128])
    base, fine = tmp_path / "base", tmp_path / "fine"
    base.write_text(study._REVISION + "\n" + "\n".join(map(json.dumps, study.study())))
    rows = list(study.study(refine=True))

    def replay(records, sha=study._REFINEMENT_REVISION):
        fine.write_text(sha + "\n" + "\n".join(map(json.dumps, records)))
        return study.compare(base, refinement=fine)

    report = replay(rows)
    original = report["maxwell"]["disk_2um"]["paired_rim"]
    assert original["changes"]["mesh_96_to_128"]["band_pp"] == [0, 0]
    result = report["refinement"]["maxwell"]
    assert result["film"]["mesh_128_over_160"]["band_percent"] == pytest.approx([-20, -20])
    small = result["disk_2um"]
    assert [p["energies"] for p in small["prediction_over_reference"]] == [33, 65]
    mesh = small["paired_rim"]["changes"]["mesh_128_to_160"]
    assert mesh["band_pp"] == pytest.approx([2, 0])
    assert mesh["max_abs_spectral_pp"] == pytest.approx([2, 0])
    large = result["disk_4um"]["paired_rim"]
    # Trapezoid bias in the band mean of E² is step²/6.
    expected = 100 * ((1.5 / 64) ** 2 - (1.5 / 32) ** 2) / 6
    for cells in (128, 160):
        delta = large["changes"][f"quadrature_{cells}cells"]["band_pp"]
        assert delta == pytest.approx([0, expected])
    with pytest.raises(ValueError, match="revision"):
        replay(rows, study._REVISION)
    with pytest.raises(ValueError, match="complete"):
        replay(rows[:-1])
    with pytest.raises(ValueError, match="energy grid"):
        replay([*rows[:-1], dict(rows[-1], energy_eV=study._GRID.tolist())])
    # Keep all logged integrals consistent while changing one repeated sample.
    for i in range(1, 5):
        flux = np.array(rows[i]["photons_per_eV"])
        flux[2, 1] *= 1.01
        changed = dict(rows[i], **study._record(study._FINE_GRID, flux))
        with pytest.raises(ValueError, match="shared spectrum"):
            replay([*rows[:i], changed, *rows[i + 1 :]])
