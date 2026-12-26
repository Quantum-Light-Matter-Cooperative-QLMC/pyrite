"""Paired rectangular study controls without the remote Maxwell sweep."""

import json

import numpy as np
import pytest

from checks import cherenkov_rectangle_692 as study
from pyrite.materials.optical_media import fused_silica_cherenkov_medium
from pyrite.montecarlo.spectrum._cherenkov_plane import (
    _joint_downstream_spectrum,
    _joint_window_spectrum,
)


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


def test_direct_study_pairs_each_path_before_averaging(monkeypatch):
    def joint(medium, energy, nodes, padding, *, batch):
        assert (nodes, padding) == (128, 4)
        assert len(np.unique(batch["electron_id"])) == 1
        return [len(batch["electron_id"]), energy]

    def direct(*, legs, energy_eV, **kwargs):
        return [len(legs) / 2, energy_eV]

    monkeypatch.setattr(study, "_plane_spectrum", direct)
    monkeypatch.setattr(study, "_propagating", joint)
    header, *records = study._sommerfeld()
    assert header["rows"] == [3, 5, 3, 8, 3, 5]
    assert header["seed"] == 11
    assert len(records) == 26
    for primary in range(7):
        subset = [r for r in records if r["primary"] == primary]
        assert len(subset) == {0: 2, 4: 9}.get(primary, 3)
        assert all(r["photons_per_eV"] == subset[0]["photons_per_eV"] for r in subset)
        assert subset[0]["photons_per_eV"][0][0] == (
            header["rows"][primary - 1] if primary else 0.5
        )
    json.dumps(records, allow_nan=False)


@pytest.mark.parametrize(
    ("primary", "energy", "expected_rows"),
    [(4, 1.5, 8), (4, 2.25, 8), (4, 3.0, 8), (5, 1.828125, 3), (5, 1.5, 3)],
)
def test_transported_planes_at_band_edges_and_spectral_extrema(primary, energy, expected_rows):
    medium, segments = study._silica_pass(0.001, 6, seed=11)
    rows, histories = study._slab_histories(segments, 6, 0.001)
    order, speeds, upstream = histories[primary - 1]
    assert len(order) == expected_rows and not upstream
    batch = {
        key: value[order]
        for key, value in segments.items()
        if getattr(value, "shape", ())[:1] == rows.electron_id.shape
    }
    joint = study._propagating(medium, energy, 128, 4, batch=batch)
    inputs = dict(
        index=np.sqrt(medium.response.epsilon(energy)),
        energy_eV=energy,
        legs=study._history_legs(rows, order, 2),
        vacuum_betas=speeds,
    )
    outgoing = study._plane_spectrum(**inputs)
    refined = study._plane_spectrum(
        **inputs, order=54, window=36, azimuths=160, shift=0.15, cutoff=4
    )
    # Reserve 0.01% for the direct integration. Compare the propagating
    # prediction against the study target only at these resolved points.
    assert np.all(refined > 0)
    if primary == 5:
        # Job 25642, both planes at the two extrema over all six paths.
        # Allow the same quadrature error as for the local refinement.
        pinned = {
            1.5: [0.000479927153288095, 0.0003258933549372842],
            1.828125: [0.0005744548285242562, 0.000409521782723701],
        }
        np.testing.assert_allclose(refined, pinned[energy], rtol=1e-4, atol=0)
    np.testing.assert_allclose(outgoing, refined, rtol=1e-4, atol=0)
    np.testing.assert_allclose(joint, refined, rtol=0.05, atol=0)


def test_sommerfeld_replay_checks_pairs_and_refinements(tmp_path, monkeypatch):
    def joint(medium, energy, nodes, padding, *, batch):
        return [1, 2]

    def direct(*, legs, propagating=False, **kwargs):
        value = 1 if propagating else len(legs)
        return [value, 2 * value]

    monkeypatch.setattr(study, "_plane_spectrum", direct)
    monkeypatch.setattr(study, "_propagating", joint)
    header, *records = study._sommerfeld()
    path = tmp_path / "sommerfeld.out"
    native = tmp_path / "native.out"
    straight = np.tile([1, 2], (33, 1))
    fft = dict(
        method="joint", nodes=128, cells=2, padding=4, photons_per_eV=[straight.tolist()] * 6
    )
    native.write_text(study._PLANE_SHA + "\n{}\n" + json.dumps(fft))

    def replay(rows, revision=study._SOMMERFELD_REVISION):
        path.write_text(revision + "\n" + "\n".join(map(json.dumps, [header, *rows])))
        samples = {
            (radius, cells, 1): straight[::step]
            for radius in study._RADII
            for cells, step in ((64, 2), (96, 2), (128, 1))
        }
        samples["fft", 256, 4] = straight
        return study._direct_report(path, native, samples, None)

    result = replay(records[::-1])
    assert len(result["straight_mesh"]) == 2
    assert result["straight_fft_over_outgoing"]["band_percent"] == [0, 0]
    ref = np.array(header["rows"])[:, None] * [3.0, 6.0]
    paired = result["fft_over_outgoing"]
    assert paired["reference_mean"] == pytest.approx(ref.mean(axis=0))
    np.testing.assert_allclose(paired["difference_sem"], ref.std(axis=0, ddof=1) / np.sqrt(6))
    # Ratio of means differs from mean of ratios for unequal primary yields.
    np.testing.assert_allclose(
        paired["mean_percent"], 100 * (np.array([1.5, 3]) / ref.mean(axis=0) - 1)
    )
    assert result["per_primary"][3]["band_percent"] == pytest.approx([-93.75] * 2)
    assert len(result["primary_4_refinement"]) == 6
    for row in result["primary_4_refinement"].values():
        np.testing.assert_allclose(row["band_percent"], 0)
    with pytest.raises(ValueError, match="revision"):
        replay(records, study._REVISION)
    with pytest.raises(ValueError, match="complete"):
        replay(records[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        replay([*records[:-1], records[0]])
    with pytest.raises(ValueError, match="control"):
        replay([dict(records[0], nodes=256), *records[1:]])
    # Alter the FFT with matching band integrals. Only the native replay catches this.
    changed = study._record(study._GRID, 2 * straight)
    with pytest.raises(ValueError, match="FFT changed"):
        replay([dict(records[0], **changed), *records[1:]])


def test_axial_mesh_comparison_separates_grid_bias_and_rim():
    # Quadratic spectra give different integrals with 17 and 33 points.
    # The film's 1/m² error has opposite signs on the two planes.
    energy = study._GRID
    film = np.column_stack((energy**2, 1 / energy))
    bias = np.array([32.0, -16.0])
    samples = {("fft", 256, 4): film * 1.05}
    fine = {}
    for radius, scale in [(None, 1.0), (2, 1.25), (4, 0.9)]:
        for cells in (64, 96, 128):
            stride = 1 if cells == 128 else 2
            samples[radius, cells, 1] = (scale * film + bias / cells**2)[::stride]
        # Off-grid energies must not enter the 33-sample reference comparison.
        values = np.full((65, 2), 1000.0)
        values[::2] = scale * film + bias / 160**2
        fine[radius, 160, 1] = values

    base = study._axial_mesh(samples, None, film)
    assert [r["cells_per_um"] for r in base] == [[64, 96], [96, 128]]
    levels = study._axial_mesh(samples, fine, film)
    assert levels[:2] == base
    assert [r["film_over_outgoing"]["energies"] for r in levels] == [17, 17, 17, 33]
    for row in levels:
        raw = row["film_over_outgoing"]["band_percent"]
        assert raw[0] > 0 > raw[1]
        np.testing.assert_allclose(
            row["extrapolated_film_over_outgoing"]["peak_percent"], 0, atol=1e-12
        )
        for radius, scale in [(2, 1.25), (4, 0.9)]:
            disk = row["extrapolated_disks"][radius]
            np.testing.assert_allclose(disk["disk_over_film"]["band_percent"], 100 * (scale - 1))
            np.testing.assert_allclose(
                disk["fft_over_disk"]["band_percent"], 100 * (1.05 / scale - 1)
            )
    # A positive finite-grid signal can extrapolate through zero.
    samples[2, 64, 1] *= 10
    with pytest.raises(ValueError, match="extrapolat"):
        study._axial_mesh(samples, fine, film)


def test_disk_replay_checks_passage_budget_and_controls(tmp_path, monkeypatch):
    def disk(e, n, legs, betas, **settings):
        assert np.isreal(n)
        return [e, 2 * e], [e, e / 2]

    monkeypatch.setattr(study, "_bent_disk", disk)
    paths = []
    for primary in range(7):
        path = tmp_path / f"bent{primary}.out"
        records = list(study._bent_study(primary))
        path.write_text(study._BENT_REVISION + "\n" + "\n".join(map(json.dumps, records)))
        paths.append(path)
    windows = np.tile(study._GRID[:, None] * [1, 2], (6, 1, 1))
    report = study._disk_report(paths, windows * 1.01, windows, {}, None)
    np.testing.assert_allclose(report["joint_over_disk"]["mean_percent"], 1)
    assert report["disk_over_film"]["mean_percent"] == [0, 0]
    passage = report["passages"][3]
    assert passage["disk_estimate_eV"] == pytest.approx(1.5 * 3.375)
    assert 0 < passage["film_bound_eV"] < 0.01 * passage["soft_loss_eV"]
    assert len(passage["controls"]) == 6
    with pytest.raises(ValueError, match="geometry"):
        study._disk_log(paths[5], 6)
    with pytest.raises(ValueError, match="complete"):
        study._disk_log(paths[4], 3)
    records[-1]["radiated_eV"][0] *= 2
    path.write_text(study._BENT_REVISION + "\n" + "\n".join(map(json.dumps, records)))
    with pytest.raises(ValueError, match="radiated energy"):
        study._disk_log(path, 6)


def test_largest_sampled_bent_disk_discrepancy():
    # Job 25644_5, far window at 1.875 eV. Reserve 0.1% for the
    # independent lower-cost truncation, then test the 5% study target.
    medium, segments = study._silica_pass(0.001, 6, seed=11)
    rows, histories = study._slab_histories(segments, 6, 0.001)
    order, speeds, upstream = histories[4]
    assert not upstream
    energy = 1.875
    batch = {
        key: value[order]
        for key, value in segments.items()
        if getattr(value, "shape", ())[:1] == rows.electron_id.shape
    }
    joint = study._propagating(medium, energy, 128, 4, batch=batch)
    windows, faces = study._bent_disk(
        energy,
        np.sqrt(medium.response.epsilon(energy)).real,
        study._history_legs(rows, order, 2),
        speeds,
        order=32,
        cut=4,
        mmax=3,
    )
    np.testing.assert_allclose(windows, [0.0005998333334541219, 0.0004294299432717408], rtol=0.001)
    np.testing.assert_allclose(faces, [0.003056470210150779, 0.00040215195533862186], rtol=0.001)
    np.testing.assert_allclose(joint, windows, rtol=0.05)


def test_constant_index_study_uses_one_response_for_both_fields(monkeypatch):
    def disk(e, n, legs, betas, **settings):
        assert n == 1.46 and settings["radius"] == 2
        return [e, 2 * e], [0.001, 0.002]

    def joint(medium, e, nodes, padding, *, batch):
        assert medium.absorption_basis == "assumed-lossless"
        assert medium.response.epsilon(e) == 1.46**2
        assert np.all(batch["electron_id"] == 3)
        return [e, 2 * e]

    monkeypatch.setattr(study, "_bent_disk", disk)
    monkeypatch.setattr(study, "_propagating", joint)
    header, fft, base, *controls = study._bent_study(4, constant=True)
    assert header["disk_bound_eV"] == 4.60
    assert header["medium_digest"] != next(study._bent_study(4))["medium_digest"]
    assert fft["photons_per_eV"] == base["photons_per_eV"]
    assert len(controls) == 6
    with pytest.raises(ValueError, match="transported"):
        next(study._bent_study(0, constant=True))


@pytest.mark.slow
def test_screened_constant_disk_against_bent_maxwell(record_property):
    # Primary 5 gave the largest spectral discrepancy in the dispersive
    # study. Keep its path and windows, change both fields to n=1.46.
    _, segments = study._silica_pass(0.001, 6, seed=11)
    rows, histories = study._slab_histories(segments, 6, 0.001)
    order, speeds, upstream = histories[4]
    assert not upstream
    batch = {
        key: value[order]
        for key, value in segments.items()
        if getattr(value, "shape", ())[:1] == rows.electron_id.shape
    }
    medium = study._constant_disk()
    ceiling = study._lossless_disk_bound_eV(batch, medium, thickness_mm=0.001, radius_mm=0.002)
    legs = study._history_legs(rows, order, 2)
    grid = np.linspace(1.5, 3, 5)
    disk, hemispheres = np.asarray(
        [study._bent_disk(e, 1.46, legs, speeds, order=32, cut=4, mmax=3, window=24) for e in grid]
    ).transpose(1, 0, 2)
    joint = np.array([study._propagating(medium, e, 128, 4, batch=batch) for e in grid])
    # Job 25654_5, b13cc0dc7a03. Pin the base solve at the largest
    # observed spectral discrepancy (1.875 eV). As for 25644_5, allow
    # 0.1% for lower mode order at the same transverse cutoff.
    assert grid[1] == 1.875
    np.testing.assert_allclose(disk[1], [0.000616799132832, 0.000440011025083], rtol=0.001)
    np.testing.assert_allclose(hemispheres[1], [0.003145311888, 0.00042113781346], rtol=0.001)
    assert np.all(hemispheres > 0) and np.all(disk > 0)
    estimate = np.trapezoid(hemispheres.sum(axis=1), grid)
    record_property("disk_estimate_eV", float(estimate))
    assert 0 < estimate < ceiling
    # The ceiling constrains energy only. Independently apply the 5%
    # study target to the signed window yields on each nested grid.
    for step in (2, 1):
        prediction, reference = (
            np.trapezoid(values[::step], grid[::step], axis=0) for values in (joint, disk)
        )
        record_property(
            f"error_{len(grid[::step])}_percent", study._percent(prediction, reference).tolist()
        )
        np.testing.assert_allclose(prediction, reference, rtol=0.05, atol=0)


@pytest.mark.parametrize("endpoint", [None, 1.45, 1.47])
def test_constant_replay_checks_response_bound_and_complete_pairs(monkeypatch, tmp_path, endpoint):
    revision = study._CONSTANT_REVISION if endpoint is None else study._ENDPOINT_REVISION

    # Reuse the same transport in all malformed-log cases. Only the
    # tampered records should vary across repeated validation attempts.
    seed, medium = study._constant_inputs(endpoint)
    capture = study._silica_pass(0.001, 6, seed=seed)
    monkeypatch.setattr(study, "_silica_pass", lambda *args, **kwargs: capture)

    def replay(paths):
        return study.constant_disk_report(paths, endpoint=endpoint)

    def disk(e, n, legs, betas, **settings):
        return [e, 2 * e], [0.001, 0.002]

    monkeypatch.setattr(study, "_bent_disk", disk)
    monkeypatch.setattr(study, "_propagating", lambda medium, e, *a, **kw: [1.01 * e, 1.98 * e])

    # Disk eV/eV are constant. Give the film the same total energy
    # only after including its guide, with different forward/backward shares.
    def faces(path, medium, grid, **kwargs):
        return [0.0015, 0.0005] / grid[:, None]

    def guided(path, *, energy_eV, **kwargs):
        return np.array([0.00025, 0.00075]) / energy_eV

    monkeypatch.setattr(study, "_joint_face_spectrum", faces)
    monkeypatch.setattr(study, "_guided_spectrum", guided)

    def write(path, rows):
        path.write_text(revision + "\n" + "\n".join(map(json.dumps, rows)))

    paths = []
    for primary in range(1, 7):
        path = tmp_path / f"constant{primary}.out"
        records = list(study._bent_study(primary, constant=True, endpoint=endpoint))
        write(path, records)
        paths.append(path)

    report = replay(paths)
    assert report["seed"] == seed and report["medium_digest"] == medium.digest
    np.testing.assert_allclose(report["joint_over_disk"]["mean_percent"], [1, -1])
    comparison = report["hemispheres"]
    assert comparison["columns"] == ["downstream", "upstream"]
    for count in (17, 33):
        faces_report = comparison[f"film_over_disk_{count}"]
        np.testing.assert_allclose(faces_report["photons"]["mean_percent"], [50, -75])
        np.testing.assert_allclose(faces_report["energy_eV"]["reference_mean"], [0.0015, 0.003])
        budget = comparison["budget_eV"][count]
        assert budget["guided_mean"] == pytest.approx(0.0015)
        assert budget["faces_over_disk"]["mean_percent"] == pytest.approx(-100 / 3)
        assert budget["faces_and_guided_over_disk"]["mean_percent"] == pytest.approx(0, abs=1e-12)
    assert report["passages"][3]["disk_estimate_eV"] == pytest.approx(0.0045)
    assert len(report["passages"][3]["controls"]) == 6
    with pytest.raises(ValueError, match="passage"):
        replay(paths[::-1])
    write(path, records[:-1])
    with pytest.raises(ValueError, match="complete"):
        replay(paths)
    # A correctly integrated spectrum can still contradict the analytic ceiling.
    excessive = dict(records[2], hemispheres_eV_per_eV=[[2, 2]] * 33, radiated_eV=[3, 3])
    write(path, [*records[:2], excessive, *records[3:]])
    with pytest.raises(ValueError, match="continuum ceiling"):
        replay(paths)
    if endpoint is not None:
        records[0]["track"]["v_hat"][-1][0] += 0.001
        write(path, records)
        with pytest.raises(ValueError, match="passage"):
            replay(paths)
        records[0] = next(study._bent_study(6, constant=True, endpoint=endpoint))
    for field in ("disk_bound_eV", "medium_digest"):
        write(path, [dict(records[0], **{field: None}), *records[1:]])
        with pytest.raises(ValueError, match="passage"):
            replay(paths)


@pytest.mark.parametrize(
    ("primary", "column", "disk_eV_per_eV", "expected_percent"),
    [(2, 0, 0.003005208262755064, -3.473986), (4, 1, 0.000440157497019578, -76.932480)],
)
def test_constant_disk_hemisphere_extrema(primary, column, disk_eV_per_eV, expected_percent):
    # Job 25654, b13cc0dc7a03, base disk solves at the largest sampled
    # discrepancy on each side. The film misses substantial backward light.
    _, segments = study._silica_pass(0.001, 6, seed=11)
    path = study._passage_rows(segments, segments["electron_id"] == primary - 1)
    grid = np.array([1.5, 1.828125, 3.0])
    density = study._joint_face_spectrum(
        path, study._constant_disk(), grid, thickness_mm=0.001, subdivisions=2, n_cos=32, n_phi=12
    )
    error = study._percent(grid[1] * density[1, column], disk_eV_per_eV)
    # 0.001 percentage point for angular quadrature and rounding of the pin.
    assert error == pytest.approx(expected_percent, abs=0.001)


def test_constant_disk_endpoint_paths_are_matched():
    for primary in range(1, 7):
        low, high = (
            next(study._bent_study(primary, constant=True, endpoint=n)) for n in (1.45, 1.47)
        )
        assert low["seed"] == high["seed"] == 29
        assert low["disk_bound_eV"] == high["disk_bound_eV"] == 4.60
        assert low["medium_digest"] != high["medium_digest"]
        assert low["n"] == [1.45] * 33
        assert high["n"] == [1.47] * 33
        assert low | {"n": high["n"], "medium_digest": high["medium_digest"]} == high
    with pytest.raises(ValueError, match="constant disk"):
        next(study._bent_study(1, endpoint=1.45))
    with pytest.raises(ValueError, match="index endpoint"):
        next(study._bent_study(1, constant=True, endpoint=1.46))


@pytest.mark.parametrize(
    ("index", "primary", "energy", "prediction", "reference"),
    [
        (1.45, 3, 1.5, 0.000318175458264, 0.000324504933881),
        (1.47, 1, 1.875, 0.000464439121412, 0.000475724800915),
    ],
)
def test_endpoint_window_extrema(index, primary, energy, prediction, reference):
    # Job 25660 tasks 3 and 7 at fdd31c44b844. Largest sampled relative
    # difference at each index, both on the 2 µm plane. Pin absolute
    # photons/eV too, so a common scaling error cannot preserve the ratio.
    seed, medium = study._constant_inputs(index)
    _, segments = study._silica_pass(0.001, 6, seed=seed)
    rows, histories = study._slab_histories(segments, 6, 0.001)
    order, betas, upstream = histories[primary - 1]
    assert not upstream
    path = study._passage_rows(segments, order)
    assert study._lossless_disk_bound_eV(path, medium, thickness_mm=0.001, radius_mm=0.002) == 4.60
    joint = study._propagating(medium, energy, 128, 4, batch=path)
    disk, _ = study._bent_disk(energy, index, study._history_legs(rows, order, 2), betas)
    # Same discretizations as the logged solves. Allow 1 ppm for platform
    # differences, well below the 0.1% numerical allowance of the 25654 pin.
    np.testing.assert_allclose([joint[1], disk[1]], [prediction, reference], rtol=1e-6, atol=0)
    np.testing.assert_allclose(joint, disk, rtol=0.05, atol=0)


def test_deflection_probe_samples_both_sides_of_threshold(monkeypatch):
    def joint(medium, energy, nodes, padding, *, batch):
        return [energy, 2 * energy]

    def disk(e, n, legs, betas, **settings):
        assert n == pytest.approx(1.46)
        assert settings["mmax"] in (8, 10)
        return [e, 2 * e], [1.0, 1.0]

    monkeypatch.setattr(study, "_propagating", joint)
    monkeypatch.setattr(study, "_bent_disk", disk)
    for task in (0, len(study._WIDE_PATHS) - 1):
        result = list(study._wide_passage(task))
        header, fft, base, refined = json.loads(json.dumps(result))
        assert header["kinetic_eV"] == (175000 if task == 0 else 230000)
        assert 0 < header["transverse"] <= 0.4
        assert 0 < header["radius_um"] <= 0.23
        assert header["electron_id"] == study._WIDE_PATHS[task][1]
        np.testing.assert_array_equal(
            study._verified_row(fft, study._GRID), study._verified_row(base, study._GRID)
        )
        assert len(study._verified_row(refined, study._GRID[::2])) == 17


@pytest.fixture
def wide_logs(tmp_path, monkeypatch):
    # Two different 256-electron transports. Reuse their rows for the
    # malformed-log cases, with no Maxwell solves in this regression.
    captures = {
        energy: study._silica_pass(0.001, 256, seed=29, energy_keV=energy) for energy in (175, 230)
    }
    monkeypatch.setattr(study, "_silica_pass", lambda *a, energy_keV, **kw: captures[energy_keV])

    def joint(medium, energy, nodes, padding, *, batch):
        primary = int(batch["electron_id"][0])
        sign = 1 if batch["E_start_keV"].max() == 175 else -1
        shift = sign * primary / 100 if primary < 6 else 0.25
        return [(1 + shift) * energy**2, (1 - shift) * energy**2]

    def disk(e, n, legs, betas, **settings):
        value = 1 if settings["order"] == 40 else 1.25
        return [value * e**2, value * e**2], [0.001 * e, 0.002 * e]

    # The hemispheres carry energy per eV. Dividing by photon energy
    # before integration makes the disk photon spectra constant.
    def faces(path, medium, grid, **settings):
        return np.tile([0.0009, 0.001], (len(grid), 1))

    monkeypatch.setattr(study, "_propagating", joint)
    monkeypatch.setattr(study, "_bent_disk", disk)
    monkeypatch.setattr(study, "_joint_face_spectrum", faces)

    paths = [tmp_path / f"wide-{task}" for task in range(28)]
    for task, path in enumerate(paths):
        _write_wide_log(path, study._wide_passage(task))
    return paths


def _write_wide_log(path, rows, revision=study._WIDE_REVISION):
    path.write_text(revision + "\n" + "\n".join(map(json.dumps, rows)))


def test_wide_replay_keeps_deflection_controls_out_of_sampling_errors(wide_logs):
    report = study.wide_disk_report(wide_logs[::-1])
    json.dumps(report, allow_nan=False)
    # Trapezoid bias for the quadratic is band width times step²/6.
    coarse, fine = (7.875 + 1.5 * (1.5 / intervals) ** 2 / 6 for intervals in (16, 32))
    for energy, sign in ((175, 1), (230, -1)):
        result = report["by_keV"][energy]
        sample = result["sample"]
        assert [p["electron_id"] for p in sample["passages"]] == list(range(6))
        assert len(result["stress"]) == 8
        assert sum(p["within_window_limits"] for p in result["stress"]) == (
            5 if energy == 175 else 6
        )
        paired = sample["photons"]
        assert paired["mean_percent"] == pytest.approx([2.5 * sign, -2.5 * sign])
        assert paired["difference_sem"] == pytest.approx([fine * 0.01 * np.sqrt(3.5 / 6)] * 2)
        for pulse in ("ramp", "triangle"):
            reading = sample["absorbed_J"][pulse]
            assert reading["mean_percent"] == pytest.approx(paired["mean_percent"])
            relative_sem = np.array(reading["difference_sem"]) / reading["reference_mean"]
            np.testing.assert_allclose(relative_sem, 0.01 * np.sqrt(3.5 / 6))
        assert sample["hemisphere_photons"]["reference_mean"] == pytest.approx([0.0015, 0.003])
        assert sample["hemisphere_photons"]["mean_percent"] == pytest.approx([-10, -50])
        control = result["stress"][0]
        assert control["disk_bound_eV"] == 4.60
        assert control["joint_over_disk"]["band_percent"] == pytest.approx([25, -25])
        assert control["joint_over_disk_17"]["band_percent"] == pytest.approx([25, -25])
        for method in ("joint", "disk"):
            shift = control["quadrature"][method]["photons_17_over_33_percent"]
            np.testing.assert_allclose(shift, 100 * (coarse / fine - 1))
        refined = control["controls"]["refined"]["window"]
        assert refined["band_percent"] == pytest.approx([-20, -20])


def test_wide_replay_verifies_paths_spectra_and_feedback(wide_logs):
    paths = wide_logs
    with pytest.raises(ValueError, match="complete"):
        study.wide_disk_report(paths[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        study.wide_disk_report([paths[1], *paths[1:]])

    header, fft, base, fine = list(study._wide_passage(0))
    path = paths[0]
    _write_wide_log(path, [header, fft, base, fine], study._BENT_REVISION)
    with pytest.raises(ValueError, match="revision"):
        study.wide_disk_report(paths)
    _write_wide_log(path, [header, fft, base])
    with pytest.raises(ValueError, match="complete"):
        study.wide_disk_report(paths)
    _write_wide_log(path, [header, fft, base, dict(fine, settings=base["settings"])])
    with pytest.raises(ValueError, match="control"):
        study.wide_disk_report(paths)
    _write_wide_log(path, [header, fft, dict(base, hemispheres_eV_per_eV=[[2, 2]] * 33), fine])
    with pytest.raises(ValueError, match="ceiling"):
        study.wide_disk_report(paths)
    _write_wide_log(path, [header, fft, base, dict(fine, hemispheres_eV_per_eV=[[1, 0]] * 17)])
    with pytest.raises(ValueError, match="hemisphere"):
        study.wide_disk_report(paths)
    header["track"]["r_mid"][0][2] += 1e-6
    _write_wide_log(path, [header, fft, base, fine])
    with pytest.raises(ValueError, match="passage"):
        study.wide_disk_report(paths)


@pytest.mark.parametrize(
    ("task", "prediction", "reference", "downstream"),
    [
        (
            9,
            [0.000199953073221265, 0.000129442603508423],
            [0.000201041633215869, 0.000133712917854301],
            0.000982868824510028,
        ),
        (
            21,
            [0.000579937624647864, 0.000403433715672912],
            [0.000584196222272527, 0.000412820488936720],
            0.00301530608927194,
        ),
    ],
)
def test_wide_window_extrema_against_finite_disk(task, prediction, reference, downstream):
    # Job 25672 at 13c279ea3799. Largest sampled window discrepancy at
    # each incident energy for transverse <= 0.30 and radius <= 0.20 µm.
    header, path, _, _, medium = study._wide_inputs(task)
    assert header["transverse"] <= 0.30 and header["radius_um"] <= 0.20
    energy = np.array([1.875])
    windows = [_joint_window_spectrum(path, medium, energy, distance_um=d)[0] for d in (1, 2)]
    # The full downstream estimate is for the film. Pin its normalization
    # in eV/eV without imposing the disk window accuracy target on it.
    face = _joint_downstream_spectrum(path, medium, energy)
    np.testing.assert_allclose(face * energy, downstream, rtol=1e-6, atol=0)
    # Allow one ppm for platform variation of the same film quadrature.
    np.testing.assert_allclose(windows, prediction, rtol=1e-6, atol=0)
    np.testing.assert_allclose(windows, reference, rtol=0.05, atol=0)


def test_production_passages_keep_all_preselected_seeds():
    assert study._PRODUCTION_PATHS == [(e, s) for e in (175, 230) for s in range(11, 15)]


def test_production_pulse_converts_charge_and_integrates_the_ramp_once():
    # A flat spectrum has integral 1.5, energy integral 3.375 and
    # absorbed energy integral 1.78125 under the 25% to 75% ramp.
    # The quadratic integrand adds trapezoid bias width * step² / 18.
    grid = np.linspace(1.5, 3, 33)
    scales = np.array([1.0, 2.0])
    values = study._production_integrals(grid, np.tile(scales, (33, 1)))
    expected = (1.78125 + 1.5 * (1.5 / 32) ** 2 / 18) * scales
    np.testing.assert_allclose(values["photons"], 1.5 * scales)
    np.testing.assert_allclose(
        values["incident_photons_per_pulse"], 1.5e-12 / 1.602176634e-19 * scales
    )
    np.testing.assert_allclose(values["incident_joule_per_pulse"], 3.375e-12 * scales)
    np.testing.assert_allclose(values["absorbed_joule_per_pulse"], 1e-12 * expected)
    np.testing.assert_allclose(values["expected_voltage_v"], 1e-4 * expected)


def test_production_gate_refuses_bad_pulse_or_either_window_but_reports_film_bias():
    windows = np.ones((33, 2))
    readings = study._production_integrals(study._GRID, windows)
    scores = [
        dict(
            collected=windows[:, i],
            optical_joint=np.full(33, 2.0),
            optical_detected={k: v[i] for k, v in readings.items() if k != "photons"},
        )
        for i in range(2)
    ]
    faces = study._GRID[:, None] * np.ones((1, 2)) * 4
    report = study._production_comparison(scores, windows, windows[::2], faces)
    assert report["joint_downstream_over_disk_percent"] == pytest.approx(-50)
    for scale in ([0.94, 1], [1, 1.06]):
        with pytest.raises(ValueError, match="exceeds 5%"):
            study._production_comparison(scores, windows / scale, windows[::2], faces)
    scores[1]["optical_detected"]["expected_voltage_v"] *= 2
    with pytest.raises(ValueError, match="pulse mismatch"):
        study._production_comparison(scores, windows, windows[::2], faces)


@pytest.mark.slow
@pytest.mark.parametrize("task", [0, 4])
def test_production_replay_checks_both_windows_without_a_maxwell_sweep(monkeypatch, task):
    # Run the actual ELSEPA recipe and both public scoring paths.
    # Replace only the independent, remote-only disk solves.
    records = study._production_passage(task)
    header = next(records)
    assert header["seed"] == 11 and header["elastic_model"] == "elsepa"
    assert len(set(header["source_identity"])) == 2
    scores = header["scores"]
    assert len(scores) == 2
    internal = np.array(scores[0]["cherenkov_internal"])
    if task == 0:
        assert np.all(internal == 0)
    else:
        assert np.all(internal > 0)
    windows = np.column_stack([s["collected"] for s in scores])

    def disk(e, n, legs, betas, **settings):
        assert n == 1.46 and len(legs) == 2 * len(header["track"]["L_ang"])
        index = np.searchsorted(study._GRID, e)
        factor = 1 if settings["order"] == 40 else 1.01
        return factor * windows[index] / [1.01, 0.98], [0.001 * e, 0.001 * e]

    monkeypatch.setattr(study, "_bent_disk", disk)
    base, fine, report = list(records)
    json.dumps([header, base, fine, report], allow_nan=False)
    assert [len(r["energy_eV"]) for r in (base, fine)] == [33, 17]
    for key in ("photons", "absorbed_joule_per_pulse", "expected_voltage_v"):
        assert report["production_over_disk_percent"][key] == pytest.approx([1, -2])
        assert report["disk_over_refined_percent"][key] == pytest.approx([-100 / 101] * 2)
    assert report["disk_bound_eV"] == 4.60
