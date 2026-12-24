"""Replay checks on synthetic constant spectra, without a Maxwell solve."""

import json

import numpy as np
import pytest

from checks import cherenkov_readout_692 as study


def _log(path, rows, revision=study._SHA):
    path.write_text(revision + "\n" + "".join(json.dumps(r) + "\n" for r in rows))
    return path


def _sample(cells, padding, energy):
    return dict(
        cells_per_L=cells,
        padding_L=padding,
        energy_eV=energy,
        by_abs_m_photons_per_eV=[[1, 2]] + [[0, 0]] * 6,
        by_abs_m_eV_per_eV=[[1, 2, 3, 6]] + [[0] * 4] * 6,
    )


def _base():
    yield study._GEOMETRY
    for nodes in (1024, 2048):
        yield dict(
            propagating_nodes=nodes,
            energy_eV=study._GRID.tolist(),
            photons_per_eV=[[1, 3]] * 17,
            photons=[1, 3],
        )
    for cells, pad, stride in ((32, 1, 1), (32, 2, 2), (64, 1, 1), (96, 1, 2)):
        energies = study._GRID[::stride]
        for e in energies:
            yield _sample(cells, pad, e)
        yield dict(
            cells_per_L=cells,
            padding_L=pad,
            energies=len(energies),
            photons=[1, 2],
            integrated_eV=[1, 2, 3, 6],
            radiated_eV=6,
        )


def test_paired_readings_and_refinement(tmp_path):
    base = _log(tmp_path / "base", _base())
    fine = [_sample(96, 1, e) for e in study._GRID[1::2]]
    fine.extend(_sample(112, 1, e) for e in study._GRID[::2])
    rows = list(study.report(base, _log(tmp_path / "fine", fine)))
    assert len(rows) == 8
    assert [(r["cells_per_L"], r["energies"]) for r in rows[-3:]] == [(96, 9), (96, 17), (112, 9)]
    for r in rows:
        assert r["radiated_eV"] == 6  # work and detector terms never added
        assert r["disk_photons"] == [1, 2]
        # Unit triangular absorptance has area 0.125 eV about 2 eV.
        expected = 1.602176634e-19 * 0.25 * np.array([1, 2])
        pulse = r["disk"]["triangle"]
        np.testing.assert_allclose(pulse["absorbed_J"], expected, rtol=1e-14, atol=0)
        np.testing.assert_allclose(pulse["expected_V"], expected * 1e12, rtol=1e-14, atol=0)
        assert pulse["response_sha256"] != r["disk"]["ramp"]["response_sha256"]
        for errors in r["absorbed_error_percent"].values():
            np.testing.assert_allclose(errors, [0, 50], atol=1e-12)
    with pytest.raises(ValueError, match="incomplete"):
        list(study.report(base, _log(tmp_path / "partial", fine[:-1])))


def test_interleaved_112_requires_exact_complement(tmp_path):
    base = _log(tmp_path / "base", _base())
    even = [_sample(112, 1, e) for e in study._GRID[::2]]
    fine = _log(tmp_path / "fine", [_sample(96, 1, e) for e in study._GRID[1::2]] + even)
    odd = [_sample(112, 1, e) for e in study._GRID[1::2]]
    for row in odd:
        row["by_abs_m_photons_per_eV"][0] = [3, 6]
    extra = _log(tmp_path / "extra", reversed(odd))
    original = list(study.report(base, fine))
    combined = list(study.report(base, fine, extra))
    assert combined[:-1] == original
    last = combined[-1]
    assert (last["cells_per_L"], last["energies"]) == (112, 17)
    # Odd nodes carry half the trapezoid weight and three times the yield.
    assert last["disk_photons"] == [2, 4]
    assert last["radiated_eV"] == 6
    with pytest.raises(ValueError, match="25302"):
        list(study.report(base, interleaved=extra))
    with pytest.raises(ValueError, match="incomplete"):
        list(study.report(base, fine, _log(extra, odd[:-1])))
    for wrong in (even[0], odd[0]):
        with pytest.raises(ValueError, match="unexpected or duplicate"):
            list(study.report(base, fine, _log(extra, [*odd[:-1], wrong])))


def test_inconsistent_evidence_refused(tmp_path):
    path = tmp_path / "base"
    rows = list(_base())
    assert len(list(study.report(_log(path, rows)))) == 6
    path.write_text(path.read_text().replace(study._SHA, "other"))
    with pytest.raises(ValueError, match="revision"):
        list(study.report(path))
    rows[-1]["radiated_eV"] = 12
    with pytest.raises(ValueError, match="integral"):
        list(study.report(_log(path, rows)))
    rows[3]["by_abs_m_eV_per_eV"][0][-1] = 5
    with pytest.raises(ValueError, match="work"):
        list(study.report(_log(path, rows)))
    rows[3] = rows[4]
    with pytest.raises(ValueError, match="duplicate"):
        list(study.report(_log(path, rows)))


def test_joint_readout_matches_pinned_aperture_study():
    from tests.montecarlo.spectrum.test_cherenkov_offset_disk import _translated_joint

    # Job 25285, 2048-node propagating film. Independent energy-weighted
    # trapezoids in J per crossing (cherenkov-offset-disk, synthetic detector).
    # Allow the same 0.01% numerical tolerance as the 512-node band edges.
    # This checks the film readout alone, not the 5% finite-geometry target.
    grid = np.linspace(1.5, 2.5, 9)
    spectra = np.array([_translated_joint(0.25, 512, energy_eV=e) for e in grid])
    result = study._readout(grid, spectra)
    for name, expected in (
        ("ramp", [2.57548173e-22, 1.38483997e-22]),
        ("triangle", [5.72837568e-23, 3.01660984e-23]),
    ):
        np.testing.assert_allclose(result[name]["absorbed_J"], expected, rtol=1e-4, atol=0)


@pytest.mark.parametrize(
    "expected_radius,revision,ratio",
    [
        (2, study._HALF_SHA, None),
        (3, study._WIDE_SHA, None),
        (3, study._THRESHOLD_SHA, 0.98),
        (3, study._THRESHOLD_SHA, 1.0),
        (3, study._THRESHOLD_SHA, 1.02),
    ],
)
def test_half_offset_study_isolated_and_signed_peaks(
    tmp_path, monkeypatch, capsys, expected_radius, revision, ratio
):
    import sys

    from checks import cherenkov_joint_692 as driver
    from tests.montecarlo.spectrum import test_cherenkov_disk_energy as energy
    from tests.montecarlo.spectrum import test_cherenkov_offset_disk as aperture

    expected_beta = 0.8 if ratio is None else ratio / 1.46

    def film(offset, nodes, *, energy_eV, beta):
        assert beta == expected_beta
        assert offset == 0.5
        return np.array([0.9 if energy_eV == 1.9375 else 1, 1.2 if energy_eV == 2.125 else 1])

    def disk(cells, max_mode, *, energy_eV, offset, padding, radius, beta):
        assert beta == expected_beta
        assert radius == expected_radius
        assert offset == 0.5 and max_mode == 10
        flux = np.zeros((11, 2))
        flux[0] = [0.875, 1]
        flux[10] = [0.125, 0]
        return flux, np.zeros((11, 4))

    monkeypatch.setattr(aperture, "_translated_joint", film)
    monkeypatch.setattr(energy, "_paired_disk_modes", disk)
    flag = "--wide-offset-disk" if expected_radius == 3 else "--half-offset-disk"
    flags = [flag] if ratio is None else ["--offset-threshold", str(ratio)]
    monkeypatch.setattr(sys, "argv", ["study", *flags])
    driver.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    base = _log(tmp_path / "half", rows, revision)
    reports = list(study.report(base, half_offset=True, radius=expected_radius, ratio=ratio))
    assert reports[-1]["beta"] == expected_beta
    if ratio is not None:
        other = 1.0 if ratio == 0.98 else 0.98
        with pytest.raises(ValueError, match="geometry"):
            list(study.report(base, half_offset=True, radius=3, ratio=other))
    assert reports[-1]["radius_L"] == expected_radius
    assert reports[-1]["revision"] == revision
    with pytest.raises(ValueError, match="revision"):
        list(study.report(base, half_offset=True, radius=5 - expected_radius))
    assert [(r["cells_per_L"], r["padding_L"], r["energies"]) for r in reports] == [
        (32, 1, 9),
        (32, 2, 9),
        (64, 1, 9),
        (64, 1, 17),
        (96, 1, 9),
        (96, 1, 17),
    ]
    assert reports[-1]["max_abs_m"] == 10
    assert reports[-1]["max_truncation_change_percent"] == [12.5, 0]
    assert reports[-1]["peak_energy_eV"] == [1.9375, 2.125]
    np.testing.assert_allclose(reports[-1]["peak_error_percent"], [-10, 20])
    with pytest.raises(ValueError, match="revision"):
        list(study.report(base))
    with pytest.raises(ValueError, match="single log"):
        list(study.report(base, base, half_offset=True))
    if ratio == 1.0:
        header = rows[0].copy()
        del header["energy_columns"]
        fine = [
            dict(r, cells_per_L=112)
            for r in rows
            if r.get("cells_per_L") == 96 and "energy_eV" in r
        ]
        path = tmp_path / "112"

        def replay(samples):
            supplement = _log(path, [header, *samples], revision)
            return list(study.report(base, supplement, half_offset=True, radius=3, ratio=1.0))

        refined = replay(fine)
        assert refined[:-2] == reports
        assert refined[-2:] == [dict(r, cells_per_L=112) for r in reports[-2:]]
        with pytest.raises(ValueError, match="incomplete"):
            replay(fine[:-1])
        with pytest.raises(ValueError, match="duplicate"):
            replay([*fine, fine[0]])
        header["beta"] = 0.98 / 1.46
        with pytest.raises(ValueError, match="geometry"):
            replay(fine)
    elif ratio is not None:
        with pytest.raises(ValueError, match="single log"):
            list(study.report(base, base, half_offset=True, radius=3, ratio=ratio))
    rows[0]["radius_L"] = 5 - expected_radius
    with pytest.raises(ValueError, match="geometry"):
        list(
            study.report(
                _log(base, rows, revision), half_offset=True, radius=expected_radius, ratio=ratio
            )
        )


def test_matched_film_energy_is_an_alternative_total(tmp_path, monkeypatch):
    from checks import cherenkov_joint_692 as driver

    calls = []

    def reference(grid, n_cos, *, beta):
        calls.append((len(grid), n_cos, beta))
        np.testing.assert_array_equal(grid, np.linspace(1.5, 2.5, len(grid)))
        return dict(downstream_eV=2, upstream_eV=1, guided_te_eV=0, guided_tm_eV=1)

    monkeypatch.setattr(driver, "_film_energy", reference)
    rows = list(study.report(_log(tmp_path / "base", _base()), film_energy=True))
    assert sorted(calls) == [(9, 128, 0.8), (17, 128, 0.8)]
    for row in rows:
        assert row["radiated_eV"] == 6
        assert row["film_energy"]["total_eV"] == 4
        assert row["film_energy"]["error_percent"] == pytest.approx(-100 / 3)


def test_threshold_film_energy_matches_displaced_disk():
    from checks.cherenkov_joint_692 import _film_energy

    # Job 25552_1, 96 cells/L, m through 10. Compare the full closed
    # surface against the film, allowing the 64/96 mesh change (0.59%)
    # plus the observed 9/17 grid changes, rounded up to 0.7%.
    components = _film_energy(np.linspace(1.5, 2.5, 17), 128, beta=1 / 1.46)
    assert components["guided_te_eV"] == 0
    assert sum(components.values()) == pytest.approx(0.00102297123592, rel=0.007, abs=0)
