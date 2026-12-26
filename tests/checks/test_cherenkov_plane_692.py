"""Native finite-plane study bookkeeping and paired field regression."""

import json

import numpy as np
import pytest

from checks import cherenkov_joint_692 as study


def test_plane_statistics_preserve_primary_and_plane_axes():
    grid = np.array([1.5, 2.0, 3.0])
    # A zero-yield history remains in both denominators. The second
    # contributes 3 and 6 photons, with opposite linear spectral slopes.
    spectra = np.array([[[0, 0]] * 3, [[0.5, 5.5], [1.5, 4.5], [3.5, 2.5]]])
    result = study._plane_summary(spectra, grid)
    assert result["photons"] == [[0, 0], [3, 6]]
    assert result["mean"] == [1.5, 3]
    np.testing.assert_allclose(result["sem"], [1.5, 3])
    with pytest.raises(ValueError, match="multiple histories"):
        study._plane_summary(spectra[1:], grid)
    with pytest.raises(ValueError, match="resolved"):
        study._plane_summary(spectra * 0, grid)


def test_rectangle_requires_full_sampling_window():
    def uniform(nx, ny):
        return np.ones((len(nx), 2))

    with pytest.raises(ValueError, match="outside sampled plane"):
        study._rectangle_photons(uniform, 2.0, 0.001, 16, (-1, 1, -1, 1))


def test_paired_spectra_keep_every_primary(monkeypatch, capsys):
    from pyrite.materials.optical_media import fused_silica_cherenkov_medium
    from pyrite.montecarlo.transport.events import EVENT_EXIT_BOTTOM
    from tests.montecarlo.spectrum.test_cherenkov_tracks import _rows

    def straight(depth, count, *, seed):
        assert (depth, count, seed) == (0.001, 6, 11)
        energies = np.linspace(180, 230, count)
        return fused_silica_cherenkov_medium((1.5, 3)), _rows(
            energies,
            energies - 1,
            depth * 1e7,
            event_kind=np.full(count, EVENT_EXIT_BOTTOM),
            t_start_ang=np.zeros(count),
        )

    monkeypatch.setattr(study, "_silica_pass", straight)
    monkeypatch.setattr(study, "_PLANE_CONTROLS", (("joint", 24, 2, 2), ("reciprocal", 24, 2, 2)))
    study._plane()
    header, joint, reference = map(json.loads, capsys.readouterr().out.splitlines())
    assert header["rows"] == [1] * 6
    assert set(joint["bands"]) == {"9", "17", "33"}
    spectra = np.asarray(joint["photons_per_eV"])
    assert spectra.shape == (6, 33, 2)
    assert np.all(np.ptp(spectra, axis=0) > 0)
    # Same waves and mesh, different evaluation of phase and current.
    np.testing.assert_allclose(spectra, reference["photons_per_eV"], rtol=1e-8, atol=0)


def _native_records():
    grid = np.linspace(1.5, 3, 33)
    header = dict(
        seed=11,
        thickness_mm=0.001,
        distances_mm=[0.001, 0.002],
        bounds_mm=[0.00025, 0.00225, -0.002, 0.002],
        energy_eV=grid.tolist(),
        rows=[3, 5, 3, 8, 3, 5],
        exit_upstream=[False] * 6,
    )
    # Constant density on each plane with one zero-yield primary.
    levels = np.arange(6)[:, None] * np.array([1, 2])
    spectra = np.broadcast_to(levels[:, None, :], (6, 33, 2))
    records = [header]
    for method, nodes, cells, padding in study._PLANE_CONTROLS:
        records.append(
            dict(
                method=method,
                nodes=nodes,
                cells=cells,
                padding=padding,
                photons_per_eV=spectra.tolist(),
                bands={
                    len(grid[::k]): study._plane_summary(spectra[:, ::k], grid[::k])
                    for k in (4, 2, 1)
                },
            )
        )

    return records


def test_path_sensitivity_matches_padding_and_retains_zero_primary(tmp_path):
    from checks import cherenkov_readout_692 as replay
    from checks.cherenkov_rectangle_692 import _path_sensitivity

    path = tmp_path / "native.out"
    path.write_text(replay._PLANE_SHA + "\n" + "\n".join(map(json.dumps, _native_records())))
    straight = {("fft", 128, pad): np.tile([pad, 2 * pad], (33, 1)) for pad in (2, 4)}
    report = _path_sensitivity(straight, path)
    assert report["revision"] == replay._PLANE_SHA
    assert [r["fft_padding"] for r in report["controls"]] == [2, 4]
    for row in report["controls"]:
        delta = 100 * (np.arange(6) / row["fft_padding"] - 1)
        expected = np.column_stack([delta, delta])
        np.testing.assert_allclose(row["per_primary_percent"], expected)
        np.testing.assert_allclose(row["mean_percent"], delta.mean())
        np.testing.assert_allclose(row["sem_pp"], delta.std(ddof=1) / np.sqrt(6))
        for name in ("ramp", "triangle"):
            np.testing.assert_allclose(row["absorbed_percent"][name], expected, atol=1e-12)


def test_native_detector_replay_requires_matching_controls(tmp_path):
    from checks import cherenkov_readout_692 as replay

    records = _native_records()
    header = records[0]
    levels = np.arange(6)[:, None] * np.array([1, 2])

    def read(rows):
        path = tmp_path / "plane.out"
        path.write_text(replay._PLANE_SHA + "\n" + "\n".join(map(json.dumps, rows)))
        return replay.plane_report(path)["controls"]

    result = read(records)
    assert len(result) == 18
    for row in result:
        # Symmetric triangle of area 0.375 eV at 2.25 eV on every grid.
        joules = levels * 0.375 * 2.25 * 1.602176634e-19
        pulse = row["detector"]["triangle"]
        np.testing.assert_allclose(pulse["absorbed_J"], joules, rtol=1e-14, atol=0)
        np.testing.assert_allclose(pulse["expected_V"], joules * 1e12, rtol=1e-14, atol=0)
        assert pulse["response_sha256"] != row["detector"]["ramp"]["response_sha256"]
    with pytest.raises(ValueError, match="complete"):
        read(records[:-1])
    with pytest.raises(ValueError, match="control"):
        read([*records[:-1], records[1]])
    with pytest.raises(ValueError, match="geometry"):
        read([dict(header, seed=29), *records[1:]])
    # Exchanging histories preserves both sample means and standard errors.
    # Even a self-consistent control must match the paired spectra.
    from copy import deepcopy

    swapped = deepcopy(records)
    swapped[-1]["photons_per_eV"].reverse()
    for band in swapped[-1]["bands"].values():
        band["photons"].reverse()
    with pytest.raises(ValueError, match="common mesh"):
        read(swapped)
    records[-1]["photons_per_eV"][1][1][0] = 2
    with pytest.raises(ValueError, match="integral"):
        read(records)
    records[-1]["photons_per_eV"][1][1][0] = -1
    with pytest.raises(ValueError, match="spectra"):
        read(records)
