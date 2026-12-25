"""Regressions for the layered frozen-phonon oracle's geometry and observable."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from pyrite.materials.channeling import planar_profile
from pyrite.montecarlo.channeling import longitudinal_kinematics
from pyrite.montecarlo.channeling.bloch import _hamiltonian


@pytest.fixture(scope="module")
def oracle():
    path = Path(__file__).parents[3] / "checks" / "abtem_channeling_oracle.py"
    spec = importlib.util.spec_from_file_location("channeling_oracle", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mos2_high_index_beam_has_right_handed_orthogonal_cell(oracle):
    profile = planar_profile("mos2", (0, 0, 1), 295.0)
    beam = np.array([1, 13, 0])
    rows, lattice = oracle.orthogonal_rows(profile, beam)
    # The old fixed +/-24 search missed this shortest y row.
    np.testing.assert_array_equal(rows, [[0, 0, -1], [-25, -11, 0], [1, 13, 0]])
    cart = rows @ lattice
    np.testing.assert_allclose(cart @ cart.T, np.diag(np.sum(cart**2, axis=1)), atol=1e-10)
    assert np.linalg.det(cart) > 0


def test_mos2_grouped_entry_survives_basis_change_and_band_cut(oracle):
    profile = planar_profile("mos2", (0, 0, 1), 295.0)
    gamma, _ = longitudinal_kinematics(16.92e6)
    grouped = []
    for order in (48, 64):
        energies, vectors = np.linalg.eigh(
            _hamiltonian(profile, gamma, 0.0, np.arange(-order, order + 1))
        )
        # Requesting four states must include the partner of state 3.
        groups = oracle.degenerate_groups(energies, 4, 1e-3)
        assert [g.tolist() for g in groups] == [[0], [1], [2], [3, 4]]
        entry = np.abs(vectors[order]) ** 2
        grouped.append([entry[g].sum() for g in groups])
    # Individual mirror-well eigenvectors can swap as H changes; summed
    # occupation of the nearly degenerate pair is the measurable quantity.
    np.testing.assert_allclose(grouped[0], grouped[1], atol=1e-7, rtol=0)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"config_indices": [0]}, "indices"),
        ({"config_indices": [1.0]}, "configuration index"),
        ({"populations": np.empty((1, 2, 0))}, "band groups"),
        ({"revision": "other"}, "PYRITE_SOURCE_REVISION"),
        ({"depth_ang": [0, 250]}, "depth grid"),
        ({"populations": np.full((1, 2, 4), np.nan)}, "finite"),
        ({}, None),
    ],
)
def test_strict_comparison_inputs(oracle, tmp_path, monkeypatch, change, message):
    import json

    monkeypatch.setenv("PYRITE_SOURCE_REVISION", "abc123")
    cfg = {}
    monkeypatch.setattr(oracle, "run", lambda args: cfg.update(oracle._config(args)))
    oracle.main(
        [
            "run",
            "--thickness",
            "50",
            "--exit-every",
            "50",
            "--cells",
            "2",
            "--orders",
            "4",
            "--out",
            "unused",
        ]
    )
    paths = [tmp_path / f"{i}.npz" for i in range(2)]
    for i, path in enumerate(paths):
        data = dict(
            config=json.dumps(cfg),
            revision="abc123",
            config_indices=[i],
            populations=np.zeros((1, 2, 9)),
            depth_ang=[0, 50],
        )
        if i or message == "band groups":
            data.update(change)
        np.savez(path, **data)
    report = tmp_path / "report.json"
    command = [
        "compare",
        str(paths[1]),
        str(paths[0]),
        "--require-configs",
        "2",
        "--bands",
        "1",
        "--out",
        str(report),
    ]
    if message is None:
        assert oracle.main(command) == 0
        assert json.loads(report.read_text())["config_indices"] == [1, 0]
        return
    with pytest.raises(SystemExit, match=message):
        oracle.main(command)
    assert not report.exists()
