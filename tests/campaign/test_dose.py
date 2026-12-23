"""Analytic dose and live trajectory checks. Validation: electron-local-dose"""

import numpy as np
import pytest

from pyrite import Physics
from pyrite.beams import Beam, PointBunch, Spot
from pyrite.campaign.trajectory_product import segment_fingerprint
from pyrite.config import FixedSampling, Numerics
from pyrite.geometry import Footprint, Slab
from pyrite.montecarlo import shell_configuration
from pyrite.montecarlo.transport.events import SegmentEvent
from pyrite.montecarlo.transport.secondaries import secondary_energy_balance
from pyrite.transport import Trajectories, score_dose, simulate_trajectories


def _score(t, *, x=(-1, 1), z=(0, 2, 4, 6)):
    return score_dose(t, x_ang=x, y_ang=(-1, 1), z_ang=z)


def _track(*, miss=0, reverse=False):
    # Carbon number density chosen to give 1 g/cm³. 4 keV along the
    # chord and 2 keV residual. No sampled track for each missed primary.
    n = 1 + miss
    case = dict(
        Ne=n,
        energy_model="midpoint",
        seed=5,
        composition=[("C", 0.602214076 / 12.011)],
        thickness_ang=4.0,
        crystal_width_mm=None,
        crystal_height_mm=None,
        abs_layers=None,
    )
    rows = dict(
        Ne=n,
        initial_E_keV=np.full(n, 6.0),
        n_step_limited=0,
        n_missed=miss,
        electron_id=[0],
        flight_id=[0],
        substep_id=[0],
        layer=[0],
        t_start_ang=[0.0],
        t_end_ang=[8.0],
        event_kind=[SegmentEvent.CUTOFF],
        E_start_keV=[6.0],
        E_end_keV=[2.0],
        r_mid=[[0.0, 0.0, 2.0]],
        v_hat=[[0.0, 0.0, -1.0 if reverse else 1.0]],
        L_ang=[4.0],
    )
    return Trajectories(
        None,
        None,
        None,
        case,
        {"segs": {k: np.asarray(v) if isinstance(v, list) else v for k, v in rows.items()}},
    )


def test_chord_cutoff_dose_and_missed_primary():
    result = _score(_track(miss=1))
    np.testing.assert_allclose(result.depth_keV, [1, 2, 0])
    np.testing.assert_allclose(result.stderr_keV.ravel(), [1, 2, 0])
    np.testing.assert_allclose(result.mass_kg.ravel(), [8e-27, 8e-27, 0], atol=0)
    np.testing.assert_allclose(result.dose_Gy.ravel(), [2.0027207925e10, 4.005441585e10, np.nan])
    np.testing.assert_allclose(result.scaled_dose(3.204353268e-19), 2 * result.dose_Gy)
    assert result.totals_keV["missed"] == 6
    assert result.layer_keV.tolist() == [3]
    assert result.ledger["residual"].tolist() == [0, 0]


def test_reversed_and_partial_chords():
    t = _track(reverse=True)
    np.testing.assert_allclose(_score(t).depth_keV, [4, 2, 0])
    result = _score(t, z=[1, 2, 3])
    np.testing.assert_allclose(result.depth_keV, [1, 1])
    assert result.totals_keV["outside"] == 4
    assert np.isnan(result.stderr_keV).all()


def test_clipped_footprint_and_layer_mass():
    t = _track()
    comp = t.case["composition"]
    t.case.update(crystal_width_mm=1e-7, abs_layers=[(0, 4, comp), (4, 5, [("C", 2 * comp[0][1])])])
    result = _score(t, z=[0, 3, 6])
    np.testing.assert_allclose(result.mass_kg.ravel(), [6e-27, 6e-27], atol=0)
    np.testing.assert_allclose(result.layer_keV, [6, 0])


def test_diagonal_corner_tangent_to_y_face():
    t = _track()
    t.segments.update(
        v_hat=np.array([[1.0, 0.0, 1.0]]) / np.sqrt(2), L_ang=np.array([4 * np.sqrt(2)])
    )
    result = score_dose(t, x_ang=[-2, 0, 2], y_ang=[-1, 0, 1], z_ang=[0, 2, 4])
    np.testing.assert_allclose(result.energy_keV[:, 1, :], [[2, 0], [0, 4]])
    assert not result.energy_keV[:, 0, :].any()


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (dict(energy_model="frozen"), "midpoint"),
        (dict(radiative_model="bremslib-soft-hard"), "uncoupled"),
        (dict(inelastic_model="shell-soft-hard"), "secondaries"),
        (dict(groove_spacing_ang=50.0), "planar"),
    ],
)
def test_unsupported_transport(change, match):
    t = _track()
    t.case.update(change)
    with pytest.raises(ValueError, match=match):
        _score(t)


def test_invalid_grid_or_history():
    t = _track()
    with pytest.raises(ValueError, match="edges"):
        _score(t, x=[0, 0])
    t.segments["initial_E_keV"][0] += 1
    with pytest.raises(ValueError, match="ledger"):
        _score(t)
    del t.segments["flight_id"]
    with pytest.raises(ValueError, match="flight_id"):
        _score(t)


def test_live_cascade(tmp_path):
    if not shell_configuration._default_path().is_file():
        pytest.skip("pinned SBETHE reference data unavailable")
    t = simulate_trajectories(
        Beam(30.0, transverse=Spot(), longitudinal=PointBunch()),
        Slab("silicon", 20000.0, tilt_deg=30, footprint=Footprint(5.0, 5.0)),
        numerics=Numerics(sampling=FixedSampling(cxr_histories=8, brem_histories=4), seed=3),
        physics=Physics(
            radiative_model="uncoupled",
            inelastic_model="shell-soft-hard",
            secondary_threshold_eV=1001.0,
            straggling=False,
        ),
    )
    assert t.segments["secondaries"]["n_generations"] > 1
    before = segment_fingerprint(t.segments)
    result = score_dose(t, x_ang=[-25e6, 25e6], y_ang=[-25e6, 25e6], z_ang=[0, 20000])
    assert before == segment_fingerprint(t.segments)
    from pyrite.storage import load_trajectories, save_trajectories

    path = save_trajectories(t, tmp_path / "shell.h5")
    streamed = score_dose(
        load_trajectories(path, stream=True),
        x_ang=[-25e6, 25e6],
        y_ang=[-25e6, 25e6],
        z_ang=[0, 20000],
        max_rows=1,
    )
    for key, values in result.ledger.items():
        np.testing.assert_allclose(streamed.ledger[key], values, atol=1e-12)
    np.testing.assert_allclose(streamed.stderr_keV, result.stderr_keV)
    balance = secondary_energy_balance(t.segments, per_history=True)
    np.testing.assert_allclose(result.ledger["inside"], balance["deposited_keV"])
    assert result.totals_keV["binding_reserved"] > 0
    assert result.totals_keV["subthreshold"] > 0
    assert result.totals_keV["escaped"] > 0
    assert result.stderr_keV.item() == pytest.approx(
        np.std(balance["deposited_keV"], ddof=1) / np.sqrt(8)
    )


def test_npz_has_history_and_identity(tmp_path):
    import json

    result = _score(_track())
    path = tmp_path / "dose.npz"
    result.save(path)
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["history_cutoff_keV"], [2.0])
        np.testing.assert_array_equal(saved["dose_Gy"], result.dose_Gy)
        assert json.loads(saved["provenance"].item()) == result.provenance


def test_all_misses_have_no_local_energy():
    t = _track()
    for key, value in t.segments.items():
        if isinstance(value, np.ndarray) and key != "initial_E_keV":
            t.segments[key] = value[:0]
    t.segments["n_missed"] = 1
    result = _score(t)
    assert result.totals_keV["missed"] == 6.0
    assert result.totals_keV["deposited"] == 0.0
    assert not result.energy_keV.any()


def test_inconsistent_material_row():
    t = _track()
    t.segments["r_mid"][0, 2] = 3
    with pytest.raises(ValueError, match="material layer"):
        _score(t)
