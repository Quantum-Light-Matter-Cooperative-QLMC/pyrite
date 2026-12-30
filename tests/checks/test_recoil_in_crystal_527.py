"""Exit verdict for the Huang Table S4 in-medium defect budget (#344)."""

import pytest

from checks import recoil_in_crystal_527 as recoil


@pytest.mark.parametrize(
    ("mip", "photon", "status"),
    [(0.0, 0.6, 0), (-0.2, 0.61, 1), (0.2, 0.5, 1), (0.0, float("nan"), 1)],
)
def test_all_geometries_gate_components_and_sum(monkeypatch, mip, photon, status):
    seen = set()

    def corrections(key, c_ang, kinetic_eV, theta_til, phi_til, theta_obs):
        # Rotate the fixture into the frame where the detector is at azimuth zero.
        seen.add((key, kinetic_eV, phi_til % 360))
        reverse = key == "hopg" and kinetic_eV == 13500 and phi_til % 360 == pytest.approx(292.6)
        zero = (0.0,) * 6
        return {2: zero, 4: (0, 0, -mip, 0, -photon, 0) if reverse else zero}

    monkeypatch.setattr(recoil, "medium_corrections", corrections)
    monkeypatch.setattr(recoil, "graphite_bloch", lambda *args: ({2: 0, 4: 0}, 0))
    assert recoil.main() == status
    assert len(seen) == 26


def test_incomplete_table_refused():
    with pytest.raises(ValueError, match="13 distinct"):
        recoil.medium_defect_budget({"rows": [("fig1d", 10.7)] * 13})
