"""Lockstep and per-electron CPU cores on the production MeV physics stack (#1618).

Validation: gpu-transport-core

The low-energy aggregate test in ``test_transport_per_electron.py`` runs the
analytic elastic model with no shell, radiative or straggling switches. This
module replays the exact transport call ``run_case`` builds for a 2 MeV h-BN
case (ELSEPA, Kawrakow deflection, shell-soft-hard collisions with sampled
soft losses, coupled BremsLib radiative loss, midpoint energy)
on both cores, at reduced thickness and statistics, and compares the bulk
moments plus the sideways path tail that drives a 90-degree detector's
bremsstrahlung and line yields. The full-thickness check is
``checks/transport_core_parity_1618.py`` on the lab box.
"""

from contextlib import suppress
from unittest import mock

import numpy as np
import pytest

SEEDS = range(31, 39)
NE = 400
THICKNESS_ANG = 3.0e6  # 300 um: every observable below is resolved per seed


class _Captured(Exception):
    pass


def _production_call(core, seed):
    import pyrite.montecarlo.runner.case_driver as driver
    from pyrite.campaign.config import material_sweep
    from pyrite.campaign.sweep import build_cases

    sweep = material_sweep(
        "hbn", thickness_ang=THICKNESS_ANG, energy_keV=2000.0, tilt_deg=10.0, tilt_azim_deg=100.0
    )
    case = dict(build_cases(sweep, n_electrons=NE, n_electrons_brem=NE)[0], seed=seed)
    seen = {}

    def capture(*a, **kw):
        seen["call"] = (a, kw)
        raise _Captured

    with mock.patch.object(driver, "simulate_trajectories", capture), suppress(_Captured):
        driver.run_case(case, transport_core=core)
    return seen["call"], driver.simulate_trajectories


def _observables(r):
    L, v = np.asarray(r["L_ang"]), np.asarray(r["v_hat"])
    hard = np.asarray(r["hard_W_keV"])
    return {
        "path per electron": L.sum() / r["Ne"],
        "rows per electron": L.size / r["Ne"],
        "transmitted fraction": r["n_transmitted"] / r["Ne"],
        "hard collisions per electron": (hard > 0).sum() / r["Ne"],
        "path-weighted v_z": (L * v[:, 2]).sum() / L.sum(),
        "path-weighted E": (L * np.asarray(r["E_keV"])).sum() / L.sum(),
        # The detector of the #1533 case looks along +x, 90 degrees off the beam.
        "path fraction heading +x (cos > 0.5)": L[v[:, 0] > 0.5].sum() / L.sum(),
    }


@pytest.mark.slow
def test_cores_agree_on_the_production_mev_stack(monkeypatch):
    from pyrite.xsgen._errors import TableNotFoundError

    # An ambient pin would override the core each run requests.
    monkeypatch.delenv("PYRITE_MC_TRANSPORT_CORE", raising=False)
    rows = {}
    for core in ("lockstep", "per-electron"):
        for seed in SEEDS:
            try:
                (a, kw), simulate = _production_call(core, seed)
            except TableNotFoundError as exc:
                pytest.skip(f"pinned transport tables are not installed: {exc}")
            assert kw["transport_core"] == core
            assert kw["radiative_model"] == "bremslib-soft-hard"
            assert kw["inelastic_model"] == "shell-soft-hard" and kw["straggling"]
            rows.setdefault(core, []).append(_observables(simulate(*a, **kw)))

    for name in rows["lockstep"][0]:
        a = np.array([row[name] for row in rows["lockstep"]])
        b = np.array([row[name] for row in rows["per-electron"]])
        spread = np.hypot(a.std(ddof=1), b.std(ddof=1)) / np.sqrt(len(SEEDS))
        assert abs(a.mean() - b.mean()) < 4.0 * spread, (name, a.mean(), b.mean(), spread)
