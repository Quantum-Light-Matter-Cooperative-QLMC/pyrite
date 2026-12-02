"""Checkpoint scoring of full-fiber trajectory artifacts (#1510).

#1490 let fiber cases stream, so ``pyrite checkpoint score-trajectories`` now
accepts their artifacts. Scoring one must write the live run's own record:
continuum and characteristic to summation order, lines within the production
Fourier bin-mean image residual (#1192), and the matched lattice-share record
unchanged. The stored dataset identity hashes the fiber case record; the
execution-only batch size stays out of it.

Validation: cxr-fiber-intensity-average
"""

import json
from dataclasses import replace

import numpy as np
import pytest

from pyrite.checkpoints.persistence import _checkpoint_load
from pyrite.cli.commands.trajectories import score_command
from pyrite.montecarlo import runner
from pyrite.montecarlo.spectrum.cxr._bin_fourier import FOURIER_RESIDUAL_TOL
from pyrite.montecarlo.spectrum.cxr.fiber import FIBER_CXR_MODEL, FiberCXRModel
from pyrite.montecarlo.trajectories import TrajectoryCapture
from pyrite.runs.run import run_sweep
from tests.helpers.cli import invoke
from tests.montecarlo.runner.test_fiber_streamed_1490 import AVERAGE, GRID, _case

_EXACT = ("spec_characteristic", "brem_wide", "brem")


def _fiber_identity():
    """The dataset identity a campaign run of the #1490 fiber domain records."""
    from pyrite.campaign.config import default_settings, material_sweep
    from pyrite.campaign.profiles import dataset_identity
    from pyrite.detectors import EnergyBins

    sweep = material_sweep("hopg", energy_bins=EnergyBins(cxr=GRID))
    sweep = replace(sweep, n_families=4, cxr_fiber=AVERAGE)
    return dataset_identity("hopg", default_settings(), sweep)


def _contains_key(payload, key):
    if isinstance(payload, dict):
        return key in payload or any(_contains_key(v, key) for v in payload.values())
    if isinstance(payload, list):
        return any(_contains_key(v, key) for v in payload)
    return False


@pytest.mark.slow
def test_scoring_a_fiber_artifact_writes_the_live_record(tmp_path, monkeypatch):
    case = _case(GRID)
    # A non-default batch is execution-only: on the case, never in the identity.
    assert case["cxr_fiber_batch_size"] == AVERAGE.reflection_batch_size != 256
    identity = _fiber_identity()
    capture = TrajectoryCapture(
        root=str(tmp_path / "traj" / "hopg"),
        provenance={
            "checkpoint_stem": "hopg",
            "parameter_sha256": identity["parameter_sha256"],
            "dataset_identity": identity,
        },
    )
    run_sweep(
        [case],
        {},
        checkpoint_path=str(tmp_path / "live" / "hopg"),
        progress=False,
        max_workers=0,
        dataset_identity=identity,
        cache_read=False,
        cache_write=False,
        trajectory_capture=capture,
    )
    live = _checkpoint_load(tmp_path / "live" / "hopg")[case["name"]][case["E0_keV"]]
    monkeypatch.setattr(
        runner, "_transport_case", lambda *a, **k: pytest.fail("scoring must not transport")
    )

    result = invoke(
        score_command,
        [
            str(tmp_path / "traj"),
            "--checkpoint-dir",
            str(tmp_path / "scored"),
            "--max-segments",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "scored 1" in result.stdout
    scored = _checkpoint_load(tmp_path / "scored" / "hopg")[case["name"]][case["E0_keV"]]
    np.testing.assert_array_equal(scored["E_grid"], live["E_grid"])
    np.testing.assert_array_equal(scored["E_grid_brem"], live["E_grid_brem"])
    for key in _EXACT:
        assert np.max(np.abs(live[key])) > 0.0, key
        np.testing.assert_allclose(scored[key], live[key], rtol=1e-12, err_msg=key)
    peak = float(np.max(np.abs(live["spec"])))
    assert peak > 0.0
    np.testing.assert_allclose(
        scored["spec"], live["spec"], rtol=0.0, atol=FOURIER_RESIDUAL_TOL * peak
    )
    assert scored["eta"] == live["eta"]
    # The matched continuum subtraction is stored and reloaded unchanged.
    share = scored["brem_lattice_share"]
    assert share == live["brem_lattice_share"]
    layer = share["layers"][0]
    assert layer["model"] == FIBER_CXR_MODEL and layer["corrected"] is True

    meta = json.loads((tmp_path / "scored" / "hopg" / "meta.json").read_text())
    stored = meta["dataset_identity"]
    assert stored["parameter_sha256"] == identity["parameter_sha256"]
    record = stored["resolved_parameters"]["sweep"]["cxr_fiber"]
    assert record == FiberCXRModel.from_numerics(AVERAGE).case_record() == case["cxr_fiber"]
    assert not _contains_key(stored, "cxr_fiber_batch_size")
