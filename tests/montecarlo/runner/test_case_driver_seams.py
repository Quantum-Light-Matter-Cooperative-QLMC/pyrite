"""Patch seams and identities of the ``runner`` facade over ``case_driver`` (#852).

Moving the per-case code into ``case_driver`` re-homed the globals its calls
resolve against. These tests pin which module a replacement must target to take
effect, and that the facade keeps the historical import and pickle identities.
"""

import pickle

import pytest

from pyrite.campaign.config import material_sweep
from pyrite.campaign.sweep import build_cases
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import case_driver

MOVED = (
    "run_case",
    "run_case_directions",
    "_transport_case",
    "_spectrum_case",
    "_spectrum_case_impl",
    "_cxr_for_case",
    "_cxr_for_segments",
    "_cxr_for_segments_once",
    "_cxr_pair_for_case",
    "_transport_cxr_for_case",
    "_directional_outputs",
    "_spectrum_stage_done",
)


@pytest.mark.parametrize("name", MOVED)
def test_facade_reexports_the_case_driver_object(name):
    assert getattr(runner, name) is getattr(case_driver, name)
    assert getattr(runner, name).__module__ == "pyrite.montecarlo.runner"


@pytest.mark.parametrize("name", MOVED)
def test_pickle_identity_keeps_the_package_qualname(name):
    payload = pickle.dumps(getattr(runner, name))
    assert b"case_driver" not in payload
    assert pickle.loads(payload) is getattr(runner, name)


def _stop(marker):
    def stop(*_args, **_kwargs):
        raise RuntimeError(marker)

    return stop


_CASE = build_cases(material_sweep("hbn"), n_electrons=2, n_electrons_brem=2)[0]


def test_simulate_trajectories_is_read_from_case_driver(monkeypatch):
    monkeypatch.setattr(runner, "simulate_trajectories", _stop("package"))
    monkeypatch.setattr(case_driver, "simulate_trajectories", _stop("case_driver"))
    with pytest.raises(RuntimeError, match="case_driver"):
        runner._transport_case(_CASE, transport_core="lockstep")


def test_package_transport_case_patch_reaches_run_case_and_directions(monkeypatch):
    monkeypatch.setattr(runner, "_transport_case", _stop("package"))
    with pytest.raises(RuntimeError, match="package"):
        runner.run_case(_CASE)
    with pytest.raises(RuntimeError, match="package"):
        runner.run_case_directions(_CASE, [[0.0, 0.0, 1.0]])
    with pytest.raises(RuntimeError, match="package"):
        case_driver._transport_cxr_for_case(_CASE)


def test_spectrum_case_impl_is_read_from_case_driver(monkeypatch):
    monkeypatch.setattr(case_driver, "_spectrum_case_impl", _stop("case_driver"))
    with pytest.raises(RuntimeError, match="case_driver"):
        runner._spectrum_case(_CASE, {"E_grid": None})


def test_timing_flag_is_read_late_from_the_package(monkeypatch):
    cleared = []
    monkeypatch.setattr(
        case_driver._cxr_setup,
        "SETUP_STATS",
        type("Stats", (), {"clear": lambda self: cleared.append(1)})(),
    )
    monkeypatch.setattr(case_driver, "_spectrum_case_impl", _stop("impl"))
    monkeypatch.setattr(runner, "_TIMING", False)
    with pytest.raises(RuntimeError, match="impl"):
        runner._spectrum_case(_CASE, {})
    assert cleared == []
    monkeypatch.setattr(runner, "_TIMING", True)
    with pytest.raises(RuntimeError, match="impl"):
        runner._spectrum_case(_CASE, {})
    assert cleared == [1]


@pytest.mark.parametrize("layered", [False, True])
@pytest.mark.parametrize("cutoff", [None, 100.0, "absent"])
def test_cxr_runner_forwards_node_support_control(monkeypatch, layered, cutoff):
    import numpy as np

    seen = []

    def spectrum(_segs, grid, **kwargs):
        seen.append(kwargs["node_support_cutoff"])
        return np.zeros(grid.size)

    case = dict(_CASE) if cutoff == "absent" else dict(_CASE, node_support_cutoff=cutoff)
    segs = {"L_ang": np.ones(1)}
    layers = None
    if layered:
        case["layer_radiators"] = [None, {k: case[k] for k in ("crystal", "hkl_list", "B_ang2")}]
        layers = [(0, 1, case["composition"])] * 2
        monkeypatch.setattr(case_driver, "_segments_in_layer", lambda *_: segs)
    monkeypatch.setattr(case_driver, "mc_cxr_spectrum", spectrum)
    case_driver._cxr_for_segments_once(segs, np.arange(1000.0, 1010.0), case, None, layers, None)
    assert seen == ["auto" if cutoff == "absent" else cutoff]


@pytest.mark.parametrize("initial", [None, "", '[workspace]\nroot = "first"'])
def test_case_reads_one_store_snapshot(monkeypatch, tmp_path, initial):
    from pyrite.console import config

    path = tmp_path / "config.toml"
    monkeypatch.setattr(config, "CONFIG_PATH", path)
    monkeypatch.delenv("PYRITE_HOME", raising=False)
    if initial is not None:
        path.write_text(initial)

    def transport(*args, **kwargs):
        root = config.resolve("workspace.root").value
        path.write_text('[workspace]\nroot = "next"')
        return root

    def score(case, root, timing):
        assert config.resolve("workspace.root").value == root
        assert config.resolve("workspace.root", "explicit").value == "explicit"
        return {"root": root}

    monkeypatch.setattr(runner, "_transport_case", transport)
    monkeypatch.setattr(case_driver, "_spectrum_with_recovery", score)
    assert runner.run_case(_CASE)["root"] == ("first" if initial else ".")
    assert runner.run_case(_CASE)["root"] == "next"


def test_failed_case_releases_store_and_keeps_environment_live(monkeypatch, tmp_path):
    from pyrite.console import config

    path = tmp_path / "config.toml"
    path.write_text('[workspace]\nroot = "first"')
    monkeypatch.setattr(config, "CONFIG_PATH", path)
    monkeypatch.delenv("PYRITE_HOME", raising=False)

    def fail(*args, **kwargs):
        assert config.resolve("workspace.root").value == "first"
        with monkeypatch.context() as env:
            env.setenv("PYRITE_HOME", "override")
            assert config.resolve("workspace.root").value == "override"
        raise RuntimeError("transport failed")

    monkeypatch.setattr(runner, "_transport_case", fail)
    with pytest.raises(RuntimeError, match="transport failed"):
        runner.run_case(_CASE)
    path.write_text('[workspace]\nroot = "next"')
    assert config.resolve("workspace.root").value == "next"


def test_directional_case_defers_store_until_first_lookup(monkeypatch, tmp_path):
    from pyrite.console import config

    path = tmp_path / "config.toml"
    path.write_text("[invalid")
    monkeypatch.setattr(config, "CONFIG_PATH", path)
    monkeypatch.delenv("PYRITE_HOME", raising=False)

    def transport(*args, **kwargs):
        assert config.resolve("workspace.root", "explicit").value == "explicit"
        path.write_text('[workspace]\nroot = "first"')
        root = config.resolve("workspace.root").value
        path.unlink()
        return root

    def directions(case, root, n_hats):
        assert root == config.resolve("workspace.root").value == "first"
        return {}

    monkeypatch.setattr(runner, "_transport_case", transport)
    monkeypatch.setattr(case_driver, "_directional_outputs", directions)
    runner.run_case_directions(_CASE, [[0.0, 0.0, 1.0]])
    assert config.resolve("workspace.root").value == "."
