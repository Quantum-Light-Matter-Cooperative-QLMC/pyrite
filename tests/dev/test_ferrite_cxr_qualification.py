"""Regression checks for the hosted Cu qualification comparison."""

import json
import runpy
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def compare():
    probe = Path(__file__).resolve().parents[2] / ".github/qualification/ferrite_cxr.py"
    return runpy.run_path(str(probe))["compare"]


@pytest.fixture
def reports(tmp_path):
    names = ("E_grid", "spec", "spec_characteristic", "brem", "E_grid_brem", "brem_wide")
    baseline_hashes = dict.fromkeys(names, "baseline")
    ferrite_hashes = baseline_hashes | {"spec": "ferrite"}
    shared = {"revision": "test-revision", "parameters": {"fixture": "Cu 30 keV"}}
    production = {"gather_calls": 18, "gather_pairs": 11_962_314}
    qualification = {
        **shared,
        "array_hashes": {"baseline": baseline_hashes, "ferrite": ferrite_hashes},
        "timed_replay": "passed",
        "production": {
            **production,
            "blocks": [
                {name: {"differing": 0} for name in ("index", "below", "above")}
                for _ in range(production["gather_calls"])
            ],
        },
        "spec": {
            "errors": {
                "differing": 22,
                "max_relative": 3.0802743761556025e-16,
                "nonfinite_mismatches": 0,
                "zero_reference_mismatches": 0,
            },
            "node_integral": {"numpy": 2.0954395986314264e-6, "ferrite": 2.0954395986314264e-6},
        },
    }

    for name, hashes in qualification["array_hashes"].items():
        forced = name == "ferrite"
        report = {
            **shared,
            "forced": forced,
            "environment": {"numba_cache": name},
            "samples": [
                {
                    "wall_s": 1.0,
                    "peak_rss_bytes": 1024,
                    "arrays": hashes,
                    **{key: value if forced else 0 for key, value in production.items()},
                }
                for _ in range(4)
            ],
        }
        (tmp_path / f"{name}.json").write_text(json.dumps(report))
    (tmp_path / "diagnostic.json").write_text(json.dumps(qualification))
    return tmp_path


def test_cxr_qualification_accepts_observed_roundoff(compare, reports, capsys):
    compare(reports)
    assert "22 CXR bins differ bitwise" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("document", "keys", "replacement", "message"),
    [
        ("diagnostic", ("spec", "errors", "max_relative"), 1e-10, "per-bin relative error"),
        ("diagnostic", ("spec", "errors", "zero_reference_mismatches"), 1, "zero or nonfinite"),
        ("diagnostic", ("spec", "errors", "nonfinite_mismatches"), 1, "zero or nonfinite"),
        ("diagnostic", ("spec", "node_integral", "ferrite"), 2e-6, "integrated yield"),
        ("diagnostic", ("timed_replay",), "skipped", "replay"),
        ("diagnostic", ("production", "blocks", 0, "below", "differing"), 1, "discrete bracket"),
        ("ferrite", ("samples", 3, "arrays", "spec"), "changed", "replay"),
        ("ferrite", ("samples", 2, "gather_calls"), 0, "dispatch"),
    ],
)
def test_cxr_qualification_rejects_contract_breaks(
    compare, reports, document, keys, replacement, message
):
    path = reports / f"{document}.json"
    report = json.loads(path.read_text())
    target = report
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = replacement
    path.write_text(json.dumps(report))
    with pytest.raises(RuntimeError, match=message):
        compare(reports)


def test_cxr_qualification_requires_exact_hashes_for_other_arrays(compare, reports):
    report_path = reports / "ferrite.json"
    report = json.loads(report_path.read_text())
    diagnostic_path = reports / "diagnostic.json"
    diagnostic = json.loads(diagnostic_path.read_text())
    for sample in report["samples"]:
        sample["arrays"]["brem"] = "changed"
    diagnostic["array_hashes"]["ferrite"]["brem"] = "changed"
    report_path.write_text(json.dumps(report))
    diagnostic_path.write_text(json.dumps(diagnostic))
    with pytest.raises(RuntimeError, match=r"Bitwise mismatch.*brem"):
        compare(reports)


def test_cxr_diagnostic_replays_numpy_gather_signature(monkeypatch):
    """The stage probe must call the shared gather with its current argument order."""
    import numpy as np

    from pyrite.montecarlo.spectrum.cxr._kernels import (
        _interp_gather_cxr_tables,
        _interp_index,
        _log_interp_fraction,
    )

    qualification = Path(__file__).resolve().parents[2] / ".github/qualification"
    monkeypatch.syspath_prepend(str(qualification))
    stages = runpy.run_path(str(qualification / "ferrite_cxr_diagnostic.py"))["ProductionStages"]

    class NumpyNative:
        @staticmethod
        def line_bracket(energy, grid):
            idx, fraction, below, above = _interp_index(energy, grid)
            return idx, fraction, _log_interp_fraction(energy, grid, idx), below, above

        @staticmethod
        def line_gather(*args):
            return _interp_gather_cxr_tables(*args[:-1], args[-1])

    rng = np.random.default_rng(1732)
    grid = np.geomspace(1e3, 3e4, 41)
    energy = rng.uniform(5e2, 3.2e4, (7, 3))
    rows = np.array([0, 2, 1], dtype=np.int32)
    tables = [rng.normal(size=(3, grid.size)) for _ in range(4)]
    log_mu = rng.normal(size=(1, grid.size))

    trace = stages(NumpyNative())
    bracket = tuple(np.ascontiguousarray(a) for a in trace.bracket(energy, grid))
    trace.gather(*bracket, *tables, log_mu, rows)
    report = trace.report()
    assert report["gather_calls"] == 1
    assert report["first_divergent_stage"] is None
