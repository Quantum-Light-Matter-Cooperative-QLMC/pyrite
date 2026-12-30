"""Exercise the CUDA evidence readers on small local numeric artifacts."""

import json
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from checks import line_window_backend_agreement as windows
from checks import optical_response_cuda as response
from checks import optical_transition_cuda as optical
from checks import sinc_bin_integration as bins


def _record(path, *, kind, fault=None, scale=1.0):
    grid = np.arange(8.0, 15.0)
    values = np.array([1.0, 2, 3, 4, 3, 2, 1]) * scale
    if fault == "dark":
        values[:] = 0
    elif fault == "negative":
        values[-1] = -1.0e-12
    elif fault == "nonfinite":
        values[2] = np.nan
    elif fault == "axis":
        grid += 1.0
    meta = {
        "backend": "cpu" if path.stem == "ref" else "cuda",
        "real": "float64",
        "fingerprint": {"n_segments": 4, "digest": "shared"},
        "payload_sha256": ("a" if fault != "transport" else "b") * 64,
    }
    if fault == "legacy":
        del meta["payload_sha256"]
    if kind == "window":
        arrays = {"E_grid": grid, "line": values}
    else:
        key = "other" if fault == "disjoint" else "reference"
        arrays = {f"{key}:grid": grid, f"{key}:node": values}
        if fault != "missing":
            arrays[f"{key}:bin-mean"] = values
        meta.update(
            reference="reference",
            rows={
                k: {"points": len(v), "yield": bins._bin_yield(grid, v)}
                for k, v in arrays.items()
                if not k.endswith(":grid")
            },
        )
        if fault == "stale":
            arrays["reference:bin-mean"] = values * 2.0
    np.savez(path, **arrays, meta=np.array(json.dumps(meta)))


@pytest.mark.parametrize("kind", ["window", "bin"])
@pytest.mark.parametrize("scale, expected", [(1.0, 0), (1.01, 1)])
def test_route_gate_checks_yield(tmp_path, kind, scale, expected):
    ref, candidate = tmp_path / "ref.npz", tmp_path / "gpu.npz"
    _record(ref, kind=kind)
    _record(candidate, kind=kind, scale=scale)
    module, command = (windows, "compare") if kind == "window" else (bins, "agree")
    assert (
        module.main(
            [command, "--reference", str(ref), "--candidate", str(candidate), "--rtol", "1e-3"]
        )
        == expected
    )


@pytest.mark.parametrize("kind", ["window", "bin"])
@pytest.mark.parametrize("fault", ["transport", "legacy", "axis", "dark", "negative", "nonfinite"])
def test_route_gate_rejects_incomparable_evaluations(tmp_path, kind, fault):
    ref, candidate = tmp_path / "ref.npz", tmp_path / "gpu.npz"
    _record(ref, kind=kind)
    _record(candidate, kind=kind, fault=fault)
    module, command = (windows, "compare") if kind == "window" else (bins, "agree")
    with pytest.raises((ValueError, AssertionError, SystemExit), match=r"payload|grid|density"):
        module.main(
            [command, "--reference", str(ref), "--candidate", str(candidate), "--rtol", "1e-3"]
        )


@pytest.mark.parametrize("fault", ["missing", "disjoint", "stale"])
def test_bin_gate_requires_comparable_bins_and_current_yields(tmp_path, fault):
    ref, candidate = tmp_path / "ref.npz", tmp_path / "gpu.npz"
    _record(ref, kind="bin")
    _record(candidate, kind="bin", fault=fault)
    with pytest.raises(SystemExit, match=r"bin-mean|yield"):
        bins.main(
            ["agree", "--reference", str(ref), "--candidate", str(candidate), "--rtol", "1e-3"]
        )


@pytest.mark.parametrize("fault", ["dark", "nonfinite", "stale", "missing"])
def test_bin_yield_gate_rejects_invalid_evaluation(tmp_path, fault):
    path = tmp_path / "gpu.npz"
    _record(path, kind="bin", fault=fault)
    with pytest.raises((AssertionError, SystemExit), match=r"bin-mean|yield|density"):
        bins.main(["yield", "--evaluation", str(path), "--rtol", "1e-3"])


def test_pair_control_is_scoped_to_bin_means_and_cannot_replace_default(tmp_path, monkeypatch):
    from pyrite.energy_grid import convergence_case
    from pyrite.energy_grid.convergence import segment_fingerprint
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import host_near_far_applies

    seen = []

    def ladder(case, *, transport):
        def lines(grid):
            seen.append((case["line_quadrature"], host_near_far_applies()))
            return np.ones_like(grid)

        return SimpleNamespace(segments=transport, lines=lines)

    monkeypatch.setattr(convergence_case, "CaseLadder", ladder)
    segments = {"L_ang": np.ones(1)}
    payload = {
        "schema": bins.PAYLOAD_SCHEMA,
        "case": {},
        "grids": {"reference": np.arange(8.0, 15.0)},
        "reference": "reference",
        "transport": segments,
        "fingerprint": segment_fingerprint(segments),
    }
    path = tmp_path / "input.pkl"
    path.write_bytes(pickle.dumps(payload))
    ref, control = tmp_path / "default.npz", tmp_path / "pairs.npz"
    evaluate = ["evaluate", "--payload", str(path), "--out"]
    assert bins.main([*evaluate, str(control), "--bin-reduction", "pairs"]) == 0
    assert bins.main([*evaluate, str(ref)]) == 0
    assert seen == [("node", True), ("bin-mean", False), ("node", True), ("bin-mean", True)]
    with pytest.raises(SystemExit, match="different bin reduction"):
        bins.main(["agree", "--reference", str(ref), "--candidate", str(control), "--rtol", "1e-5"])


@pytest.mark.parametrize("value", [0.0, np.nan, np.inf])
def test_matching_unresolved_optical_fields_are_not_parity(value):
    field = np.full(2, value)
    with pytest.raises(AssertionError, match="field"):
        optical._compare("field", field, field, {})


@pytest.mark.parametrize("module", [optical, response])
def test_cuda_optical_comparison_refuses_hip(monkeypatch, module):
    runtime = SimpleNamespace(is_hip=True, getDeviceCount=lambda: 1)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(runtime=runtime)))
    with pytest.raises(RuntimeError, match="CUDA hardware"):
        module.main()


@pytest.mark.parametrize("module", [windows, bins])
def test_legacy_payload_cannot_rerun_selection_on_the_scoring_backend(tmp_path, module):
    path = tmp_path / "old.pkl"
    path.write_bytes(
        pickle.dumps(
            {
                "schema": 1,
                "case": {"reflection_selection": {"automatic": True}},
                "grids": {"reference": [1.0, 2.0]},
            }
        )
    )
    with pytest.raises(SystemExit, match="regenerate the payload"):
        module.main(["evaluate", "--payload", str(path), "--out", str(tmp_path / "unused.npz")])


def test_legacy_archives_support_ungated_reports(tmp_path):
    ref, candidate = tmp_path / "ref.npz", tmp_path / "gpu.npz"
    for path in (ref, candidate):
        _record(path, kind="window", fault="legacy")
    assert windows.main(["compare", "--reference", str(ref), "--candidate", str(candidate)]) == 0


def test_bin_gate_checks_reference_yield_and_rejects_invalid_tolerance(tmp_path):
    path = tmp_path / "gpu.npz"
    _record(path, kind="bin")
    assert bins.main(["yield", "--evaluation", str(path), "--rtol", "1e-3"]) == 0
    with pytest.raises(ValueError, match="tolerance"):
        bins.main(["yield", "--evaluation", str(path), "--rtol", "nan"])
