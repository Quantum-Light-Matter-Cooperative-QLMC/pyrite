"""Exercise the #1638 report without transporting or scoring a real case."""

import hashlib
import json

import numpy as np
import pytest

from checks import weighted_mosaic_1638 as probe
from pyrite._precision import DEFAULT_PRECISION


@pytest.mark.parametrize("energy", [30, 300])
def test_sampled_hopg_case(energy):
    case = probe.build_case(energy, 163932)
    assert case["crystal"] == "hopg"
    assert (case["E0_keV"], case["seed"]) == (energy, 163932)
    assert (case["thickness_ang"], case["tilt_deg"], case["tilt_azim_deg"]) == (1e4, 30, 0)
    assert case["mosaic_mc_sampling"] == "history" and case["mosaic_mc_nodes"] == 2
    assert case["mosaic_mc_fwhm_rad"] == pytest.approx(np.deg2rad(3.5))
    assert case["reflection_selection"]["automatic"] and case["line_quadrature"] == "bin-mean"
    assert case["cone_split"]["target_weight"] == 0.05
    assert case["cone_split"]["cone_factor"] == 1.0
    assert case["adaptive_precision"] == DEFAULT_PRECISION.to_dict()
    assert case["Ne"] == DEFAULT_PRECISION.max_histories
    assert case["Ne_brem"] == DEFAULT_PRECISION.brem_max_histories


@pytest.fixture
def synthetic(monkeypatch):
    """Two blocks, with speculative draws past the realized prefix before convergence."""
    options = dict(capped=False, fault=None)
    monkeypatch.setattr(probe.runner, "_cxr_for_segments", lambda rows: None)

    def score(case, route):
        native = case["_weighted_copy_lines"]
        assert case["_shared_strata_lines"] == native
        fault = options["fault"] if native and route == "streamed" else None
        capped = options["capped"]
        n = case["Ne"] if capped else 477
        ids = np.arange(n if capped else n + 3)
        if fault == "incomplete":
            ids = ids[1:]
        probe.mosaic.history_tilts(case["seed"], ids, case["mosaic_mc_fwhm_rad"], 2)
        if fault == "changed tilt":
            probe.mosaic.history_tilts(case["seed"] + 1, ids[:1], case["mosaic_mc_fwhm_rad"], 2)
        tally = probe.SplitTally(case)
        for start, count in [(0, 267), (267, n - 267)]:
            record = dict(
                electron_start=start,
                parent=[2 if fault == "lineage" else 1],
                weight=[0.5],
                killed=np.zeros(count),
                n_hat=[0, 0, 1],
                half_angle_rad=0.1,
                target_weight=0.05,
            )
            tally.add({"cone_split": record})
        if native and fault != "activation":
            probe.runner._cxr_for_segments({"elec_id": [0, 1], "_cxr_copy_weights": [0.5, 0.5]})
        stats = dict(
            precision=case["adaptive_precision"],
            realized_electrons=n,
            realized_electrons_brem=267,
            statistics_limited=capped,
            stop_reason="max_electrons" if capped else "converged",
            statistics={
                key: dict(
                    n_electrons=count,
                    independent_unit="original_primary_history",
                    mean=2.0 if fault == "stats" else 1.0,
                    elapsed_s=float(native),
                )
                for key, count in (("cxr", n), ("brem", 267))
            },
        )
        return dict(
            adaptive_sampling=stats,
            cone_split=tally.record(),
            reflection_selection={
                "radiators": [
                    {"selected_set_sha256": "b" * 64 if fault == "selection" else "a" * 64}
                ]
            },
            E_grid=[1.0, 2.0],
            E_grid_brem=[1.0, 4.0 if fault == "axes" else 3.0],
            spec=[2.0, 1.0 if fault == "spec" else 1e-7 * native],
            spec_characteristic=[0.0, 1e-20 if fault == "zero" else 0.0],
            brem=[1.0, 1.0],
            brem_wide=[1.0, np.nan if fault == "finite" else 1.0],
        )

    def transport(case, *, transport_core):
        assert transport_core == "per-electron"
        return "retained"

    def stream(case, block, *, transport_core):
        assert transport_core == "per-electron" and block == 4096
        return score(case, "streamed")

    monkeypatch.setattr(probe.runner, "_transport_case", transport)
    monkeypatch.setattr(probe.runner, "_spectrum_with_recovery", score)
    monkeypatch.setattr(probe, "run_case_streamed", stream)
    return options


@pytest.mark.parametrize("capped", [False, True])
def test_reproducible_report(tmp_path, synthetic, capped):
    synthetic["capped"] = capped
    out = tmp_path / "report.json"
    probe.main(["--energy-keV", "300", "--seed", "163932", "--out", str(out)])
    report = json.loads(out.read_text())
    assert report["seed"] == 163932 and report["energy_keV"] == 300
    assert report["revision"] == probe.current_revision()
    assert report["backend"] and report["device"]
    assert report["stats"]["statistics_limited"] is capped
    assert "elapsed_s" not in report["stats"]["statistics"]["cxr"]
    assert report["lineage"] == hashlib.sha256(b"[[1, 0.5], [268, 0.5]]").hexdigest()
    n = report["stats"]["realized_electrons"]
    draws = probe.mosaic.history_tilts(163932, np.arange(n), np.deg2rad(3.5), 2)
    assert report["draw_sha"] == hashlib.sha256(draws.tobytes()).hexdigest()
    assert [(row["route"], row["calls"]) for row in report["arms"]] == [
        ("retained", []),
        ("retained", [2]),
        ("streamed", [2]),
        ("streamed", []),
    ]
    assert report["arms"][2]["residual"]["spec"] == pytest.approx(5e-8)


@pytest.mark.parametrize(
    "fault",
    [
        "activation",
        "lineage",
        "selection",
        "axes",
        "stats",
        "spec",
        "zero",
        "finite",
        "incomplete",
        "changed tilt",
    ],
)
def test_rejects_divergent_native_stream(synthetic, fault):
    synthetic["fault"] = fault
    with pytest.raises(ValueError, match=fault):
        probe.compare(30, 163832)
