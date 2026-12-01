"""Opt-in absorption pruning of final incoherent CXR lines (#1600).

Validation: absorption-pruning-escape-bound
"""

from dataclasses import replace

import numpy as np
import pytest

from pyrite._absorption_pruning import (
    ABSORPTION_PRUNING_MODEL,
    LINE_PRUNING_MODEL,
    AbsorptionPruning,
)
from pyrite.montecarlo.runner import absorption_pruning as scope
from tests.montecarlo.spectrum.test_absorption_pruning_policy import (
    _base_case,
    _run,
    _streamable_case,
)


def test_line_record_is_opt_in_and_versioned():
    assert AbsorptionPruning().to_dict() == {
        "threshold": 1e-8,
        "model": ABSORPTION_PRUNING_MODEL,
    }
    assert AbsorptionPruning.from_dict({"threshold": 1e-8, "lines": False}) == AbsorptionPruning()
    lines = AbsorptionPruning(lines=True)
    assert lines.to_dict() == {
        "threshold": 1e-8,
        "model": ABSORPTION_PRUNING_MODEL,
        "lines": True,
        "lines_model": LINE_PRUNING_MODEL,
    }
    assert AbsorptionPruning.from_dict(lines.to_dict()) == lines
    with pytest.raises(ValueError, match="lines_model"):
        AbsorptionPruning(lines=True, lines_model="other")
    with pytest.raises(ValueError, match="lines_model"):
        AbsorptionPruning(lines_model=LINE_PRUNING_MODEL)
    with pytest.raises(TypeError, match="bool"):
        AbsorptionPruning(lines=1)


@pytest.mark.parametrize(
    ("key", "value"),
    [("coherent_emission", True), ("temporal_profile", True), ("line_roulette", {"floor": 1})],
)
def test_line_pruning_refuses_unqualified_line_routes(key, value):
    AbsorptionPruning().validate_case({key: value})  # continuum-only stays admitted
    with pytest.raises(ValueError, match=f"line pruning does not support {key}"):
        AbsorptionPruning(lines=True).validate_case({key: value})


def test_case_identity_distinguishes_line_pruning():
    from pyrite.campaign.profiles import case_content_key

    case = _base_case()
    continuum = replace(case, absorption_pruning={"threshold": 1e-8})
    lines = replace(case, absorption_pruning={"threshold": 1e-8, "lines": True})
    assert lines.absorption_pruning["lines_model"] == LINE_PRUNING_MODEL
    assert "lines" not in continuum.absorption_pruning
    assert case_content_key(lines) != case_content_key(continuum)


def _lines(case, threshold):
    return replace(case, absorption_pruning={"threshold": threshold, "lines": True})


def test_line_pruning_on_host_is_bit_identical_and_records_why():
    case = _base_case()
    reference = _run(case)
    opted = _run(_lines(case, 1e-8))
    for key in ("spec", "brem_wide", "spec_characteristic"):
        np.testing.assert_array_equal(opted[key], reference[key], err_msg=key)
    bypasses = opted["absorption_pruning"]["bypasses"]
    assert {"cxr:unadmitted_backend", "cxr:single_pass_selection"} & set(bypasses)
    assert "cxr" not in opted["absorption_pruning"]["counts"]


def test_admitted_line_pruning_only_lowers_final_lines(monkeypatch):
    case = _base_case()
    reference = _run(case)
    monkeypatch.setattr(scope, "line_admission_refusal", lambda: None)
    # A threshold near one drops most lines, so the omission is visible.
    opted = _run(_lines(case, 0.99))
    record = opted["absorption_pruning"]
    if "cxr" not in record["counts"]:
        pytest.skip(f"no final line evaluation was admitted: {record['bypasses']}")
    counts = record["counts"]["cxr"]
    assert counts["kept"] < counts["items"]
    scale = float(np.max(reference["spec"]))
    assert np.all(opted["spec"] <= reference["spec"] + 1e-12 * scale)
    assert np.any(opted["spec"] < reference["spec"])
    # The continuum (host: unadmitted) and characteristic lines stay analog.
    for key in ("brem_wide", "spec_characteristic"):
        np.testing.assert_array_equal(opted[key], reference[key], err_msg=key)
    # Selection and truncation audits score analog lines.
    for key in ("reflection_selection", "line_grid_truncation"):
        if key in reference:
            assert opted[key] == reference[key], key


def test_streamed_blocks_prune_lines_as_the_joined_case(monkeypatch):
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed

    monkeypatch.setattr(scope, "line_admission_refusal", lambda: None)
    case = {
        **_streamable_case(),
        "absorption_pruning": AbsorptionPruning(threshold=0.99, lines=True).to_dict(),
    }
    joined = runner._spectrum_case(
        case, runner._transport_case(case, transport_core="per-electron")
    )
    streamed = run_case_streamed(case, 5, transport_core="per-electron")
    np.testing.assert_allclose(streamed["spec"], joined["spec"], rtol=1e-12, atol=0)
    counts = streamed["absorption_pruning"]["counts"]
    if "cxr" in joined["absorption_pruning"]["counts"]:
        assert counts["cxr"]["items"] == joined["absorption_pruning"]["counts"]["cxr"]["items"]
        assert counts["cxr"]["kept"] == joined["absorption_pruning"]["counts"]["cxr"]["kept"]


def test_single_pass_selection_stays_analog(monkeypatch):
    from pyrite.montecarlo.runner import reflection_cutoff

    sink = scope.new_sink()
    calls = []

    def fake_selection(*_args):
        calls.append("selection")
        return {}, {"model": "x"}, np.ones(3), False

    monkeypatch.setattr(reflection_cutoff, "_line_selection", fake_selection)
    record = AbsorptionPruning(lines=True).to_dict()
    with scope.line_pruning_session({"absorption_pruning": record}, sink):
        spectrum, _record = reflection_cutoff.selected_line_spectrum(
            {}, lambda pilot: None, np.zeros(3)
        )
    assert calls == ["selection"]
    np.testing.assert_array_equal(spectrum, np.ones(3))
    assert sink["bypasses"] == {"cxr:single_pass_selection": 1}


def test_final_lines_is_inert_without_a_line_session():
    from pyrite.montecarlo.spectrum import _escape_pruning

    with scope.final_lines():
        assert _escape_pruning._ACTIVE.get() is None
    continuum_only = {"absorption_pruning": AbsorptionPruning().to_dict()}
    with scope.line_pruning_session(continuum_only, scope.new_sink()), scope.final_lines():
        assert _escape_pruning._ACTIVE.get() is None
