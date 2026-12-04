"""Adaptive chunk budgets for the dense CPU spectrum routes (#1425)."""

import numpy as np
import pytest

from pyrite.montecarlo.runner import chunking
from pyrite.montecarlo.runner.scheduling import case_runtime_plan

BINS = 1_600


@pytest.fixture
def spectrum_case(monkeypatch):
    monkeypatch.delenv("PYRITE_MC_CXR_BUDGET_MB", raising=False)
    policy = chunking._RESOURCE_POLICY
    monkeypatch.setattr(policy, "gpu", False)
    monkeypatch.setattr(policy, "spec_budget_mb", 1920)
    monkeypatch.setattr(policy, "cpu_dense_budget_mb", 4)
    monkeypatch.setattr(policy, "spec_chunk", 0)
    monkeypatch.setattr(policy, "brem_chunk", 0)
    monkeypatch.setattr(chunking._spectrum_mod, "REAL", np.float64)
    return {"E_grid": np.arange(BINS), "E_grid_brem": np.arange(BINS)}


@pytest.mark.parametrize(
    ("model", "coherent", "line_rows", "brem_rows"),
    [
        ("eedl", False, 50_000, 39),
        ("bethe-heitler", True, 104, 39),
        ("bremslib", True, 104, 18_750),
    ],
)
def test_default_budget_follows_scoring_route(spectrum_case, model, coherent, line_rows, brem_rows):
    plan = case_runtime_plan(
        dict(spectrum_case, bremsstrahlung_model=model, coherent_emission=coherent)
    )
    assert plan["spec_chunk"] == line_rows
    assert plan["brem_chunk"] == brem_rows


def test_pinned_chunks_win_over_dense_defaults(spectrum_case, monkeypatch):
    policy = chunking._RESOURCE_POLICY
    monkeypatch.setattr(policy, "spec_chunk", 123)
    monkeypatch.setattr(policy, "brem_chunk", 456)
    case = dict(spectrum_case, coherent_emission=True)
    plan = case_runtime_plan(case)
    assert (plan["spec_chunk"], plan["brem_chunk"]) == (123, 456)
    plan = case_runtime_plan(dict(case, spec_chunk=789, brem_chunk=321))
    assert (plan["spec_chunk"], plan["brem_chunk"]) == (789, 321)


def test_legacy_budget_override_still_applies_to_both_budgets(monkeypatch):
    monkeypatch.setenv("PYRITE_MC_CXR_BUDGET_MB", "32")
    policy = chunking._resolve_runner_resource_policy()
    assert policy.spec_budget_mb == policy.cpu_dense_budget_mb == 32


def test_device_uses_the_shared_budget_for_dense_routes(spectrum_case, monkeypatch):
    policy = chunking._RESOURCE_POLICY
    monkeypatch.setattr(policy, "gpu", True)
    monkeypatch.setattr(policy, "device_budget_bytes", 1920 << 20)
    plan = case_runtime_plan(dict(spectrum_case, coherent_emission=True))
    assert (plan["spec_chunk"], plan["brem_chunk"]) == (50_000, 18_750)


def test_dual_line_scoring_uses_a_small_chunk_only_for_the_coherent_pass(
    spectrum_case, monkeypatch
):
    from pyrite.montecarlo.runner import case_driver

    case = dict(
        spectrum_case,
        crystal="hopg",
        hkl_list=[(0, 0, 2)],
        B_ang2=0.8,
        composition=[("C", 0.1)],
        coherent_emission=True,
    )
    calls = []

    def score(_segments, _grid, *, chunk, coherent, **_kwargs):
        calls.append((coherent, chunk))

    monkeypatch.setattr(case_driver, "mc_cxr_spectrum", score)
    for coherent in (False, True):
        case_driver._cxr_for_segments_once(
            {}, case["E_grid"], case, None, None, None, coherent=coherent
        )
    assert calls == [(False, 50_000), (True, 104)]
