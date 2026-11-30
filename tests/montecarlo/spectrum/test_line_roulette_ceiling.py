"""The screen and weighted reduction must share the ceiling keep window.

Validation: line-scoring-roulette
Validation: reflection-yield-tolerance-selector
"""

import numpy as np
import pytest

from pyrite._line_roulette import LineRoulette
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.emission_adapters import EmissionBatch
from pyrite.montecarlo.runner.line_roulette import LineScreen


@pytest.mark.parametrize("multipart", [False, True])
@pytest.mark.parametrize("floor", [0.25, 1.0])
@pytest.mark.parametrize("block_size", [2, 6])
def test_v1_ceiling_screen_and_weighted_score_share_domain(
    monkeypatch, multipart, floor, block_size
):
    """A resonance above the short axis still contributes its tail to scoring."""
    masses = np.array([[8.0, 4.0, 1.0, 0.0, 6.0, 2.0], [2.0, 6.0, 1.0, 4.0, 0.0, 1.0]])
    near = np.array([[1.0, 0.0, 1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]])
    n = masses.shape[1]
    case = {
        "seed": 7,
        "line_roulette": LineRoulette(floor=floor, pilot_histories=2).to_dict(),
    }
    parts = tuple({**case, "test_part": i} for i in range(2)) if multipart else (case,)
    grid = np.array([500.0, 2000.0])
    audit = {"start_eV": 500.0, "stop_eV": 2000.0, "ceiling_eV": 8000.0, "n_electrons": n}

    def score(segments, energy, selected_case, *_args, Ne, truncation_audit=None, **_kwargs):
        ids = segments["electron_id"]
        index = selected_case.get("test_part", 0)
        # A ceiling-aware scorer keeps both near and far resonances. A call
        # without the ceiling would instead discard the far-resonance tail.
        domain = (
            masses[index] if (truncation_audit or {}).get("ceiling_eV") == 8000.0 else near[index]
        )
        per_primary = np.bincount(ids, weights=domain[ids], minlength=Ne)
        if truncation_audit is not None:
            truncation_audit["line_mass"] = float(per_primary.sum())
            if "n_electrons" in truncation_audit:
                truncation_audit["electron_mass"] = per_primary
            if truncation_audit.get("mass_only"):
                return np.zeros_like(energy)
        return np.full_like(energy, per_primary.sum() / Ne)

    monkeypatch.setattr(runner, "_cxr_for_segments", score)
    screen = LineScreen(case, n)
    spectrum = np.zeros_like(grid)
    for start in range(0, n, block_size):
        batch = EmissionBatch(
            {"electron_id": np.arange(start, min(start + block_size, n))},
            grid,
            case,
            None,
            electron_limit=n,
            truncation_audit=audit,
        )
        spectrum += screen.score_parts(batch, parts)

    expected_mass = masses.sum(axis=0) if multipart else masses[0]
    np.testing.assert_array_equal(screen.mass, expected_mass)
    np.testing.assert_array_equal(audit["electron_mass"], expected_mass)
    assert audit["line_mass"] == expected_mass.sum()
    weighted = expected_mass @ (screen.kept / screen.probability)
    np.testing.assert_allclose(spectrum, weighted / n)
    assert screen.record()["line_mass_estimate"] == pytest.approx(weighted)
    if floor == 1.0:
        np.testing.assert_allclose(spectrum, expected_mass.mean())
