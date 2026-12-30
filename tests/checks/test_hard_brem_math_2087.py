"""A faster mismatched run cannot reprice the hard-brem screen."""

import json

import numpy as np
import pytest

from checks import hard_brem_math_2087 as bench
from pyrite._util.hashing import canonical_json_digest, file_sha256

GRID = np.array([5e6, 10e6, 15e6, 20e6])


@pytest.fixture(autouse=True)
def _test_grid(monkeypatch):
    monkeypatch.setattr(bench, "GRID", canonical_json_digest(GRID.tolist()))


def _receipt(path, mode, elapsed, *, shifted=False):
    path.mkdir()
    resolved = np.tile([1.0, 2.0, 3.0], (bench.ROOTS, 1))
    if shifted:
        # Same means and integrated score. Two individual families changed.
        resolved[0, :2] += [-1, 1]
        resolved[1, :2] += [1, -1]
    np.savez(
        path / "whole-roots.npz",
        integrated=resolved.sum(axis=1),
        resolved=resolved,
        scorer_grid_eV=GRID,
    )
    return dict(
        seed=bench.SEEDS[0],
        mode=mode,
        revision="test",
        backend="cuda",
        arm="cone",
        real_dtype="float64",
        fast_model="test-fast",
        block=512,
        roots=bench.ROOTS,
        grid_sha256=bench.GRID,
        counts={"copies": 5, "primary_rows": 100, "copy_rows": 15},
        dispatch={"scored_rows": 460, "compound_launches": 8},
        root_scores_sha256=file_sha256(path / "whole-roots.npz"),
        process_through_write_s=elapsed,
        scoring_s=elapsed * 0.5,
    )


def test_speedup_requires_exact_family_scores_and_work_counts(tmp_path):
    base = _receipt(tmp_path / "reproducible", "reproducible", 2.0)
    fast = _receipt(tmp_path / "fast", "fast", 1.0)
    assert bench.compare(tmp_path, base, fast)["speedup"] == 2
    fast["counts"]["copy_rows"] += 1
    assert bench.compare(tmp_path, base, fast)["speedup"] is None


def test_same_mean_and_integral_do_not_prove_paired_parity(tmp_path):
    base = _receipt(tmp_path / "reproducible", "reproducible", 2.0)
    fast = _receipt(tmp_path / "fast", "fast", 1.0, shifted=True)
    row = bench.compare(tmp_path, base, fast)
    assert row["speedup"] is None
    assert row["changed_families"] == 2
    assert row["max_abs_delta"] == [0, 1, 1, 0]


@pytest.mark.parametrize(
    "change",
    [
        {"seed": 1},
        {"revision": "other"},
        {"mode": "reproducible"},
        {"block": 2048},
        {"backend": "rocm"},
        {"real_dtype": "float32"},
        {"fast_model": "another-model"},
        {"process_through_write_s": np.nan},
    ],
)
def test_incomparable_measurements_are_rejected(tmp_path, change):
    base = _receipt(tmp_path / "reproducible", "reproducible", 2.0)
    fast = _receipt(tmp_path / "fast", "fast", 1.0)
    with pytest.raises(ValueError, match="unmatched"):
        bench.compare(tmp_path, base, {**fast, **change})


def test_corrupt_scores_and_unsealed_scorer_are_rejected(tmp_path):
    base = _receipt(tmp_path / "reproducible", "reproducible", 2.0)
    fast = _receipt(tmp_path / "fast", "fast", 1.0)
    path = tmp_path / "fast/whole-roots.npz"
    path.write_text(json.dumps({"seed": 1}))
    with pytest.raises(ValueError, match="digest"):
        bench.compare(tmp_path, base, fast)
    with pytest.raises(ValueError, match="scorer"):
        bench.load_scorer(path)


@pytest.mark.parametrize("block", [1024, 2048])
def test_larger_blocks_must_score_the_same_work(tmp_path, block):
    base = _receipt(tmp_path / "reproducible", "reproducible", 2.0)
    variant = f"block-{block}"
    candidate = _receipt(tmp_path / variant, "reproducible", 1.0)
    candidate.update(variant=variant, block=block)
    assert bench.compare(tmp_path, base, candidate, variant)["speedup"] == 2
    candidate["dispatch"]["scored_rows"] -= 1
    assert bench.compare(tmp_path, base, candidate, variant)["speedup"] is None
    candidate["block"] = 512
    with pytest.raises(ValueError, match="unmatched"):
        bench.compare(tmp_path, base, candidate, variant)


def test_nvrtc_trial_only_compiles_the_compound_band_and_leaves_transport_alone():
    from pyrite.montecarlo.spectrum import _brem_compound_shared as compound

    class Compiler:
        @staticmethod
        def RawKernel(source, name, *, options):
            return name, options

    kwargs = (2, True, "shared_each", "single")
    original = compound._kernel
    _, usual = original(Compiler, "compound_band", *kwargs)
    with bench.band_compiler_trial():
        assert compound._kernel(Compiler, "compound_band", *kwargs) == (
            "compound_band",
            (*usual, "--use_fast_math"),
        )
        assert compound._kernel(Compiler, "compound_spectrum", *kwargs) == (
            "compound_spectrum",
            usual,
        )
    assert compound._kernel is original
    assert original(Compiler, "compound_band", *kwargs) == ("compound_band", usual)


def test_diagnostic_orders_balance_all_four_positions():
    orders = [bench._order(index, diagnostics=True) for index in range(len(bench.SEEDS))]
    for position in zip(*orders, strict=True):
        assert set(position) == {"reproducible", "nvrtc", "block-1024", "block-2048"}
