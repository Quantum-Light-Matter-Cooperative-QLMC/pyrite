"""Fixed-prefix and whole-family invariants of the #2087 admission screen."""

import numpy as np
import pytest
from scipy.stats import t

from checks import hard_brem_admission_2087 as screen
from checks.hard_brem_admission_2087 import EDGES, assess, audit_screen, readback_debit, root_scores
from pyrite._util.hashing import canonical_json_digest, file_sha256


def test_late_dominant_family_reverses_an_early_pass():
    # Equiprobable 0.9 and 1.1 plus an independent 4000 with probability
    # 1/16384. This fixed path hides the entire rare component until the end.
    values = np.tile([0.9, 1.1], 8192)
    values[-1] += 4000
    truth = 1 + 4000 / len(values)
    early = assess(values[:8192], allowance=0.1, debit=0.0)
    assert early["failed"] == []
    assert truth - early["mean"] > 0.1
    final = assess(values, allowance=0.1, debit=0.0)
    assert final["mean"] == pytest.approx(truth)
    assert final["largest_centered_root_ordinal"] == 16384
    assert final["centered_variance_share"] > 0.999
    assert set(final["failed"]) == {"width", "vov", "share"}


def test_analog_comparison_and_readback_are_separate_gates():
    values = np.tile([0.99, 1.01], 256)
    accepted = assess(values, allowance=0.1, debit=0.0, analog=(10.0, 0.01))
    assert accepted["failed"] == []
    # Equal central values still fail if the independent comparison is too noisy.
    assert assess(values, allowance=0.1, debit=0.0, analog=(10.0, 0.4))["failed"] == ["analog"]
    assert assess(values, allowance=0.1, debit=0.1)["failed"] == ["width"]
    assert assess(np.ones(8), allowance=1, debit=0)["failed"]


def test_tier_a_retains_the_four_look_multiplicity_budget():
    values = np.tile([0.0, 2.0], 256)
    # This width would pass if the two unaffordable looks were reclaimed.
    n = values.size
    critical = t.ppf(1 - 0.01 / (2 * 4 * np.array([2, 4])), n - 1)
    allowance = critical.mean() / np.sqrt(n - 1)
    row = assess(values, allowance=allowance, debit=0)
    assert row["failed"] == ["width"]
    assert row["allowance_fraction"] == pytest.approx(critical[1] / critical.mean())
    assert row["guarded_vov"] == pytest.approx(1 / n)
    assert row["centered_variance_share"] == pytest.approx(1 / n)


def test_readback_uses_the_separately_scored_band_and_exact_written_density(tmp_path):
    # Keep the band contiguous. Stacking with the bins before reduction
    # changes the summation order on the original 25308_2 evidence.
    integrated = np.full(512, 2**-54)
    integrated[0] = 1.0
    resolved = np.column_stack((integrated, np.zeros((512, 2))))
    density = resolved.mean(axis=0) / np.diff(EDGES)
    path = tmp_path / "spectrum.npz"
    np.savez(path, energy_edges_eV=EDGES, bin_mean_photons_per_eV_sr_root=density)
    debit = readback_debit(path, integrated, resolved)
    expected = integrated.mean() - resolved.mean(axis=0)[0]
    assert expected > 0
    np.testing.assert_array_equal(debit, [expected, 0, 0, 0])
    density[:2] = density[1::-1]
    np.savez(path, energy_edges_eV=EDGES, bin_mean_photons_per_eV_sr_root=density)
    with pytest.raises(ValueError, match="density"):
        readback_debit(path, integrated, resolved)


def test_root_rows_must_agree_before_pooling_even_if_means_match(tmp_path):
    grid = np.linspace(5e6, 20e6, 16)
    path = tmp_path / "whole-roots.npz"
    resolved = np.array([[2.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    np.savez(path, scorer_grid_eV=grid, integrated=[1.0, 4.0], resolved=resolved)
    with pytest.raises(ValueError, match="family"):
        root_scores(path, 2, canonical_json_digest(grid.tolist()))


def test_missing_or_corrupt_attempt_cannot_be_admitted(tmp_path):
    with pytest.raises(FileNotFoundError):
        audit_screen(tmp_path)
    directory = tmp_path / "25757_0"
    directory.mkdir()
    (directory / "design.env").write_text("seeds=(1 2 3)")
    altered = file_sha256(directory / "design.env")
    (directory / "SHA256SUMS").write_text(f"{altered}  design.env\n")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        audit_screen(tmp_path)


def test_allocations_include_overhead_and_every_gpu_task(tmp_path):
    receipt = tmp_path / "sacct.txt"
    header = "JobID|State|ElapsedRaw|ExitCode|AllocTRES\n"
    rows = "".join(f"9_{i}|COMPLETED|4800|0:0|cpu=4,gres/gpu=1\n" for i in range(3))
    receipt.write_text(header + rows)
    attempts = [dict(through_write_s=4500)] * 3
    digest = file_sha256(receipt)
    assert screen._allocated_hours(receipt, 9, attempts, (digest, 14400)) == 4
    with pytest.raises(ValueError, match="overhead"):
        screen._allocated_hours(receipt, 9, attempts, (digest, 14399))
    for original, invalid in [
        ("9_2", "9_1"),
        ("4800", "4400"),
        ("COMPLETED", "TIMEOUT"),
        ("gpu=1", "gpu=10"),
    ]:
        receipt.write_text(header + rows.replace(original, invalid))
        with pytest.raises(ValueError, match="Slurm"):
            screen._allocated_hours(receipt, 9, attempts, (file_sha256(receipt), 14400))
    with pytest.raises(ValueError, match="digest"):
        screen._allocated_hours(receipt, 9, attempts, (digest, 14400))


@pytest.mark.parametrize("design", [screen.TIER_A, screen.TIER_B], ids=["A", "B"])
def test_receipt_requires_the_frozen_seed_block_and_both_ordered_looks(tmp_path, design):
    seed = design.seeds[0]
    (tmp_path / "exits.tsv").write_text(f"{seed}\t0\n")
    (tmp_path / "device.csv").write_text("NVIDIA GeForce RTX 5080")
    (tmp_path / "provenance.txt").write_text("\n".join(screen.PROVENANCE))
    for name in ("screen.sbatch", "launcher.sbatch"):
        (tmp_path / name).write_text("sealed")
    looks = [dict(roots=n, acquisition_seconds=i + 1) for i, n in enumerate(design.looks)]
    report = dict(
        arm="cone",
        backend="cuda",
        real_dtype="float64",
        seed=seed,
        revision=screen.REVISION,
        units="photons/sr/original root",
        grid_sha256=screen.GRID,
        bin_edges_eV=EDGES.tolist(),
        block=design.block,
        roots=design.looks[-1],
        counts=dict(copies=12, primary_rows=34),
        looks=looks,
        process_through_write_s=3,
    )
    screen._check_attempt(tmp_path, report, seed, design)
    for change in (dict(seed=design.seeds[1]), dict(block=2 * design.block)):
        with pytest.raises(ValueError, match="identity"):
            screen._check_attempt(tmp_path, report | change, seed, design)
    for wrong in (looks[1:], looks[::-1]):
        with pytest.raises(ValueError, match="looks"):
            screen._check_attempt(tmp_path, report | dict(looks=wrong), seed, design)


@pytest.mark.parametrize("design", [screen.TIER_A, screen.TIER_B], ids=["A", "B"])
def test_one_failed_attempt_vetoes_admission_but_cannot_hide_later_damage(
    tmp_path, monkeypatch, design
):
    results = []
    for i, seed in enumerate(design.seeds):
        directory = tmp_path / f"{design.job}_{i}"
        directory.mkdir()
        (directory / "design").write_text("frozen")
        (directory / "score").write_text(str(seed))
        for name, entry in (("SHA256SUMS", "design"), ("RESULT-SHA256", "score")):
            (directory / name).write_text(f"{file_sha256(directory / entry)}  {entry}\n")
        results.append(file_sha256(directory / "RESULT-SHA256"))
    synthetic = design._replace(
        inputs=file_sha256(directory / "SHA256SUMS"), results=tuple(results)
    )
    if design.allocation is not None:
        receipt = tmp_path / "sacct.txt"
        receipt.write_text(
            "JobID|State|ElapsedRaw|ExitCode|AllocTRES\n"
            + "".join(f"{design.job}_{i}|COMPLETED|2406|0:0|gres/gpu=1\n" for i in range(3))
        )
        synthetic = synthetic._replace(allocation=(file_sha256(receipt), design.allocation[1]))
    failed = set()

    def replay(path, seed, inputs, outputs, frozen):
        assert frozen == synthetic
        assert (path / "score").read_text() == str(seed)
        return dict(passed=seed not in failed, through_write_s=2400)

    monkeypatch.setattr(screen, "_replay", replay)
    assert audit_screen(tmp_path, synthetic)["admitted"] is True
    failed.add(design.seeds[0])
    report = audit_screen(tmp_path, synthetic)
    assert report["admitted"] is False
    assert report["recurring_gpu_hours"] == 2
    if design.allocation is not None:
        assert report["allocated_gpu_hours"] == 7218 / 3600
    (directory / "score").write_text("altered")
    with pytest.raises(ValueError, match="score"):
        audit_screen(tmp_path, synthetic)
