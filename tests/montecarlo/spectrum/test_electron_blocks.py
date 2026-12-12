"""Electron-aligned segment blocks for over-budget line sums (#192)."""

import sys
from dataclasses import replace

import numpy as np
import pytest

from pyrite._backend import BACKEND
from pyrite.campaign.config import material_sweep
from pyrite.campaign.sweep import build_cases
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import electron_blocks as blocks
from pyrite.montecarlo.spectrum.cxr._attribution import merge_cxr_attribution
from tests.helpers import scaled_rtol


def _segments(ids):
    ids = np.asarray(ids)
    return {
        "electron_id": ids,
        "L_ang": np.arange(ids.size, dtype=float),
        "r_mid": np.arange(3 * ids.size, dtype=float).reshape(ids.size, 3),
        "Ne": 99,
    }


@pytest.mark.parametrize("ids", [[0, 0, 1, 1, 1, 2, 3, 3, 4, 5], [3, 0, 1, 3, 0, 2, 1, 5, 4, 1]])
def test_blocks_partition_rows_without_splitting_electrons(ids):
    segments = _segments(ids)
    parts = list(blocks.iter_electron_blocks(segments, 3))
    assert 1 < len(parts) <= 3
    rows = np.concatenate([part["L_ang"] for part in parts])
    assert sorted(rows) == list(segments["L_ang"])
    owners = [set(part["electron_id"].tolist()) for part in parts]
    assert all(a.isdisjoint(b) for i, a in enumerate(owners) for b in owners[i + 1 :])
    for part in parts:
        assert part["Ne"] == 99
        np.testing.assert_array_equal(part["r_mid"][:, 0], 3 * part["L_ang"])
        assert np.all(np.diff(part["L_ang"]) > 0)  # original order kept


def test_one_block_is_the_input_itself(monkeypatch):
    def unexpected_download(_segments):
        pytest.fail("identity split should not inspect electron IDs")

    monkeypatch.setattr(blocks, "_electron_ids", unexpected_download)
    segments = _segments([0, 1, 2])
    assert list(blocks.iter_electron_blocks(segments, 1)) == [segments]


def test_single_electron_is_never_split():
    parts = list(blocks.iter_electron_blocks(_segments([7] * 5), 4))
    assert len(parts) == 1 and parts[0]["L_ang"].size == 5


@pytest.mark.hardware
@pytest.mark.skipif(BACKEND.name != "cuda", reason="requires CUDA scoring")
@pytest.mark.parametrize(
    ("ids", "n_blocks", "cone", "fallback"),
    [
        ([0, 0, 2, 2, 2, 5, 9, 10, 10], 2, None, False),
        ([0, 0, 2, 2, 2, 5, 9, 10, 10], 16, None, False),
        ([7] * 9, 16, None, False),
        (np.repeat(np.arange(2800), 3), 5, None, False),
        ([0, 4, 2, 9, 2, 5, 3, 10, 10], 3, None, True),
        ([1, 1, 2, 4, 4], 4, {"parent_range": (1, 5)}, True),
    ],
)
def test_cuda_block_boundaries_match_host(ids, n_blocks, cone, fallback, monkeypatch):
    cp = BACKEND.cp
    host = _segments(np.asarray(ids, dtype=np.int64) + (1 << 33) if cone is None else ids)
    if cone is not None:
        host["cone_split"] = cone
    expected = list(blocks.iter_electron_blocks(host, n_blocks))
    device = {
        key: cp.asarray(value) if isinstance(value, np.ndarray) else value
        for key, value in host.items()
    }
    downloads = []
    download = blocks._electron_ids

    def observe(segments):
        downloads.append(True)
        return download(segments)

    monkeypatch.setattr(blocks, "_electron_ids", observe)
    actual = list(blocks.iter_electron_blocks(device, n_blocks))
    assert bool(downloads) == fallback
    for part, ref in zip(actual, expected, strict=True):
        for key in ("electron_id", "L_ang", "r_mid"):
            np.testing.assert_array_equal(cp.asnumpy(part[key]), ref[key])
        assert part.get("cone_split") == ref.get("cone_split")
        assert part["Ne"] == ref["Ne"]


@pytest.mark.parametrize("ids", [[0, 0, 1, 1, 1, 2, 3, 3, 4, 5], [3, 0, 1, 3, 0, 2, 1, 5, 4, 1]])
def test_sized_blocks_follow_each_request_without_splitting_electrons(ids):
    segments = _segments(ids)
    sizes = iter([2, 4, 1, 99])
    parts = list(blocks.iter_sized_electron_blocks(segments, lambda: next(sizes)))
    # Cut before the electron owning the target row; electron 3 (rows 6-7) is
    # larger than its one-row request, so it goes whole.
    owners = [sorted(set(part["electron_id"].tolist())) for part in parts]
    assert owners == [[0], [1, 2], [3], [4, 5]]
    rows = np.concatenate([part["L_ang"] for part in parts])
    assert sorted(rows) == list(segments["L_ang"])
    for part in parts:
        assert part["Ne"] == 99
        np.testing.assert_array_equal(part["r_mid"][:, 0], 3 * part["L_ang"])
        assert np.all(np.diff(part["L_ang"]) > 0)


def test_a_population_within_the_first_request_is_the_input_itself():
    segments = _segments([0, 1, 2])
    assert list(blocks.iter_sized_electron_blocks(segments, lambda: 3)) == [segments]


@pytest.mark.parametrize("parent_range", [None, (1, 5)])
def test_sized_blocks_give_each_cone_copy_parent_to_one_block(parent_range):
    record = {"weight": None} if parent_range is None else {"parent_range": parent_range}
    segments = {**_segments([1, 1, 2, 4, 4]), "cone_split": record}
    parts = list(blocks.iter_sized_electron_blocks(segments, lambda: 2))
    ranges = [part["cone_split"]["parent_range"] for part in parts]
    low, high = parent_range or (0, sys.maxsize)
    # Contiguous over the caller's range, parent 3 (no primary row) included.
    assert ranges[0][0] == low and ranges[-1][1] == high
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:], strict=False))
    for part, (first, last) in zip(parts, ranges, strict=True):
        assert all(first <= i < last for i in part["electron_id"])
    assert segments["cone_split"] is record and record.get("parent_range") == parent_range


def test_block_count_follows_headroom():
    per = blocks.CXR_DEVICE_BYTES_PER_SEGMENT
    assert blocks.electron_block_count(1_000, None) == 1
    assert blocks.electron_block_count(1_000, 1_000 * per) == 1
    assert blocks.electron_block_count(1_000, 1_000 * per // 3) == 4
    assert blocks.electron_block_count(1_000, 0) == blocks.MAX_ELECTRON_BLOCKS
    assert blocks.electron_block_count(10**12, 1) == blocks.MAX_ELECTRON_BLOCKS


def test_audit_restore_undoes_partial_accumulation():
    audit = {"start_eV": 1.0, "line_mass": 2.0, "collect": [("a",)]}
    saved = blocks.snapshot_audit(audit)
    audit["line_mass"] = 5.0
    audit["mass_above"] = 1.0
    audit["collect"].append(("b",))
    blocks.restore_audit(audit, saved)
    assert audit == {"start_eV": 1.0, "line_mass": 2.0, "collect": [("a",)]}
    blocks.restore_audit(None, blocks.snapshot_audit(None))


def test_audit_restore_truncates_appended_attribution():
    audit = {"start_eV": 1.0, "attribute": {"top": 2}}
    saved = blocks.snapshot_audit(audit)
    audit.setdefault("attribution", []).append({"mass": 1.0})
    blocks.restore_audit(audit, saved)
    assert audit["attribution"] == []
    assert audit["attribute"] == {"top": 2}


@pytest.fixture(scope="module")
def small_transport():
    sweep = material_sweep("hbn")
    # Fixed families: block additivity, not selection, is under test (#1301).
    sweep = replace(sweep, beam=replace(sweep.beam, energy_keV=100.0), n_families=2)
    case = build_cases(sweep, n_electrons=6, n_electrons_brem=6)[0]
    return case, runner._transport_case(case, transport_core="lockstep")


_LINES_ONCE = runner._cxr_for_segments_once


def _once(case, tp, segments, audit=None):
    return _LINES_ONCE(
        segments,
        tp["E_grid"],
        case,
        tp["n_hat"],
        case.get("abs_layers"),
        tp.get("groove"),
        coherent=False,
        Ne=tp["Ne_lines"],
        truncation_audit=audit,
    )


def test_electron_blocks_add_to_the_whole_line_sum(small_transport):
    case, tp = small_transport
    whole = np.asarray(_once(case, tp, tp["segs"]))
    assert whole.sum() > 0.0
    split = sum(
        np.asarray(_once(case, tp, part)) for part in blocks.iter_electron_blocks(tp["segs"], 3)
    )
    # Splitting only reorders the per-bin sum of line contributions: a few
    # REAL-precision adds per bin (observed on CUDA-fp32: ~2 eps).
    np.testing.assert_allclose(
        split, whole, rtol=scaled_rtol(1e-10, eps_multiple=16), atol=1e-12 * whole.max()
    )


def test_block_oom_doubles_blocks_and_restores_the_audit(monkeypatch, small_transport):
    case, tp = small_transport
    expected = np.asarray(_once(case, tp, tp["segs"]))
    calls = []

    class FakeOOM(MemoryError):
        pass

    def once(segments, **kwargs):
        calls.append(segments["L_ang"].size)
        kwargs["truncation_audit"]["line_mass"] = kwargs["truncation_audit"].get("line_mass", 0) + 1
        if len(calls) == 1:
            raise FakeOOM
        return _once(case, tp, segments)

    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(runner.case_driver, "device_headroom_bytes", lambda: 1)
    monkeypatch.setattr(runner.case_driver, "electron_block_count", lambda n, headroom: 2)
    monkeypatch.setattr(runner, "_is_gpu_oom", lambda error: isinstance(error, FakeOOM))
    monkeypatch.setattr(runner.case_driver, "_cxr_for_segments_once", once)
    audit = {"start_eV": 50.0}
    spec = runner._cxr_for_segments(
        tp["segs"],
        tp["E_grid"],
        case,
        tp["n_hat"],
        None,
        None,
        coherent=False,
        Ne=tp["Ne_lines"],
        truncation_audit=audit,
    )
    # Same reordering argument as the whole-line sum above.
    np.testing.assert_allclose(
        spec, expected, rtol=scaled_rtol(1e-10, eps_multiple=16), atol=1e-12 * expected.max()
    )
    n_blocks = len(calls) - 1
    assert 2 < n_blocks <= 4  # first block failed at 2, retried at 4
    assert audit["line_mass"] == n_blocks  # the failed attempt was undone


def test_cpu_and_coherent_sums_are_never_split(monkeypatch, small_transport):
    case, tp = small_transport
    seen = []
    monkeypatch.setattr(
        runner.case_driver, "_cxr_for_segments_once", lambda segments, **kw: seen.append(segments)
    )
    monkeypatch.setattr(runner.case_driver, "electron_block_count", lambda n, headroom: 4)
    # Pin the CPU policy: a device session would otherwise split this call.
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", False)
    runner._cxr_for_segments(
        tp["segs"], tp["E_grid"], case, tp["n_hat"], None, None, coherent=False
    )
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(runner.case_driver, "device_headroom_bytes", lambda: 1)
    runner._cxr_for_segments(tp["segs"], tp["E_grid"], case, tp["n_hat"], None, None, coherent=True)
    # A device session stages a copy of the rows, so compare sizes, not identity.
    assert [part["L_ang"].size for part in seen] == [tp["segs"]["L_ang"].size] * 2


def test_line_attribution_accounts_for_the_whole_line_mass(small_transport):
    """#201 diagnostic: per-electron masses sum to the audited line mass, the
    per-electron tails to the audited upper-edge bound, and the kept lines are
    the heaviest; the spectrum is unchanged."""
    case, tp = small_transport
    grid = np.asarray(tp["E_grid"])
    stop = float(grid[-1])
    audit = {
        "start_eV": float(grid[0]),
        "stop_eV": stop,
        "attribute": {"top": 5, "stop_eV": stop},
    }
    spec = np.asarray(_once(case, tp, tp["segs"], audit))
    np.testing.assert_array_equal(spec, np.asarray(_once(case, tp, tp["segs"])))
    merged = merge_cxr_attribution(audit["attribution"], 5)
    np.testing.assert_allclose(
        merged["electron_mass"].sum(),
        float(audit["line_mass"]),
        rtol=scaled_rtol(1e-9, eps_multiple=16),
    )
    np.testing.assert_allclose(
        merged["electron_tail"].sum(),
        float(audit["mass_above"]),
        rtol=scaled_rtol(1e-9, eps_multiple=16),
    )
    assert set(merged["electron_ids"]) <= set(range(tp["Ne_lines"]))
    for rank in ("mass", "tail"):
        lines = merged[f"lines_by_{rank}"]
        assert lines[rank].size == 5 and np.all(np.diff(lines[rank]) <= 0)
        # One REAL-precision product per line.
        np.testing.assert_allclose(
            lines["mass"],
            lines["weight"] * lines["width_eV"],
            rtol=scaled_rtol(1e-12, eps_multiple=4),
        )
        assert np.all(lines["A2"] > 0) and np.all(lines["T_abs"] <= 1.0)


def _force_gpu_blocks(monkeypatch, count):
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(blocks, "device_headroom_bytes", lambda: 1)
    monkeypatch.setattr(blocks, "electron_block_count", lambda n, headroom: count)


def test_score_blocks_double_on_oom_and_restart_the_sum(monkeypatch):
    class FakeOOM(MemoryError):
        pass

    segments = {"L_ang": np.ones(8), "elec_id": np.repeat(np.arange(4), 2), "Ne": 4}
    sizes = []

    def score(block):
        sizes.append(block["L_ang"].size)
        if len(sizes) == 1:
            raise FakeOOM
        return block["L_ang"].sum()

    _force_gpu_blocks(monkeypatch, 2)
    monkeypatch.setattr(runner, "_is_gpu_oom", lambda error: isinstance(error, FakeOOM))
    assert blocks.score_in_electron_blocks(score, segments) == 8.0
    assert sizes == [4, 2, 2, 2, 2]


def test_score_blocks_reraise_unrelated_errors(monkeypatch):
    segments = {"L_ang": np.ones(2), "elec_id": np.arange(2), "Ne": 2}

    def score(block):
        raise ValueError("not an allocation failure")

    _force_gpu_blocks(monkeypatch, 2)
    with pytest.raises(ValueError, match="not an allocation"):
        blocks.score_in_electron_blocks(score, segments)


@pytest.mark.parametrize(
    "scorer, energy_key",
    [
        (runner._characteristic_from_segments, "E_grid"),
        (runner._brem_wide_from_segments, "E_brem"),
    ],
)
def test_background_blocks_add_to_the_whole_spectrum(
    monkeypatch, small_transport, scorer, energy_key
):
    """Blocks keep ``Ne`` normalization, so their spectra sum to the whole."""
    case, tp = small_transport
    args = (tp["segs"], tp[energy_key], case, tp["n_hat"], case.get("abs_layers"))
    kwargs = {"groove": tp.get("groove"), "Ne": tp["Ne_brem"]}
    whole = np.asarray(scorer(*args, **kwargs))
    assert whole.sum() > 0.0
    _force_gpu_blocks(monkeypatch, 3)
    split = np.asarray(scorer(*args, **kwargs))
    np.testing.assert_allclose(
        split, whole, rtol=scaled_rtol(1e-10, eps_multiple=16), atol=1e-12 * whole.max()
    )


def test_per_electron_brem_band_weights_split_into_electron_blocks(monkeypatch, small_transport):
    """The adaptive monitor's per-electron brem measure is blocked too (#1320).

    Each electron's band integral comes from the one block that holds all its
    rows, in their original order, and every other block adds zero to it.
    """
    case, tp = small_transport
    E_brem = tp["E_brem"]
    weights = np.linspace(0.5, 1.5, E_brem.size)

    def measure():
        return np.asarray(
            runner._brem_wide_from_segments(
                tp["segs"],
                E_brem,
                case,
                tp["n_hat"],
                case.get("abs_layers"),
                Ne=tp["Ne_brem"],
                electron_band_weights=weights,
            )
        )

    whole = measure()
    assert whole.shape == (tp["Ne_brem"],) and whole.sum() > 0.0
    sizes = []
    original = blocks.iter_electron_blocks

    def counted(segments, n_blocks):
        for part in original(segments, n_blocks):
            sizes.append(part["L_ang"].size)
            yield part

    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(blocks, "device_headroom_bytes", lambda: 1)
    monkeypatch.setattr(blocks, "electron_block_count", lambda n, headroom: 3)
    monkeypatch.setattr(blocks, "iter_electron_blocks", counted)
    split = measure()
    assert len(sizes) > 1
    np.testing.assert_array_equal(split, whole)


def test_block_capacity_reuses_only_a_comfortably_capped_driver_query(monkeypatch):
    from types import SimpleNamespace

    from pyrite.montecarlo.runner import electron_blocks as blocks

    probes = []
    gib = 1 << 30
    pool = SimpleNamespace(total_bytes=lambda: gib, get_limit=lambda: 3 * gib, used_bytes=lambda: 5)
    runtime = SimpleNamespace(memGetInfo=lambda: (probes.append(1) or 4 * gib, 8 * gib))
    cp = SimpleNamespace(
        get_default_memory_pool=lambda: pool, cuda=SimpleNamespace(runtime=runtime)
    )
    monkeypatch.setattr(blocks, "BACKEND", SimpleNamespace(cp=cp))
    with blocks.block_device_capacity():
        assert blocks.device_headroom_bytes() == 3 * gib - 5
        pool.used_bytes = lambda: 80
        assert blocks.device_headroom_bytes() == 3 * gib - 80
        assert len(probes) == 1
        pool.get_limit = lambda: 5 * gib
        assert blocks.device_headroom_bytes() == 5 * gib - 80
        assert len(probes) == 2
        pool.get_limit = lambda: 0
        assert blocks.device_headroom_bytes() == 5 * gib - 80
        assert len(probes) == 3
    pool.get_limit = lambda: gib
    assert blocks.device_headroom_bytes() == gib - 80
    assert len(probes) == 4
