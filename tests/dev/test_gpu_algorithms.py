"""Engineering gates for the paired GPU audit, independent of a GPU allocation."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from checks.gpu_algorithms import compare, workloads
from checks.thread_pipeline_integration import _digest
from pyrite._precision import Precision
from pyrite.montecarlo.runner import stream_sizing
from pyrite.montecarlo.spectrum import _brem_primary_bands as bands
from pyrite.montecarlo.spectrum.cxr import _line_tables
from pyrite.montecarlo.transport import photon_navigation


def test_rotating_pairs_balance_all_offsets_in_the_pool_release_cycle():
    assert [compare._pair_order(i, False) for i in range(8)] == [
        ("base", "trial"),
        ("trial", "base"),
    ] * 4
    for i in range(-compare.WARMUPS, 0):
        assert compare._pair_order(i, True) == compare._pair_order(i, False)
    calls = [arm for i in range(24) for arm in compare._pair_order(i, True)]
    for offset in range(8):
        assert Counter(calls[offset::8]) == {"base": 3, "trial": 3}


def test_gpu_controls_restore_previous_work_only_in_baseline(monkeypatch):
    monkeypatch.setattr(workloads, "xp", np)
    monkeypatch.setattr(_line_tables, "xp", np)
    monkeypatch.setattr(bands, "xp", np)
    monkeypatch.delenv("PYRITE_FERRITE_CXR", raising=False)
    settings = Precision(
        target_rse=0.1, min_histories=100, max_histories=512, observables=("brem",)
    )
    weights = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    energies = np.full(workloads.N_RAYS, 6400.0)

    def work():
        return (
            stream_sizing._device_first_stop(settings, 512),
            tuple(bands._fused_band_launch(weights, weights)[1]),
            _line_tables.line_table_values(10, 8),
            photon_navigation._rate_energies(energies)[0].size,
        )

    assert work() == (134, (1, 4), 180, 1)
    with workloads.earlier_work():
        assert work() == (512, (0, 4), 320, workloads.N_RAYS)
    assert work() == (134, (1, 4), 180, 1)


def test_gpu_comparison_checks_every_scientific_field():
    ref = dict(E_grid=np.arange(4.0), spec=np.arange(4.0), seed=17)

    def validate(track, **edits):
        out = {"base": ref, "trial": dict(ref, **edits)}
        return compare.validate(track, out, {arm: _digest(d) for arm, d in out.items()})

    assert validate("standard") == {"changed": []}
    close = ref["spec"] * (1 + 1e-8)
    with pytest.raises(RuntimeError, match="Standard scientific"):
        validate("standard", spec=close)
    assert validate("fast", spec=close)["changed"] == ["spec"]
    with pytest.raises(RuntimeError, match="outside"):
        validate("fast", seed=18)
    with pytest.raises(RuntimeError, match="exceeded"):
        validate("fast", spec=ref["spec"] * 1.01)
    with pytest.raises(RuntimeError, match="fallback"):
        workloads.host_output({"_backend_fallback_reason": "allocation"})
    with pytest.raises(RuntimeError, match="Retained transport refused"):
        workloads.host_output({workloads.adaptive.STREAMED_ROUTE_KEY: "device headroom"})


@pytest.mark.parametrize(
    ("track", "old_work", "fast_math"),
    [("standard", True, False), ("fast", False, True), ("combined", True, True)],
)
@pytest.mark.parametrize("rotate", [False, True])
def test_paired_controls_isolate_schedule_and_scoring(
    monkeypatch, track, old_work, fast_math, rotate
):
    calls = []
    earlier = False

    @contextmanager
    def restore(name):
        nonlocal earlier
        earlier = True
        try:
            yield
        finally:
            earlier = False

    def workload(name, *, fast, **kwargs):
        def run():
            calls.append((earlier, fast))
            return dict(E_grid=np.arange(3.0), spec=np.ones(3) * (1 + fast * 1e-8))

        return run, 17

    def measure(call):
        call()
        return {}

    monkeypatch.setattr(compare, "workload", workload)
    monkeypatch.setattr(compare, "earlier_work", restore)
    monkeypatch.setattr(compare, "observed_work", lambda name: nullcontext({}))
    monkeypatch.setattr(compare, "device_peak_probe", lambda xp: measure)
    monkeypatch.setattr(compare, "timed", lambda call: (1.0, call()))
    monkeypatch.setattr(compare, "metadata", lambda *args: {})
    args = SimpleNamespace(phase="case", track=track, pairs=8, rotate=rotate)
    row = compare.compare(args, "hopg")
    a, b = (old_work, False), (False, fast_math)
    # Two warmup pairs, eight measured pairs, then untimed memory and work probes.
    second = [b, a, a, b] if rotate else [a, b, b, a]
    assert calls == [a, b, b, a] * 3 + second * 2 + [a, b]
    assert row["rotate"] == rotate
    assert row["accuracy"]["changed"] == (["spec"] if fast_math else [])


def test_audit_uses_the_pinned_stamp_inside_another_worktree(tmp_path, monkeypatch):
    stamp = tmp_path / ".pyrite-sync"
    stamp.write_text("code_revision: abc123\ncode_dirty: False\n", encoding="utf-8")
    monkeypatch.setenv("CODE_SHA", "abc123")
    monkeypatch.setattr(compare, "current_revision", lambda: "unrelated")
    assert compare.revision(tmp_path) == "abc123"
    monkeypatch.setenv("CODE_SHA", "unrelated")
    with pytest.raises(RuntimeError, match="CODE_SHA"):
        compare.revision(tmp_path)


def test_audit_requires_interpolation_and_rejects_its_use_for_decisions():
    args = SimpleNamespace(phase="case", track="fast")
    work = {"base": {}, "trial": {}}
    with pytest.raises(RuntimeError, match="No interpolated"):
        compare.verify_route(args, "dense", work)
    work["trial"] = dict(fast_batches=1, fast_full_cells=100, fast_cells=71)
    compare.verify_route(args, "dense", work)
    with pytest.raises(RuntimeError, match="bypassed"):
        compare.verify_route(args, "explicit", work)
    with pytest.raises(RuntimeError, match="bypassed"):
        compare.verify_route(args, "selection", work)
    with pytest.raises(RuntimeError, match="batched draws"):
        compare.verify_route(args, "axial", work)


def test_decision_sample_check_ignores_discarded_histories_only():
    settings = Precision(target_rse=0.1, min_histories=10, max_histories=100, observables=("cxr",))

    def collect(scores, chunks):
        monitor = workloads.adaptive.StoppingMonitor(
            settings, lambda start, stop, _: {"cxr": scores[start:stop]}
        )
        with workloads.decision_samples() as records:
            start = 0
            for end in chunks:
                monitor.on_block(start, end, None)
                monitor.should_stop(min(end, 20))
                start = end
        return records

    scores = np.arange(100, dtype=float)
    baseline = collect(scores, [100])
    assert baseline["cxr"]
    scores[20:] = 1
    assert collect(scores, [7, 12, 33]) == baseline
    scores[1] = np.nextafter(scores[1], 0.0)
    assert collect(scores, [100]) != baseline


def test_transport_audit_separates_replay_from_monitor_work(monkeypatch):
    monkeypatch.setattr(compare, "REAL", np.float64)
    args = SimpleNamespace(phase="transport", track="standard")
    work = dict(
        base=dict(histories=15, monitor_brem=12),
        trial=dict(histories=11, reused_histories=3, monitor_brem=4),
    )
    compare.verify_route(args, "quickstart", work)
    with pytest.raises(RuntimeError, match="continuum observations"):
        compare.verify_route(
            args, "quickstart", dict(work, trial=dict(work["trial"], monitor_brem=12))
        )
    with pytest.raises(RuntimeError, match="Unexpected adaptive work"):
        compare.verify_route(args, "early", work)
    with pytest.raises(RuntimeError, match="Unexpected adaptive work"):
        compare.verify_route(
            args, "quickstart", dict(work, trial=dict(work["trial"], histories=12))
        )
    monkeypatch.setattr(compare, "REAL", np.float32)
    compare.verify_route(args, "early", work)
    compare.verify_route(args, "quickstart", work)
    work["trial"].update(reused_histories=0)
    with pytest.raises(RuntimeError, match="prefix reused"):
        compare.verify_route(args, "quickstart", work)


def test_seed_offsets_share_the_cpu_audit_inputs():
    for name, expected in (("hopg", 373), ("mos2", 374), ("silicon", 375)):
        for fast in (False, True):
            _, seed = workloads.workload(name, fast=fast, phase="case", seed_offset=101)
            assert seed == expected


def test_wide_continuum_search_counts_include_the_exact_kinematic_tip(monkeypatch):
    monkeypatch.setattr(compare, "REAL", np.float32)
    available = np.array([1, 0, 1, 1], dtype=np.float32)
    kinetic = np.array([1, 2, 3, 0], dtype=np.float32)
    grid = np.array([2000, 0, 1000, 3000, 3001], dtype=np.float32)
    assert workloads._spectrum_search_cells(kinetic, grid, available) == 4
    for name in ("wide-hopg", "wide-silicon", "wide-mos2"):
        scene = workloads.scene(name)
        assert scene["Ne"] == scene["Ne_brem"] == 4096
        assert scene["E_grid_brem"].size == 3857
        assert scene["E_grid_brem"][-1] == scene["E0_keV"] * 1000.0
    args = SimpleNamespace(phase="case", track="standard")
    work = dict(base=dict(continuum_searches=8), trial=dict(continuum_searches=4))
    compare.verify_route(args, "wide-hopg", work)
    with pytest.raises(RuntimeError, match="one search"):
        compare.verify_route(args, "wide-hopg", dict(base={}, trial={}))


def test_unmodified_reference_excludes_warmup_and_checks_repeats(monkeypatch):
    outputs = iter([0, 1, 2, 2, 2, 0, 1, 2, 2, 3])
    monkeypatch.setattr(workloads, "workload", lambda *a, **kw: (lambda: {"n": next(outputs)}, 41))
    row = workloads.reference("hopg", "case")
    assert row["seed"] == 41 and len(row["times_ms"]) == 3
    assert row["signature"] == _digest({"n": 2})
    with pytest.raises(RuntimeError, match="Unstable reference"):
        workloads.reference("hopg", "case")


def test_reference_preserves_the_distance_of_each_escaping_ray():
    distances = np.array([np.inf, 15.0])
    rays = dict(distance_ang=distances, layer=np.array([-1, 2]))
    assert workloads.scientific_signature(rays) == _digest(rays)
    for invalid in ([0, 15], [-np.inf, 15], [np.inf, np.nan], [np.inf, np.inf]):
        with pytest.raises(ValueError, match="photon distance"):
            workloads.scientific_signature(dict(rays, distance_ang=np.array(invalid)))


def test_scatter_diagnostic_cannot_hide_work_or_divergence(monkeypatch):
    params = SimpleNamespace(phase="case", track="repeatability", pairs=2)
    counts = Counter(window_rows=1)
    trial = dict(change=1e-15)

    def workload(name, *, fast, phase):
        def draw():
            result = dict(E_grid=np.arange(3.0), spec=np.ones(3), Ne=1)
            if fast:
                result["spec"][1] -= trial["change"]
                result["Ne"] = trial.get("Ne", 1)
            return result

        return draw, 27

    monkeypatch.setattr(compare, "workload", workload)
    monkeypatch.setattr(compare, "observed_work", lambda name: nullcontext(counts))
    monkeypatch.setattr(compare, "metadata", lambda args, name, seed: dict(seed=seed))
    diagnostic = compare.repeatability(params, "explicit")
    assert diagnostic.keys() == {"seed", "samples"}
    assert diagnostic["samples"]["trial"][0]["changed"] == ["spec"]
    assert diagnostic["seed"] == 27
    counts.update(fast_batches=1)
    with pytest.raises(RuntimeError, match="scatter only"):
        compare.repeatability(params, "explicit")
    counts["fast_batches"] = 0
    trial["change"] = 1e-9
    with pytest.raises(RuntimeError, match="Large change"):
        compare.repeatability(params, "explicit")
    trial["Ne"] = 2
    with pytest.raises(RuntimeError, match="outside"):
        compare.repeatability(params, "explicit")


def test_continuum_audit_isolates_interpolation_and_checks_the_published_axis():
    grid = np.arange(4.0) + 1
    values = np.array([3.0, 2.0, 1.0, 0.0])
    ref = dict(
        E_grid=grid,
        E_grid_brem=grid,
        spec=values,
        spec_characteristic=values,
        brem=values,
        brem_wide=values,
    )
    trial = dict(ref, brem=values * (1 + 1e-8), brem_wide=values * (1 + 1e-8))
    outputs = {"base": ref, "trial": trial}

    def validate():
        return compare.validate("continuum", outputs, {}, sampled_continuum=True)

    with pytest.raises(RuntimeError, match="outside"):
        compare.validate("fast", outputs, {})
    record = validate()
    assert record["changed"] == ["brem", "brem_wide"]
    assert record["combined"]["l1"] == pytest.approx(1e-8 / 3)
    assert record["continuum"]["l1"] == record["resampled"]["l1"]
    trial["brem_wide"][-1] = 1e-16
    with pytest.raises(RuntimeError, match="support"):
        validate()
    trial["brem_wide"] = values
    trial["brem"] = values + 1e-3
    with pytest.raises(RuntimeError, match="exceeded"):
        validate()
    trial["spec"] = values + 1e-9
    with pytest.raises(RuntimeError, match="outside"):
        validate()


def test_continuum_audit_requires_fewer_nodes_and_a_full_dense_cutoff_control():
    args = SimpleNamespace(track="continuum")
    base = dict(fast_batches=1, continuum_nodes=100, continuum_cells=10000)
    work = dict(base=base, trial=dict(base))
    compare.verify_route(args, "wide-hopg", work)
    with pytest.raises(RuntimeError, match="No continuum work"):
        compare.verify_route(args, "wide-silicon", work)
    work["trial"].update(continuum_nodes=60, continuum_cells=6000, sampled_continua=1)
    compare.verify_route(args, "wide-silicon", work)
    with pytest.raises(RuntimeError, match="dense cutoff"):
        compare.verify_route(args, "wide-hopg", work)
    work["trial"]["fast_batches"] = 0
    with pytest.raises(RuntimeError, match="Line scoring"):
        compare.verify_route(args, "wide-silicon", work)
    for name in ("smooth-silicon", "smooth-mos2"):
        scene = workloads.scene(name)
        assert scene["Ne"] == scene["Ne_brem"] == 1024
        assert scene["E_grid_brem"].size == 16385
