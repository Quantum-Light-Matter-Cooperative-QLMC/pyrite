"""Device-resident benchmark rows score exactly like host rows (#1993)."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite._backend import BACKEND
from pyrite.montecarlo.transport.events import SegmentEvent as Event

HARNESS = Path(__file__).resolve().parents[2] / "checks/geant4_performance/pyrite_bench.py"
BENCH = runpy.run_path(str(HARNESS))
TERMINAL = (Event.EXIT_TOP, Event.EXIT_BOTTOM, Event.EXIT_SIDE, Event.CUTOFF)


def test_cone_audit_allows_shared_population_metadata():
    forbidden = BENCH["forbidden"]
    module = "pyrite.montecarlo.spectrum.cxr._packed_rows"
    assert not forbidden(module, "full_population")
    assert forbidden(module, "pack_rows")


def block(n=9, per=(5, 60), seed=3, length_dtype=np.float32):
    """Interleaved primaries (unsorted ids), one terminal row each, FP32 or FP64 lengths."""
    rng = np.random.default_rng(seed)
    ids, events = [], []
    for primary in range(n):
        rows = int(rng.integers(*per))
        ids += [primary] * rows
        events += [Event.ELASTIC] * (rows - 2) + [Event.HARD_RADIATIVE, TERMINAL[primary % 4]]
    order = rng.permutation(len(ids))
    ids = np.asarray(ids, dtype=np.int32)[order]
    events = np.asarray(events, dtype=np.int8)[order]
    rows = ids.size
    # Photon energies straddle every band edge, including the edges themselves.
    edges = np.array([1e3, 1e4, 5e4, 1e5], dtype=np.float32)
    k = rng.choice(np.concatenate([edges, np.nextafter(edges, 0), [0.0, 3e5]]), rows)
    v = rng.normal(size=(rows, 3)).astype(np.float32)
    return dict(
        Ne=n,
        elec_id=ids,
        electron_id=ids,
        event_kind=events,
        L_ang=rng.uniform(1.0, 50.0, rows).astype(length_dtype),
        E_end_keV=rng.uniform(0.0, 300.0, rows).astype(np.float32),
        v_hat=v / np.linalg.norm(v, axis=1, keepdims=True),
        hard_radiative_k_eV=k.astype(np.float32),
        host_only=np.arange(rows, dtype=np.float64),
        thickness_ang=1e4,
    )


def test_host_blocks_pass_through_unchanged():
    r = block()
    assert BENCH["host_segments"](r) is r
    k, photon = BENCH["_photon_rows"](r["hard_radiative_k_eV"], 1e3)
    expected = np.flatnonzero(r["hard_radiative_k_eV"].astype(np.float64) >= 1e3)
    np.testing.assert_array_equal(photon, expected)
    assert k.dtype == np.float64


@pytest.mark.skipif(BACKEND.name != "cuda", reason="CUDA device-resident rows")
@pytest.mark.parametrize("length_dtype", [np.float32, np.float64])
def test_device_rows_match_host_tallies_and_groups_exactly(length_dtype):
    import cupy as cp

    host = block(n=300, per=(5, 400), length_dtype=length_dtype)
    device = {
        k: cp.asarray(v) if isinstance(v, np.ndarray) and k != "host_only" else v
        for k, v in host.items()
    }
    expected = BENCH["block_scores"](host, host["Ne"], 300.0)
    actual = BENCH["block_scores"](device, host["Ne"], 300.0)
    assert expected.keys() == actual.keys()
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)

    groups = list(BENCH["electron_groups"](host, host["Ne"], 5000))
    device_groups = list(BENCH["electron_groups"](device, host["Ne"], 5000))
    assert len(groups) > 2 and len(groups) == len(device_groups)
    for (first, count, sub), (d_first, d_count, d_sub) in zip(groups, device_groups, strict=True):
        assert (first, count) == (d_first, d_count)
        assert sub.keys() == d_sub.keys()
        for key, value in sub.items():
            got = d_sub[key]
            if key == "host_only":
                assert isinstance(got, np.ndarray)
            got = got.get() if hasattr(got, "__cuda_array_interface__") else got
            np.testing.assert_array_equal(got, value, err_msg=key)
    host_copy = BENCH["host_segments"](device)
    assert all(not hasattr(v, "__cuda_array_interface__") for v in host_copy.values())


def flushes(r, count, seed=5):
    """Split a block into ``count`` row-sink flushes, each primary's rows kept in order.

    A primary's ``j``-th of ``m`` rows goes to flush ``j * count // m``
    shifted by a per-primary offset, so primaries straddle flushes at
    different points, as transport flushes split them (#1998).
    """
    ids = np.asarray(r["electron_id"])
    shift = np.random.default_rng(seed).integers(0, count, r["Ne"])
    flush = np.empty(ids.size, dtype=np.int64)
    for primary in range(r["Ne"]):
        rows = np.flatnonzero(ids == primary)
        flush[rows] = np.minimum(
            np.arange(rows.size) * count // rows.size + shift[primary], count - 1
        )
    per_row = {k for k, v in r.items() if getattr(v, "shape", ())[:1] == ids.shape}
    return [{k: (v[flush == f] if k in per_row else v) for k, v in r.items()} for f in range(count)]


def assert_scores_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)


def test_flushed_block_rows_concatenate_to_the_block_rows():
    r = block(n=40, per=(5, 120))
    parts = flushes(r, 4)
    assert all(part["electron_id"].size for part in parts)
    kinds = max(Event) + 1
    counts, path_um = BENCH["_block_tally_kernel"]()(
        r["electron_id"], r["event_kind"], r["L_ang"], r["Ne"], kinds
    )
    rows = BENCH["concat_block_rows"]([BENCH["block_rows"](part) for part in parts])
    actual = BENCH["scores_from_tallies"](counts, path_um, rows, r["Ne"], 300.0)
    assert_scores_equal(actual, BENCH["block_scores"](r, r["Ne"], 300.0))


@pytest.mark.skipif(BACKEND.name != "cuda", reason="CUDA device-resident rows")
@pytest.mark.parametrize("count", [1, 3, 7])
def test_flushed_device_block_scores_equal_the_whole_block(count):
    import cupy as cp

    host = block(n=300, per=(5, 400))
    expected = BENCH["block_scores"](host, host["Ne"], 300.0)
    sink = BENCH["FlushedBlock"](
        host["Ne"],
        300.0,
        cone_scorer=lambda r, n: {
            "cone": np.bincount(cp.asnumpy(r["electron_id"]), minlength=n).astype(float)
        },
    )
    for part in flushes(host, count):
        sink({k: cp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in part.items()})
    actual = sink.finish()
    cone = actual.pop("cone")
    assert_scores_equal(actual, expected)
    np.testing.assert_array_equal(cone, expected["rows"])
    assert sink.flushes == count and sink.rows == host["electron_id"].size


def device_args(**overrides):
    base = dict(
        device_segments="auto",
        flush_mib=None,
        transport_core="cuda",
        estimator="continuous",
        capture_tracks=None,
        capture_only=False,
        forward_request=None,
        forward_rule=None,
        spectrum_step_ev=[],
        spectrum_geometric_nodes=[],
    )
    return SimpleNamespace(**(base | overrides))


@pytest.mark.parametrize(
    ("overrides", "free_gib", "expected"),
    [
        ({}, 14.6, 42951),
        ({"block": 5000}, 15.5, 5000),
        ({"block_rows": 32_000_000}, 15.5, 3846),
        ({"flush_mib": 0}, 15.5, 7692),
        ({"cone_mode": "adaptive"}, 15.5, 7692),
        ({"tables_only": True}, 15.5, 7692),
        ({}, 12, 7692),
    ],
)
def test_cleo_block_default_respects_workload_and_limits(
    monkeypatch, overrides, free_gib, expected
):
    spec = json.loads(HARNESS.with_name("scenes.json").read_text(encoding="utf-8"))
    scene = next(scene for scene in spec["scenes"] if scene["id"] == "w-3MeV-100um")
    base = dict(
        block=0,
        block_rows=0,
        tables_only=False,
        flush_mib=2048,
        cone_mode="point",
        transport_precision="mixed",
        rows_per_round=1024,
        scratch_mib=4096,
        pool_fraction=0.85,
    )
    runtime = SimpleNamespace(memGetInfo=lambda: (int(free_gib * 1024**3), 16 * 1024**3))
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(runtime=runtime)))
    assert BENCH["resolve_block"](SimpleNamespace(**(base | overrides)), scene, spec) == expected


@pytest.mark.parametrize(
    ("overrides", "scene_overrides", "bounds_overrides", "cone_overrides", "device", "admitted"),
    [
        ({}, {}, {}, {}, "NVIDIA GeForce RTX 5080", True),
        ({"cone_order": 4, "cone_energy_order": 8}, {}, {}, {}, "NVIDIA GeForce RTX 5080", True),
        ({"cone_order": 4}, {}, {}, {}, "NVIDIA GeForce RTX 5080", False),
        ({"tally": "absorbing"}, {}, {}, {}, "NVIDIA GeForce RTX 5080", False),
        ({"cone_mode": "fixed"}, {}, {}, {}, "NVIDIA GeForce RTX 5080", False),
        ({"device_staging": False}, {}, {}, {}, "NVIDIA GeForce RTX 5080", False),
        ({"transport_precision": "fp64"}, {}, {}, {}, "NVIDIA GeForce RTX 5080", False),
        ({"flush_mib": 0}, {}, {}, {}, "NVIDIA GeForce RTX 5080", False),
        ({"block": 11_657}, {}, {}, {}, "NVIDIA GeForce RTX 5080", False),
        ({"rows_per_round": 256}, {}, {}, {}, "NVIDIA GeForce RTX 5080", False),
        ({"max_de_frac": 0.01}, {}, {}, {}, "NVIDIA GeForce RTX 5080", False),
        ({}, {"thickness_um": 100}, {}, {}, "NVIDIA GeForce RTX 5080", False),
        ({}, {}, {"hard_photon_cutoff_eV": 2000}, {}, "NVIDIA GeForce RTX 5080", False),
        ({}, {}, {}, {"half_angle_deg": 5}, "NVIDIA GeForce RTX 5080", False),
        ({}, {}, {}, {}, "NVIDIA GeForce RTX 5090", False),
    ],
)
def test_short_bands_require_the_calibrated_live_cleo_request(
    overrides, scene_overrides, bounds_overrides, cone_overrides, device, admitted
):
    spec = json.loads(HARNESS.with_name("scenes.json").read_text(encoding="utf-8"))
    scene = next(s for s in spec["scenes"] if s["id"] == "si-3MeV-1mm") | scene_overrides
    args = device_args(
        cone_mode="point",
        cone_order=8,
        cone_energy_order=None,
        tally="source",
        device_segments=True,
        device_staging=True,
        transport_precision="mixed",
        flush_mib=2048,
        block=328_495,
        rows_per_round=1024,
        max_de_frac=0.05,
        mixed_c1=None,
        inelastic_cutoff_ev=None,
    )
    vars(args).update(overrides)
    w = next(s for s in spec["scenes"] if s["id"] == "w-3MeV-100um")
    if scene_overrides:
        w = w | {"thickness_um": 1000}
    tungsten = SimpleNamespace(**(vars(args) | {"block": 42_951} | overrides))
    assert (
        BENCH["_cleo_band_scene"](
            tungsten,
            w,
            spec["bounds"] | bounds_overrides,
            spec["cone"] | cone_overrides,
            lambda: device,
        )
        is admitted
    )
    assert (
        BENCH["_use_cleo_short_bands"](
            args,
            scene,
            spec["bounds"] | bounds_overrides,
            spec["cone"] | cone_overrides,
            lambda: device,
        )
        is admitted
    )


def test_short_band_counts_follow_executed_tiles_separately_for_each_request():
    from pyrite.montecarlo.spectrum._brem_primary_bands import _record_short_band_tile

    def run(seed):
        _record_short_band_tile(split=seed == 107)
        _record_short_band_tile(split=False)
        return {}, 0.0, 0.0, {}

    request = BENCH["_short_band_request"](run)
    *_, split = request(107)
    *_, fallback = request(108)
    assert split["cone_band_tiles"] == {"split": 1, "fallback": 1}
    assert fallback == {"cone_band_tiles": {"split": 0, "fallback": 2}}
    assert run(107)[-1] == {}


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, (True, 2048)),
        ({"flush_mib": 0}, (True, 0)),
        ({"flush_mib": 4096}, (True, 4096)),
        ({"device_segments": "off"}, (False, 0)),
        ({"estimator": "discrete"}, (False, 0)),
        ({"estimator": "discrete", "device_segments": "on"}, (True, 0)),
        ({"transport_core": "per-electron", "estimator": "discrete"}, (False, 0)),
        ({"capture_only": True}, (False, 0)),
        ({"spectrum_step_ev": [25.0]}, (False, 0)),
        ({"spectrum_step_ev": [25.0], "device_segments": "on"}, (True, 0)),
    ],
)
def test_cuda_continuous_scoring_defaults_to_flushed_device_rows(overrides, expected):
    assert BENCH["resolve_device_rows"](device_args(**overrides)) == expected
    assert BENCH["DEFAULT_FLUSH_MIB"] == 2048


@pytest.mark.parametrize(
    "overrides",
    [
        {"device_segments": "on", "transport_core": "per-electron"},
        {"flush_mib": -1},
        {"flush_mib": 1024, "device_segments": "off"},
        {"flush_mib": 1024, "estimator": "discrete", "device_segments": "on"},
    ],
)
def test_unsupported_device_row_controls_are_refused(overrides):
    with pytest.raises(ValueError, match=r"requires --transport-core cuda|--flush-mib needs"):
        BENCH["resolve_device_rows"](device_args(**overrides))


def test_wide_band_request_selects_only_measured_variant():
    from pyrite.montecarlo.spectrum._brem_primary_bands import _WIDE_MATERIAL, _WIDE_TRIAL

    def run():
        assert _WIDE_MATERIAL.get() == "W"
        if trial := _WIDE_TRIAL.get():
            assert trial[0] == "B10_B13"
            trial[1]["ordinary"] += 1
        return {}, 0.0, 0.0, {}

    wrap = BENCH["_wide_band_request"]
    metadata = BENCH["_band_scoring_metadata"]
    assert wrap(run, "W", enabled=False)()[-1] == {}
    with pytest.raises(ValueError, match="tungsten"):
        wrap(run, "Si", enabled=True)
    request = wrap(run, "W", enabled=True)
    for _ in range(2):
        work = request()[-1]
        assert work["wide_band_tiles"] == dict(variant="B10_B13", ordinary=1, split=0, refused=0)
        assert metadata(work) == {"band_scoring_model": "cuda-fp32-cleo-b10-b13-v1"}
    assert _WIDE_TRIAL.get() is _WIDE_MATERIAL.get() is None
    assert metadata({}) == {}
    assert metadata({"cone_band_tiles": {"split": 1}}) == {
        "band_scoring_model": BENCH["CONE_BAND_SCORING_MODEL"]
    }


@pytest.mark.parametrize("partial", [False, True])
def test_wide_band_request_rejects_missing_or_partial_execution(partial):
    from pyrite.montecarlo.spectrum._brem_primary_bands import _WIDE_TRIAL

    def run():
        if partial:
            _WIDE_TRIAL.get()[1].update(ordinary=1, refused=1)
        return {}, 0.0, 0.0, {}

    with pytest.raises(RuntimeError, match="did not cover"):
        BENCH["_wide_band_request"](run, "W", enabled=True)()
    assert _WIDE_TRIAL.get() is None
