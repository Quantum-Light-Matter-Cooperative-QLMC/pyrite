"""Flush contracts of the CUDA continuation streaming route (#2077)."""

from dataclasses import replace

import numpy as np
import pytest

from checks import cxr_streaming_2077 as stream
from checks import cxr_streaming_cuda_2077 as route
from pyrite.montecarlo.transport import events

try:  # pragma: no cover - depends on the machine, not the branch
    import cupy

    _HAS_CUDA = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:
    _HAS_CUDA = False

needs_cuda = pytest.mark.skipif(not _HAS_CUDA, reason="no CUDA device")


def _pilot(rows, directions, omega):
    return rows["L_ang"][:, None] * (1 + directions[:, 2]) * omega


def _primary(owner, size, light):
    return dict(
        L_ang=np.where(np.arange(size) % 3 == 0, light, 1.0),
        electron_id=np.full(size, owner),
        flight_id=np.arange(size),
        substep_id=np.zeros(size, dtype=int),
        event_kind=np.zeros(size, dtype=int),
    )


def _flushes(primaries, cuts):
    """History-major flushes: each takes the next ``cut`` rows of every live primary."""
    offsets = [0] * len(primaries)
    for cut in cuts:
        parts = []
        for i, rows in enumerate(primaries):
            n = len(rows["L_ang"])
            part = {k: v[offsets[i] : min(offsets[i] + cut, n)] for k, v in rows.items()}
            offsets[i] = min(offsets[i] + cut, n)
            parts.append(part)
        yield {k: np.concatenate([p[k] for p in parts]) for k in primaries[0]} | {"Ne": 3}
    assert offsets == [len(p["L_ang"]) for p in primaries]


def _sink(directions, omega, count):
    return route.StreamSink(3, 5, directions, omega, count, 2, pilot=_pilot, xp=np)


def test_flushes_equal_the_replay_of_whole_histories(monkeypatch):
    monkeypatch.setattr(stream.flight, "pilot_weights", _pilot)
    primaries = [_primary(0, 41, 2.0), _primary(1, 63, 0.0), _primary(2, 5, 4.0)]
    d, omega = stream.flight.sphere(2)
    keys = [route.lane_key(5, i) for i in range(3)]
    singles = [{k: v for k, v in p.items() if k != "electron_id"} | {"Ne": 1} for p in primaries]
    for count in (48, 192):
        expected = stream.replay(singles, keys, d, omega, count, 2)
        for cuts in ([64], [1] * 64, [7, 1, 30, 0, 50], [16, 16, 16, 16]):
            sink = _sink(d, omega, count)
            for flush in _flushes(primaries, cuts):
                sink(flush)
            route.assert_same_draws(expected, sink.finish())
            assert [lane.seen for lane in sink.lanes] == [41, 63, 5]
            assert len({lane.array_bytes for lane in sink.lanes}) == 1  # length-independent


def test_rejects_interleaved_flushes_substeps_and_missing_primaries():
    d, omega = stream.flight.sphere(2)
    rows = _primary(0, 4, 1.0)
    interleaved = {k: np.concatenate([v[:2], v[:0], v[2:]]) for k, v in rows.items()}
    interleaved["electron_id"] = np.array([0, 1, 0, 1])
    with pytest.raises(ValueError, match="history-major"):
        _sink(d, omega, 48)(interleaved)
    split = dict(rows, substep_id=np.array([0, 1, 0, 0]))
    with pytest.raises(ValueError, match="complete unsplit"):
        _sink(d, omega, 48)(split)
    sink = _sink(d, omega, 48)
    sink(rows)
    with pytest.raises(ValueError, match="every primary"):
        sink.finish()


@pytest.mark.hardware
@needs_cuda
def test_cuda_sink_matches_cpu_replay_and_resumes_exactly():
    report = route.parity(Ne=8, count=48)
    assert report["rows"] > 8
    assert "device_pilot_error" not in report, report.get("device_pilot_traceback")
    if "device_pilot" not in report:  # Only GPU spectrum backends run it.
        assert report["device_pilot_max_rel"] < 1e-9


@pytest.mark.hardware
@needs_cuda
def test_cuda_terminal_rows_with_hard_photons_reach_lanes_once():
    """Coupled hard photons, including on terminal rows, are streamed exactly once."""
    from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
    from tests.helpers.bremslib import synthetic_bremslib_arrays

    def table(z):
        t = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=z)
        return replace(
            t, scaled_sdcs_mb=t.scaled_sdcs_mb * 1e5, scaled_ddcs_mb_sr=t.scaled_ddcs_mb_sr * 1e5
        )

    kw = dict(
        radiative_model="bremslib-soft-hard",
        radiative_cutoff_eV=1_000.0,
        bremslib_tables={"B": table(5), "N": table(7)},
        _complete_hard_photons=False,
        E_cut_keV=10.0,  # The synthetic tables start at 10 keV.
    )
    Ne, seed = 16, 2078
    retained = route.transport(Ne, seed, **kw)
    k = np.asarray(route._host(retained["hard_radiative_k_eV"]))
    kind = np.asarray(route._host(retained["event_kind"]))
    terminal = (kind >= events.EVENT_EXIT_TOP) & (kind <= events.EVENT_CUTOFF)
    assert np.any(k > 0) and np.any(terminal)
    _, _, sink, _ = route.streamed(Ne, seed, 48, 0, pilot=route.copy_pilot, **kw)
    owners = np.asarray(route._host(retained["electron_id"]))
    assert [lane.seen for lane in sink.lanes] == np.bincount(owners, minlength=Ne).tolist()
    assert np.any(terminal & (k > 0)), "fixture needs a terminal row carrying a photon"
