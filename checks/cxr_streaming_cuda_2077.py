"""Opt-in CUDA continuation route for bounded escaped PXR/CBS selection (#2077).

Research only. A continuation ``_row_sink`` (#1998) receives each flush of
device rows, history-major and chronological per history, splits it by primary
and streams it into the per-primary lanes of ``checks.cxr_streaming_2077``.
Pending blocks and selected payloads stay on the device. The pilot runs once per
round over every full pending block, on the device or on host copies. Lane
control and the Philox selection streams stay on the host, keyed by primary
and repeat, so the draws do not depend on flush, round or population sizes.

Transport, its RNG and production defaults are unchanged. The sink needs full
rows, so this route excludes direct photon rows (#2073) and completed
hard-photon directions. Weighted marks estimate escaped means only.

Run on a CUDA host: pixi run --locked -e nvidia python -m checks.cxr_streaming_cuda_2077
"""

import json
import sys
from dataclasses import replace
from time import perf_counter

import numpy as np

from checks import cxr_batch_411 as batch
from checks import cxr_flight_sampling_411 as flight
from checks import cxr_streaming_2077 as stream
from pyrite.montecarlo.geometry import tilted_geometry
from pyrite.montecarlo.spectrum.cxr._kernels import _SEG_ARRAYS
from pyrite.montecarlo.transport import TransportLUTConfig, _simulate_trajectories
from pyrite.montecarlo.transport.batching import DEFAULT_PER_ELECTRON_TRANSPORT_CONFIG
from pyrite.montecarlo.transport.continuation import TransportContinuationConfig

GEOMETRY = ("thickness_ang", "crystal_width_ang", "crystal_height_ang", "n_layers")
NO_LUT = TransportLUTConfig(enabled=False)


def _host(value):
    return value.get() if hasattr(value, "__cuda_array_interface__") else value


def copy_pilot(rows, directions, omega):
    """Pilot from host copies of one round's pending blocks.

    The spectrum still runs on the process backend (``PYRITE_MC_BACKEND``),
    which uploads the copies; ``cpu_parity`` gives the NumPy comparison.
    """
    return flight.pilot_weights({k: _host(v) for k, v in rows.items()}, directions, omega)


def _device_masses(rows, direction):
    """``flight.flight_masses`` for device rows, returned on the host."""
    import cupy

    ids = cupy.arange(rows["L_ang"].size)
    slots = dict(rows, Ne=int(ids.size), elec_id=ids, electron_id=ids)
    audit = dict(
        mass_only=True,
        start_eV=flight.BAND[0],
        stop_eV=flight.BAND[1],
        spectral_bands_eV=[flight.BAND],
        n_electrons=int(ids.size),
    )
    with np.errstate(over="ignore"):
        flight.mc_cxr_spectrum(
            slots, np.array(flight.BAND), **flight.PARAMS, n_hat=direction, truncation_audit=audit
        )
    if "electron_spectral_mass" not in audit:
        return np.zeros(ids.size)
    mass = np.asarray(_host(audit["electron_spectral_mass"][0]))
    if not np.all(np.isfinite(mass)) or np.any(mass < 0):
        raise ValueError("invalid spectral masses")
    return mass


def device_pilot(rows, directions, omega):
    """``flight.pilot_weights`` with the eight spectral-mass scans on the device."""
    mu = np.polynomial.legendre.leggauss(4)[0]
    pilot = []
    for z in mu:
        x = np.sqrt(1 - z * z)
        scans = [_device_masses(rows, np.array([sign * x, 0, z])) for sign in (-1, 1)]
        pilot.append(np.mean(scans, axis=0))
    proxy = np.array([np.interp(directions[:, 2], mu, m) for m in np.array(pilot).T])
    return proxy * omega


def lane_key(seed, primary):
    return int(seed) * 2**20 + int(primary)


def transport(Ne, seed, continuation=None, **kw):
    """The #411 h-BN slab on the exact CUDA core under continuation rounds."""
    beam, _ = tilted_geometry(*np.deg2rad([119, 17, 130]))
    cont = TransportContinuationConfig() if continuation is None else continuation
    config = replace(DEFAULT_PER_ELECTRON_TRANSPORT_CONFIG, continuation=cont)
    options = dict(
        composition=flight.PARAMS["composition"],
        beam_dir=beam,
        seed=seed,
        transport_core="cuda",
        transport_lut_config=NO_LUT,
        per_electron_config=config,
        crystal_width_mm=1,
        crystal_height_mm=1,
        radiative_model="uncoupled",
        energy_model="midpoint",
        max_dE_frac=0,
    )
    return _simulate_trajectories(20, Ne, 9210, **(options | kw))


class StreamSink:
    """Continuation row sink that keeps bounded per-primary selection state."""

    def __init__(
        self, Ne, seed, directions, omega, count, repeat, *, pilot=device_pilot, xp=None,
        block_size=16,
    ):  # fmt: skip
        if xp is None:
            import cupy as xp
        self.xp = xp
        self.block_size = block_size
        self.lanes = [None] * Ne
        self.seed = seed
        self.args = directions, omega, count, repeat
        self.pilot = pilot
        self.schema = None
        self.flushes = 0
        self.rows = 0
        self.peak_flush_rows = 0

    def _lane(self, primary, result):
        if self.schema is None:
            n = len(result["electron_id"])
            self.schema = {
                k: result[k] for k in _SEG_ARRAYS if getattr(result.get(k), "shape", ())[:1] == (n,)
            }
            self.metadata = {k: result[k] for k in GEOMETRY if k in result} | {"Ne": 1}
        if self.lanes[primary] is None:
            directions, omega, count, repeat = self.args
            key = lane_key(self.seed, primary)
            self.lanes[primary] = stream.Lane(
                self.metadata, self.schema, directions, omega, key, count, repeat,
                self.block_size, xp=self.xp,
            )  # fmt: skip
        return self.lanes[primary]

    def __call__(self, result):
        owners = np.asarray(_host(result["electron_id"]))
        self.flushes += 1
        self.rows += owners.size
        self.peak_flush_rows = max(self.peak_flush_rows, owners.size)
        if not owners.size:
            return
        keys = {
            k: np.asarray(_host(result[k]))
            for k in ("flight_id", "substep_id", "event_kind")
            if k in result
        }
        starts = np.flatnonzero(np.r_[True, owners[1:] != owners[:-1]])
        ends = np.r_[starts[1:], owners.size]
        if np.unique(owners[starts]).size != starts.size:
            raise ValueError("a flush must be history-major")
        chunks = {}
        for a, b in zip(starts, ends, strict=True):
            primary = int(owners[a])
            lane = self._lane(primary, result)
            lane._check({k: v[a:b] for k, v in keys.items()})
            chunks[primary] = [{k: result[k][a:b] for k in self.schema}, 0]
        directions, omega, *_ = self.args
        stream.stream_chunks(self.lanes, chunks, directions, omega, self.pilot)

    def finish(self):
        """Flush every partial block and return host slots and pair columns."""
        if any(lane is None for lane in self.lanes):
            raise ValueError("every primary needs at least one complete flight")
        directions, omega, count, _ = self.args
        tail = [lane for lane in self.lanes if lane.fill]
        if tail:
            stream._flush_together(tail, directions, omega, self.pilot)
        selected, columns = zip(*(lane.draws() for lane in self.lanes), strict=True)
        slots = dict(self.metadata)
        for k in self.schema:
            slots[k] = np.concatenate([_host(s[k]) for s in selected])
        pairs = (
            np.arange(len(self.lanes) * count),
            *map(np.concatenate, zip(*columns, strict=True)),
        )
        return slots, pairs


def streamed(
    Ne, seed, count, repeat, *, pilot=device_pilot, continuation=None, block_size=16, **kw
):
    """Run transport with the sink; the selected slots, pairs, sink and result."""
    directions, omega = flight.sphere(8)
    sink = StreamSink(
        Ne, seed, directions, omega, count, repeat, pilot=pilot, block_size=block_size
    )
    base = TransportContinuationConfig() if continuation is None else continuation
    result = transport(
        Ne,
        seed,
        replace(base, _row_sink=sink),
        keep_segments_on_device=True,
        **kw,
    )
    if result["electron_id"].size:
        raise AssertionError("a sink pass must return no joined rows")
    slots, pairs = sink.finish()
    return slots, pairs, sink, result


def histories(result):
    """Split retained host rows into the single-primary dicts of the CPU replay."""
    owners = np.asarray(_host(result["electron_id"]))
    rows = {
        k: np.asarray(_host(result[k]))
        for k in _SEG_ARRAYS
        if getattr(result.get(k), "shape", ())[:1] == (owners.size,)
    }
    meta = {k: result[k] for k in GEOMETRY if k in result} | {"Ne": 1}
    edges = np.r_[0, np.flatnonzero(np.diff(owners)) + 1, owners.size]
    if np.any(np.diff(owners[edges[:-1]]) <= 0) or len(edges) - 1 != result["Ne"]:
        raise ValueError("retained rows must be primary-major with every primary present")
    return [
        meta | {k: v[a:b] for k, v in rows.items()}
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    ]


def assert_same_draws(expected, actual):
    for key in (k for k in _SEG_ARRAYS if k in expected[0]):
        np.testing.assert_array_equal(expected[0][key], actual[0][key])
    for before, after in zip(expected[1], actual[1], strict=True):
        np.testing.assert_array_equal(before, after)


def parity(Ne=32, seed=2077, count=48, repeat=3, dump=None):
    """Host-pilot sink draws equal the CPU replay of the same retained CUDA rows.

    Exact resume: the draws are bitwise identical across round quanta,
    populations and flush budgets. The device pilot agrees with the host pilot
    to rounding on every retained row.
    """
    directions, omega = flight.sphere(8)
    retained = histories(transport(Ne, seed))
    keys = [lane_key(seed, i) for i in range(Ne)]
    cpu = stream.replay(retained, keys, directions, omega, count, repeat)
    report = {"rows": sum(len(h["flight_id"]) for h in retained)}
    schedules = {
        "default": None,
        "quantum1-lanes7-flush-every-round": TransportContinuationConfig(
            rows_per_round=1, active_histories=7, staging_budget_bytes=0
        ),
        "quantum7-lanes37-mid-budget": TransportContinuationConfig(
            rows_per_round=7, active_histories=37, staging_budget_bytes=200_000
        ),
        "quantum256-one-flush": TransportContinuationConfig(
            rows_per_round=256, staging_budget_bytes=1 << 40
        ),
    }
    for name, cont in schedules.items():
        slots, pairs, sink, _ = streamed(
            Ne, seed, count, repeat, pilot=copy_pilot, continuation=cont
        )
        assert_same_draws(cpu, (slots, pairs))
        assert [lane.seen for lane in sink.lanes] == [len(h["flight_id"]) for h in retained]
        report[name] = {"flushes": sink.flushes, "peak_flush_rows": sink.peak_flush_rows}
    _, slots, _ = batch.pack(retained)
    host = flight.pilot_weights(slots, directions, omega)
    from pyrite import _backend

    if _backend.xp is np:
        report["device_pilot"] = "skipped: NumPy spectrum backend (PYRITE_MC_BACKEND=cpu)"
        return report
    try:
        import cupy

        rows = {k: cupy.asarray(v) if isinstance(v, np.ndarray) else v for k, v in slots.items()}
        device = device_pilot(rows, directions, omega)
        _, dpairs, dsink, _ = streamed(Ne, seed, count, repeat)
    except Exception as error:  # Record why the device pilot is unsupported.
        import traceback

        report["device_pilot_error"] = f"{type(error).__name__}: {error}"
        report["device_pilot_traceback"] = traceback.format_exc()[-3000:]
        return report
    scale = np.maximum(np.abs(host), np.abs(host).max() * 1e-12)
    report["device_pilot_max_rel"] = float(np.max(np.abs(device - host) / scale))
    report["device_pilot_same_pairs"] = float(np.mean(dpairs[1] == cpu[1][1]))
    report["device_pilot_seen"] = sum(lane.seen for lane in dsink.lanes)
    if dump is not None:
        np.savez(
            dump,
            edges=np.cumsum([0, *(len(h["flight_id"]) for h in retained)]),
            raw=host,
            count=count,
            repeat=repeat,
            seed=seed,
            draw_j=cpu[1][1],
            draw_q=cpu[1][2],
            draw_flight=cpu[0]["flight_id"],
            **{f"meta_{k}": retained[0][k] for k in GEOMETRY if k in retained[0]},
            **{f"row_{k}": v for k, v in slots.items() if k in _SEG_ARRAYS},
        )
    return report


def cpu_parity(path):
    """Replay dumped GPU rows on the NumPy backend; pilot and draw agreement.

    Run in a separate process with ``PYRITE_MC_BACKEND=cpu``.
    """
    from pyrite import _backend

    if _backend.xp is not np:
        raise RuntimeError("cpu_parity needs PYRITE_MC_BACKEND=cpu")
    data = np.load(path)
    edges = data["edges"]
    meta = {k[5:]: data[k][()] for k in data.files if k.startswith("meta_")} | {"Ne": 1}
    rows = {k[4:]: data[k] for k in data.files if k.startswith("row_")}
    retained = [
        meta | {k: v[a:b] for k, v in rows.items()} | {"flight_id": np.arange(b - a)}
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    ]
    directions, omega = flight.sphere(8)
    _, slots, _ = batch.pack(retained)
    raw = flight.pilot_weights(slots, directions, omega)
    scale = np.maximum(np.abs(raw), np.abs(raw).max() * 1e-12)
    seed, count, repeat = (int(data[k]) for k in ("seed", "count", "repeat"))
    keys = [lane_key(seed, i) for i in range(len(retained))]
    picked, pairs, _ = stream.replay(retained, keys, directions, omega, count, repeat)
    same = (pairs[1] == data["draw_j"]) & (picked["flight_id"] == data["draw_flight"])
    q_rel = np.abs(pairs[2] - data["draw_q"]) / data["draw_q"]
    return {
        "rows": int(edges[-1]),
        "gpu_vs_cpu_pilot_max_rel": float(np.max(np.abs(raw - data["raw"]) / scale)),
        "same_draw_fraction": float(same.mean()),
        "q_max_rel_on_same_draws": float(q_rel[same].max()) if same.any() else None,
    }


def _pool():
    import cupy

    pool = cupy.get_default_memory_pool()
    cupy.cuda.Device().synchronize()
    pool.free_all_blocks()
    return pool


def benchmark(Ne, seed, *, repeats=5, counts=(48, 192), device=True):
    """Whole-request timings including transport, with pool and row counts."""
    directions, omega = flight.sphere(8)
    retained = histories(transport(Ne, seed))
    _, slots, edges = batch.pack(retained)
    exact = np.array([flight.flight_masses(slots, n) for n in directions]).T * omega
    truth = np.add.reduceat(exact.sum(axis=1), edges[:-1])
    qs = batch.plans(slots, edges, directions, omega)
    conditional = np.array(
        [
            np.sum((exact[a:b] - y * q) ** 2 / q)
            for a, b, y, q in zip(edges[:-1], edges[1:], truth, qs, strict=True)
        ]
    )
    keys = [lane_key(seed, i) for i in range(Ne)]
    row_bytes = sum(slots[k].nbytes for k in _SEG_ARRAYS if k in slots)

    def retained_arm(count, repeat):
        pool = _pool()
        t0 = perf_counter()
        rows = histories(transport(Ne, seed))
        t1 = perf_counter()
        _, packed, offsets = batch.pack(rows)
        q = batch.plans(packed, offsets, directions, omega)
        pairs = batch.draw_pairs(q, offsets, keys, count, repeat)
        _, w = batch.score(packed, directions, omega, pairs)
        return w, (t1 - t0, perf_counter() - t1, pool.total_bytes())

    def stream_arm(count, repeat, pilot, block):
        pool = _pool()
        t0 = perf_counter()
        picked, pairs, sink, _ = streamed(Ne, seed, count, repeat, pilot=pilot, block_size=block)
        t1 = perf_counter()
        _, w = batch.score(picked, directions, omega, pairs)
        info = {
            "lane_array_bytes": sink.lanes[0].array_bytes,
            "flushes": sink.flushes,
            "pilot_calls": round(sum(lane.pilot_calls for lane in sink.lanes)),
            "pilot_s": sum(lane.pilot_seconds for lane in sink.lanes),
        }
        return w, (t1 - t0, perf_counter() - t1, pool.total_bytes()), info

    print(
        json.dumps(
            {
                "Ne": Ne,
                "rows": int(edges[-1]),
                "retained_row_bytes": int(row_bytes),
                "mean": truth.mean(),
                "conditional_draw_variance": conditional.mean(),
            }
        ),
        flush=True,
    )
    arms = [("retained", None, 0), ("stream-copy-16", copy_pilot, 16)]
    if device:
        arms += [("stream-device-16", device_pilot, 16), ("stream-device-128", device_pilot, 128)]
    for count in counts:
        times = {name: [] for name, *_ in arms}
        estimates = {name: [] for name, *_ in arms}
        infos = {}
        for repeat in range(repeats + 1):
            for idx in np.roll(np.arange(len(arms)), repeat):
                name, pilot, block = arms[idx]
                if name == "retained":
                    w, timing = retained_arm(count, repeat)
                else:
                    w, timing, infos[name] = stream_arm(count, repeat, pilot, block)
                if repeat:  # The first pass warms every arm.
                    times[name].append(timing)
                    estimates[name].append(w.reshape(Ne, count))
        se = np.sqrt((conditional / count).sum() / (repeats * Ne**2))
        for name, *_ in arms:
            t = np.array(times[name])
            whole = t[:, 0] + t[:, 1]
            record = {
                "arm": name,
                "count": count,
                # Retained: transport only. Stream: transport with in-sink selection.
                "transport_or_stream_s_median": float(np.median(t[:, 0])),
                "select_score_s_median": float(np.median(t[:, 1])),
                "whole_s_min_median_max": [float(f(whole)) for f in (np.min, np.median, np.max)],
                "pool_bytes_max": int(t[:, 2].max()),
                "mean_error_se": float((np.mean(estimates[name]) - truth.mean()) / se),
            } | infos.get(name, {})
            print(json.dumps(record), flush=True)


def profile(arm, Ne, seed=2077, count=48):
    """One warm-up and one traced request of one arm, for kernel-trace profilers.

    Profiled times are attribution only, never speedup evidence.
    """
    directions, omega = flight.sphere(8)
    keys = [lane_key(seed, i) for i in range(Ne)]
    for _ in range(2):
        t0 = perf_counter()
        if arm == "retained":
            _, packed, offsets = batch.pack(histories(transport(Ne, seed)))
            q = batch.plans(packed, offsets, directions, omega)
            batch.score(packed, directions, omega, batch.draw_pairs(q, offsets, keys, count, 0))
        else:
            name, _, block = arm.rpartition("-")
            pilot = copy_pilot if name == "stream-copy" else device_pilot
            picked, pairs, _, _ = streamed(Ne, seed, count, 0, pilot=pilot, block_size=int(block))
            batch.score(picked, directions, omega, pairs)
        print(json.dumps({"profile": arm, "Ne": Ne, "wall_s": perf_counter() - t0}), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "cpu-parity":
        print(json.dumps({"cpu_parity": cpu_parity(sys.argv[2])}), flush=True)
        sys.exit()
    if mode == "profile":
        profile(sys.argv[2], int(sys.argv[3]))
        sys.exit()
    device = True
    if mode in ("parity", "all"):
        report = parity(dump=sys.argv[2] if len(sys.argv) > 2 else None)
        device = "device_pilot_error" not in report
        print(json.dumps({"parity": report}), flush=True)
    if mode in ("benchmark", "all"):
        for population in (32, 256, 1024):
            benchmark(population, 2077, device=device)
