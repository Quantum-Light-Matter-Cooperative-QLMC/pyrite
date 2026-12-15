"""Bounded CPU replay of the retained #411 mixture, for unsplit h-BN flights.

For each draw, choose the pilot branch with probability 0.9. For a block of
weight B after accumulated weight A, replace the slot with probability B/(A+B)
and choose within the block in proportion to weight. Induction gives a
categorical draw over the full stream. Uniform slots use block length as weight
and choose the direction by solid angle. Pilot slots follow the uniform rule
until the first nonzero pilot block, which replaces all of them. In particular
an all-dark pilot is exactly uniform.

At completion the marginal pair density is q = .9 * raw / total + .1 *
solid_angle / (N * total_solid_angle), or the uniform term alone for a dark
pilot. Each draw's score is the reference pair mass times solid angle divided
by q, so the expectation in each energy bin equals the retained sum. Repeated
pairs have independent line/bin draws. These are escaped means for the fixed
incoherent reference, with no transport RNG use.
"""

from functools import partial
from time import perf_counter
from tracemalloc import get_traced_memory, start, stop

import numpy as np

from checks import cxr_batch_411 as batch
from checks import cxr_flight_sampling_411 as flight
from pyrite.montecarlo.spectrum.cxr._kernels import _SEG_ARRAYS
from pyrite.montecarlo.transport.events import EVENT_SUBSTEP


class Lane:
    """Single-primary replay state, with at most block_size + draws row slots."""

    def __init__(
        self, metadata, schema, directions, omega, seed, count, repeat, block_size=16, *, xp=np
    ):
        self.xp = xp  # Row payloads live here; selection state stays on the host.
        self.metadata = metadata
        self.directions = directions
        self.omega = omega
        self.angular = omega / omega.sum()
        self.rng = np.random.Generator(np.random.Philox([int(seed), repeat, 2077]))
        self.pilot = self.rng.random(count) < 0.9
        self.slots = {k: xp.empty((count, *v.shape[1:]), v.dtype) for k, v in schema.items()}
        self.pending = {k: xp.empty((block_size, *v.shape[1:]), v.dtype) for k, v in schema.items()}
        self.j = np.empty(count, dtype=int)
        self.raw = np.empty(count)
        self.total = 0.0
        self.seen = 0
        self.fill = 0
        self.block_size = block_size
        self.closed = False
        self.writes = 0
        self.pilot_seconds = 0.0
        self.pilot_calls = 0
        self.prepared_blocks = 0

    @property
    def array_bytes(self):
        return sum(
            v.nbytes
            for v in (*self.pending.values(), *self.slots.values(), self.pilot, self.j, self.raw)
        )

    def _accept(self, rows, offset):
        """Copy rows into the pending block up to its capacity and return the new offset."""
        n = min(self.block_size - self.fill, len(rows["flight_id"]) - offset)
        for k, v in self.pending.items():
            v[self.fill : self.fill + n] = rows[k][offset : offset + n]
        self.fill += n
        self.writes += n
        return offset + n

    def _check(self, rows):
        """Refuse substeps and gaps. ``rows`` holds host copies of the key columns."""
        ids = rows["flight_id"]
        start = self.seen + self.fill
        if (
            self.closed
            or np.any(rows["substep_id"] != 0)
            or np.any(rows.get("event_kind", 0) == EVENT_SUBSTEP)
            or not np.array_equal(ids, np.arange(start, start + len(ids)))
        ):
            raise ValueError("need consecutive complete unsplit flights in an open lane")

    @property
    def full(self):
        return self.fill == self.block_size

    def block(self):
        """Pending rows with local flight IDs, ready for the pilot."""
        rows = {k: v[: self.fill] for k, v in self.pending.items()}
        local = dict(self.metadata, **rows)
        local["flight_id"] = self.xp.arange(self.fill)
        return local

    def push(self, rows):
        """Accept consecutive complete rows. A yield leaves the pending block intact."""
        self._check(rows)
        offset = 0
        while offset < len(rows["flight_id"]):
            offset = self._accept(rows, offset)
            if self.full:
                self._flush()

    def _flush(self):
        start = perf_counter()
        raw = flight.pilot_weights(self.block(), self.directions, self.omega)
        self.pilot_seconds += perf_counter() - start
        self.pilot_calls += 1
        self.consume(raw)

    def consume(self, raw):
        """Update every draw slot from the pilot weights of the pending block."""
        self.prepared_blocks += 1
        if (
            raw.shape != (self.fill, len(self.omega))
            or not np.all(np.isfinite(raw))
            or np.any(raw < 0)
        ):
            raise ValueError("invalid pilot weights")
        mass = raw.sum()
        total = self.total + mass
        active = self.pilot & (total > 0)
        replace = np.full(len(active), self.fill / (self.seen + self.fill))
        if total > 0:
            replace[active] = mass / total
        change = self.rng.random(len(active)) < replace
        uniform = np.flatnonzero(change & ~active)
        pilot = np.flatnonzero(change & active)
        if uniform.size:
            i = self.rng.integers(self.fill, size=uniform.size)
            j = self.rng.choice(len(self.omega), size=uniform.size, p=self.angular)
            self._write(uniform, i, j, raw)
        if pilot.size:
            i, j = np.unravel_index(
                self.rng.choice(raw.size, size=pilot.size, p=raw.ravel() / mass), raw.shape
            )
            self._write(pilot, i, j, raw)
        self.total = total
        self.seen += self.fill
        self.fill = 0

    def _write(self, slots, i, j, raw):
        to, frm = self.xp.asarray(slots), self.xp.asarray(i)
        for k, v in self.slots.items():
            v[to] = self.pending[k][frm]
        self.j[slots] = j
        self.raw[slots] = raw[i, j]
        self.writes += len(slots)

    def finish(self):
        if self.closed or not (self.seen or self.fill):
            raise ValueError("need a nonempty open lane")
        if self.fill:
            self._flush()
        return self.draws()

    def draws(self):
        """Close the lane and return its selected rows and pair columns."""
        if self.closed or self.fill or not self.seen:
            raise ValueError("need a nonempty open lane")
        self.closed = True
        uniform = self.angular[self.j] / self.seen
        q = 0.9 * self.raw / self.total + 0.1 * uniform if self.total else uniform
        count = len(q)
        return self.slots, (self.j, q, self.rng.random(count), self.rng.random(count))


def _flush_together(lanes, directions, omega, pilot=None):
    """Evaluate the pending pilot blocks of several lanes in one call.

    Pilot weights are per flight, so concatenating blocks changes only the
    call count. Each lane still consumes its own block with its own stream.
    """
    xp = lanes[0].xp
    blocks = [lane.block() for lane in lanes]
    sizes = [len(b["flight_id"]) for b in blocks]
    rows = dict(lanes[0].metadata)
    for k in lanes[0].pending:
        rows[k] = xp.concatenate([b[k] for b in blocks])
    rows["flight_id"] = xp.arange(sum(sizes))
    start = perf_counter()
    raw = (pilot or flight.pilot_weights)(rows, directions, omega)
    raw = getattr(xp, "asnumpy", np.asarray)(raw)
    elapsed = perf_counter() - start
    for lane, part, size in zip(lanes, np.split(raw, np.cumsum(sizes)[:-1]), sizes, strict=True):
        lane.pilot_seconds += elapsed * size / len(rows["flight_id"])
        lane.pilot_calls += 1 / len(lanes)
        lane.consume(part)


def stream_chunks(lanes, chunks, directions, omega, pilot=None):
    """Feed ``{lane: [rows, 0]}`` chunks, evaluating full blocks together."""
    while chunks:
        for i, item in chunks.items():
            item[1] = lanes[i]._accept(*item)
        ready = [lanes[i] for i in chunks if lanes[i].full]
        if ready:
            _flush_together(ready, directions, omega, pilot)
        chunks = {i: c for i, c in chunks.items() if c[1] < len(c[0]["flight_id"])}


def replay(
    histories, seeds, directions, omega, count, repeat, *, quantum=16, reverse=False, batched=True
):
    """Replay transport captures using bounded lane state and forced row yields.

    With batched, every round evaluates all full pending blocks in one pilot
    call, as a device kernel would evaluate them across lanes. Lane state and
    draws are unchanged; only transient pilot scratch spans the lanes.
    """
    first = histories[0]
    schema = {k: first[k] for k in _SEG_ARRAYS if k in first}
    geometry = ("Ne", "thickness_ang", "crystal_width_ang", "crystal_height_ang", "n_layers")
    metadata = {k: first[k] for k in geometry if k in first}
    lanes = [Lane(metadata, schema, directions, omega, s, count, repeat) for s in seeds]
    lengths = [len(h["flight_id"]) for h in histories]
    order = range(len(lanes))
    if reverse:
        order = reversed(order)
    order = tuple(order)
    for offset in range(0, max(lengths), quantum):
        chunks = {}
        for i in order:
            if offset < lengths[i]:
                sl = slice(offset, min(offset + quantum, lengths[i]))
                chunk = {k: histories[i][k][sl] for k in schema}
                if batched:
                    lanes[i]._check(chunk)
                    chunks[i] = [chunk, 0]
                else:
                    lanes[i].push(chunk)
        stream_chunks(lanes, chunks, directions, omega)
    if batched:
        tail = [lane for lane in lanes if lane.fill]
        if tail:
            _flush_together(tail, directions, omega)
        results = [lane.draws() for lane in lanes]
    else:
        results = [lane.finish() for lane in lanes]
    selected, draw_columns = zip(*results, strict=True)
    slots = dict(metadata, **{k: np.concatenate([s[k] for s in selected]) for k in schema})
    pairs = (np.arange(len(lanes) * count), *map(np.concatenate, zip(*draw_columns, strict=True)))
    return slots, pairs, lanes


def check_replay(histories, seeds, directions, omega, count):
    """Compare actual h-BN marks across forced yields and primary reorder."""

    def marks(group, keys, quantum, reverse):
        slots, pairs, _ = replay(
            group, keys, directions, omega, count, 77, quantum=quantum, reverse=reverse
        )
        bins, weights = batch.score(slots, directions, omega, pairs)
        return slots["flight_id"], pairs[1], bins, weights

    expected = marks(histories, seeds, 16, False)
    actual = marks(histories[::-1], seeds[::-1], 1, True)
    for before, after in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(before.reshape(-1, count), after.reshape(-1, count)[::-1])


def _timed_arm(setup, finish, *, trace):
    if trace:
        start()
    try:
        t0 = perf_counter()
        prepared = setup()
        t1 = perf_counter()
        result = finish(prepared)
        t2 = perf_counter()
        peak = get_traced_memory()[1] if trace else None
    finally:
        if trace:
            stop()
    return prepared, result, (t1 - t0, t2 - t1, peak)


def benchmark(seeds):
    """Rotated warm comparisons with the same captured histories in each arm."""
    flight.prefix(None, seed=seeds[0])  # Warm transport before measuring the shared capture.
    transport_start = perf_counter()
    histories = [flight.prefix(None, seed=s) for s in seeds]
    transport = perf_counter() - transport_start
    directions, omega = flight.sphere(8)
    _, slots, edges = batch.pack(histories)
    exact = np.array([flight.flight_masses(slots, n) for n in directions]).T * omega
    truth = np.add.reduceat(exact.sum(axis=1), edges[:-1])
    qs = batch.plans(slots, edges, directions, omega)
    flat_q = np.concatenate(qs)
    for count in (48, 192):
        check_replay(histories[:2], seeds[:2], directions, omega, count)
    conditional = np.array(
        [
            np.sum((exact[a:b] - y * q) ** 2 / q)
            for a, b, y, q in zip(edges[:-1], edges[1:], truth, qs, strict=True)
        ]
    )
    arms = [("direct", 0)]
    arms += [(arm, n) for n in (48, 192) for arm in ("retained", "lane", "stream")]
    times = {key: [] for key in arms}
    estimates = {key: [] for key in arms if key[1]}
    pilot_times = {key: [] for key in arms if key[0] in ("lane", "stream")}
    print(
        "seeds",
        seeds[0],
        seeds[-1],
        "rows",
        edges[-1],
        "transport_s",
        transport,
        "mean",
        truth.mean(),
        "primary_variance",
        truth.var(ddof=1),
        "conditional_draw_variance",
        conditional.mean(),
        flush=True,
    )

    def prepare_retained(count, repeat):
        _, rows, offsets = batch.pack(histories)
        q = batch.plans(rows, offsets, directions, omega)
        return rows, batch.draw_pairs(q, offsets, seeds, count, repeat)

    def prepare_direct():
        return batch.pack(histories)[0]

    def score_marks(prepared):
        return batch.score(prepared[0], directions, omega, prepared[1])

    def score_direct(prepared):
        return flight.direct_band(prepared, directions, omega)

    for repeat in range(7):
        for idx in np.roll(np.arange(len(arms)), repeat):
            arm, count = key = arms[idx]
            if arm in ("lane", "stream"):
                setup = partial(
                    replay,
                    histories,
                    seeds,
                    directions,
                    omega,
                    count,
                    repeat,
                    batched=arm == "stream",
                )
            elif arm == "retained":
                setup = partial(prepare_retained, count, repeat)
            else:
                setup = prepare_direct
            finish = score_marks if count else score_direct
            prepared, result, timing = _timed_arm(setup, finish, trace=repeat == 6)
            if count:
                bins, w = result
                _, pairs, *rest = prepared
                ids, j, q, *_ = pairs
                if rest:
                    ids = prepared[0]["flight_id"] + np.repeat(edges[:-1], count)
                    expected_q = flat_q[ids, j]
                    np.testing.assert_allclose(q, expected_q, rtol=1e-13, atol=0)
                    if 0 < repeat < 6:
                        pilot_times[key].append(sum(lane.pilot_seconds for lane in rest[0]))
                np.testing.assert_allclose(w * q, exact[ids, j], rtol=1e-10, atol=0)
                np.testing.assert_array_equal(bins >= 0, w > 0)
                if 0 < repeat < 6:
                    estimates[key].append(w.reshape(len(seeds), count))
            else:
                np.testing.assert_allclose(result, exact.sum(axis=0), rtol=1e-10, atol=0)
            if 0 < repeat < 6:
                times[key].append(timing[:2])
            if repeat == 6:
                staged = prepared[0] if count else prepared
                row_bytes = sum(staged[k].nbytes for k in _SEG_ARRAYS if k in staged)
                msg = [
                    key,
                    "peak_traced_bytes",
                    timing[2],
                    "staged_row_bytes",
                    row_bytes,
                    "staged_row_writes",
                    len(staged["flight_id"]),
                ]
                if count and rest:
                    lanes = rest[0]
                    msg += [
                        "lane_array_bytes",
                        lanes[0].array_bytes,
                        "row_slot_writes",
                        sum(lane.writes for lane in lanes),
                        "pilot_blocks",
                        sum(lane.prepared_blocks for lane in lanes),
                        "pilot_calls",
                        round(sum(lane.pilot_calls for lane in lanes)),
                        "pilot_s_median",
                        np.median(pilot_times[key]),
                    ]
                print(*msg, flush=True)
    refvar = truth.var(ddof=1)
    direct = np.median(np.sum(times["direct", 0], axis=1))
    for (arm, count), stages in times.items():
        score_request = np.sum(stages, axis=1)
        elapsed = np.median(score_request)
        ratio = refvar / (refvar + conditional.mean() / count) if count else 1.0
        print(
            (arm, count),
            "prep_score_s",
            np.median(stages, axis=0),
            "request_s_min_median_max",
            (score_request.min(), elapsed, score_request.max()),
            "variance_ratio",
            ratio,
            "scoring_FOM",
            ratio * direct / elapsed,
            "whole_FOM",
            ratio * (direct + transport) / (elapsed + transport),
        )
        if count:
            w = np.array(estimates[arm, count])
            left = w[:, :, : count // 2].mean(axis=2)
            right = w[:, :, count // 2 :].mean(axis=2)
            variance = 2 * conditional / count
            n = w.shape[0] * len(seeds) ** 2
            se = np.sqrt((conditional / count).sum() / n)
            se2 = np.sqrt((variance**2 + 2 * truth**2 * variance).sum() / n)
            print(
                "mean_error_se",
                (w.mean() - truth.mean(), se),
                "second_moment_error_se",
                ((left * right).mean() - (truth**2).mean(), se2),
                flush=True,
            )


if __name__ == "__main__":
    for first in (421, 1421):
        benchmark(np.arange(first, first + 32))
