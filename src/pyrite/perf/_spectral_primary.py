"""Mergeable spectral evidence, with one row per independent incident primary."""

from collections.abc import Mapping
from itertools import groupby, pairwise

import numpy as np
from numpy.typing import NDArray

from pyrite._util.hashing import canonical_json_digest
from pyrite.montecarlo.runner.adaptive import TAIL_SCORES, RunningMoments

SCHEMA = "pyrite.spectral-primary.v1"
TOP = TAIL_SCORES + 1
ROLES = {
    "pilot",
    "tuning",
    "numerical",
    "accuracy-reference",
    "confirmation",
    "profiling",
    "stress-test",
}
OUTCOMES = {"failed", "missing", "unsupported", "unqualified", "over-budget"}


def _integer(value, minimum):
    return type(value) is int and value >= minimum


def _sealed(payload):
    return {**payload, "sha256": canonical_json_digest(payload)}


def _open(record):
    payload = {key: value for key, value in record.items() if key != "sha256"}
    if canonical_json_digest(payload) != record.get("sha256"):
        raise ValueError("invalid spectral payload digest")
    return payload


def freeze_population(
    *, scene, arm, role, namespace, edges_keV, exact, fine, shards, projections=None
):
    """Freeze the score layout and disjoint RNG streams before a population runs.

    Each shard declares an ID, a batch ID, a stream ID, a global primary start,
    and a count. Shards sharing a batch are combined before retaining its mean.
    The scene identity must bind the scoring contract and physical endpoints.
    """
    exact, fine = list(exact), list(fine)
    fields = exact + fine
    edges = np.asarray(edges_keV, dtype=float)
    if (
        role not in ROLES
        or not all(isinstance(key, str) and key for key in (scene, arm, namespace, *fields))
        or not exact
        or not fine
        or len(set(fields)) != len(fields)
        or edges.ndim != 1
        or len(edges) < 2
        or not np.all(np.isfinite(edges))
        or edges[0] < 0
        or np.any(np.diff(edges) <= 0)
    ):
        raise ValueError("invalid spectral layout or population identity")
    projections = _projections(projections or {}, exact, fine, len(edges) - 1)
    return _sealed(
        dict(
            schema=SCHEMA,
            scene=scene,
            arm=arm,
            role=role,
            namespace=namespace,
            edges_keV=edges.tolist(),
            exact=exact,
            fine=fine,
            projections=projections,
            shards=_shard_layout(shards),
        )
    )


def _projections(projections, exact, fine, bins):
    result = {}
    for name, row in projections.items():
        start, stop = row["bins"]
        if (
            name not in exact
            or row["fine"] not in fine
            or not _integer(start, 0)
            or not _integer(stop, start + 1)
            or stop > bins
        ):
            raise ValueError("invalid exact spectral projection")
        result[name] = dict(fine=row["fine"], bins=[start, stop])
    return result


def _shard_layout(shards):
    if not shards or any(
        not all(isinstance(row[k], str) and row[k] for k in ("id", "batch", "stream"))
        or not _integer(row["start"], 0)
        or not _integer(row["count"], 1)
        for row in shards
    ):
        raise ValueError("invalid spectral shard layout")
    ordered = sorted(shards, key=lambda row: row["start"])
    if any(len({row[key] for row in ordered}) != len(ordered) for key in ("id", "stream")):
        raise ValueError("duplicate shard or reused substream")
    batches = [name for name, _ in groupby(ordered, key=lambda row: row["batch"])]
    if len(set(batches)) != len(batches):
        raise ValueError("batch primary ranges must be contiguous")
    stop = 0
    for row in ordered:
        if row["start"] != stop:
            raise ValueError("overlapping or missing primary ranges")
        stop += row["count"]
    return ordered


def admit_populations(*populations, engine=None):
    """Reject reused logical streams and known adapters' RNG collisions.

    An adapter can supply its engine when calling this for a custom arm name.
    """
    seen = set()
    geant4_seeds = []
    pyrite_shards = []
    for record in populations:
        pop = _open(record)
        streams = {(pop["namespace"], row["stream"]) for row in pop["shards"]}
        if len(streams) != len(pop["shards"]) or seen & streams:
            raise ValueError("reused primary substream")
        seen.update(streams)
        arm_engine = engine or pop["arm"]
        if arm_engine == "geant4":
            for namespace, stream in streams:
                seed = geant4_seed(namespace, stream)
                geant4_seeds.extend((seed, seed + WARMUP_SEED_OFFSET))
        if arm_engine == "pyrite":
            pyrite_shards.extend(
                (pyrite_seed(pop["namespace"], row["stream"]), row["count"])
                for row in pop["shards"]
            )
    if len(set(geant4_seeds)) != len(geant4_seeds):
        raise ValueError("reused Geant4 adapter seed in a measured run or reserved warm-up")
    if pyrite_shards:
        _audit_pyrite_streams(pyrite_shards)


def _score_matrix(pop, exact, fine):
    projected = pop["projections"]
    if set(exact) != set(pop["exact"]) - set(projected) or set(fine) != set(pop["fine"]):
        raise ValueError("spectral score fields differ from the frozen layout")
    exact = {name: np.asarray(value, dtype=float) for name, value in exact.items()}
    fine = {name: np.asarray(value, dtype=float) for name, value in fine.items()}
    for name, spec in projected.items():
        start, stop = spec["bins"]
        spectrum = fine[spec["fine"]]
        if spectrum.ndim != 2:
            raise ValueError("fine spectra require one row per primary and one column per bin")
        exact[name] = spectrum[:, start:stop].sum(axis=1)
    scalars = [exact[name] for name in pop["exact"]]
    spectra = [fine[name] for name in pop["fine"]]
    if scalars[0].ndim != 1 or scalars[0].size == 0:
        raise ValueError("need one score per primary")
    n = scalars[0].size
    bins = len(pop["edges_keV"]) - 1
    if any(x.shape != (n,) for x in scalars) or any(x.shape != (n, bins) for x in spectra):
        raise ValueError("invalid exact or fine primary score dimensions")
    scores = np.column_stack([*scalars, *spectra])
    if not np.all(np.isfinite(scores)) or np.any(scores < 0):
        raise ValueError("primary scores must be finite and nonnegative")
    return scores


class _Moments:
    """Central sums and scatter, with bounded per-column top values."""

    n: int
    mean: NDArray[np.float64]
    m2: NDArray[np.float64]
    m3: NDArray[np.float64]
    m4: NDArray[np.float64]
    scatter: NDArray[np.float64]
    zeros: NDArray[np.int64]
    top: NDArray[np.float64]

    @classmethod
    def block(cls, scores, exact_count):
        out = cls()
        out.n = len(scores)
        out.mean = scores.mean(axis=0)
        centered = scores - out.mean
        squared = centered**2
        out.m2 = squared.sum(axis=0)
        out.m3 = (squared * centered).sum(axis=0)
        out.m4 = (squared**2).sum(axis=0)
        exact = centered[:, :exact_count]
        out.scatter = exact.T @ exact
        out.zeros = np.count_nonzero(scores == 0, axis=0)
        out.top = _top(scores)
        return out

    @classmethod
    def restore(cls, payload, width, exact_count):
        out = cls()
        out.n = payload["n"]
        if not _integer(out.n, 1):
            raise ValueError("invalid primary moment count")
        shapes: dict[str, tuple[int, ...]] = dict.fromkeys(
            ("mean", "m2", "m3", "m4", "zeros"), (width,)
        )
        shapes.update(scatter=(exact_count, exact_count), top=(min(out.n, TOP), width))
        for name, shape in shapes.items():
            values = np.asarray(payload[name], dtype=float)
            if values.shape != shape or not np.all(np.isfinite(values)):
                raise ValueError(f"invalid primary moment array {name}")
            if name == "zeros":
                if (
                    np.any(values < 0)
                    or np.any(values > out.n)
                    or np.any(values != np.floor(values))
                ):
                    raise ValueError("invalid zero primary counts")
                values = values.astype(np.int64)
            setattr(out, name, values)
        return out

    def payload(self):
        return {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in vars(self).items()
        }

    def merge(self, other):
        # Expand each block's central sums about the combined mean, using
        # the old M2 and M3 in the higher-order terms.
        a, b = self.n, other.n
        n = a + b
        delta = other.mean - self.mean
        cross = a * b / n
        self.m4 += (
            other.m4
            + delta**4 * cross * (a * a - a * b + b * b) / n**2
            + 6 * delta**2 * ((a / n) ** 2 * other.m2 + (b / n) ** 2 * self.m2)
            + 4 * delta * (a / n * other.m3 - b / n * self.m3)
        )
        self.m3 += (
            other.m3
            + delta**3 * cross * (a - b) / n
            + 3 * delta * (a / n * other.m2 - b / n * self.m2)
        )
        self.m2 += other.m2 + delta**2 * cross
        shift = delta[: len(self.scatter)]
        self.scatter += other.scatter + np.outer(shift, shift) * cross
        self.mean += delta * (b / n)
        self.n = n
        self.zeros += other.zeros
        self.top = _top(np.concatenate((self.top, other.top)))

    def diagnostics(self, index, elapsed_s):
        scalar = RunningMoments()
        scalar.n = self.n
        for field in ("mean", "m2", "m3", "m4"):
            setattr(scalar, field, float(getattr(self, field)[index]))
        scalar.total = scalar.mean * scalar.n
        scalar.total_sq = scalar.m2 + scalar.n * scalar.mean**2
        scalar.top = self.top[:, index]
        scalar.largest = float(scalar.top.max())
        rse, shift = scalar.relative_se(), scalar.shift()
        return dict(
            vov=scalar.variance_of_variance(),
            shift=shift,
            shift_over_se=shift / rse if rse and shift is not None else None,
            fom=scalar.figure_of_merit(elapsed_s),
            hill_density_slope=scalar.tail_slope(),
            effective_count=scalar.effective_sample_size(),
            largest_yield_share=scalar.max_share(),
            top_variance_share=(
                float(np.sum((scalar.top - scalar.mean) ** 2) / scalar.m2) if scalar.m2 else None
            ),
        )


def _top(scores):
    keep = min(len(scores), TOP)
    return np.sort(np.partition(scores, len(scores) - keep, axis=0)[-keep:], axis=0)


def _width(pop):
    return len(pop["exact"]) + len(pop["fine"]) * (len(pop["edges_keV"]) - 1)


def reduce_block(population, shard_id, start, *, exact: Mapping, fine: Mapping):
    """Reduce a contiguous block of complete primaries to a restartable record."""
    pop = _open(population)
    moments = _Moments.block(_score_matrix(pop, exact, fine), len(pop["exact"]))
    return _sealed(
        dict(
            population=population["sha256"],
            shard=shard_id,
            start=start,
            moments=moments.payload(),
        )
    )


def _admit_block(population, block, shard):
    data = _open(block)
    if data["population"] != population["sha256"] or data["shard"] != shard["id"]:
        raise ValueError("block does not match frozen population and shard")
    if not _integer(data["start"], shard["start"]):
        raise ValueError("invalid primary block start")
    return _Moments.restore(data["moments"], _width(population), len(population["exact"]))


def finish_shard(population, shard_id, blocks):
    """Merge complete, disjoint block ranges and seal the shard for transport."""
    _open(population)
    shard = next((row for row in population["shards"] if row["id"] == shard_id), None)
    if shard is None:
        raise ValueError("unknown frozen shard")
    pos = shard["start"]
    merged = None
    for block in sorted(blocks, key=lambda row: row["start"]):
        moments = _admit_block(population, block, shard)
        if block["start"] != pos:
            raise ValueError("missing or duplicate primary block")
        pos += moments.n
        merged = _merge(merged, moments)
    if merged is None or pos != shard["start"] + shard["count"]:
        raise ValueError("incomplete spectral shard")
    return _sealed(
        dict(
            population=population["sha256"],
            shard=shard_id,
            start=shard["start"],
            moments=merged.payload(),
        )
    )


def native_shard(population, shard_id, moments):
    """Seal one shard an engine reduced natively into the `_Moments` payload.

    `moments` holds the frozen layout's columns, exact fields then each fine
    field's bins, with ``n``, ``mean``, ``m2``-``m4``, exact ``scatter``,
    ``zeros`` and the ascending ``top`` rows. The shard must cover exactly its
    frozen primary range; `merge_population` then admits it like `finish_shard`.
    """
    _open(population)
    shard = next((row for row in population["shards"] if row["id"] == shard_id), None)
    if shard is None:
        raise ValueError("unknown frozen shard")
    restored = _Moments.restore(moments, _width(population), len(population["exact"]))
    if restored.n != shard["count"]:
        raise ValueError("native shard does not cover its frozen primary range")
    return _sealed(
        dict(
            population=population["sha256"],
            shard=shard_id,
            start=shard["start"],
            moments=restored.payload(),
        )
    )


def stream_key(namespace, stream):
    """Unsigned 64-bit key of a frozen (namespace, stream) pair for seeding an engine."""
    if not all(isinstance(key, str) and key for key in (namespace, stream)):
        raise ValueError("invalid RNG namespace or stream")
    return int(canonical_json_digest([namespace, stream])[:16], 16)


# Fine fields shared with the Geant4 tally, from the keys and units of
# `pyrite.perf.detector_scoring.replay_cone_spectrum` (photon counts, eV sums).
REPLAY_FIELDS = {
    "source_count": ("source_photons", 1.0),
    "source_energy_keV": ("source_energy_eV", 1e-3),
    "escape_count": ("escape_photons", 1.0),
    "escape_energy_keV": ("escape_energy_eV", 1e-3),
}
WARMUP_SEED_OFFSET = 1_000_000
PYRITE_AUDIT_SEED_OFFSET = 2_000_000
PYRITE_AUDIT_MAX = 5000
PYRITE_SEED_MODULUS = 2**62  # leaves room for the auxiliary offsets below 2**63
G4_SEED_MAX = 2**31 - 1 - WARMUP_SEED_OFFSET


def geant4_seed(namespace, stream):
    """Seed argument passed to g4bench, leaving room for its warm-up offset."""
    return 1 + stream_key(namespace, stream) % G4_SEED_MAX


def pyrite_seed(namespace, stream):
    """PyRITE transport seed of a frozen (namespace, stream) pair."""
    return stream_key(namespace, stream) % PYRITE_SEED_MODULUS


def _audit_pyrite_streams(shards):
    from pyrite.montecarlo.transport.kinematics import _SM64_GOLDEN

    modulus = 2**64
    inverse = pow(int(_SM64_GOLDEN), -1, modulus)
    intervals = []
    for seed, count in shards:
        if count > modulus:
            raise ValueError("PyRITE primary RNG range exceeds the key space")
        for offset, n in (
            (0, count),
            (WARMUP_SEED_OFFSET, count),
            (PYRITE_AUDIT_SEED_OFFSET, min(count, PYRITE_AUDIT_MAX)),
        ):
            # SplitMix64 is bijective. Dividing its input by the odd stride
            # modulo 2**64 maps each sequence to consecutive indices.
            start = ((seed + offset) * inverse + 1) % modulus
            stop = start + n
            intervals.append((start, min(stop, modulus)))
            if stop > modulus:
                intervals.append((0, stop - modulus))
    intervals.sort()
    if any(stop > start for (_, stop), (start, _) in pairwise(intervals)):
        raise ValueError(
            "reused PyRITE primary RNG key in a measured run or reserved auxiliary run"
        )


class ReplayShardReducer:
    """Accumulate ordered PyRITE score blocks without retaining raw shard rows."""

    def __init__(self, population, shard_id, *, bin_edges_eV, seed):
        pop = _open(population)
        shard = next((row for row in pop["shards"] if row["id"] == shard_id), None)
        if shard is None:
            raise ValueError("unknown frozen shard")
        if seed != pyrite_seed(pop["namespace"], shard["stream"]):
            raise ValueError("replay seed is not the frozen stream's seed")
        if list(bin_edges_eV) != [1e3 * edge for edge in pop["edges_keV"]]:
            raise ValueError("replay edges differ from the frozen population")
        if set(pop["exact"]) - set(pop["projections"]):
            raise ValueError("PyRITE replay exact fields must be fine-field projections")
        if set(pop["fine"]) - REPLAY_FIELDS.keys():
            raise ValueError("unknown PyRITE replay fine field")
        self.population = population
        self.shard = shard
        self.moments: _Moments | None = None

    def append(self, offset, count, scores):
        """Reduce `count` consecutive primaries from a shard-local offset."""
        pos = 0 if self.moments is None else self.moments.n
        if offset != pos or not 0 < count <= self.shard["count"] - pos:
            raise ValueError("missing, duplicate or out-of-range replay block")
        fine = {}
        for name in self.population["fine"]:
            key, scale = REPLAY_FIELDS[name]
            if key not in scores:
                raise ValueError(f"{name}: not in this PyRITE replay")
            fine[name] = np.asarray(scores[key], dtype=float) * scale
        matrix = _score_matrix(self.population, {}, fine)
        if len(matrix) != count:
            raise ValueError("replay score rows differ from the primary block count")
        self.moments = _merge(self.moments, _Moments.block(matrix, len(self.population["exact"])))

    def finish(self):
        if self.moments is None or self.moments.n != self.shard["count"]:
            raise ValueError("incomplete PyRITE replay shard")
        return native_shard(self.population, self.shard["id"], self.moments.payload())


def replay_shard(population, shard_id, scores, *, bin_edges_eV, seed, block=65536):
    """Seal one shard of PyRITE per-primary forward scores as primary evidence.

    `scores` maps replay keys to ``(count, bins)`` arrays in local primary
    order, with ``primary_ids`` equal to ``0..count-1``. The run must have used
    the frozen stream's `pyrite_seed` and edges equal to the population's keV
    edges times 1000. Fine fields take the shared tally names; exact fields
    must be predeclared projections, since the replay has no aggregates.
    """
    reducer = ReplayShardReducer(population, shard_id, bin_edges_eV=bin_edges_eV, seed=seed)
    count = reducer.shard["count"]
    if not np.array_equal(scores.get("primary_ids"), np.arange(count)):
        raise ValueError("replay does not cover the frozen shard's primaries in order")
    if not _integer(block, 1):
        raise ValueError("replay reduction block size must be positive")
    arrays = {}
    for name in population["fine"]:
        key, _ = REPLAY_FIELDS[name]
        if key not in scores:
            raise ValueError(f"{name}: not in this PyRITE replay")
        values = np.asarray(scores[key])
        if values.ndim != 2 or len(values) != count:
            raise ValueError(f"{name}: expected one replay score row per primary")
        arrays[key] = values
    for first in range(0, count, block):
        n = min(block, count - first)
        reducer.append(first, n, {key: values[first : first + n] for key, values in arrays.items()})
    return reducer.finish()


def _merge(left: _Moments | None, right: _Moments) -> _Moments:
    if left is None:
        return right
    left.merge(right)
    return left


def merge_population(population, shards):
    """Admit every planned shard exactly once and keep independent batch means."""
    _open(population)
    by_id = {record["shard"]: record for record in shards}
    if len(by_id) != len(shards) or set(by_id) != {row["id"] for row in population["shards"]}:
        raise ValueError("missing, duplicate or unexpected spectral shards")
    total, batches, prefixes = None, [], []
    n_total = sum(row["count"] for row in population["shards"])
    for name, rows in groupby(population["shards"], key=lambda row: row["batch"]):
        batch = _merge_shards(population, rows, by_id)
        batches.append(dict(id=name, n=batch.n, mean=batch.mean.tolist()))
        total = _merge(total, batch)
        if 2 * total.n >= n_total and total.n > 1:
            prefixes.append(
                [
                    total.n,
                    [total.diagnostics(i, None)["vov"] for i in range(len(population["exact"]))],
                ]
            )
    if total is None:
        raise ValueError("missing spectral shards")
    return _sealed(
        dict(
            schema=SCHEMA,
            status="ok",
            population=population,
            moments=total.payload(),
            batches=batches,
            vov_prefixes=prefixes,
            shard_digests=[by_id[row["id"]]["sha256"] for row in population["shards"]],
        )
    )


def _merge_shards(population, rows, by_id):
    batch = None
    for row in rows:
        record = by_id[row["id"]]
        moments = _admit_block(population, record, row)
        if record["start"] != row["start"] or moments.n != row["count"]:
            raise ValueError("shard range differs from frozen population")
        batch = _merge(batch, moments)
    if batch is None:
        raise ValueError("missing spectral batch shards")
    return batch


def _vov_trend(trend):
    if len(trend) < 3:
        return None
    n, vov = np.asarray(trend).T
    return float(np.polyfit(np.log(n), np.log(vov), 1)[0])


def population_statistics(evidence, *, elapsed_s=None):
    """Return exact covariance of the mean and diagonal fine mean variances.

    Fine cross-bin inference needs the independent batch means. A declared
    exact field can be a coarse bin, cumulative score, aggregate energy or
    either member of a paired source/escape ratio.
    """
    _open(evidence)
    pop = _open(evidence["population"])
    moments = _Moments.restore(evidence["moments"], _width(pop), len(pop["exact"]))
    if moments.n < 2:
        raise ValueError("inference needs at least two independent primaries")
    scale = moments.n * (moments.n - 1)
    diagnostics = {}
    for i, field in enumerate(pop["exact"]):
        row = moments.diagnostics(i, elapsed_s)
        trend = [(n, vov[i]) for n, vov in evidence["vov_prefixes"] if vov[i] and vov[i] > 0]
        row["vov_trend_slope"] = _vov_trend(trend)
        diagnostics[field] = row
    return dict(
        n=moments.n,
        mean=moments.mean,
        covariance_mean=moments.scatter / scale,
        variance_mean=moments.m2 / scale,
        diagnostics=diagnostics,
    )


def population_outcome(population, status, reason):
    """Keep unsuccessful planned work in the same evidence stream."""
    _open(population)
    if status not in OUTCOMES or not isinstance(reason, str) or not reason:
        raise ValueError("invalid spectral population outcome")
    return _sealed(dict(schema=SCHEMA, status=status, reason=reason, population=population))
