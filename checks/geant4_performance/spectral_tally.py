"""Read, merge and independently recompute g4bench spectral tallies (#1663).

``g4bench --workload A|B|C|D`` reduces every primary into a fixed-size tally
(``g4bench/spectral_tally.hh``). This module is its Python side:

* :func:`read_tally` parses one tally file;
* :func:`merge_tallies` merges independent shards without concatenating raw
  events, refusing overlaps, gaps, duplicate shard IDs or seeds, mismatched
  requests and identity checksums that disagree with the declared primary range;
* :func:`oracle_tally` recomputes every accumulator directly from bounded raw
  audit rows, binning with :func:`pyrite.perf.comparison.spectral_bin_indices`
  rather than the C++ code path;
* :func:`summarize` turns accumulators into per-primary means, standard errors
  and the exact covariance of the aggregate/coarse fields.

Layout (per primary): 15 aggregates, 4 x 32 coarse and 4 x 256 fine fields.
Covariance is exact over aggregates + coarse; fine fields keep power sums,
nonzero counts and ``id mod batches`` batch sums.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"G4STALLY"
FINE = 256
COARSE = 32
STRIDE = FINE // COARSE
AGGREGATES = (
    "transmitted",
    "backscattered",
    "side_exited",
    "stopped",
    "transmitted_energy_keV",
    "source_count",
    "source_energy_keV",
    "escape_count",
    "escape_energy_keV",
    "escape_entrance_count",
    "escape_entrance_energy_keV",
    "escape_downstream_count",
    "escape_downstream_energy_keV",
    "escape_side_count",
    "escape_side_energy_keV",
)
SPECTRAL_FIELDS = ("source_count", "source_energy_keV", "escape_count", "escape_energy_keV")
N_AGG = len(AGGREGATES)
N_COV = N_AGG + 4 * COARSE
N_FINE = 4 * FINE
TOP_FIELDS = AGGREGATES[5:9]
TERMINAL_FIELD = {4: 1, 5: 0, 6: 2, 7: 3}  # PyRITE terminal code -> aggregate index
RAW_PHOTON = np.dtype(
    [("primary", "<i8"), ("energy_keV", "<f8"), ("cosine", "<f8"), ("kind", "<i4"), ("face", "<i4")]
)
RAW_TERMINAL = np.dtype(
    [("primary", "<i8"), ("terminal", "<i4"), ("pad", "<i4"), ("exit_keV", "<f8")]
)
ADDITIVE = (
    "cov_sum",
    "cov_cross",
    "cov_nonzero",
    "agg_p3",
    "agg_p4",
    "fine_sum",
    "fine_sumsq",
    "fine_nonzero",
    "batch_n",
    "batch_sum",
)
COUNTERS = (
    "created",
    "below_floor",
    "outside_acceptance",
    "overflow",
    "escaped",
    "removed",
    "zero_spectral",
    "photon_steps",
    "electron_steps",
)
_MASK = (1 << 64) - 1


def read_tally(path: Path) -> dict[str, Any]:
    """Parse one tally file into its header and named float64 arrays."""
    data = Path(path).read_bytes()
    if data[:8] != MAGIC:
        raise ValueError(f"{path}: not a g4bench spectral tally")
    length = int.from_bytes(data[8:16], "little")
    header = json.loads(data[16 : 16 + length])
    if header.get("format") != "g4bench-spectral-tally" or header.get("version") != 1:
        raise ValueError(f"{path}: unsupported tally format")
    offset = 16 + length
    arrays = {}
    for name, count in header.pop("arrays"):
        arrays[name] = np.frombuffer(data, dtype="<f8", count=count, offset=offset).copy()
        offset += 8 * count
    if offset != len(data):
        raise ValueError(f"{path}: trailing or truncated tally data")
    arrays["cov_cross"] = arrays["cov_cross"].reshape(N_COV, N_COV)
    arrays["batch_sum"] = arrays["batch_sum"].reshape(header["batches"], N_FINE)
    k = header["top_k"]
    arrays["top_value"] = arrays["top_value"].reshape(len(TOP_FIELDS), k)
    arrays["top_id"] = arrays["top_id"].reshape(len(TOP_FIELDS), k)
    header["edges_keV"] = np.asarray(header["edges_keV"], dtype=np.float64)
    return {"header": header, **arrays}


def _mix(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def id_checksum(first: int, count: int, chunk: int = 1 << 22) -> int:
    """Expected order-independent identity checksum of primaries ``first..first+count-1``."""
    total = 0
    for start in range(first, first + count, chunk):
        ids = np.arange(start, min(start + chunk, first + count), dtype=np.uint64)
        total = (total + int(_mix(ids).sum(dtype=np.uint64))) & _MASK
    return total


def score_checksum(ids: np.ndarray, cov_vectors: np.ndarray) -> int:
    """Order-independent checksum of each primary's id and covariance-field scores."""
    h = _mix(ids)
    bits = np.ascontiguousarray(cov_vectors, dtype="<f8").view(np.uint64)
    for i in range(N_COV):
        h = _mix(h ^ bits[:, i])
    return int(h.sum(dtype=np.uint64))


def _top(values: np.ndarray, ids: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    keep = values > 0
    values, ids = values[keep], ids[keep]
    order = np.lexsort((ids, -values))[:k]
    out_v = np.full(k, np.nan)
    out_i = np.full(k, -1.0)
    out_v[: len(order)] = values[order]
    out_i[: len(order)] = ids[order]
    return out_v, out_i


def _hex(value: int) -> str:
    return f"{value & _MASK:016x}"


def check_identity(tally: dict[str, Any]) -> None:
    """Refuse a tally whose primaries are not exactly its declared range."""
    h = tally["header"]
    if h["n"] != h["histories"]:
        raise ValueError(f"tally covers {h['n']} of {h['histories']} declared primaries")
    if h["id_checksum"] != _hex(id_checksum(h["first_primary"], h["histories"])):
        raise ValueError("primary identity checksum disagrees with the declared range")
    if h["counters"]["overflow"]:
        raise ValueError("photon above the endpoint or nonpositive energy was produced")
    if h["workload"] == "D":
        c = h["counters"]
        tracked = c["escaped"] + c["removed"]
        # Counters give the admitted population even without the source co-tally.
        admitted = c["created"] - c["below_floor"] - c["outside_acceptance"] - c["overflow"]
        source = tally["cov_sum"][AGGREGATES.index("source_count")]
        if tracked != admitted or (
            h["source_cotally"] and not np.isclose(tracked, source, rtol=0, atol=0.5)
        ):
            raise ValueError("admitted forward photons are neither escaped nor removed")


def merge_tallies(shards: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge independent shards; each must carry a ``shard`` identity dict."""
    if not shards:
        raise ValueError("no shards to merge")
    ref = shards[0]["header"]
    same = ("workload", "batches", "top_k", "floor_keV", "min_cosine", "source_cotally")
    for s in shards:
        h = s["header"]
        check_identity(s)
        if any(h[k] != ref[k] for k in same) or not np.array_equal(
            h["edges_keV"], ref["edges_keV"]
        ):
            raise ValueError("shards were produced for different requests")
        if s["shard"]["request_sha256"] != shards[0]["shard"]["request_sha256"]:
            raise ValueError("shards resolve different request digests")
    ids = [s["shard"]["index"] for s in shards]
    seeds = [s["shard"]["seed"] for s in shards]
    if len(set(ids)) != len(ids) or len(set(seeds)) != len(seeds):
        raise ValueError("duplicate shard index or reused seed")
    spans = sorted((s["header"]["first_primary"], s["header"]["histories"]) for s in shards)
    cursor = 0
    for first, count in spans:
        if first != cursor:
            raise ValueError(f"primary ranges overlap or leave a gap at {cursor}")
        cursor = first + count
    merged = {k: sum(s[k] for s in shards) for k in ADDITIVE}
    k = ref["top_k"]
    merged["top_value"] = np.empty((len(TOP_FIELDS), k))
    merged["top_id"] = np.empty((len(TOP_FIELDS), k))
    for f in range(len(TOP_FIELDS)):
        v = np.concatenate([s["top_value"][f] for s in shards])
        i = np.concatenate([s["top_id"][f] for s in shards])
        finite = np.isfinite(v)
        merged["top_value"][f], merged["top_id"][f] = _top(v[finite], i[finite], k)
    header = {key: ref[key] for key in (*same, "edges_keV")}
    header.update(
        first_primary=0,
        histories=cursor,
        n=sum(s["header"]["n"] for s in shards),
        counters={c: sum(s["header"]["counters"][c] for s in shards) for c in COUNTERS},
        id_checksum=_hex(sum(int(s["header"]["id_checksum"], 16) for s in shards)),
        score_checksum=_hex(sum(int(s["header"]["score_checksum"], 16) for s in shards)),
        raw_overflow=any(s["header"]["raw_overflow"] for s in shards),
        shards=sorted((s["shard"] for s in shards), key=lambda d: d["first_primary"]),
    )
    merged["header"] = header
    check_identity(merged)
    return merged


def read_raw(stems: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate bounded raw audit rows from every worker stem."""
    photons = [np.fromfile(f"{s}.photons", dtype=RAW_PHOTON) for s in stems]
    terminals = [np.fromfile(f"{s}.terminals", dtype=RAW_TERMINAL) for s in stems]
    return np.concatenate(photons), np.concatenate(terminals)


def primary_vectors(
    request: dict[str, Any],
    workload: str,
    photons: np.ndarray,
    terminals: np.ndarray,
    *,
    source_cotally: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Direct per-primary ``(ids, cov_vectors, fine_vectors)`` from raw rows."""
    from pyrite.perf.comparison import spectral_bin_indices

    ids = np.sort(terminals["primary"])
    if len(np.unique(ids)) != len(ids):
        raise ValueError("raw audit repeats a primary terminal")
    row = {int(p): i for i, p in enumerate(ids)}
    cov = np.zeros((len(ids), N_COV))
    fine = np.zeros((len(ids), N_FINE))
    for t in terminals:
        r = row[int(t["primary"])]
        cov[r, TERMINAL_FIELD[int(t["terminal"])]] = 1.0
        if t["terminal"] == 5:
            cov[r, 4] = t["exit_keV"]

    def score(rows: np.ndarray, pair: int) -> None:
        if not len(rows):
            return
        bins = spectral_bin_indices(request, rows["energy_keV"])
        accepted = (bins >= 0) & (rows["cosine"] >= request["acceptance"]["min_cosine"])
        for p, b, e, face in zip(
            rows["primary"][accepted],
            bins[accepted],
            rows["energy_keV"][accepted],
            rows["face"][accepted],
            strict=True,
        ):
            r = row[int(p)]
            fine[r, 2 * pair * FINE + b] += 1.0
            fine[r, (2 * pair + 1) * FINE + b] += e
            cov[r, 5 + 2 * pair] += 1.0
            cov[r, 6 + 2 * pair] += e
            if pair == 1:
                cov[r, 9 + 2 * face] += 1.0
                cov[r, 10 + 2 * face] += e

    created = photons[photons["kind"] == 0]
    escaped = photons[photons["kind"] == 1]
    if workload in "BC" or (workload == "D" and source_cotally):
        score(created, 0)
    if workload == "D":
        score(escaped, 1)
    elif len(escaped) or np.any(photons["kind"] == 2):
        raise ValueError(f"workload {workload} recorded photon transport")
    for field in range(4):
        block = fine[:, field * FINE : (field + 1) * FINE].reshape(len(ids), COARSE, STRIDE)
        coarse = cov[:, N_AGG + field * COARSE : N_AGG + (field + 1) * COARSE]
        for j in range(STRIDE):  # sequential, matching the C++ summation order
            coarse += block[:, :, j]
    return ids, cov, fine


def oracle_tally(
    ids: np.ndarray, cov: np.ndarray, fine: np.ndarray, *, batches: int, top_k: int
) -> dict[str, Any]:
    """Accumulators computed directly from per-primary vectors."""
    batch = (ids % batches).astype(int)
    batch_sum = np.zeros((batches, N_FINE))
    np.add.at(batch_sum, batch, fine)
    top_value = np.empty((len(TOP_FIELDS), top_k))
    top_id = np.empty((len(TOP_FIELDS), top_k))
    for f in range(len(TOP_FIELDS)):
        top_value[f], top_id[f] = _top(cov[:, 5 + f], ids.astype(float), top_k)
    agg = cov[:, :N_AGG]
    return dict(
        cov_sum=cov.sum(axis=0),
        cov_cross=np.triu(cov.T @ cov),
        cov_nonzero=(cov != 0).sum(axis=0).astype(float),
        agg_p3=(agg**3).sum(axis=0),
        agg_p4=(agg**4).sum(axis=0),
        fine_sum=fine.sum(axis=0),
        fine_sumsq=(fine**2).sum(axis=0),
        fine_nonzero=(fine != 0).sum(axis=0).astype(float),
        batch_n=np.bincount(batch, minlength=batches).astype(float),
        batch_sum=batch_sum,
        top_value=top_value,
        top_id=top_id,
        zero_spectral=int(np.sum((cov[:, 5] == 0) & (cov[:, 7] == 0))),
        score_checksum=_hex(score_checksum(ids, cov)),
    )


def compare_to_oracle(tally: dict[str, Any], oracle: dict[str, Any], rtol: float = 1e-12) -> None:
    """Raise unless streaming accumulators equal the direct raw calculation."""
    for key in (*ADDITIVE, "top_value", "top_id"):
        if not np.allclose(tally[key], oracle[key], rtol=rtol, atol=0.0, equal_nan=True):
            raise ValueError(f"streaming {key} disagrees with the raw oracle")
    if tally["header"]["counters"]["zero_spectral"] != oracle["zero_spectral"]:
        raise ValueError("zero-primary count disagrees with the raw oracle")


def summarize(tally: dict[str, Any]) -> dict[str, Any]:
    """Per-primary means, standard errors and exact covariance of the mean."""
    n = tally["header"]["n"]
    if n < 2:
        raise ValueError("need at least two primaries")
    mean = tally["cov_sum"] / n
    cross = tally["cov_cross"] + np.triu(tally["cov_cross"], 1).T
    cov_mean = (cross - n * np.outer(mean, mean)) / (n - 1) / n
    fine_mean = tally["fine_sum"] / n
    fine_var = np.maximum(tally["fine_sumsq"] / n - fine_mean**2, 0.0) * n / (n - 1)
    se = np.sqrt(np.maximum(np.diag(cov_mean), 0.0))
    return dict(
        n=n,
        aggregates={
            name: dict(mean=float(mean[i]), se=float(se[i]), nonzero=int(tally["cov_nonzero"][i]))
            for i, name in enumerate(AGGREGATES)
        },
        cov_mean=cov_mean,
        fine_mean=fine_mean.reshape(4, FINE),
        fine_se=np.sqrt(fine_var / n).reshape(4, FINE),
        batch_mean=tally["batch_sum"] / np.maximum(tally["batch_n"], 1)[:, None],
    )
