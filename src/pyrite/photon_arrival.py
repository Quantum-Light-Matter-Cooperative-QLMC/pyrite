"""Arrival-time scoring for tracked photon hits."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c

from .photon_observation import _marginal_rtol

ARRIVAL_MODEL = "ordinary-hit-arrival.v1"
TIME_REFERENCE = "bunch-reference-at-target-entrance"
ARRIVAL_ARRAYS = ("arrival_time_edges_s", "arrival_counts_per_primary")
_ANG_TO_S = 1.0e-10 / c
_MAX_CELLS = 1_000_000


@dataclass(frozen=True, slots=True)
class PhotonArrivalTally:
    """Joint arrival-time and energy counts in photons per incident electron.

    The axes of `counts_per_primary` are time bin, energy bin, and category
    (direct or redistributed). The final index on each bin axis retains all
    hits outside the corresponding edges. The energy edges are those of the
    parent aperture tally, in eV. The time edges are in seconds.
    """

    time_edges_s: np.ndarray
    time_reference: str
    counts_per_primary: np.ndarray


def advance_photon_clock(clock_ang: float, distance_ang: float) -> float:
    """Advance the lab-frame clock recorded as c times elapsed time in Å.

    Source: NIST SP 330 §2.3.1, vacuum light-speed definition, so
    `c * dt = ds`. Assume vacuum-speed rays in all traversed media and
    prompt collisions/atomic relaxation. A zero flight gives zero delay.
    Validation: photon-mc-arrival-time.
    """
    return clock_ang + distance_ang


def segment_emission_clock(segments, sources):
    """Interpolate start/end transport ages at the sampled path fraction.

    Source: the charged transport output contract (start/end age and bunch
    offset) with a linear time interpolant over one straight row. Start and
    end points reproduce the corresponding transport ages plus one bunch
    offset. Validation: photon-mc-arrival-time.
    """
    n = len(segments["L_ang"])
    clocks = []
    for field in ("t_start_ang", "t_end_ang", "t0_ang"):
        clock = np.asarray(segments.get(field), dtype=float)
        if clock.shape != (n,) or not np.isfinite(clock).all():
            raise ValueError(f"photon arrival scoring requires finite segment field {field}")
        clocks.append(clock)
    start, end, bunch = clocks
    if np.any(end < start):
        raise ValueError("photon arrival scoring requires forward segment clocks")
    row = sources.segment_index
    length = segments["L_ang"][row]
    offset = sources.position_ang - segments["r_mid"][row]
    along = np.sum(offset * segments["v_hat"][row], axis=1)
    fraction = np.clip(0.5 + along / length, 0.0, 1.0)
    return bunch[row] + start[row] + fraction * (end[row] - start[row])


def validate_arrival_grid(edges, n_energy_bins):
    if len(edges) * (n_energy_bins + 1) > _MAX_CELLS:
        raise ValueError("photon arrival histogram exceeds 1,000,000 time-energy cells")


def _bins(values, edges):
    index = np.searchsorted(edges[1:-1], values, side="right")
    index[(values < edges[0]) | (values > edges[-1])] = edges.size - 1
    return index


def score_arrival(score, time_edges_s, direct_exits):
    exits = score.histories.exits
    hit = np.asarray(exits["detected"], dtype=bool)
    time_edges_s = np.asarray(time_edges_s, dtype=float)
    clock = exits["time_ang"][hit] * _ANG_TO_S
    if not np.isfinite(clock).all():
        raise ValueError("photon hits lack finite arrival times")
    t = _bins(clock, time_edges_s)
    e = _bins(exits["energy_eV"][hit], score.edges_eV)
    shape = (time_edges_s.size, score.edges_eV.size, 2)
    keys = np.ravel_multi_index((t, e, (~direct_exits[hit]).astype(int)), shape)
    counts = np.bincount(keys, weights=exits["weight"][hit], minlength=np.prod(shape))
    return dict(
        arrival_time_edges_s=time_edges_s,
        arrival_counts_per_primary=counts.reshape(shape) / score.n_primaries,
    )


def arrival_from_payload(metadata, arrays):
    config = metadata["provenance"].get("arrival_scoring")
    present = set(ARRIVAL_ARRAYS) & arrays.keys()
    if config is None and not present:
        return None
    if config is None or present != set(ARRIVAL_ARRAYS):
        raise ValueError("incomplete transported photon arrival tally")
    if config["model"] != ARRIVAL_MODEL or config["time_reference"] != TIME_REFERENCE:
        raise ValueError("unsupported transported photon arrival model")
    time, counts = (arrays[name] for name in ARRIVAL_ARRAYS)
    edges = arrays["edges_eV"]
    if (
        time.dtype.kind != "f"
        or not np.array_equal(time, config["time_edges_s"])
        or time.ndim != 1
        or time.size < 2
        or not np.isfinite(time).all()
        or np.any(np.diff(time) <= 0)
        or counts.dtype.kind != "f"
        or counts.shape != (time.size, edges.size, 2)
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
    ):
        raise ValueError("invalid transported photon arrival arrays")
    validate_arrival_grid(time, edges.size - 1)
    expected = (
        np.column_stack((arrays["direct_per_primary_eV"], arrays["redistributed_per_primary_eV"]))
        * np.diff(edges)[:, None]
    )
    marginal = counts.sum(axis=0)
    rtol = _marginal_rtol(metadata)
    if not (
        np.allclose(marginal[:-1], expected, rtol=rtol, atol=0)
        and np.isclose(
            marginal[-1].sum(), metadata["unbinned_detected_per_primary"], rtol=rtol, atol=0
        )
    ):
        raise ValueError("arrival-time marginal disagrees with the photon aperture tally")
    return PhotonArrivalTally(time, config["time_reference"], counts)
