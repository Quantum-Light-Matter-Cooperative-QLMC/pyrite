"""Opt-in electron deposition from completed midpoint histories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.constants import elementary_charge

from ..materials._composition_density import _density
from ..montecarlo.transport.events import SegmentEvent, check_segment_event_contract
from ..montecarlo.transport.secondaries import secondary_energy_balance
from ..montecarlo.transport.shell_transport import hard_event_energy_accounting

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from .trajectory_product import Trajectories


@dataclass(frozen=True, eq=False)
class DoseResult:
    """Cartesian scores in x, y, z order per sampled primary.

    Layer means include deposition outside the grid. Ledger arrays are raw
    keV by primary. Vacuum dose and single-primary standard error are NaN.
    """

    edges_ang: tuple[np.ndarray, ...]
    energy_keV: np.ndarray
    stderr_keV: np.ndarray
    mass_kg: np.ndarray
    dose_Gy: np.ndarray
    layer_keV: np.ndarray
    ledger: dict[str, np.ndarray]
    provenance: dict[str, str | int | float]

    @property
    def depth_keV(self) -> np.ndarray:
        """Energy per primary per z interval integrated over the grid aperture."""
        return self.energy_keV.sum(axis=(0, 1))

    @property
    def totals_keV(self) -> dict[str, float]:
        """Ledger summed over the sampled population."""
        return {k: float(v.sum()) for k, v in self.ledger.items()}

    def scaled_dose(self, charge_C: float) -> np.ndarray:
        """Dose in Gy for incident charge magnitude in C (or Gy/s for C/s)."""
        if not np.isfinite(charge_C) or charge_C < 0:
            raise ValueError("charge must be finite and nonnegative")
        return self.dose_Gy * (charge_C / elementary_charge)

    def save(self, path: str | Path) -> None:
        """Write a compressed NPZ score with JSON provenance and no pickle."""
        with Path(path).open("wb") as stream:
            np.savez_compressed(
                stream,
                allow_pickle=False,
                x_ang=self.edges_ang[0],
                y_ang=self.edges_ang[1],
                z_ang=self.edges_ang[2],
                energy_keV=self.energy_keV,
                stderr_keV=self.stderr_keV,
                mass_kg=self.mass_kg,
                dose_Gy=self.dose_Gy,
                depth_keV=self.depth_keV,
                layer_keV=self.layer_keV,
                provenance=json.dumps(self.provenance, sort_keys=True),
                **{f"history_{k}_keV": v for k, v in self.ledger.items()},
            )


def _edges(values):
    a = np.array(values, dtype=float, copy=True)
    if a.ndim != 1 or a.size < 2 or not np.isfinite(a).all() or np.any(np.diff(a) <= 0):
        raise ValueError("expected finite strictly increasing 1-D edges")
    return a


def _overlap(edges, lo, hi):
    return np.maximum(0, np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo))


def _mass(case, layers, edges):
    widths = []
    for axis, key in zip(edges[:2], ("crystal_width_mm", "crystal_height_mm"), strict=True):
        half = np.inf if case[key] is None else case[key] * 5e6
        widths.append(_overlap(axis, -half, half))
    column = sum(_density(comp) * _overlap(edges[2], lo, hi) for lo, hi, comp in layers)
    return np.outer(*widths)[:, :, None] * column * 1e-27  # g/cm³ × Å³ → kg


def _check_rows(rows, shell):
    required = [
        "layer",
        "electron_id",
        "L_ang",
        "E_start_keV",
        "E_end_keV",
        "event_kind",
        "flight_id",
        "substep_id",
        "t_start_ang",
        "t_end_ang",
    ]
    if shell:
        required.extend(["hard_W_keV", "hard_channel", "track_id"])
    if not isinstance(rows.get("L_ang"), np.ndarray):
        raise ValueError("dose requires complete host segment arrays")
    n = rows["L_ang"].size
    for key in [*required, "r_mid", "v_hat"]:
        shape = (n, 3) if key in ("r_mid", "v_hat") else (n,)
        if np.shape(rows.get(key)) != shape or not np.isfinite(rows[key]).all():
            raise ValueError(f"missing or invalid segment field {key}")
    if np.any(rows["L_ang"] < 0) or not np.allclose(np.linalg.norm(rows["v_hat"], axis=1), 1):
        raise ValueError("invalid segment length or direction")
    if rows.get("initial_E_keV") is None or rows.get("n_missed") is None:
        raise ValueError("missing incident metadata")
    if np.isin(
        rows["event_kind"],
        [
            SegmentEvent.GROOVE_SURFACE,
            SegmentEvent.DECHANNEL,
            SegmentEvent.ANNIHILATION,
            SegmentEvent.HARD_RADIATIVE,
        ],
    ).any():
        raise ValueError("unsupported electron event")
    check_segment_event_contract(
        dict(rows, electron_id=rows["track_id"] if shell else rows["electron_id"])
    )


def _validate(case, rows):
    if case.get("energy_model") != "midpoint":
        raise ValueError("dose requires midpoint transport")
    if case.get("radiative_model", "uncoupled") != "uncoupled" or any(
        rows.get(k) is not None for k in ("radiative", "hard_radiative_k_eV", "pair_production")
    ):
        raise ValueError("dose requires uncoupled radiation")
    if case.get("groove_spacing_ang") is not None or case.get("channeling") is not None:
        raise ValueError("dose requires planar electron transport")
    shell = case.get("inelastic_model", "continuous") == "shell-soft-hard"
    if shell:
        required = (
            "track_id",
            "secondary_tracks",
            "secondaries",
            "hard_W_keV",
            "hard_channel",
            "inelastic",
        )
        if any(rows.get(k) is None for k in required):
            raise ValueError("shell dose requires transported secondaries and hard event metadata")
        threshold = case.get("secondary_threshold_eV")
        if threshold is None or not np.isclose(
            rows["secondaries"]["threshold_eV"], threshold, rtol=1e-15, atol=0
        ):
            raise ValueError("inconsistent secondary threshold")
    elif any(rows.get(k) is not None for k in ("hard_W_keV", "secondaries", "inelastic")):
        raise ValueError("unexpected shell metadata")
    if rows.get("Ne") != case["Ne"] or rows.get("n_step_limited") != 0:
        raise ValueError("incomplete primary population")
    _check_rows(rows, shell)
    return shell


def _check_material(rows, layers, shell):
    layer = rows["layer"]
    if np.any(layer < 0) or np.any(layer >= len(layers)):
        raise ValueError("invalid segment layer")
    bounds = np.array([(lo, hi) for lo, hi, _ in layers])
    z = rows["r_mid"][:, 2]
    half = abs(rows["L_ang"] * rows["v_hat"][:, 2]) / 2
    # Match the row contract's interface nudge tolerance in angstroms.
    if np.any(z - half < bounds[layer, 0] - 1e-5) or np.any(z + half > bounds[layer, 1] + 1e-5):
        raise ValueError("segment crosses its material layer")
    if shell:
        transfer = rows["hard_W_keV"]
        hard = rows["event_kind"] == SegmentEvent.HARD_INELASTIC
        allowed = hard | (rows["event_kind"] == SegmentEvent.CUTOFF)
        if (
            np.any(transfer < 0)
            or np.any(transfer > rows["E_end_keV"])
            or np.any((transfer > 0) != (rows["hard_channel"] >= 0))
            or np.any(hard & (transfer == 0))
            or np.any(~allowed & (transfer > 0))
        ):
            raise ValueError("inconsistent hard event transfer")
        tracks = rows["secondary_tracks"]
        track = rows["track_id"]
        if (
            np.any(track < 0)
            or np.any(track >= len(tracks["track_id"]))
            or not np.array_equal(tracks["electron_id"][track], rows["electron_id"])
        ):
            raise ValueError("inconsistent secondary history")


def _losses(rows, shell, n):
    owner = rows["electron_id"]
    kind = rows["event_kind"]
    end = rows["E_end_keV"]
    loss = rows["E_start_keV"] - end
    if np.any(owner < 0) or np.any(owner >= n) or np.any(loss < 0) or np.any(end < 0):
        raise ValueError("invalid history or row energy")
    incident = np.asarray(rows["initial_E_keV"], dtype=float)
    if incident.shape != (n,) or not np.isfinite(incident).all() or np.any(incident < 0):
        raise ValueError("missing incident history")

    def total(values):
        return np.bincount(owner, weights=values, minlength=n).astype(float)

    binding = np.zeros_like(loss)
    local = np.zeros_like(loss)
    if shell:
        hard = hard_event_energy_accounting(rows)
        idx = hard["row"]
        binding[idx] = hard["binding_keV"]
        kinetic = hard["secondary_keV"]
        local[idx] = np.where(kinetic <= rows["secondaries"]["threshold_eV"] * 1e-3, kinetic, 0)
    elif np.any(kind == SegmentEvent.HARD_INELASTIC):
        raise ValueError("missing hard transfer metadata")
    cut = np.where(kind == SegmentEvent.CUTOFF, end - rows.get("hard_W_keV", 0), 0)
    if np.any(cut < 0):
        raise ValueError("negative cutoff residual")
    exits = np.isin(kind, [SegmentEvent.EXIT_TOP, SegmentEvent.EXIT_BOTTOM, SegmentEvent.EXIT_SIDE])
    escaped = total(np.where(exits, end, 0))
    reserved = total(binding)
    deposited = total(loss + cut + local)
    if shell:
        balance = secondary_energy_balance(rows, per_history=True)
        if not np.allclose(balance["deposited_keV"], deposited, atol=1e-8, rtol=1e-12):
            raise ValueError("secondary deposition disagrees with transport")
    return (
        loss,
        cut + local,
        dict(
            escaped=escaped,
            continuous=total(loss),
            cutoff=total(cut),
            subthreshold=total(local),
            binding_reserved=reserved,
            deposited=deposited,
        ),
    )


def _crossings(start, delta, edges):
    """Enumerate only planes strictly inside each parametric chord."""
    stop = start + delta
    first = edges.searchsorted(np.minimum(start, stop), side="right")
    last = edges.searchsorted(np.maximum(start, stop))
    counts = np.maximum(last - first, 0)
    row = np.repeat(np.arange(start.size), counts)
    plane = first[row] + np.arange(row.size) - (counts.cumsum() - counts)[row]
    return row, (edges[plane] - start[row]) / delta[row]


def _pieces(start, delta, edges, loss, point):
    cuts = [_crossings(start[:, i], delta[:, i], axis) for i, axis in enumerate(edges)]
    idx = np.arange(len(loss))
    row = np.concatenate([idx, *(c[0] for c in cuts)])
    t = np.concatenate([np.zeros(len(loss)), *(c[1] for c in cuts)])
    order = np.lexsort((t, row))
    row, t = row[order], t[order]
    last = np.r_[row[:-1] != row[1:], True]
    dt = np.where(last, 1.0, np.roll(t, -1)) - t
    positions = start[row] + delta[row] * (t + dt / 2)[:, None]
    # A face hit stays in the incident cell. Tangent axes use right bins.
    hit = idx[point > 0]
    endpoint = start[hit] + delta[hit]
    positions = np.vstack((positions, np.nextafter(endpoint, start[hit])))
    values = np.r_[loss[row] * dt, point[hit]]
    bins = []
    inside = np.ones(len(values), bool)
    for i, axis in enumerate(edges):
        x = positions[:, i]
        inside &= (x >= axis[0]) & (x <= axis[-1])
        bins.append(np.minimum(axis.searchsorted(x, side="right") - 1, len(axis) - 2))
    shape = tuple(len(axis) - 1 for axis in edges)
    voxel = np.ravel_multi_index(tuple(b[inside] for b in bins), shape)
    return np.r_[row, hit][inside], voxel, values[inside]


def _accumulate(rows, edges, loss, point, sums, squares, inside):
    owner = rows["electron_id"]
    delta = rows["v_hat"] * rows["L_ang"][:, None]
    start = rows["r_mid"] - delta / 2
    size = sums.size
    # Keep descendants together when accumulating the second moment.
    order = owner.argsort(kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(owner[order] // 256)) + 1)
    for batch in groups:
        if not batch.size:
            continue
        row, voxel, value = _pieces(start[batch], delta[batch], edges, loss[batch], point[batch])
        history = owner[batch[row]].astype(np.int64)
        np.add.at(inside, history, value)
        keys, inverse = np.unique(history * size + voxel, return_inverse=True)
        sample = np.bincount(inverse, weights=value)
        np.add.at(sums, keys % size, sample)
        np.add.at(squares, keys % size, sample**2)


def _blocks(trajectories, max_rows):
    if not trajectories._stream:
        yield trajectories.segments
        return
    from ..montecarlo.trajectories import iter_electron_row_blocks

    yield from iter_electron_row_blocks(trajectories._source, max_rows)


def _fingerprint(trajectories):
    from .trajectory_io import stored_segment_fingerprint
    from .trajectory_product import segment_fingerprint

    value = (
        stored_segment_fingerprint(trajectories._source)
        if trajectories._stream
        else segment_fingerprint(trajectories.segments)
    )
    if trajectories._stored_fingerprint and value != trajectories._stored_fingerprint:
        raise ValueError("trajectory fingerprint mismatch")
    return value


def _reduce(trajectories, edges, mass, layers, max_rows):
    case = trajectories.case
    n = int(case["Ne"])
    sums = np.zeros(mass.size)
    squares = np.zeros_like(sums)
    inside = np.zeros(n)
    entered = np.zeros(n, dtype=bool)
    by_layer = np.zeros(len(layers))
    ledger = {}
    for rows in _blocks(trajectories, max_rows):
        shell = _validate(case, rows)
        _check_material(rows, layers, shell)
        loss, point, terms = _losses(rows, shell, n)
        owner = rows["electron_id"]
        if entered[owner].any():
            raise ValueError("split primary history")
        entered[owner] = True
        layer = rows["layer"]
        by_layer += np.bincount(layer, weights=loss + point, minlength=len(layers))
        _accumulate(rows, edges, loss, point, sums, squares, inside)
        if not ledger:
            ledger = terms
        else:
            for key, values in terms.items():
                ledger[key] += values
    if (~entered).sum() != rows["n_missed"]:
        raise ValueError("missing incident history")
    incident = np.asarray(rows["initial_E_keV"], dtype=float)
    missed = np.where(entered, 0, incident)
    residual = (
        incident - missed - ledger["escaped"] - ledger["binding_reserved"] - ledger["deposited"]
    )
    if not np.allclose(residual, 0, atol=1e-8):
        raise ValueError("electron energy ledger does not close")
    ledger.update(incident=incident.copy(), missed=missed, residual=residual, inside=inside)
    mean = sums / n
    stderr = np.full_like(mean, np.nan)
    if n > 1:
        stderr = np.sqrt(np.maximum(0, squares - sums * mean) / (n * (n - 1)))
    return mean.reshape(mass.shape), stderr.reshape(mass.shape), by_layer / n, ledger


def score_dose(
    trajectories: Trajectories,
    *,
    x_ang: ArrayLike,
    y_ang: ArrayLike,
    z_ang: ArrayLike,
    max_rows: int = 65536,
) -> DoseResult:
    """Score local electron deposition on Cartesian slab-frame edges in Å.

    Pass complete host midpoint trajectories from simulate_trajectories
    with uncoupled radiation and continuous stopping or explicit shell
    secondary transport. Only flat slabs and planar stacks are supported.

    Streamed artifacts use whole-primary blocks of up to max_rows rows
    (one larger history may exceed that limit). Fingerprint verification
    reads one full column at a time.

    IAEA Radiation Oncology Physics §2.5 Eq. (2.10), finite-volume mean
    energy imparted divided by material mass. Uniform row losses, terminal
    residuals and unlaunched electron kinetic energy are local. A contained
    stopped electron without binding deposits all its energy. Binding is
    reserved. No photon absorption or relaxation is inferred.

    Validation: electron-local-dose
    """
    case = trajectories.case
    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    edges = tuple(map(_edges, (x_ang, y_ang, z_ang)))
    layers = case["abs_layers"] or [(0, case["thickness_ang"], case["composition"])]
    mass = _mass(case, layers, edges)
    n = int(case["Ne"])
    mean, stderr, by_layer, ledger = _reduce(trajectories, edges, mass, layers, max_rows)
    inside = ledger["inside"]
    outside = ledger["deposited"] - inside
    if np.any(outside < -1e-8) or np.any((mass == 0) & (mean > 1e-8)):
        raise ValueError("deposition exceeds available energy or lies in vacuum")
    ledger["outside"] = np.maximum(0, outside)
    dose = np.divide(
        mean * elementary_charge * 1e3, mass, out=np.full_like(mean, np.nan), where=mass > 0
    )
    return DoseResult(
        edges,
        mean,
        stderr,
        mass,
        dose,
        by_layer,
        ledger,
        dict(
            model="electron-local-v1",
            primaries=n,
            seed=int(case["seed"]),
            secondary_threshold_eV=float(case.get("secondary_threshold_eV", 0)),
            radiation="uncoupled",
            segments=_fingerprint(trajectories),
            straggling=bool(case.get("straggling", False)),
            cutoff_lines_keV=float(
                trajectories._engine_overrides.get("E_cut_keV", case.get("E_cut_lines_keV", 5.0))
            ),
            cutoff_brem_keV=float(
                trajectories._engine_overrides.get("E_cut_keV", case.get("E_cut_brem_keV", 1.0))
            ),
            stopping=case.get("inelastic_model", "continuous"),
        ),
    )
