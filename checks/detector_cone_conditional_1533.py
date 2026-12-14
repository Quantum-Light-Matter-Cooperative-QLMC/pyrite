"""Forced-elastic-event discriminator for the 30 MeV h-BN cone-split tail.

Integrate the analog ELSEPA density over the cap itself, then score uniform
cap directions with their analog likelihoods. Compare with the production
event chooser and weight ladder at the same fixed collision states. Both use
unsplit continuations and the same full BremsLib continuum grid. This measures
the conditional contribution of a collision, before averaging over transport
histories. It does not estimate production FOM or qualify the full cell.
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from detector_cone_acceptance_379 import paired_equivalence
from numpy.polynomial.legendre import leggauss

from pyrite._backend import BACKEND, REAL, _to_cpu
from pyrite._util.io import atomic_write_text
from pyrite.campaign.config import material_sweep
from pyrite.campaign.sweep import build_cases
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.adaptive import RunningMoments, band_weights
from pyrite.montecarlo.runner.cutoffs import electron_cutoffs
from pyrite.montecarlo.runner.emission import _coupled_brem_from_segments
from pyrite.montecarlo.runner.stage_chunks import _resolve_brem_chunk
from pyrite.montecarlo.runner.step_budget import retry_step_budget
from pyrite.montecarlo.transport.cone_split import (
    _event_key,
    cone_split_event,
    split_stream_keys,
    weight_ladder,
)
from pyrite.montecarlo.transport.lut import TransportLUTConfig
from pyrite.montecarlo.transport.scattering import pack_elsepa_tables
from pyrite.montecarlo.transport.secondaries import LaunchState, SecondaryPass, _radiative_keys
from pyrite.montecarlo.transport.stopping import _MC2_KEV
from pyrite.validation.check_records import current_revision

ENERGY_KEV = 30_000.0
THICKNESS_ANG = 1e6
HALF_ANGLE = 8.0 / (1.0 + ENERGY_KEV / _MC2_KEV)
SEED = 153331


@dataclass(frozen=True)
class AngularLaw:
    mu: np.ndarray
    density: np.ndarray
    survival: np.ndarray
    fraction: float

    @classmethod
    def from_table(cls, table, row, fraction):
        mu = table["mu"]
        density = table["dcs_cm2_sr"][row : row + 2].astype(float)
        widths = np.diff(mu)
        panel_mass = widths * (density[:, :-1] + density[:, 1:]) / 2.0
        tail = np.pad(np.cumsum(panel_mass[:, ::-1], axis=1)[:, ::-1], ((0, 0), (0, 1)))
        norm = tail[:, :1]
        return cls(mu, density / norm, tail / norm, fraction)

    def survival_at(self, mu):
        panel = np.clip(np.searchsorted(self.mu, mu, side="right") - 1, 0, self.mu.size - 2)
        width = self.mu[panel + 1] - self.mu[panel]
        distance = self.mu[panel + 1] - mu
        right = self.density[:, panel + 1]
        slope = (self.density[:, panel] - right) / width
        return self.survival[:, panel + 1] + distance * (right + 0.5 * slope * distance)

    def row_quantile(self, row, tail):
        # Work from the right to retain the small upper-tail probabilities.
        panel = np.searchsorted(-self.survival[row], -tail, side="right") - 1
        panel = np.clip(panel, 0, self.mu.size - 2)
        width = self.mu[panel + 1] - self.mu[panel]
        right = self.density[row, panel + 1]
        slope = (self.density[row, panel] - right) / width
        mass = tail - self.survival[row, panel + 1]
        density = np.sqrt(np.maximum(0.0, right**2 + 2.0 * slope * mass))
        distance = 2.0 * mass / (right + density)
        return self.mu[panel + 1] - distance, density

    def pdf(self, mu):
        # The geometric quantile lies between the two row quantiles. Its
        # derivative in CDF coordinates is Q * sum(f_i / (q_i * p_i)).
        # At a tabulated energy this reduces to the original linear density.
        ends = self.survival_at(mu)
        low, high = ends.min(axis=0), ends.max(axis=0)
        f = self.fraction
        for _ in range(40):
            tail = (low + high) / 2.0
            q0, _ = self.row_quantile(0, tail)
            q1, _ = self.row_quantile(1, tail)
            mixed = np.exp((1.0 - f) * np.log(q0) + f * np.log(q1))
            low, high = np.where(mixed > mu, tail, low), np.where(mixed > mu, high, tail)
        tail = (low + high) / 2.0
        q0, p0 = self.row_quantile(0, tail)
        q1, p1 = self.row_quantile(1, tail)
        return 1.0 / (mu * ((1.0 - f) / (q0 * p0) + f / (q1 * p1)))


def cap_frame(axis):
    basis = np.eye(3)[np.argmin(np.abs(axis))]
    tangent = np.cross(axis, basis)
    tangent /= np.linalg.norm(tangent)
    return tangent, np.cross(axis, tangent)


def cap_samples(axis, radial, azimuth):
    # Uniform in cos(theta) and azimuth gives a constant density per steradian.
    tangent, bitangent = cap_frame(axis)
    cap_fraction = np.sin(HALF_ANGLE / 2.0) ** 2
    cosine = 1.0 - 2.0 * cap_fraction * radial
    sine = np.sqrt((1.0 - cosine) * (1.0 + cosine))
    azimuth = 2.0 * np.pi * azimuth
    return (
        cosine[:, None] * axis
        + (sine * np.cos(azimuth))[:, None] * tangent
        + (sine * np.sin(azimuth))[:, None] * bitangent
    ), cap_fraction


def cap_weights(angular_law, incident, axis, radial, azimuth):
    directions, cap_fraction = cap_samples(axis, radial, azimuth)
    # dmu = sin(theta) dtheta / 2. Uniform analog azimuth gives p(mu)/(4*pi)
    # per steradian, so the likelihood ratio is the cap fraction times p(mu).
    mu = (1.0 - directions @ incident) / 2.0
    return directions, cap_fraction * angular_law.pdf(mu)


def integrate_cap(law, incident, axis, order):
    nodes, weights = leggauss(order)
    radial, azimuth = np.meshgrid((nodes + 1.0) / 2.0, np.arange(2 * order) / (2 * order))
    _, likelihood = cap_weights(law, incident, axis, radial.ravel(), azimuth.ravel())
    return float(likelihood.reshape(radial.shape).mean(axis=0) @ (weights / 2.0))


def check_analytic_caps():
    mu = np.linspace(0.0, 1.0, 9)
    axis = np.array([1.0, 0.0, 0.0])
    incident = np.array([0.6, 0.8, 0.0])
    cap_fraction = np.sin(HALF_ANGLE / 2.0) ** 2
    # For p(mu)=2*mu, the mean cosine over the cap is 1-cap_fraction.
    linear_mass = cap_fraction * (1.0 - (1.0 - cap_fraction) * (axis @ incident))
    for density, expected in ((np.ones_like(mu), cap_fraction), (2.0 * mu, linear_mass)):
        table = {"mu": mu, "dcs_cm2_sr": np.stack((density, density))}
        actual = integrate_cap(AngularLaw.from_table(table, 0, 0.5), incident, axis, 8)
        if not math.isclose(actual, expected, rel_tol=1e-12):
            raise AssertionError(f"Analytic cap mass {expected:.16g}, got {actual:.16g}")


def device_chooser():
    from pyrite.montecarlo._cupy_jit import jit
    from pyrite.montecarlo.transport._jit_cone_split import (
        _cone_event_key,
        _cone_ladder,
        _cone_split_event,
    )

    @jit.rawkernel()
    def choose(keys, incident, axis, c, s, target, energy, cdf, pdf, mu, guide, n_mu, cells,
               row, fraction, out):  # fmt: skip
        i = jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x
        if i < keys.size:
            event = _cone_event_key(keys[i], np.int32(0))
            made, x, y, z, weight = _cone_split_event(
                incident[0], incident[1], incident[2], axis[0], axis[1], axis[2], c, s,
                target, np.float64(1.0), event, energy, cdf, pdf, mu, n_mu, guide, cells,
                row, fraction,
            )  # fmt: skip
            out[i, 0] = x
            out[i, 1] = y
            out[i, 2] = z
            out[i, 3] = _cone_ladder(weight, event) if made else np.float64(0.0)

    return choose


def split_chooser(core, packed, row, fraction, energy, incident, axis, target):
    _, _, _, log_energy, _, cdf, pdf, mu, guide = packed
    cosine, sine = math.cos(HALF_ANGLE), math.sin(HALF_ANGLE)
    if core == "cuda":
        import cupy as cp

        choose = device_chooser()
        rows = [cp.asarray(x.ravel()) for x in (cdf, pdf, mu, guide.astype(np.int32))]
        incident_dev, axis_dev = cp.asarray(incident), cp.asarray(axis)

        def draw(keys):
            n = keys.size
            out = cp.empty((n, 4), dtype=cp.float64)
            choose(
                ((n + 127) // 128,), (128,),
                (cp.asarray(keys), incident_dev, axis_dev, cosine, sine, target, energy,
                 *rows, np.int32(mu.size), np.int32(guide.shape[1] - 1), np.int32(row),
                 fraction, out),
            )  # fmt: skip
            return out.get()

        return draw

    def draw(keys):
        keys = split_stream_keys(keys)
        policy = np.array([target, 0.4 * ENERGY_KEV, 1.0])
        result = np.zeros((keys.size, 4))
        for i, key in enumerate(keys):
            event = np.uint64(_event_key(key, 0))
            made, x, y, z, weight = cone_split_event(
                *incident, *axis, cosine, sine, policy, event, energy, log_energy,
                cdf, pdf, mu, guide, row, 2,
            )  # fmt: skip
            if made:
                result[i] = x, y, z, weight
        selected = np.flatnonzero(result[:, 3])
        kept, ladder = weight_ladder(
            result[selected, 3], keys[selected], np.zeros(selected.size, dtype=np.int64)
        )
        result[selected, 3] = np.where(kept, ladder, 0.0)
        return result

    return draw


def continuum(case, core, grid, axis, elastic):
    cutoff = float(electron_cutoffs(case).min())
    table_range = (cutoff, ENERGY_KEV)
    weights = band_weights(grid, grid[0], grid[-1])
    options = {
        **runner._case_inelastic_kwargs(case),
        **runner._case_radiative_kwargs(case),
        **elastic,
        "stopping_tables": runner._case_stopping_tables(case),
        "energy_model": case["energy_model"],
        "max_dE_frac": case.get("max_dE_frac", 0.0),
        "straggling": case["straggling"],
        "transport_precision": "fp64",
        "transport_lut_config": TransportLUTConfig(enabled=False),
    }

    def score(depth, energy, directions, keys):
        n = keys.size
        if not n:
            return np.zeros(0)
        launch = LaunchState(
            np.broadcast_to([0.0, 0.0, depth * THICKNESS_ANG], (n, 3)).copy(),
            np.ascontiguousarray(directions), np.full(n, energy), np.zeros(n), np.zeros(n),
            keys, _radiative_keys(keys),
        )  # fmt: skip
        segments = retry_step_budget(
            runner.simulate_trajectories, energy, n, THICKNESS_ANG,
            composition=case["composition"], E_cut_keV=cutoff, transport_core=core,
            _secondary=SecondaryPass(launch, table_range, SEED, lineage=True),
            _energy_range_keV=table_range, _complete_hard_photons=False, **options,
        )  # fmt: skip
        values = _coupled_brem_from_segments(
            segments, grid, case, axis, case.get("abs_layers"), Ne=n,
            brem_chunk=_resolve_brem_chunk(case, grid.size), electron_band_weights=weights,
        )  # fmt: skip
        return np.asarray(_to_cpu(values))

    return score


def evaluate_state(case, core, axis, grid, elastic, element, depth, energy, incident, args):
    element_index = [name for name, _ in case["composition"]].index(element)
    table = elastic["elastic_tables"][0][element_index]
    packed = pack_elsepa_tables([[table]], [[1.0]])
    log_energy = packed[3]
    row = int(
        np.clip(np.searchsorted(log_energy, np.log(energy * 1e3)) - 1, 0, log_energy.size - 2)
    )
    fraction = float((np.log(energy * 1e3) - log_energy[row]) / np.diff(log_energy)[row])
    law = AngularLaw.from_table(table, row, fraction)
    coarse = integrate_cap(law, incident, axis, 24)
    entry = integrate_cap(law, incident, axis, 48)
    if not np.isclose(coarse, entry, rtol=1e-4, atol=0.0) or entry <= 0.0:
        raise ValueError(f"Cap integral did not converge: {coarse:.12g}, {entry:.12g}")
    target = entry / 8.0
    choose = split_chooser(core, packed, row, fraction, energy, incident, axis, target)
    score = continuum(case, core, grid, axis, elastic)
    repeats = []
    moments = {key: RunningMoments() for key in ("reference_brem", "split_brem")}
    for child in np.random.SeedSequence(SEED).spawn(args.repeats):
        reference_rng, event_rng, transport_rng = map(np.random.default_rng, child.spawn(3))
        continuation_keys = transport_rng.bit_generator.random_raw(args.draws)
        directions, weights = cap_weights(
            law, incident, axis, *reference_rng.random((2, args.draws))
        )
        split = choose(event_rng.bit_generator.random_raw(args.draws))
        if np.any(~np.isfinite(split[:, 3]) | (split[:, 3] < 0.0)):
            raise RuntimeError("Split sampler returned an invalid ladder weight")
        kept = split[:, 3] > 0
        if np.any(split[kept, :3] @ axis < math.cos(HALF_ANGLE) - 1e-12):
            raise AssertionError("Split sampler returned a direction outside the cap")
        reference_brem = weights * score(depth, energy, directions, continuation_keys)
        split_brem = np.zeros(args.draws)
        split_brem[kept] = split[kept, 3] * score(
            depth, energy, split[kept, :3], continuation_keys[kept]
        )
        moments["reference_brem"].add_block(reference_brem)
        moments["split_brem"].add_block(split_brem)
        repeats.append(
            {
                "reference_entry": float(weights.mean()),
                "split_entry": float(split[:, 3].mean()),
                "reference_brem": float(reference_brem.mean()),
                "split_brem": float(split_brem.mean()),
                "copies": int(kept.sum()),
            }
        )
    return {
        "element": element,
        "depth_fraction": depth,
        "collision_energy_keV": energy,
        "incident": incident.tolist(),
        "quadrature_order_24": coarse,
        "entry": entry,
        "target_weight": target,
        "repeats": repeats,
        "brem_statistics": {
            key: {
                "rse": stats.relative_se(),
                "ess": stats.effective_sample_size(),
                "max_share": stats.max_share(),
                "vov": stats.variance_of_variance(),
            }
            for key, stats in moments.items()
        },
        "ratios": {
            name: paired_equivalence(
                np.full(len(repeats), entry)
                if name == "entry"
                else np.array([r[f"reference_{name}"] for r in repeats]),
                np.array([r[f"split_{name}"] for r in repeats]),
            )
            for name in ("entry", "brem")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--core", choices=("cuda", "per-electron"), default="cuda")
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if args.draws < 1 or args.repeats < 2:
        parser.error("need at least one draw and two repeats")
    backend = "cuda" if args.core == "cuda" else "cpu"
    if BACKEND.name != backend or np.dtype(REAL) != np.dtype("float64"):
        parser.error(f"requires {backend} with PYRITE_FP64=1")
    check_analytic_caps()
    sweep = material_sweep(
        "hbn",
        thickness_ang=THICKNESS_ANG,
        energy_keV=ENERGY_KEV,
        tilt_deg=10.0,
        tilt_azim_deg=100.0,
    )
    case = dict(build_cases(sweep, n_electrons=2, n_electrons_brem=2, cxr_source="none")[0])
    _, grid, beam, axis, _ = runner._case_geometry(case)
    elastic = runner._case_elastic_kwargs(case)
    toward_axis = axis - (beam @ axis) * beam
    toward_axis /= np.linalg.norm(toward_axis)
    incident_off_axis = np.cos(np.pi / 6) * beam + np.sin(np.pi / 6) * toward_axis
    report = {
        "revision": current_revision(),
        "device": BACKEND.device.name,
        "core": args.core,
        "fp64": True,
        "axis": axis.tolist(),
        "half_angle_rad": HALF_ANGLE,
        "seed": SEED,
        "draws_per_repeat": args.draws,
        "repeats": args.repeats,
        "energy_keV": ENERGY_KEV,
        "thickness_ang": THICKNESS_ANG,
        "grid_eV": grid.tolist(),
        "states": [],
    }
    for depth, energy, incident in ((0.25, 30000.0, beam), (0.75, 29500.0, incident_off_axis)):
        for element in ("B", "N"):
            state = evaluate_state(
                case, args.core, axis, grid, elastic, element, depth, energy, incident, args
            )
            report["states"].append(state)
            atomic_write_text(args.output, json.dumps(report, indent=2) + "\n")
            print(element, depth, state["entry"], state["ratios"], flush=True)


if __name__ == "__main__":
    main()
