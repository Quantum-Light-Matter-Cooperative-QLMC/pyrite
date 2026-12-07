"""Paired hard-event and track-length moments on the same PyRITE W histories."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare import ATOMS_ANG3, TUNGSTEN, nodes

from pyrite.materials.attenuation import plasma_energy_eV
from pyrite.montecarlo.spectrum._brem_source_4pi import _row_knots, _row_panels, _shared_points
from pyrite.montecarlo.spectrum.brem_bremslib import (
    _evaluate,
    _integrated_bremslib_segment_state,
    bremslib_segment_state,
    dielectric_scoring_factor,
    stage_bremslib_table,
)
from pyrite.montecarlo.transport import _simulate_trajectories
from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables
from pyrite.xsgen.elsepa.catalog import resolve_layer_tables
from pyrite.xsgen.sbethe.catalog import resolve_catalog_table

HARD_CUTOFF_EV = 10_000.0
CAP_SCALES = (0.0, 1.0, 0.5)
SEED = 103921
MOMENTS = ("count", "energy_MeV", "energy2_MeV2", "cos_beam", "cos2_beam")
TILE = 256


def angular_basis(theta):
    t, weights = nodes(theta, 12)
    alpha = (t - theta[:-1, None]) / np.diff(theta)[:, None]
    mu = np.cos(t)
    out = np.zeros((2, len(theta)))
    for j, value in enumerate((mu, mu**2)):
        d_omega = 2 * np.pi * np.sin(t) * weights * value
        out[j, :-1] = np.sum((1 - alpha) * d_omega, axis=1)
        out[j, 1:] += np.sum(alpha * d_omega, axis=1)
    return out


def mark_moments(staged, basis, energy, cos_beam, k, plasma):
    sdcs_state = bremslib_segment_state(staged, energy)
    ddcs_state = _integrated_bremslib_segment_state(
        staged, energy, np.broadcast_to(basis, (energy.size, *basis.shape))
    )
    sdcs = _evaluate(staged, sdcs_state, k)
    angular = _evaluate(staged, ddcs_state, np.repeat(k, 2, axis=0))
    m1, m2 = angular.reshape(energy.size, 2, -1).transpose(1, 0, 2)
    c = cos_beam[:, None]
    lab_m2 = c**2 * m2 + (1 - c**2) * (sdcs - m2) / 2
    moments = np.stack((sdcs, sdcs * k * 1e-6, sdcs * (k * 1e-6) ** 2, c * m1, lab_m2))
    if plasma:
        moments *= dielectric_scoring_factor(energy, k, plasma, array_module=np)
    return moments


def integrated(staged, basis, energy, cos_beam, edges, plasma, rule):
    state = bremslib_segment_state(staged, energy)
    e_eV = energy * 1000
    low, shared = _shared_points(edges, HARD_CUTOFF_EV, HARD_CUTOFF_EV)
    left, width, _ = _row_panels(e_eV, _row_knots(staged, state), edges, low, shared)
    gauss_x, gauss_w = rule
    k = left[:, :, None] * np.exp(width[:, :, None] * ((gauss_x + 1) / 2))
    k = np.minimum(k.reshape(energy.size, -1), e_eV[:, None])
    measure = (width[:, :, None] * (gauss_w / 2)).reshape(k.shape) * k
    return np.sum(mark_moments(staged, basis, energy, cos_beam, k, plasma) * measure, axis=2)


def add_primary(out, ids, values):
    for column, weight in zip(out, values, strict=True):
        column += np.bincount(ids, weights=weight, minlength=column.size)


def prepare_moments(staged, basis, beam_keV, plasma, order, grid_size):
    edges = np.array([HARD_CUTOFF_EV, beam_keV * 1000])
    lo = HARD_CUTOFF_EV / 1000
    grid = np.unique(np.r_[np.geomspace(lo, beam_keV, grid_size), staged.table.incident_energy_keV])
    grid = grid[(grid >= lo) & (grid <= beam_keV)]
    rule = np.polynomial.legendre.leggauss(order)

    def integrate(energy):
        return integrated(staged, basis, energy, np.ones_like(energy), edges, plasma, rule)

    table = np.column_stack([integrate(grid[i : i + TILE]) for i in range(0, grid.size, TILE)])

    def lookup(energy, cos_beam):
        if np.any(energy < lo - 1e-10) or np.any(energy > beam_keV + 1e-10):
            raise ValueError("flight energy outside the lookup grid")
        values = np.array([np.interp(energy, grid, row) for row in table])
        values[3] *= cos_beam
        values[4] = cos_beam**2 * values[4] + (1 - cos_beam**2) * (values[0] - values[4]) / 2
        return values

    midpoints = np.sqrt(grid[:-1] * grid[1:])[:: max(1, (grid.size - 1) // 256)]
    direct = integrate(midpoints)
    error = np.max(abs(lookup(midpoints, np.ones_like(midpoints)) - direct), axis=1)
    return lookup, (error / np.max(abs(direct), axis=1)).tolist()


def score(staged, basis, rows, lookup, flight_order):
    """Compare native event marks, midpoint, and frozen-hazard flight integrals."""
    path_x, path_w = np.polynomial.legendre.leggauss(flight_order)
    methods = ("event", "midpoint", "frozen_hazard", "refined_flight")
    primary = {name: np.zeros((len(MOMENTS), rows["Ne"])) for name in methods}
    for offset in range(0, len(rows["L_ang"]), TILE):
        block = slice(offset, offset + TILE)
        ids = rows["elec_id"][block]
        c = rows["v_hat"][block, 2]
        path = rows["L_ang"][block] * ATOMS_ANG3 * 1e16
        start = rows["E_keV"][block]
        end = rows["E_end_keV"][block]
        mid = rows["E_repr_keV"][block]

        start_rate = lookup(start, c)[0]
        midpoint = lookup(mid, c)
        add_primary(primary["midpoint"], ids, midpoint * path)
        frozen = np.zeros_like(midpoint)
        refined = np.zeros_like(midpoint)
        for x, w in zip(path_x, path_w, strict=True):
            values = lookup(start + (end - start) * ((x + 1) / 2), c)
            ratio = np.divide(
                start_rate, values[0], out=np.zeros_like(start_rate), where=values[0] > 0
            )
            frozen += w / 2 * values * ratio
            refined += w / 2 * values
        add_primary(primary["frozen_hazard"], ids, frozen * path)
        add_primary(primary["refined_flight"], ids, refined * path)
        k = rows["hard_radiative_k_eV"][block]
        event = k > 0
        if np.any(event):
            values = mark_moments(staged, basis, end[event], c[event], k[event, None], 0)[..., 0]
            add_primary(primary["event"], ids[event], values / values[0])
    return primary


def summarize(primary):
    means = {method: value.mean(axis=1).tolist() for method, value in primary.items()}
    n = primary["event"].shape[1]
    paired = {}
    for method in ("midpoint", "frozen_hazard"):
        delta = primary["event"] - primary[method]
        paired[method] = {
            "mean": delta.mean(axis=1).tolist(),
            "se": (delta.std(ddof=1, axis=1) / np.sqrt(n)).tolist(),
        }
    return {"mean": means, "event_minus_continuous": paired}


def run(beam_keV, histories, output):
    table = load_bremsstrahlung_tables(["W"])["W"]
    staged = stage_bremslib_table(table, array_module=np)
    elastic = resolve_layer_tables(TUNGSTEN.composition)
    stopping = resolve_catalog_table("tungsten")
    setup = {
        "beam_keV": beam_keV,
        "histories_per_rung": histories,
        "hard_cutoff_eV": HARD_CUTOFF_EV,
        "electron_cutoff_keV": 10.0,
        "seed": SEED,
        "moment_order": MOMENTS,
        "table": {table.key: table.digest},
        "elsepa": {table.key: table.digest for item in elastic for table in item.tables},
        "sbethe": {stopping.key: stopping.digest},
        "results": [],
    }
    basis = angular_basis(staged.theta_rad)
    plasma = plasma_energy_eV(TUNGSTEN)
    coarse, _ = prepare_moments(staged, basis, beam_keV, plasma, 8, 2049)
    fine, lookup_error = prepare_moments(staged, basis, beam_keV, plasma, 16, 4097)
    setup["lookup_error_relative_to_peak_by_moment"] = lookup_error
    primaries = {}
    baseline_scale = 0.0
    for rung, scale in enumerate(CAP_SCALES):
        cap = scale * baseline_scale
        rows = _simulate_trajectories(
            E0_keV=beam_keV,
            Ne=histories,
            thickness_ang=1e6,
            E_cut_keV=10.0,
            crystal_width_mm=10,
            crystal_height_mm=10,
            composition=list(TUNGSTEN.composition),
            transport_core="lockstep",
            transport_precision="fp64",
            elastic_tables=[[item.arrays for item in elastic]],
            stopping_tables=[stopping.arrays()],
            atomic_electron_deflection="kawrakow",
            energy_model="midpoint",
            max_dE_frac=cap,
            straggling=False,
            seed=SEED,
            radiative_model="bremslib-soft-hard",
            radiative_moments="exact",
            radiative_cutoff_eV=HARD_CUTOFF_EV,
            bremslib_tables={"W": table},
        )
        loss_fraction = (rows["E_keV"] - rows["E_end_keV"]) / rows["E_keV"]
        loss_p95 = float(np.quantile(loss_fraction, 0.95))
        if rung == 0:
            baseline_scale = loss_p95
            setup["cap_rule"] = "uncapped, uncapped p95 continuous fractional loss, half p95"
        order8 = score(staged, basis, rows, coarse, 2)
        scores = score(staged, basis, rows, fine, 4)
        rel = {
            name: float(np.max(abs(scores[name].mean(axis=1) / values.mean(axis=1) - 1)))
            for name, values in order8.items()
            if name != "event"
        }
        setup["results"].append(
            {
                "max_dE_frac": cap,
                "continuous_fractional_loss_p95": loss_p95,
                "n_rows": len(rows["L_ang"]),
                "hard_events": int(np.count_nonzero(rows["hard_radiative_k_eV"])),
                "quadrature_and_lookup_refinement_max_relative_error": rel,
                **summarize(scores),
            }
        )
        primaries.update({f"rung_{rung}_{name}": values for name, values in scores.items()})
        print(f"beam_keV={beam_keV} cap={cap} rows={len(rows['L_ang'])}", flush=True)
    output.with_suffix(".json").write_text(json.dumps(setup, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(output.with_suffix(".npz"), **primaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("beam_keV", type=float)
    parser.add_argument("histories", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.beam_keV, args.histories, args.output)


if __name__ == "__main__":
    main()
