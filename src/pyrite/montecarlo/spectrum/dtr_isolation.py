"""Conservative photon-detuning screen for independent two-beam solves."""

from itertools import combinations

import numpy as np

from ...materials.crystal import (
    CRYSTALS,
    HBARC_EV_ANG,
    _orientation_R,
    reciprocal_g_vector,
    reflection_coupling_tables,
)

ISOLATION_MODEL = "photon-detuning-isolation-v1"
TAIL_AMPLITUDE_BUDGET = 0.05


def reflection_vector(case, radiator, hkl):
    """Use the outgoing-transfer convention of the driven Maxwell system."""
    lattice = CRYSTALS[radiator["crystal"]]["lattice"]
    vector, _ = reciprocal_g_vector(hkl, lattice)
    rotation = _orientation_R(
        lattice,
        radiator.get("beam_uvw"),
        radiator.get("azimuth_rad", case.get("azimuth_rad", 0.0)),
        radiator.get("recip_miscut_rad", case.get("recip_miscut_rad")),
        surface_hkl=radiator.get("surface_hkl"),
    )
    return vector if rotation is None else rotation @ vector


def _minimum_separation(offset, slope, width, kmin, kmax):
    """Minimize max of two absolute affine detunings over the band."""
    a, b = offset / width, slope / width
    # The maximum is convex and piecewise linear. Its minimum lies at
    # an endpoint, a zero, or an intersection of the two absolute lines.
    numerators = np.stack([-a[:, 0], -a[:, 1], a[:, 1] - a[:, 0], -a[:, 1] - a[:, 0]])
    denominators = np.stack([b[:, 0], b[:, 1], b[:, 0] - b[:, 1], b[:, 0] + b[:, 1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        breaks = np.divide(
            numerators,
            denominators,
            out=np.full_like(numerators, kmin),
            where=denominators != 0,
        )
    ends = np.broadcast_to(np.array([[kmin], [kmax]]), (2, len(a)))
    candidates = np.clip(np.concatenate([ends, breaks]), kmin, kmax)
    separation = np.max(np.abs(a[None, :, :] + candidates[:, :, None] * b[None, :, :]), axis=2)
    _, ray = np.unravel_index(np.argmin(separation), separation.shape)
    return float(separation.min()), int(ray)


def _coupling_envelope(radiator, rows, energy):
    # Both Fourier directions matter. The difference harmonic couples the
    # two sidebands in the projected wave equation.
    signed = sorted(set(rows) | {tuple(-h for h in row) for row in rows})
    k_squared = (energy / HBARC_EV_ANG) ** 2
    coupling = {}
    for start in range(0, len(signed), 64):
        chunk = signed[start : start + 64]
        re, im, _, _ = reflection_coupling_tables(
            radiator["crystal"], chunk, energy, radiator["B_ang2"], True
        )
        magnitude = np.max(np.hypot(re, im) * k_squared, axis=1)
        coupling.update(zip(chunk, magnitude, strict=True))
    return {row: np.maximum(coupling[row], coupling[tuple(-h for h in row)]) for row in signed}


def _pair_separation(g, directions, kmin, kmax, thickness, refraction, coupling):
    """Enclose the Caticha two-wave vacuum deviation plus optical/slab widths.

    Lengths are in Angstrom, so the detuning and every width are in inverse
    square Angstrom. This near-Bragg screen assumes a passive, homogeneous
    planar layer. At infinite thickness the finite-slab width vanishes.

    Validation: photon-reflection-isolation
    """
    normal = np.abs(directions[:, 2, None])
    gz = np.abs(g[:, 2])
    refractive_width = 2 * kmax * gz * refraction / normal
    # The finite integral falls below its on-shell amplitude times
    # 2/(L |delta kz|). Map 2/L to the squared dispersion residual.
    longitudinal_shift = 2 / thickness
    slab_width = longitudinal_shift * (
        2 * (kmax * normal + gz + kmax * refraction / normal) + longitudinal_shift
    )
    width = coupling + slab_width + refractive_width
    offset = (g * g).sum(axis=1)
    # Each slab mode can propagate towards either face at fixed tangential
    # wavevector. Permit independent signs for the two sidebands.
    tangential = directions[:, :2] @ g[:, :2].T
    longitudinal = directions[:, 2, None] * g[:, 2]
    signs = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]])
    slopes = 2 * (tangential[None] + signs[:, None] * longitudinal[None])
    width = np.broadcast_to(width, slopes.shape).reshape(-1, 2)
    separation, index = _minimum_separation(offset, slopes.reshape(-1, 2), width, kmin, kmax)
    return separation, index % len(directions)


def reflection_isolation(case, radiator, energy, directions, thickness, eps):
    """Audit every distinct selected pair over the scored band and ray set.

    Pair separation is in local width units. The allowed tail amplitude is
    allocated equally across the other selected harmonics. Unknown widths
    are reported per pair. The output is finite and JSON serializable.

    Validation: photon-reflection-isolation
    """
    rows = sorted({tuple(row) for row in radiator["hkl_list"]})
    pairs = list(combinations(rows, 2))
    threshold = (len(rows) - 1) / TAIL_AMPLITUDE_BUDGET
    record = {"model": ISOLATION_MODEL, "threshold": threshold, "pairs": []}
    if not pairs:
        return {**record, "status": "isolated"}
    reason = _unknown_support(energy, directions, thickness, eps)
    if reason:
        record["pairs"] = [
            {"hkls": [list(row) for row in pair], "reason": reason} for pair in pairs
        ]
        return {**record, "status": "unknown"}
    differences = {pair: tuple(a - b for a, b in zip(*pair, strict=True)) for pair in pairs}
    coupling = _coupling_envelope(radiator, set(rows) | set(differences.values()), energy)
    vectors = {row: reflection_vector(case, radiator, row) for row in rows}
    kmin, kmax = np.array([energy.min(), energy.max()]) / HBARC_EV_ANG
    refraction = float(np.max(np.abs(eps - 1)))
    record["support"] = {
        "energy_eV": [float(energy.min()), float(energy.max())],
        "directions": len(directions),
    }
    status = "isolated"
    for pair, difference in differences.items():
        widths = np.array([coupling[row] + coupling[difference] for row in pair])
        if not np.all(np.isfinite(widths)):
            status = "unknown"
            record["pairs"].append(
                {"hkls": [list(row) for row in pair], "reason": "missing Fourier optical data"}
            )
            continue
        separation, ray = _pair_separation(
            np.array([vectors[row] for row in pair]),
            directions,
            kmin,
            kmax,
            thickness,
            refraction,
            widths,
        )
        if separation < threshold and status != "unknown":
            status = "overlap"
        record["pairs"].append(
            {
                "hkls": [list(row) for row in pair],
                "separation": separation,
                "ray": ray,
                "direction": directions[ray].tolist(),
            }
        )
    return {**record, "status": status}


def _unknown_support(energy, directions, thickness, eps):
    if not np.isfinite(thickness) or thickness <= 0:
        return "unresolved crystal thickness"
    if not energy.size or not np.all(np.isfinite(energy) & (energy > 0)):
        return "unresolved photon energy support"
    if eps is None or not np.all(np.isfinite(eps)):
        return "missing mean optical data"
    if not directions.size or not np.all(np.isfinite(directions)):
        return "unresolved angular support"
    min_normal_squared = np.min(directions[:, 2] ** 2)
    if min_normal_squared <= 1e-24 or min_normal_squared + np.min(eps.real - 1) <= 0:
        return "grazing or evanescent observed wave"
    return None
