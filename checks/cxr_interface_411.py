"""Research only. Refract one h-BN flight through the slab faces, then propagate it (#411).

Run with pixi run --locked python -m checks.cxr_interface_411.
Bracketed rows are the angular scorer, then the internal wave, transmission and the
back-face reflection added cumulatively.
Add --ensemble for first-order changes summed over every flight and line of 32 primaries.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context

import numpy as np

from checks import cxr_aperture_411 as aperture
from checks import cxr_batch_411 as batch
from checks import cxr_crossings_2078 as crossing
from checks import cxr_flight_sampling_411 as flight
from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.spectrum.cxr._recoil import _quantum_line_factors, _recoil_compton_ang

K = crossing.K
ROTATION = crossing.ROTATION
THICKNESS = 9210.0  # Å
# Lab polar angle, radius in mm, polar order and flight order. Largest task first.
DISKS = (
    (119, 2.922, 18, 96),
    (119, 2.922, 12, 64),
    (165, 2.922, 12, 96),
    (119, 0.01, 12, 96),
    (165, 2.922, 8, 64),
    (119, 0.01, 8, 64),
)


def fresnel(index, cosine):
    """Normal wavenumber inside, inward transmission (s, p) and internal reflection (s, p)."""
    outside = K * cosine
    inside = np.sqrt((index * K) ** 2 - K**2 * (1 - cosine**2) + 0j)
    permittivity = index**2
    transmission = np.array(
        [
            2 * outside / (outside + inside),
            2 * index * outside / (permittivity * outside + inside),
        ]
    )
    reflection = np.array(
        [
            (inside - outside) / (inside + outside),
            (inside - permittivity * outside) / (inside + permittivity * outside),
        ]
    )
    return inside, transmission, reflection


def optics(rows, direction):
    """Refractive decrement times K and absorption per Å, exactly as captured by the scorer."""
    found = []

    def capture(st, idx, coefs, good, lines):
        start, end = (float(a[idx[0]]) for a in st.escape_ends)
        found.append((float(st.delta_omega_grid[1]), 4 * float(lines[5][0]) / (end - start)))

    flight.mc_cxr_spectrum(
        rows,
        np.array([250.0, crossing.ENERGY, 1500.0]),
        **dict(flight.PARAMS, hkl_list=[(0, 0, 2)]),
        n_hat=direction @ ROTATION,
        coherent=True,
        coefficient_capture=capture,
        node_support_cutoff=None,
    )
    [result] = found
    return result


def line_records(rows, direction, **params):
    """Every combined line of a sample-frame direction as arrays, indexed by row in electron."""
    count = rows["L_ang"].size
    ids = np.arange(count)
    slots = dict(rows, Ne=count, elec_id=ids, electron_id=ids, flight_id=ids)
    audit = {"collect": [], "attribute": {"top": np.iinfo(np.int32).max}}
    flight.mc_cxr_spectrum(
        slots,
        np.array(flight.BAND),
        **dict(flight.PARAMS, **params),
        n_hat=direction,
        truncation_audit=audit,
    )
    blocks = [r["lines_by_mass"] for r in audit["attribution"]]
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def couplings(records, axes, wavevector):
    """PXR and CBS amplitudes of each line along real axes (..., 3) in the sample frame.

    The scorer already evaluates them at the refracted wavevector k, in inverse Å.
    """
    v = np.column_stack([records[k] for k in ("vx", "vy", "vz")])
    g = np.column_stack([records[k] for k in ("gx", "gy", "gz")])
    pxr, cbs = _quantum_line_factors(
        _recoil_compton_ang(),
        records["gamma"],
        records["vdg"],
        np.sum(v * wavevector, axis=1),
        records["k_dot_g"],
        np.sum(g**2, axis=1),
        records["k_mag"] ** 2,
        *(np.sum(a * axes, axis=-1) for a in (v, g, wavevector)),
    )
    chi = records["chi_re"] + 1j * records["chi_im"]
    potential = records["u_re"] + 1j * records["u_im"]
    return chi / records["detuning"] * pxr, potential * cbs


def decrement(records, m):
    """Refractive decrement used for each line, from |k|/omega on the scorer's Snell vector."""
    grad2 = 1 / m[2] ** 2
    deficit = 1 - (records["k_mag"] * HBARC_EV_ANG / records["E_res_eV"]) ** 2
    return deficit / (1 + np.sqrt(1 - grad2 * deficit))


def refracted(energy, delta, m):
    """First-order Snell wavevector of the scorer for exit through either face."""
    k = np.outer(energy / HBARC_EV_ANG, m)
    k[:, 2] += energy / HBARC_EV_ANG * delta / -m[2]
    return k


def current(rows, m, delta):
    """Sample-frame (002) current. Transverse part in the scorer, then the full vector.

    The electron field that drives PXR carries 1/epsilon_0, which the scorer omits. Take
    its delta at the photon energy. The scorer coupling stays at the line energy.
    """
    records = line_records(rows, m, hkl_list=[(0, 0, 2)])
    [i] = np.flatnonzero(np.isclose(records["gz"], 2 * np.pi / 3.33, rtol=0.01))
    line = {k: v[[i]] for k, v in records.items()}
    k = refracted(line["E_res_eV"], decrement(line, m), m)
    pxr, cbs = np.array([couplings(line, axis, k) for axis in np.eye(3)])[..., 0].T
    scored = pxr + cbs
    return scored - (scored @ m) * m, pxr / (1 - delta) ** 2 + cbs


def envelope(rows, m, rule, medium):
    """Sample-frame current with the scorer's vacuum and slab path factors removed.

    The scorer keeps only the part transverse to the vacuum direction m. Replace it by
    the full current because the internal p axis is not transverse to m.
    """
    decrement, absorption = medium
    r = rows["r_mid"][0] + np.outer(rule[0], rows["v_hat"][0]) * rows["L_ang"][0] / 2
    escape = (r[:, 2] if m[2] < 0 else THICKNESS - r[:, 2]) / abs(m[2])
    samples = crossing.plane_samples(rows, ROTATION @ m, rule)[1] @ ROTATION
    transverse, full = current(rows, m, decrement / K)
    scale = samples @ transverse.conj() / np.vdot(transverse, transverse).real
    path = 1j * (K * (r @ m) + decrement * escape) + absorption * escape / 2
    return r, np.outer(scale, full) * np.exp(path)[:, None]


@lru_cache
def fine_rule(order):
    return np.polynomial.legendre.leggauss(order)


def amplitudes(rows, direction, rule, medium, back=True):
    """Far-field lab vectors for exit through the entrance face, one row per stage.

    By reciprocity the field at the source from a distant dipole is one refracted
    plane wave plus reflections. Only the first back-face reflection is kept.
    The scorer coupling already contains the refracted wavevector for vacuum direction m,
    so evaluate it at m. Change the mean-medium field, the polarization axes and the path.
    """
    scorer = rule[1] @ crossing.plane_samples(rows, direction, rule)[1] / 2
    decrement, absorption = medium
    m = direction @ ROTATION
    assert m[2] < 0
    inside, transmission, reflection = fresnel(1 - (decrement - 0.5j * absorption) / K, -m[2])
    s = np.array([m[1], -m[0], 0]) / np.hypot(m[0], m[1])
    inner = np.array([K * m[0], K * m[1], -inside.real])
    inner /= np.linalg.norm(inner)

    def channels(mirror, depth, rule):
        r, vectors = envelope(rows, m * mirror, rule, medium)
        phase = 1j * (inside * depth(r[:, 2]) - K * (r[:, :2] @ m[:2]))
        axes = np.array([s, np.cross(s, inner * mirror)])
        return axes @ (rule[1] @ (vectors * np.exp(phase)[:, None]) / 2)

    direct = channels(np.ones(3), lambda z: z, rule)
    reflected = 0
    if back:
        # Far off resonance the phase advances by hundreds of radians along the flight.
        fine = fine_rule(8 * len(rule[0]))
        reflected = reflection * channels(np.array([1, 1, -1]), lambda z: 2 * THICKNESS - z, fine)
    pairs = np.array([direct, direct * transmission, (direct + reflected) * transmission])
    return np.vstack([scorer, pairs @ np.array([s, np.cross(s, m)]) @ ROTATION.T])


def tangents(n):
    first = np.cross(n, [0, 1, 0])
    first /= np.linalg.norm(first)
    return first, np.cross(n, first)


def near_term(pattern, n, step=5e-4):
    """First outgoing Helmholtz coefficient, Laplacian on the sphere over 2iK, in Å."""
    center = pattern(n)
    total = 0
    for t in tangents(n):
        for a, c in ((step, 16 / 12), (2 * step, -1 / 12)):
            pair = pattern(np.cos(a) * n + np.sin(a) * t) + pattern(np.cos(a) * n - np.sin(a) * t)
            total = total + c * (pair - 2 * center) / step**2
    return center, total / (2j * K)


def rim_term(pattern, axis, half_angle, distance_ang, order=48, step=5e-4):
    """First-order change of the count in a cone at finite distance, from its rim alone."""
    first, second = tangents(axis)
    total = 0.0
    for phi in 2 * np.pi * np.arange(order) / order:
        t = np.cos(phi) * first + np.sin(phi) * second
        outer2, outer, rim, inner, inner2 = (
            pattern(np.cos(a) * axis + np.sin(a) * t)
            for a in half_angle + step * np.arange(2, -3, -1)
        )
        slope = (8 * (outer - inner) - outer2 + inner2) / (12 * step)
        total = total + np.sum(rim.conj() * slope, axis=-1).imag
    return total * 2 * np.pi / order * np.sin(half_angle) / (K * distance_ang)


def axis_at(angle):
    theta = np.deg2rad(angle)
    return np.array([np.sin(theta), 0, np.cos(theta)])


def intensity(vectors):
    return np.sum(np.abs(vectors) ** 2, axis=-1)


def ppm(value, reference):
    return 1e6 * (value / reference - 1)


def cone(angle, half, order):
    """Lab directions and solid-angle weights."""
    directions, weights, _ = aperture.grid(
        areas=[4 * np.pi * np.sin(half / 2) ** 2], orders=[(order, 4 * order)], polar_deg=angle
    )
    return directions @ ROTATION.T, weights


def point(rows, medium, angle, order):
    """Compare each stage with the scorer, then its finite-distance term with straight rays."""
    n = axis_at(angle)
    rule = np.polynomial.legendre.leggauss(order)
    center, first = near_term(lambda d: amplitudes(rows, d, rule, medium), n)
    far = intensity(center)
    lines = [f"point {angle} order {order} scorer {far[0]:.9e} far ppm {ppm(far, far[0])}"]
    for scale in (1, 10):
        length = scale * crossing.DISTANCE * 1e7
        near = ppm(intensity(center + first / length), far)
        straight = ppm(intensity(crossing.local_field(rows, n, length, rule)), far[0])
        lines.append(
            f"  {length / 1e7:g} mm over far ppm {near} straight-ray scorer {straight:.6f}"
        )
    return lines


def disk(rows, medium, angle, radius, order, flight_order):
    """Integrate each stage over one fixed cone and add the rim term at the disk edge."""
    half = np.arctan2(radius, crossing.DISTANCE)
    rule = np.polynomial.legendre.leggauss(flight_order)

    def pattern(d):
        return amplitudes(rows, d, rule, medium)

    directions, weights = cone(angle, half, order)
    count = weights @ np.array([intensity(pattern(d)) for d in directions])
    near = rim_term(pattern, axis_at(angle), half, np.hypot(radius, crossing.DISTANCE) * 1e7)
    return [
        f"disk {angle} {radius} mm order {order} scorer {count[0]:.9e} per eV",
        f"  far ppm {ppm(count, count[0])}",
        f"  20 mm over far ppm {1e6 * near / count}",
    ]


def closure(rows, medium, angle, half, order=5):
    """Check the rim term against straight-ray fields integrated over a small spherical cap."""
    rule = np.polynomial.legendre.leggauss(64)
    length = crossing.DISTANCE * 1e7
    directions, weights = cone(angle, half, order)
    far = weights @ [crossing.plane_samples(rows, d, rule)[0] for d in directions]
    near = weights @ [intensity(crossing.local_field(rows, d, length, rule)) for d in directions]

    def pattern(d):
        return rule[1] @ crossing.plane_samples(rows, d, rule)[1] / 2

    rim = rim_term(pattern, axis_at(angle), half, length)
    return [
        f"closure {angle} half {half} cap ppm {ppm(near, far):.6f} rim ppm {1e6 * rim / far:.6f}"
    ]


def fixture():
    rows = flight.select(flight.prefix(None, seed=411), slice(1))
    return rows, optics(rows, crossing.AXIS)


def run(task):
    function, *args = task
    return function(*fixture(), *args)


def emission_centroid(q):
    """Mean flight coordinate in [-1, 1] for an escaping weight exp(-2 q u)."""
    x = 2 * np.asarray(q, dtype=float)
    small = np.abs(x) < 1e-3
    safe = np.where(small, 1, x)
    return -np.where(small, x / 3, 1 / np.tanh(safe) - 1 / safe)


def line_table(rows, direction):
    """Records, delta, emission centroids in Å and photons/sr by band for every line.

    Integrating |A|^2 over energy gives the transmission averaged along the flight.
    Integrating Im(A* dA) gives its phase gradient at the transmission-weighted centroid.
    """
    m = direction @ ROTATION
    if m[2] >= 0:
        raise ValueError("expected exit through the entrance face")
    records = line_records(rows, m)
    row = records["electron"].astype(int)
    v = np.column_stack([records[k] for k in ("vx", "vy", "vz")])
    np.testing.assert_allclose(np.cross(v, rows["v_hat"][row]), 0, atol=1e-12)
    half = rows["v_hat"][row] * rows["L_ang"][row, None] / 2
    q = records["mu"] * half[:, 2] / -m[2] / 2
    centroid = rows["r_mid"][row] + emission_centroid(q)[:, None] * half
    mass = np.array(
        [
            flight.line_band_masses(
                np.pi / records["width_eV"], records["E_res_eV"], records["weight"], lo, lo + 250
            )
            for lo in range(250, 1500, 250)
        ]
    ).T
    return records, decrement(records, m), centroid, mass


def by_primary(rows, records, mass):
    """Sum (line, band) values to (primary, band)."""
    totals = np.zeros((rows["Ne"], mass.shape[1]))
    np.add.at(totals, rows["elec_id"][records["electron"].astype(int)], mass)
    return totals


def face_slopes(records, delta, centroid, m):
    """Relative change of each line per unit delta. Field, axis, absorption, transmission.

    The mean medium multiplies the PXR amplitude by 1/epsilon_0 = 1 + 2 delta. The
    internal p axis is turned by delta tan(theta) away from the vacuum direction. The
    refracted path is longer by delta tan(theta)^2. Both |t|^2 are 1 + delta / cos^2.
    """
    cosine = -m[2]
    tangent = np.hypot(m[0], m[1]) / cosine
    s = np.array([m[1], -m[0], 0]) / np.hypot(m[0], m[1])
    k = refracted(records["E_res_eV"], delta, m)
    pxr, cbs = np.array([couplings(records, axis, k) for axis in (s, np.cross(s, m), m)]).transpose(
        1, 0, 2
    )
    total = pxr + cbs
    power = np.sum(np.abs(total[:2]) ** 2, axis=0)
    np.testing.assert_allclose(power, records["A2"], rtol=1e-5)
    field = 4 * np.sum(total[:2].conj() * pxr[:2], axis=0).real / power
    # s x inner = s x m - turn m to first order.
    axis = -2 * tangent * np.real(total[1].conj() * total[2]) / power
    absorption = -(tangent**2) * records["mu"] * centroid[:, 2] / cosine
    return np.array([field, axis, absorption, np.full_like(power, 1 / cosine**2)])


@lru_cache
def index_table(step):
    """Midpoint energies in eV over the five bands and the scorer's decrement."""
    energies = np.arange(250 + step / 2, 1500, step)
    found = []

    def capture(st, idx, coefs, good, lines):
        found.append(np.array(st.delta_omega_grid, dtype=float))

    flight.mc_cxr_spectrum(
        flight.prefix(None, seed=411),
        energies,
        **dict(flight.PARAMS, hkl_list=[(0, 0, 2)]),
        n_hat=axis_at(119) @ ROTATION,
        coherent=True,
        coefficient_capture=capture,
        node_support_cutoff=None,
    )
    return energies, found[0] * HBARC_EV_ANG / energies


def index_moments(records, delta, m, step=0.5):
    """Photons/sr by line and band weighted by delta(E), and the change from dispersion.

    The scorer freezes delta at the line. The flight phase really follows
    E (D_vac - delta(E) v.grad L), with grad L = z / cos(theta) for the entrance face.
    """
    energies, index = index_table(step)
    bands = len(energies) // 5
    slope = records["vz"] / -m[2] / records["denom"]
    result = []
    for part in np.array_split(np.arange(len(delta)), len(delta) // 500 + 1):
        center, width = (records[k][part, None] for k in ("E_res_eV", "width_eV"))
        offset = energies - center
        frozen = np.sinc(offset / width) ** 2
        shift = slope[part, None] * energies * (index - delta[part, None])
        moved = np.sinc((offset - shift) / width) ** 2
        moments = np.array([frozen * index, moved - frozen]).reshape(2, len(part), 5, bands)
        result.append(moments.sum(axis=-1) * step * records["weight"][part, None])
    return np.concatenate(result, axis=1)


def ensemble_cone(rows, angle, radius=2.922, order=2, rim_order=24):
    """Per-primary counts, then field, axis, absorption, transmission, dispersion, distance."""
    half = np.arctan2(radius, crossing.DISTANCE)
    stages = 0
    for direction, weight in zip(*cone(angle, half, order), strict=True):
        m = direction @ ROTATION
        records, delta, centroid, mass = line_table(rows, direction)
        slopes = face_slopes(records, delta, centroid, m)
        weighted, dispersion = index_moments(records, delta, m)
        stages = stages + weight * np.array(
            [
                by_primary(rows, records, values)
                for values in (mass, *(c[:, None] * weighted for c in slopes), dispersion)
            ]
        )
    axis = axis_at(angle)
    first, second = tangents(axis)
    rim = 0
    for phi in 2 * np.pi * np.arange(rim_order) / rim_order:
        t = np.cos(phi) * first + np.sin(phi) * second
        outward = np.cos(half) * t - np.sin(half) * axis
        records, _, centroid, mass = line_table(rows, np.cos(half) * axis + np.sin(half) * t)
        offset = centroid @ (outward @ ROTATION)
        rim = rim + by_primary(rows, records, offset[:, None] * mass)
    length = np.hypot(radius, crossing.DISTANCE) * 1e7
    return np.array([*stages, -np.sin(half) / length * rim * 2 * np.pi / rim_order])


def relative(change, count):
    """Ratio of means over primaries and its paired standard error, with the band sum last."""
    change, count = (np.column_stack((a, a.sum(axis=1))) for a in (change, count))
    ratio = change.sum(axis=0) / count.sum(axis=0)
    spread = np.std(change - ratio * count, axis=0, ddof=1)
    return ratio, spread / np.sqrt(len(count)) / count.mean(axis=0)


def ensemble_case(angle, order, rim_order):
    """Held-out primaries 453 to 484 on the 2.922 mm disk."""
    rows = batch.pack([flight.prefix(None, seed=s) for s in range(453, 485)])[0]
    count, *changes = ensemble_cone(rows, angle, order=order, rim_order=rim_order)
    directions, weights = cone(angle, np.arctan2(2.922, crossing.DISTANCE), order)
    direct = aperture.band_caps(rows, directions @ ROTATION, weights, [len(weights)])[0]
    lines = [
        f"ensemble {angle} order {order} rim {rim_order} bands then total, photons per electron "
        f"{np.append(count.mean(axis=0), count.sum(axis=1).mean())}",
        f"  over band scorer ppm {ppm(count.sum(axis=0), direct.sum(axis=0))}",
    ]
    changes.append(sum(changes))
    labels = ("field", "axis", "absorption", "transmission", "dispersion", "20 mm", "total")
    for label, change in zip(labels, changes, strict=True):
        ratio, se = relative(change, count)
        lines.append(f"  {label} ppm {np.round(1e6 * ratio, 2)} SE {np.round(1e6 * se, 2)}")
    return lines


def ensemble_study():
    cases = [(angle, *rule) for angle in (119, 165) for rule in ((4, 48), (2, 24))]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        for lines in pool.map(ensemble_case, *zip(*cases, strict=True)):
            print(*lines, sep="\n", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble", action="store_true", help="sum held-out primaries by band")
    if parser.parse_args().ensemble:
        ensemble_study()
        return
    tasks = [(disk, *case) for case in DISKS]
    tasks += [(closure, 119, 0.02), (closure, 165, 0.02)]
    tasks += [(point, angle, order) for angle in (119, 165) for order in (64, 96)]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        for lines in pool.map(run, tasks):
            print(*lines, sep="\n", flush=True)


if __name__ == "__main__":
    main()
