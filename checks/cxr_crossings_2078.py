"""Research only. Test a sharp Wigner crossing law on one escaped h-BN flight."""

import argparse

import numpy as np
from numpy.polynomial import chebyshev

from checks import cxr_aperture_411 as aperture
from checks import cxr_batch_411 as batch
from checks import cxr_flight_sampling_411 as flight
from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.geometry import sample_to_lab_R
from pyrite.montecarlo.spectrum.cxr._kernels import _polarization_pair

ENERGY = 850.6
K = ENERGY / HBARC_EV_ANG
DISTANCE = 20.0  # mm
ROTATION = sample_to_lab_R(*np.deg2rad([17, 130]))
THETA = np.deg2rad(119)
AXIS = np.array([np.sin(THETA), 0, np.cos(THETA)])
X = np.array([np.cos(THETA), 0, -np.sin(THETA)])
Y = np.cross(AXIS, X)
NODES, WEIGHTS = np.polynomial.legendre.leggauss(48)


def lab_vector(direction, pair):
    """(002) sigma, pi to lab Cartesian. Kernel pi is sigma cross n."""
    sigma, pi = _polarization_pair(direction @ ROTATION, [0, 0, 1])
    return ROTATION @ (sigma * pair[0] + pi * pair[1])


def field(rows, direction, distance_ang=None):
    """One unsplit flight. Compare the plane limit with the production trace."""
    return matched_field(rows, direction, distance_ang, (NODES, WEIGHTS))[1]


def plane_samples(rows, direction, rule):
    """Return the angular trace and lab vector integrand before flight averaging."""
    nodes, weights = rule
    sample = direction @ ROTATION
    result = []

    def capture(st, idx, coefs, good, lines):
        # All tested rays leave through the entrance face.
        assert len(idx) == 1 and good[0] and st.capture_mosaic_weight == 1
        energy, slope, half_change, total, _, q = (a[0] for a in lines)
        decrement = st.delta_omega_grid[1]
        phase = K * st.capture_centre_ang[0] - st.capture_phase_rad[0]
        phase -= decrement * sum(a[idx[0]] for a in st.escape_ends) / 2
        v = slope * (ENERGY - energy) - decrement * half_change
        # apb = 2 exp(-tau_mid/2) cosh(q). Safe for this thin flight.
        integrand = total / (2 * np.cosh(q)) * np.exp(1j * phase + (1j * v - q) * nodes)
        vector = lab_vector(direction, [c[0] for c in coefs])
        result.append(integrand[:, None] * vector)

    spectrum = flight.mc_cxr_spectrum(
        rows,
        np.array([250.0, ENERGY, 1500.0]),
        **dict(flight.PARAMS, hkl_list=[(0, 0, 2)]),
        n_hat=sample,
        coherent=True,
        coefficient_capture=capture,
        node_support_cutoff=None,
    )
    [samples] = result
    plane = weights @ samples / 2
    np.testing.assert_allclose(np.vdot(plane, plane).real, spectrum[1], rtol=1e-8, atol=1e-23)
    return spectrum[1], samples


def paths(rows, direction, distance_ang, nodes):
    """Compute length and cancellation-safe excess over the axial path in Å."""
    sample = direction @ ROTATION
    r = rows["r_mid"][0] + np.outer(nodes, rows["v_hat"][0]) * rows["L_ang"][0] / 2
    transverse2 = np.sum(np.cross(r, sample) ** 2, axis=1)
    axial = distance_ang - r @ sample
    length = np.sqrt(axial**2 + transverse2)
    return r, length, transverse2 / (length + axial)


def matched_field(rows, direction, distance_ang, rule):
    """Freeze the directional coefficients along the flight."""
    nodes, weights = rule
    trace, samples = plane_samples(rows, direction, rule)
    if distance_ang is not None:
        _, length, residual = paths(rows, direction, distance_ang, nodes)
        weights = weights * (distance_ang / length) * np.exp(1j * K * residual)
    return trace, weights @ samples / 2


def local_field(rows, direction, distance_ang, rule):
    """Recapture each node along its own ray, replacing only its vacuum plane phase."""
    nodes, weights = rule
    r, length, residual = paths(rows, direction, distance_ang, nodes)
    sample = direction @ ROTATION
    local = (distance_ang * sample - r) / length[:, None]
    # Each capture also checks the whole plane integral against the angular scorer.
    samples = np.array(
        [plane_samples(rows, m @ ROTATION.T, rule)[1][i] for i, m in enumerate(local)]
    )
    residual += np.sum((local - sample) * r, axis=1)
    return (weights * (distance_ang / length) * np.exp(1j * K * residual)) @ samples / 2


def direction_study(rows):
    """Compare point intensities at the minimum and on the weak-direct axis."""
    for angle in (119, 165):
        theta = np.deg2rad(angle)
        n = np.array([np.sin(theta), 0, np.cos(theta)])
        for order in (64, 96):
            rule = np.polynomial.legendre.leggauss(order)
            for distance in (DISTANCE, 10 * DISTANCE):
                trace, frozen = matched_field(rows, n, distance * 1e7, rule)
                local = local_field(rows, n, distance * 1e7, rule)
                fixed = np.vdot(frozen, frozen).real
                varied = np.vdot(local, local).real
                print(angle, order, distance, trace, fixed, varied, varied / fixed - 1, flush=True)


def matched_disk(rows, angle, radius, order, flight_order, distance=DISTANCE):
    """Integrate production and spherical intensities on identical angular nodes."""
    theta = np.deg2rad(angle)
    axis = np.array([np.sin(theta), 0, np.cos(theta)])
    area = 4 * np.pi * np.sin(np.arctan2(radius, distance) / 2) ** 2
    directions, weights, _ = aperture.grid(
        areas=[area], orders=[(order, 4 * order)], polar_deg=angle
    )
    rule = np.polynomial.legendre.leggauss(flight_order)
    counts = np.zeros(2)
    for n, w in zip(directions @ ROTATION.T, weights, strict=True):
        length = distance * 1e7 / (n @ axis)
        trace, amplitude = matched_field(rows, n, length, rule)
        counts += w * np.array([trace, np.vdot(amplitude, amplitude).real])
    return counts


def propagation_study(rows):
    """Compare fixed angular acceptances at the benchmark distance and ten times farther."""
    for angle, radius in [(119, 2.922), (165, 2.922), (119, 0.01)]:
        for order, flight_order in [(12, 64), (24, 96)]:
            for scale in (1, 10):
                plane, spherical = matched_disk(
                    rows, angle, scale * radius, order, flight_order, scale * DISTANCE
                )
                print(
                    angle, radius, order, scale, plane, spherical, spherical / plane - 1, flush=True
                )


def witness(rows):
    """Necessary Fourier bound for positive transverse position at fixed direction cosine."""
    amplitudes = []
    for p in (-0.01, 0.0, 0.01):
        mu = np.sqrt(1 - p * p)
        amplitudes.append(field(rows, mu * AXIS + p * X) / np.sqrt(mu))
    left, middle, right = amplitudes
    return abs(np.vdot(left, right)), np.vdot(middle, middle).real


def density(rows, x, y):
    """Spherical field flux per mm² per eV for a screen normal to AXIS."""
    point = DISTANCE * AXIS + x * X + y * Y
    length = np.linalg.norm(point)
    a = field(rows, point / length, length * 1e7)
    return np.vdot(a, a).real * DISTANCE / length**3


def shifted_disks(rows, radius, order, offsets):
    """Integrate screen flux over disks centered at (x, y) offsets in mm."""
    extent = radius + np.max(np.abs(offsets)) + 0.001
    nodes = chebyshev.chebpts1(order)
    values = np.array([[density(rows, x * extent, y * extent) for y in nodes] for x in nodes])
    transform = chebyshev.chebvander(nodes, order - 1).T * (2 / order)
    transform[0] /= 2
    coefficients = transform @ values @ transform.T

    def interpolated(x, y):
        return chebyshev.chebval2d(x / extent, y / extent, coefficients)

    return integrate_disks(interpolated, radius, order, offsets)


def integrate_disks(flux, radius, order, offsets):
    """Area quadrature in squared radius and azimuth, exact for the interpolant."""
    u, w = np.polynomial.legendre.leggauss(order)
    phi = np.arange(2 * order) * np.pi / order
    ring = radius * np.sqrt((1 + u[:, None]) / 2)
    x, y = ring * np.cos(phi), ring * np.sin(phi)

    def count(dx, dy):
        values = flux(x + dx, y + dy)
        return np.pi * radius**2 * (w @ values.mean(axis=1)) / 2

    return np.array([count(dx, dy) for dx, dy in offsets])


def disks(rows, radius, order):
    """Independent two-point blurs. 10 um in position and 0.5 mrad in slope."""
    offsets = np.column_stack((np.arange(-2, 3) * 0.01, np.zeros(5)))
    left, near, central, far, right = shifted_disks(rows, radius, order, offsets)
    return np.array([central, (near + far) / 2, (left + 2 * central + right) / 4])


def mixture_threshold(center, shifted):
    """Smallest mixture fraction giving a 1% change over the tested offsets."""
    shifted = np.asarray(shifted)
    if not (np.isfinite(center) and center > 0 and np.all(np.isfinite(shifted) & (shifted >= 0))):
        raise ValueError("require positive center and nonnegative finite shifted counts")
    change = np.max(np.abs(shifted - center))
    return 0.01 * center / change if change >= 0.01 * center else None


def tail_study(rows):
    """Sensitivity to hypothetical incoherent mixtures of translated screen images."""
    shifts = np.array([0.01, 0.05, 0.5])
    for radius, orders in [(0.01, (2, 4)), (2.922, (40, 56))]:
        for order, n in zip(orders, (16, 32), strict=True):
            phi = np.arange(n) * (2 * np.pi / n)
            ring = np.column_stack((np.cos(phi), np.sin(phi)))
            offsets = np.vstack([np.zeros((1, 2)), *(s * ring for s in shifts)])
            if radius == 0.01:
                # Resolve the minimum locally instead of interpolating across 100 disk radii.
                flux = np.vectorize(lambda x, y: density(rows, x, y), otypes=[float])
                counts = integrate_disks(flux, radius, order, offsets)
            else:
                counts = shifted_disks(rows, radius, order, offsets)
            center = counts[0]
            print("radius mm, order, directions, center", radius, order, n, center)
            for shift, values in zip(shifts, counts[1:].reshape(-1, n), strict=True):
                threshold = mixture_threshold(center, values)
                print(
                    "shift mm, min/max ratio, fraction for 1%",
                    shift,
                    values.min() / center,
                    values.max() / center,
                    threshold,
                    flush=True,
                )


def sightlines(rows, samples, *, coherent=False):
    """Point and 1 eV mean angular densities at three polar offsets, per electron."""
    # Preserve the broad line selection of field(), even for near-null wing values.
    energies = np.r_[250.0, ENERGY + np.arange(-samples, samples + 1) / (2 * samples), 1500.0]
    result = []
    for dx in (-0.5, 0.0, 0.5):
        point = DISTANCE * AXIS + dx * X
        spectrum = flight.mc_cxr_spectrum(
            rows,
            energies,
            **dict(flight.PARAMS, hkl_list=[(0, 0, 2)]),
            n_hat=(point / np.linalg.norm(point)) @ ROTATION,
            coherent=coherent,
            node_support_cutoff=None,
        )[1:-1]
        result.append([spectrum[samples], np.mean(spectrum[1::2])])
    return np.array(result)


def averaging_study(primary, first):
    """Separate energy averaging from changing policy or adding flights."""
    groups = [("first coherent", first, True), ("first", first, False), ("411", primary, False)]
    for seed in (421, 437):
        rows, _, _ = batch.pack([flight.prefix(None, seed=s) for s in range(seed, seed + 16)])
        groups.append((f"{seed}-{seed + 15}", rows, False))
    for label, rows, coherent in groups:
        for samples in (32, 64):
            values = sightlines(rows, samples, coherent=coherent)
            if coherent:
                np.testing.assert_allclose(values[1, 0], witness(first)[1], rtol=1e-8, atol=0)
            print(label, samples, "point and mean per eV sr electron", values)


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--propagation", action="store_true", help="match angular and screen counts")
    modes.add_argument("--direction", action="store_true", help="vary direction along the flight")
    modes.add_argument("--tails", action="store_true", help="compare translated screen images")
    args = parser.parse_args()
    primary = flight.prefix(None, seed=411)
    rows = flight.select(primary, slice(1))
    if args.propagation:
        propagation_study(rows)
        return
    if args.direction:
        direction_study(rows)
        return
    if args.tails:
        averaging_study(primary, rows)
        tail_study(rows)
        return
    cross, mass = witness(rows)
    print("cross, mass, ratio", cross, mass, cross / mass, flush=True)
    assert cross > mass
    for radius, orders in [(0.01, (6, 10)), (2.922, (36, 48))]:
        for order in orders:
            print(radius, order, disks(rows, radius, order), flush=True)


if __name__ == "__main__":
    main()
