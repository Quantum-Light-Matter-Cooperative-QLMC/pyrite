"""Research only. Test a sharp Wigner crossing law on one escaped h-BN flight."""

import numpy as np
from numpy.polynomial import chebyshev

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
        integrand = total / (2 * np.cosh(q)) * np.exp(1j * phase + (1j * v - q) * NODES)
        vector = lab_vector(direction, [c[0] for c in coefs])
        plane = vector * (WEIGHTS @ integrand / 2)
        if distance_ang is not None:
            # Replace the vacuum plane phase by the spherical path difference.
            r = rows["r_mid"][0] + np.outer(NODES, rows["v_hat"][0]) * rows["L_ang"][0] / 2
            projected = r @ sample
            transverse2 = np.sum(np.cross(r, sample) ** 2, axis=1)
            axial = distance_ang - projected
            length = np.sqrt(axial**2 + transverse2)
            residual = transverse2 / (length + axial)
            integrand *= (distance_ang / length) * np.exp(1j * K * residual)
        result.append((plane, vector * (WEIGHTS @ integrand / 2)))

    spectrum = flight.mc_cxr_spectrum(
        rows,
        np.array([250.0, ENERGY, 1500.0]),
        **dict(flight.PARAMS, hkl_list=[(0, 0, 2)]),
        n_hat=sample,
        coherent=True,
        coefficient_capture=capture,
        node_support_cutoff=None,
    )
    [(plane, propagated)] = result
    np.testing.assert_allclose(np.vdot(plane, plane).real, spectrum[1], rtol=1e-8, atol=1e-23)
    return propagated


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


def disks(rows, radius, order):
    """Interpolate screen flux once for all symmetric position/slope offsets."""
    extent = radius + 0.021
    nodes = chebyshev.chebpts1(order)
    values = np.array([[density(rows, x * extent, y * extent) for y in nodes] for x in nodes])
    transform = chebyshev.chebvander(nodes, order - 1).T * (2 / order)
    transform[0] /= 2
    coefficients = transform @ values @ transform.T
    # Integrate in squared radius and azimuth, exactly for the interpolant.
    u, w = np.polynomial.legendre.leggauss(order)
    phi = np.arange(2 * order) * np.pi / order
    ring = radius * np.sqrt((1 + u[:, None]) / 2)
    x, y = ring * np.cos(phi), ring * np.sin(phi)

    def count(offset):
        flux = chebyshev.chebval2d((x + offset) / extent, y / extent, coefficients)
        return np.pi * radius**2 * (w @ flux.mean(axis=1)) / 2

    # Independent two-point blurs. 10 um in position and 0.5 mrad in slope.
    central = count(0)
    single = (count(-0.01) + count(0.01)) / 2
    both = (count(-0.02) + 2 * central + count(0.02)) / 4
    return np.array([central, single, both])


def main():
    rows = flight.select(flight.prefix(seed=411), slice(1))
    cross, mass = witness(rows)
    print("cross, mass, ratio", cross, mass, cross / mass, flush=True)
    assert cross > mass
    for radius, orders in [(0.01, (6, 10)), (2.922, (36, 48))]:
        for order in orders:
            print(radius, order, disks(rows, radius, order), flush=True)


if __name__ == "__main__":
    main()
