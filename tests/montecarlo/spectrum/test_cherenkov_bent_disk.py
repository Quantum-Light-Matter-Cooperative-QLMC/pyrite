"""Fourier–Bessel reference for radiation from bent disk crossings.

Validation: cherenkov-bent-disk
"""

import numpy as np
import pytest
from scipy.special import jv

from pyrite.materials.crystal import ALPHA_FS, HC_EV_ANG
from tests.montecarlo.spectrum.test_cherenkov_sommerfeld import (
    _BOUNDS_UM,
    _DISTANCES_UM,
    _axial,
    _gauss,
)


def _basis(u, weight, radius, m, index):
    """Project epsilon onto transverse helicity and axial components.

    Angular Fourier expansion of the disk indicator. The scalar block
    becomes identity at zero contrast. Validation: cherenkov-bent-disk
    """
    size = len(u)
    eye = np.eye(size)
    U = np.diag(u)
    x, w = _gauss(0, radius, int(u.max() * radius) + 20)

    def block(harmonic):
        J = jv(harmonic, np.outer(u, x)) * np.sqrt(weight[:, None] * x * w)
        return eye + (index**2 - 1) * (J @ J.T)

    higher, lower = block(m + 1), block(m - 1)
    a = (higher + lower) / 2
    b = 1j * (higher - lower) / 2
    return np.vstack((U @ np.linalg.inv(block(m)), np.zeros_like(U))), np.block([[a, b], [-b, a]])


def _vacuum(u, w, hx, hy, v, beta, x, t):
    """Split the uniform vacuum particular solution into +/- wave traces.

    Integrate the transformed current from each infinity to the face.
    Subtracting both traces cancels uniform vacuum motion.
    Validation: cherenkov-bent-disk
    """
    slow = 1 / beta
    r = hx * v[0] + hy * v[1]
    s = hx * v[1] - hy * v[0]
    phase = np.exp(1j * (t - u[:, None] * (hx * x[0] + hy * x[1])))
    return np.stack(
        [
            np.vstack([u[:, None] * v[2] - q[:, None] * r, -s / q[:, None]])
            * np.tile(phase / (2j * (slow - u[:, None] * r - q[:, None] * v[2])), (2, 1))
            for q in (w, -w)
        ]
    )


def _current(legs, betas, u, w, k, order, az):
    """Fourier project both vacuum continuations and the clocked path.

    The point current contributes d(position) with no extra speed
    factor. A centered axial path has only m=0.
    Validation: cherenkov-bent-disk
    """
    hx, hy = np.cos(az), np.sin(az)
    z = np.zeros(3)
    ent = _vacuum(u, w, hx, hy, legs[0][0], betas[0], z, 0)
    v, x, t, *_ = legs[-1]
    ext = _vacuum(u, w, hx, hy, v, betas[1], k * x, k * t)
    tails = np.fft.fft(np.stack((ent, ext)), axis=-1) / len(az)
    h, g = _gauss(0, 1, order)
    ps = []
    zs = []
    for v, x, t, length, dt in legs:
        r = x[:, None] - v[:, None] * (length * h)
        phase = k * (t - dt * h)[None, :, None] - u[:, None, None] * k * (
            r[0, :, None] * hx + r[1, :, None] * hy
        )
        p = np.exp(1j * phase) * k * length * g[None, :, None]
        ps.append(np.vstack([p * (hx * v[0] + hy * v[1]), p * (hx * v[1] - hy * v[0]), p * v[2]]))
        zs.append(k * r[2])
    return tails, np.fft.fft(np.concatenate(ps, axis=1), axis=-1) / len(az), np.concatenate(zs)


def _mode(u, w, weight, radius, m, index, tails, current, z, D):
    """Solve Maxwell curls in units of 1/k at orders m and -m.

    F = -z cross Z0 H. Between sources E' = i A F and F' = i B E.
    Match both tangential fields to vacuum with no incoming radiation.
    At zero contrast and fixed velocity the outgoing amplitudes vanish.
    Validation: cherenkov-bent-disk
    """
    C, B = _basis(u, weight, radius, m, index)
    n = len(u)
    B[n:, n:] -= np.diag(u**2)
    A = np.eye(2 * n, dtype=complex)
    A[:, :n] -= C * u
    y = np.r_[1 / w, w][:, None]
    # Launch each evanescent wave from its decaying end.
    lam, V = np.linalg.eig(A @ B)
    q = np.sqrt(lam.astype(complex))
    q = np.where(lam.real < 0, np.where(q.imag < 0, -q, q), q)
    W = B @ V / q
    i = np.array([0] if m == 0 else [m, -m])
    sh = (n * 2, len(z), len(i))
    root = np.sqrt(weight)
    J = current[:, :, i] * np.tile(root, 3)[:, None, None]
    G = (np.linalg.solve(V, C @ J[2 * n :].reshape(n, -1))).reshape(sh)
    H = (np.linalg.solve(W, J[: 2 * n].reshape(2 * n, -1))).reshape(sh)

    def drive(dist, src):
        return np.einsum("ij,ijk->ik", np.exp(1j * q[:, None] * dist), src) / 2

    plus = drive(D - z, G - H)
    minus = drive(z, -G - H)
    (L, backward), (forward, R) = tails[:, :, :, i] * np.tile(root, 2)[None, None, :, None]
    # Symmetric and antisymmetric combinations of the two face equations.
    S = y * V + W
    T = y * V - W
    P = np.exp(1j * q * D)
    a = 2 * y * L - T @ minus
    b = 2 * y * R - T @ plus
    f = np.linalg.solve(S + T * P, a + b)
    g = np.linalg.solve(S - T * P, a - b)
    down = V @ (P[:, None] * (f + g) / 2 + plus + (f - g) / 2) - forward - R
    up = V @ (P[:, None] * (f - g) / 2 + minus + (f + g) / 2) - backward - L
    return np.stack((down, up)) / np.tile(root, 2)[None, :, None]


def _bent_disk(
    energy,
    index,
    legs,
    betas,
    *,
    radius=2,
    order=40,
    cut=4,
    mmax=4,
    window=24,
    track_order=20,
    azimuths=32,
):
    """Return two signed plane spectra and both hemisphere energies.

    Maxwell curls and positive-frequency Parseval (Jackson, Classical
    Electrodynamics, 3rd ed., §§6.3, 6.7). Lossless 1 µm thick disk
    in vacuum, real scalar index, radius 2 µm as in the matched study.
    One forward electron from the origin, linear clock legs in mm.
    Subtract exterior particular fields. Uniform vacuum motion gives
    zero. Photons/eV at 1 and 2 µm, eV/eV downstream and upstream.
    Only the finite disk radiates entirely into the vacuum continuum.
    Refine the transverse cutoff, quadratures and harmonic order.

    Validation: cherenkov-bent-disk
    """
    if not np.isrealobj(index) or not 1 <= index <= 1.5 or not 1.5 <= energy <= 3:
        raise ValueError("expected lossless silica study parameters")
    if radius != 2:
        raise ValueError("expected the 2 µm study disk")
    if not 0 <= mmax <= 10 or cut < 3 or not all(0 < b <= 0.75 for b in betas):
        raise ValueError("invalid mode cutoff or speed")
    point, clock = np.zeros(3), 0.0
    for v, x, t, length, dt in legs:
        if not (
            v[2] > 0
            and np.linalg.norm(v[:2]) <= 0.4
            and np.linalg.norm(x[:2]) <= 0.00025
            and dt >= length > 0
        ):
            raise ValueError("expected near-normal forward study path")
        if not (
            np.allclose(point + length * v, x, rtol=0, atol=1e-14)
            and abs(clock + dt - t) < 1e-14
            and abs(np.linalg.norm(v) - 1) < 1e-12
        ):
            raise ValueError("expected continuous clock and path from the origin")
        point, clock = x, t
    if abs(point[2] - 0.001) > 1e-14:
        raise ValueError("expected a 1 µm crossing")
    k = 2 * np.pi * energy / (HC_EV_ANG * 1e-7)
    D = k * 0.001
    w, dw = _gauss(0, 1, order)
    t, dt = _gauss(0, cut, int(cut * order * 0.65))
    weight = np.r_[w * dw, t * dt]
    w = np.r_[w, 1j * t]
    u = np.sqrt(1 - w**2).real
    if azimuths < 32:
        raise ValueError("expected at least 32 incident azimuths")
    az = 2 * np.pi * np.arange(azimuths) / azimuths
    tails, current, z = _current(legs, betas, u, w, k, track_order, az)
    # Smooth the source cutoff beyond all propagating material waves.
    taper = np.exp(-(np.maximum((u - 1.65) / (cut - 1.65), 0) ** 6) * 30)
    tails *= np.tile(taper, 2)[None, None, :, None]
    current *= np.tile(taper, 3)[:, None, None]
    out = np.zeros_like(tails[0])
    # Reflection exchanges m and -m and reverses the azimuthal component.
    # Transform the negative orders before sharing the +m operator.
    n = len(u)
    if mmax:
        tails[:, :, n:, -mmax:] *= -1
        current[n : 2 * n, :, -mmax:] *= -1
    for m in range(mmax + 1):
        vals = _mode(u, w, weight, radius * D, m, index, tails, current, z, D)
        out[:, :, m] = vals[:, :, 0]
        out[:, :, -m] = vals[:, :, -1]
    p, s = np.split(out, 2, axis=1)
    if mmax:
        s[:, :, -mmax:] *= -1
    scale = -np.sqrt(ALPHA_FS / energy) / np.pi
    p *= scale
    s *= scale * w[None, :, None]
    band = 2 * np.pi * energy * np.einsum("j,ijk->i", dw, (abs(p) ** 2 + abs(s) ** 2)[:, :order])
    # Zero-pad angular coefficients for synthesis across the full window.
    az = 2 * np.pi * np.arange(128) / 128
    ids = np.arange(-mmax, mmax + 1)
    padded = np.zeros((2, len(u), len(az)), complex)
    padded[:, :, ids] = np.stack((p[0][:, ids], s[0][:, ids]))
    return _windows(*padded, az, w, u, weight, D, window), band


def _windows(p, s, az, w, u, weight, D, window):
    """Coherent Weyl synthesis. Validation: cherenkov-bent-disk."""
    p, s = (np.fft.ifft(v, axis=-1) * len(az) for v in (p, s))
    # Weyl synthesis after summing both signs of every angular order.
    x, y = np.cos(az), np.sin(az)
    w = w[:, None]
    fields = (w * x * p - y * s, w * y * p + x * s, -w * x * s - y * p, -w * y * s + x * p)
    left, right, bottom, top = np.array(_BOUNDS_UM) * D
    xs, wx = _gauss(left, right, window)
    ys, wy = _gauss(bottom, top, window * 2)
    result = []
    px = np.exp(1j * xs[:, None] * np.outer(u, x).ravel())
    py = np.exp(1j * np.outer(u, y).ravel()[:, None] * ys)
    for d in _DISTANCES_UM:
        phase = weight[:, None] / w * np.exp(1j * d * D * w) / len(az)
        ex, ey, hx, hy = ((px * (component * phase).ravel()) @ py for component in fields)
        result.append(wx @ (ex * hy.conj() - ey * hx.conj()).real @ wy)
    return np.array(result)


def test_vacuum_and_lossless_limits():
    legs, speeds = _axial()
    planes, energy = _bent_disk(1.5, 1, legs, speeds, order=12, cut=3, mmax=0)
    np.testing.assert_allclose([planes, energy], 0, atol=1e-22)
    with pytest.raises(ValueError, match="study disk"):
        _bent_disk(1.5, 1.46, legs, speeds, radius=None)
    with pytest.raises(ValueError, match="continuous"):
        _bent_disk(1.5, 1.46, legs * 2, speeds)
    with pytest.raises(ValueError, match="lossless"):
        _bent_disk(1.5, 1.46 + 1e-12j, legs, speeds)


def test_straight_disk_matches_staggered_maxwell():
    from pyrite.materials.optical_media import fused_silica_cherenkov_medium

    medium = fused_silica_cherenkov_medium((1.5, 3.0))
    n = np.sqrt(medium.response.epsilon(2.25)).real
    planes, energy = _bent_disk(2.25, n, *_axial(), order=32, cut=3, mmax=0)
    # Job 25629, 160 cells/µm, R=2 µm. Reserve one fifth of the
    # study tolerance for the independent Maxwell discretizations.
    np.testing.assert_allclose(planes, [0.0007000851536435514, 0.0005204553787391106], rtol=0.01)
    assert np.all(energy > 0)


def test_bent_vacuum_matches_direct_quadrature():
    from tests.montecarlo.spectrum.test_cherenkov_sommerfeld import _plane_spectrum

    speed = 0.72
    u = np.array([0.0, 0.0, 1.0])
    v = np.array([-0.06, 0.03, np.sqrt(1 - 0.06**2 - 0.03**2)])
    first = 0.0004
    second = 0.0006 / v[2]
    legs = [
        (u, u * first, first / speed, first, first / speed),
        (v, u * first + v * second, (first + second) / speed, second, second / speed),
    ]
    speeds = (speed, speed)
    expected = _plane_spectrum(index=1, energy_eV=1.5, legs=legs, vacuum_betas=speeds)
    actual, energy = _bent_disk(1.5, 1, legs, speeds, order=24, cut=3, mmax=3)
    # Nonzero velocity-change radiation survives zero contrast. The
    # quadratures and truncations together get 1/10 of the study target.
    assert np.all(expected > 0)
    np.testing.assert_allclose(actual, expected, rtol=0.005)
    # Independent endpoint angular integral in cherenkov-bent-disk.
    # Allow 1 ppm for the finite angular order and quadrature.
    np.testing.assert_allclose(energy, [6.126395895e-6, 1.377536392e-6], rtol=1e-6)


def test_disk_reflection_preserves_window_and_energy():
    # The rectangular window and disk are symmetric across y=0.
    u = np.array([0.0, 0.0, 1.0])

    def reflected(y):
        v = np.array([-0.06, y, np.sqrt(1 - 0.06**2 - y**2)])
        a, b = 0.0004, 0.0006 / v[2]
        legs = [(u, u * a, a / 0.72, a, a / 0.72), (v, u * a + v * b, (a + b) / 0.72, b, b / 0.72)]
        return _bent_disk(1.5, 1.46, legs, (0.72, 0.72), order=20, cut=3, mmax=2)

    np.testing.assert_allclose(reflected(0.04), reflected(-0.04), rtol=1e-10)
