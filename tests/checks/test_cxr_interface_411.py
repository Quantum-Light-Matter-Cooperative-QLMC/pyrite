"""Test the slab exit field against a boundary-value solve and exact displaced sources."""

import numpy as np
import pytest

from checks import cxr_interface_411 as probe
from pyrite._backend import xp

K = probe.K
RULE = np.polynomial.legendre.leggauss(64)


def test_fresnel_conserves_flux_and_has_equal_weak_contrast_limits():
    for cosine in (0.4, 0.97):
        inside, t, r = probe.fresnel(1.3, cosine)
        np.testing.assert_allclose(inside.real / (K * cosine) * t**2 + r**2, 1, rtol=1e-14)
        delta = 1e-6
        _, t, r = probe.fresnel(1 - delta, cosine)
        np.testing.assert_allclose(t - 1, delta / (2 * cosine**2), rtol=1e-5)
        assert r[0] == pytest.approx(-delta / (2 * cosine**2), rel=1e-5)


def slab_field(index, m, polarization, points):
    """Solve both interfaces for a unit wave arriving from vacuum direction m."""
    s = np.array([m[1], -m[0], 0]) / np.hypot(m[0], m[1])
    out = -K * m[2]
    inside = np.sqrt((index * K) ** 2 - K**2 * (1 - m[2] ** 2) + 0j)
    # Tangential E and dE/dz for s. Tangential H and (1/eps) dH/dz for p.
    slope = inside if polarization == 0 else inside / index**2
    a = np.exp(1j * inside * probe.THICKNESS)
    system = np.array(
        [
            [-1, 1, 1, 0],
            [out, slope, -slope, 0],
            [0, a, 1 / a, -1],
            [0, slope * a, -slope / a, -out],
        ]
    )
    _, forward, backward, _ = np.linalg.solve(system, np.array([1, out, 0, 0], dtype=complex))
    total = np.zeros((len(points), 3), dtype=complex)
    for coefficient, sign in ((forward, 1), (backward, -1)):
        k = np.array([-K * m[0], -K * m[1], sign * inside])
        # Incident E along s x m carries H = -s.
        vector = s if polarization == 0 else np.cross(k, s) / (K * index**2)
        total += coefficient * np.exp(1j * points @ k)[:, None] * vector
    return total


def split_current(vector):
    """Stand in for the line coupling, transverse part and full vector."""
    return lambda rows, m, delta: (vector - m * (m @ vector), vector)


@pytest.mark.parametrize("angle", [119, 165])
@pytest.mark.parametrize("absorption", [0.0, 8.6e-5])
def test_slab_amplitude_matches_boundary_value_solution(monkeypatch, angle, absorption):
    n = probe.axis_at(angle)
    m = n @ probe.ROTATION
    s = np.array([m[1], -m[0], 0]) / np.hypot(m[0], m[1])
    decrement = 3e-4
    # Absorption leaves an O(beta) longitudinal field that the captured transverse source omits.
    current = np.array([0.3, -0.7, 0.5]) if absorption == 0 else s
    rows = dict(
        r_mid=np.array([[60.0, -70.0, 300.0]]),
        v_hat=np.array([[0.0, 0.6, 0.8]]),
        L_ang=np.array([40.0]),
    )

    def points(nodes):
        return rows["r_mid"][0] + np.outer(nodes, rows["v_hat"][0]) * 20

    def samples(rows, direction, rule):
        d = direction @ probe.ROTATION
        r = points(rule[0])
        escape = (r[:, 2] if d[2] < 0 else probe.THICKNESS - r[:, 2]) / abs(d[2])
        phase = -1j * (K * (r @ d) + decrement * escape) - absorption * escape / 2
        vector = probe.ROTATION @ (current - d * (d @ current))
        return 0.0, np.exp(phase)[:, None] * vector

    monkeypatch.setattr(probe.crossing, "plane_samples", samples)
    monkeypatch.setattr(probe, "current", split_current(current))
    result = probe.amplitudes(rows, n, RULE, (decrement, absorption)) @ probe.ROTATION
    index = 1 - (decrement - 0.5j * absorption) / K
    r = points(RULE[0])
    expected = [RULE[1] @ (slab_field(index, m, p, r) @ current) / 2 for p in (0, 1)]
    scale = np.linalg.norm(expected)
    actual = result[3] @ np.array([s, np.cross(s, m)]).T
    np.testing.assert_allclose(actual, expected, atol=1e-5 * scale, rtol=0)
    if absorption == 0:
        # The current along the vacuum ray enters through the internal p axis.
        monkeypatch.setattr(probe, "current", lambda *a: split_current(current)(*a)[:1] * 2)
        lost = probe.amplitudes(rows, n, RULE, (decrement, absorption)) @ probe.ROTATION
        assert np.linalg.norm(lost[3] - result[3]) > 3e-5 * scale
    # Omitting the back face or transmission must be detectable at this tolerance.
    assert np.linalg.norm(result[2] - result[3]) > 3e-5 * scale
    assert np.linalg.norm(result[1] - result[2]) > 1e-4 * scale


def test_no_contrast_leaves_the_scorer_amplitude(monkeypatch):
    rows = dict(
        r_mid=np.array([[60.0, -70.0, 300.0]]),
        v_hat=np.array([[0.0, 0.6, 0.8]]),
        L_ang=np.array([40.0]),
    )

    def samples(rows, direction, rule):
        r = rows["r_mid"][0] + np.outer(rule[0], rows["v_hat"][0]) * 20
        vector = probe.ROTATION @ split_current(source)(None, direction @ probe.ROTATION, 0)[0]
        return 0.0, np.exp(-1j * K * (r @ (direction @ probe.ROTATION)))[:, None] * vector

    source = np.array([0.2, 0.5, 1j])
    monkeypatch.setattr(probe.crossing, "plane_samples", samples)
    monkeypatch.setattr(probe, "current", split_current(source))
    result = probe.amplitudes(rows, probe.axis_at(119), RULE, (0.0, 0.0))
    np.testing.assert_allclose(result, result[[0]].repeat(4, axis=0), atol=1e-12)


def test_near_term_matches_exact_displaced_dipole():
    moment = np.array([0.3, -0.8j, 0.4])
    source = np.array([300.0, -250.0, 400.0])
    n = probe.axis_at(119)
    length = 2e8

    def pattern(d):
        return (moment - d * (d @ moment)) * np.exp(-1j * K * (d @ source))

    center, first = probe.near_term(pattern, n)
    ray = length * n - source
    distance = np.linalg.norm(ray)
    ray /= distance
    along = ray * (ray @ moment)
    near_zone = (3 * along - moment) * (1 / (K * distance) ** 2 - 1j / (K * distance))
    excess = (source @ source - (n @ source) ** 2) / (distance + length - n @ source)
    phase = np.exp(1j * K * (excess - n @ source))
    exact = length / distance * phase * (moment - along + near_zone)
    error = np.linalg.norm(exact - center - first / length)
    assert error < 1e-3 * np.linalg.norm(first / length)


def test_rim_term_is_the_solid_angle_change_of_a_displaced_source():
    axis = probe.axis_at(165)
    source = 200 * axis + 150 * probe.tangents(axis)[0]
    half, length = 0.14, 2e8

    def pattern(d):
        return np.array([np.exp(-1j * K * (d @ source))])

    # First order in source offset. Only the axial displacement changes the solid angle.
    expected = 2 * np.pi * np.sin(half) ** 2 * 200 / length
    assert probe.rim_term(pattern, axis, half, length) == pytest.approx(expected, rel=1e-5)


def test_emission_centroid_is_the_escape_weighted_mean():
    x, w = RULE
    for q in (0.0, 2e-4, 0.3, -2.0):
        weight = w * np.exp(-2 * q * x)
        expected = weight @ x / weight.sum()
        assert probe.emission_centroid(q) == pytest.approx(expected, rel=1e-6, abs=1e-15)


def test_relative_change_has_no_error_for_a_common_factor():
    count = np.random.default_rng(411).random((8, 5))
    ratio, error = probe.relative(0.01 * count, count)
    np.testing.assert_allclose(ratio, 0.01)
    np.testing.assert_allclose(error, 0, atol=1e-16)


@pytest.mark.slow
@pytest.mark.skipif(xp is not np, reason="CPU FP64 line records")
def test_first_order_terms_match_the_slab_amplitude_on_resonance():
    rows, medium = probe.fixture()
    n = probe.axis_at(117.41)
    m = n @ probe.ROTATION
    records = probe.line_records(rows, m, hkl_list=[(0, 0, 2)])
    [i] = np.flatnonzero(np.isclose(records["gz"], 1.8866, rtol=1e-3))
    line = {k: v[[i]] for k, v in records.items()}
    energy = line["E_res_eV"][0]
    assert energy == pytest.approx(probe.crossing.ENERGY, abs=0.02)
    # The scorer already projects g on the refracted wavevector.
    delta = probe.decrement(line, m)
    assert delta[0] == pytest.approx(medium[0] / probe.K, rel=1e-3)
    ratio = line["k_dot_g"][0] / (line["gz"][0] * energy / probe.HBARC_EV_ANG)
    assert ratio == pytest.approx(m[2] + delta[0] / -m[2], rel=1e-10)
    slopes = probe.face_slopes(line, delta, rows["r_mid"][[0]], m)[:, 0]
    field, axis, absorption, transmission = 1e6 * delta[0] * slopes
    exact = probe.intensity(probe.amplitudes(rows, n, RULE, medium, back=False))
    exact = probe.ppm(exact, exact[0])
    assert field > 1000
    assert exact[1] == pytest.approx(field + axis + absorption, rel=0.005)
    assert exact[2] - exact[1] == pytest.approx(transmission, rel=0.01)


def modulated_slab(polarization, omega, q, delta, chi, g, velocity, count):
    """Radiation of a uniform charge crossing a weak grating, from Maxwell's equations.

    Reciprocity turns it into v.E exp(iwt) dt with E the wave sent in by a distant dipole.
    Integrate that wave through epsilon(z) with RK4, back from the transmitted side. No
    coupled-wave or emission formula enters. Returns the overlap per unit incident field.
    """
    vx, vy, vz = velocity
    start, stop, length = 1200.0, 3800.0, 5000.0
    mean = 1 - 2 * delta
    step = length / count
    z = np.arange(2 * count + 1) * step / 2
    inside = (z > start) & (z < stop)
    window = np.where(inside, np.sin(np.pi * (z - start) / (stop - start)) ** 2, 0)
    eps = mean + chi * window * np.exp(-1j * g * z)
    # State (Ey, dEy) for s and (Hy, Ex) for p, obeying a' = up b and b' = down a.
    if polarization == 0:
        up, down = np.ones_like(eps), q**2 - eps * omega**2
    else:
        up, down = 1j * omega * eps, 1j * (omega - q**2 / (omega * eps))
    kz = np.sqrt(mean * omega**2 - q**2)
    state = np.array([1, 1j * kz if polarization == 0 else kz / (omega * mean)], dtype=complex)

    def slope(i, y):
        return np.array([up[i] * y[1], down[i] * y[0]])

    path = np.empty((count + 1, 2), dtype=complex)
    path[count] = state
    for i in range(2 * count, 0, -2):
        k1 = slope(i, state)
        k2 = slope(i - 1, state - step / 2 * k1)
        k3 = slope(i - 1, state - step / 2 * k2)
        k4 = slope(i - 2, state - step * k3)
        state = state - step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        path[i // 2 - 1] = state
    a, b = path.T
    z, eps = z[::2], eps[::2]
    outside = np.sqrt(omega**2 - q**2)
    if polarization == 0:
        force, incident = vy * a, (a[0] + b[0] / (1j * outside)) / 2
    else:
        force, incident = vx * b - vz * q * a / (omega * eps), (a[0] + b[0] * omega / outside) / 2
    # Fade the current in and out where the medium is uniform.
    edge = np.clip(np.minimum(z / start, (length - z) / (length - stop)), 0, 1)
    fade = np.sin(np.pi * edge / 2) ** 4
    return np.sum(fade * force * np.exp(1j * (omega + q * vx) * z / vz)) * step / vz / incident


def deflected_charge(polarization, omega, q, delta, potential, g, velocity, count):
    """First-order radiation of a charge deflected by a weak windowed potential.

    Integrate the relativistic motion and overlap it with the refracted wave of a distant
    dipole. The potential energy is -potential W(z) exp(-igz) in electron masses.
    """
    v = np.array(velocity)
    start, stop, length = 1200.0, 3800.0, 5000.0
    mean = 1 - 2 * delta
    z = np.linspace(0, length, count + 1)
    time = z / v[2]
    step = time[1]
    inside = (z > start) & (z < stop)
    angle = np.pi * (z - start) / (stop - start)
    window = np.where(inside, np.sin(angle) ** 2, 0)
    slope = np.where(inside, np.pi / (stop - start) * np.sin(2 * angle), 0)
    force = potential * (slope - 1j * g * window) * np.exp(-1j * g * z)
    acceleration = np.outer(force, np.array([0, 0, 1]) - v[2] * v) * np.sqrt(1 - v @ v)

    def cumulative(y):
        rate = np.gradient(y, step, axis=0)
        parts = (y[1:] + y[:-1]) / 2 * step - (rate[1:] - rate[:-1]) * step**2 / 12
        return np.vstack([np.zeros(3), np.cumsum(parts, axis=0)])

    speed = cumulative(acceleration)
    shift = cumulative(speed)
    outside, kz = np.sqrt(omega**2 - q**2), np.sqrt(mean * omega**2 - q**2)
    if polarization == 0:
        wave = 2 * outside / (outside + kz) * np.array([0, 1, 0])
    else:
        wave = 2 * outside / (outside + kz / mean) * np.array([kz, 0, -q]) / (omega * mean)
    phase = np.exp(1j * ((omega + q * v[0]) * time + kz * z))
    fade = np.sin(np.pi / 2 * np.minimum(1, (length - z) / (length - stop))) ** 4
    drift = speed @ wave + 1j * (shift @ np.array([q, 0, kz])) * (v @ wave)
    return np.sum(fade * phase * drift) * step


@pytest.mark.slow
@pytest.mark.parametrize(
    ("cosine", "velocity", "potential"),
    [
        (0.63, (0.25, 0.3, 0.38), 0),
        (0.63, (0.25, 0.3, 0.38), 1.5),
        (0.95, (-0.3, 0.2, 0.4), 0),
        (0.95, (-0.3, 0.2, 0.4), -0.4 + 0.1j),
    ],
)
def test_index_terms_match_full_wave_solution(monkeypatch, cosine, velocity, potential):
    monkeypatch.setattr(probe, "_recoil_compton_ang", lambda: 0.0)
    omega, delta, chi = 0.431, 1e-3, 1e-7
    sine = np.sqrt(1 - cosine**2)
    m = np.array([sine, 0, -cosine])
    v = np.array(velocity)
    full, scored = np.zeros(2), np.zeros(2)
    for j, d in enumerate((0.0, delta)):
        k = np.array([omega * sine, 0, -np.sqrt((1 - 2 * d) * omega**2 - (omega * sine) ** 2)])
        g = (omega - k @ v) / v[2]
        for polarization in (0, 1):
            pair = [
                modulated_slab(polarization, omega, -omega * sine, d, c, g, velocity, 24000)
                for c in (chi, -chi)
            ]
            # Susceptibility -1, so that PXR and CBS interfere with the physical sign.
            wave = -(pair[0] - pair[1]) / (2 * chi)
            wave += deflected_charge(
                polarization, omega, -omega * sine, d, potential, g, velocity, 48000
            )
            full[j] += abs(wave) ** 2
        line = dict(
            gamma=1 / np.sqrt(1 - v @ v),
            vdg=v[2] * g,
            k_dot_g=k[2] * g,
            k_mag=np.linalg.norm(k),
            detuning=g**2 + 2 * k[2] * g,
            E_res_eV=omega * probe.HBARC_EV_ANG,
            **dict(zip(("vx", "vy", "vz"), velocity, strict=True)),
            **dict(u_re=np.real(potential), u_im=np.imag(potential)),
            **dict(gx=0.0, gy=0.0, gz=g, chi_re=-1.0, chi_im=0.0, mu=0.0),
        )
        line = {name: np.array([value]) for name, value in line.items()}
        axes = (np.array([0, 1.0, 0]), np.cross([0, 1.0, 0], m))
        line["A2"] = sum(np.abs(sum(probe.couplings(line, e, k[None]))) ** 2 for e in axes)
        scored[j] = line["A2"][0]
    slopes = probe.face_slopes(line, np.array([delta]), np.zeros((1, 3)), m)[:, 0]
    # The window integral over v_z sets the scale. Agreement with and without a potential
    # fixes the relative size and sign of CBS.
    assert full[0] / scored[0] == pytest.approx((1300 / velocity[2]) ** 2, rel=2e-3)
    measured = (full[1] / full[0]) / (scored[1] / scored[0]) - 1
    if potential == 0:
        assert slopes[0] == pytest.approx(4)
    # The remainder is second order in delta, far below the 4 delta mean-field term.
    assert measured / delta == pytest.approx(slopes.sum(), abs=0.05)


@pytest.mark.skipif(xp is not np, reason="CPU FP64 line records")
def test_index_moments_reduce_to_the_scorer_for_a_constant_index(monkeypatch):
    energies = np.arange(250.25, 1500, 0.5)
    monkeypatch.setattr(probe, "index_table", lambda step: (energies, np.full(2500, 1e-3)))
    m = probe.axis_at(119) @ probe.ROTATION
    records = dict(vz=0.2, denom=1.1, E_res_eV=850.6, width_eV=30.0, weight=2.0)
    records = {k: np.array([v]) for k, v in records.items()}
    weighted, dispersion = probe.index_moments(records, np.array([1e-3]), m)
    mass = [
        probe.flight.line_band_masses(np.pi / 30, 850.6, 2.0, lo, lo + 250)
        for lo in range(250, 1500, 250)
    ]
    np.testing.assert_allclose(weighted[0], 1e-3 * np.ravel(mass), rtol=1e-3)
    np.testing.assert_allclose(dispersion, 0, atol=1e-12)
    # The weight is the index at the photon energy, not the value frozen at the line.
    weighted, _ = probe.index_moments(records, np.array([3e-3]), m)
    np.testing.assert_allclose(weighted[0], 1e-3 * np.ravel(mass), rtol=1e-3)


def test_dispersion_rescales_the_line_width_by_the_jacobian(monkeypatch):
    energies = np.arange(250.25, 1500, 0.5)
    center, rate = 875.0, -1e-5
    index = 1e-3 + rate * (energies - center)
    monkeypatch.setattr(probe, "index_table", lambda step: (energies, index))
    m = probe.axis_at(119) @ probe.ROTATION
    records = dict(vz=0.2, denom=1.1, E_res_eV=center, width_eV=5.0, weight=2.0)
    records = {k: np.array([v]) for k, v in records.items()}
    _, dispersion = probe.index_moments(records, np.array([1e-3]), m)
    # d/dE of E (D_vac - delta(E) v.grad L) replaces the frozen Doppler factor D.
    jacobian = 1.1 - center * rate * 0.2 / -m[2]
    assert dispersion.sum() / (2.0 * 5.0) == pytest.approx(1.1 / jacobian - 1, rel=0.03)


@pytest.mark.slow
@pytest.mark.skipif(xp is not np, reason="CPU FP64 line records")
def test_distance_term_matches_rays_from_a_displaced_flight():
    rows = probe.flight.select(probe.flight.prefix(None, seed=411), slice(1))
    # Shift within the slab plane, which leaves the escape path unchanged.
    rows["r_mid"] = rows["r_mid"] + np.array([3e5, -2e5, 0])
    order, half = 6, np.arctan2(2.922, probe.crossing.DISTANCE)
    length = np.hypot(2.922, probe.crossing.DISTANCE) * 1e7
    *_, change = probe.ensemble_cone(rows, 119, order=2)
    rays = far = 0
    for d, w in zip(*probe.cone(119, half, order), strict=True):
        records, _, centroid, mass = probe.line_table(rows, d)
        far = far + w * probe.by_primary(rows, records, mass)
        # Centroids of one flight differ by well under an Å between its lines.
        ray = length * d - probe.ROTATION @ centroid[0]
        distance = np.linalg.norm(ray)
        records, _, _, mass = probe.line_table(rows, ray / distance)
        jacobian = (ray @ d) / distance * (length / distance) ** 2
        rays = rays + w * jacobian * probe.by_primary(rows, records, mass)
    assert np.abs(change.sum()) > 1e-4 * far.sum()
    assert change.sum() == pytest.approx((rays - far).sum(), rel=0.01)


@pytest.mark.slow
@pytest.mark.skipif(xp is not np, reason="CPU FP64 coefficient capture")
def test_h_bn_finite_distance_term_agrees_with_straight_rays():
    rows, medium = probe.fixture()
    n = probe.axis_at(165)
    length = probe.crossing.DISTANCE * 1e7
    center, first = probe.near_term(
        lambda d: probe.amplitudes(rows, d, RULE, medium, back=False), n
    )
    far = probe.intensity(center)
    wave = probe.ppm(probe.intensity(center + first / length), far)
    rays = probe.ppm(probe.intensity(probe.crossing.local_field(rows, n, length, RULE)), far[0])
    assert rays == pytest.approx(wave[0], rel=0.01)
    # Transmission changes the far intensity by 2 Re(t - 1), about delta over cos squared.
    m = n @ probe.ROTATION
    expected = 1e6 * medium[0] / K / m[2] ** 2
    assert probe.ppm(far[2], far[1]) == pytest.approx(expected, rel=0.01)
