"""Independent small systems for the #2185 nonresonant expansion.

Validation: cxr-nonresonant-multiwave
"""

import numpy as np
import pytest

from checks import cxr_medium_2185 as medium
from pyrite._backend import _to_cpu
from pyrite.materials.crystal import (
    HBARC_EV_ANG,
    M_E_EV,
    chi_0,
    emission_coupling_tables,
)
from pyrite.montecarlo.spectrum.cxr._recoil import _quantum_line_factors


def _maxwell(p, omega, eps=1.0):
    return (p @ p - eps * omega**2) * np.eye(3) - np.outer(p, p)


def _dense_system(x, a, chi, u, scale):
    """Solve two stationary electron problems and the coupled 9x9 Maxwell
    system. Four labels 0,a,b,a+b suffice through quadratic order.
    """
    labels = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    waves = labels @ np.array([a, x.g - a])

    def coupling(coeff, diff):
        for idx, direction in enumerate(labels[1:3]):
            if np.array_equal(diff, direction):
                return scale * coeff[idx]
            if np.array_equal(diff, -direction):
                return scale * coeff[idx].conjugate()
        return 0.0

    def electron(p, sign):
        momenta = p + sign * HBARC_EV_ANG * waves
        energies = np.sqrt(M_E_EV**2 + np.sum(momenta**2, axis=1))
        # Transfer -a from the incident state, +a from the final state.
        hamiltonian = np.diag(energies) - np.array(
            [[coupling(u, sign * (j - i)) for j in labels] for i in labels]
        )
        hamiltonian -= np.eye(4) * energies[0]
        side = np.linalg.solve(hamiltonian[1:, 1:], -hamiltonian[1:, 0])
        return momenta, energies, np.r_[1, side]

    pi, ei, ci = electron(x.pi, -1)
    pf, ef, cf = electron(x.pf, 1)
    source = np.zeros((4, 3), complex)
    for t, h in enumerate(labels):
        for i, left in enumerate(labels):
            for j, right in enumerate(labels):
                if np.all(left + right + h == 1):
                    source[t] += ci[i] * cf[j].conjugate() * (pi[i] + pf[j]) / (ei[i] + ef[j])

    block = np.block(
        [
            [
                _maxwell(x.k + waves[t + 1], x.omega)
                if t == s
                else -(x.omega**2) * coupling(chi, j - i) * np.eye(3)
                for s, j in enumerate(labels[1:])
            ]
            for t, i in enumerate(labels[1:])
        ]
    )
    fields = np.linalg.solve(block, x.omega**2 * source[1:].ravel()).reshape(3, 3)
    return -source[0] - np.array([coupling(chi, i) for i in labels[1:]]) @ fields


@pytest.mark.parametrize("optical,static", [(1, 0), (0, 1), (1, 1)])
def test_quadratic_paths_against_coupled_system(optical, static):
    x = medium.line()
    a = np.array([0.75, -0.51, 0.43])
    chi = optical * np.array([0.013 + 0.002j, -0.006 + 0.003j])
    u = static * np.array([2 + 1j, 1 - 3j])
    _, fg, _, _ = medium.direct(x)
    paths = medium.amplitudes(x, np.array([a, x.g - a]), chi, chi[::-1], u, u[::-1], fg)

    def even(h):
        return sum(_dense_system(x, a, chi, u, sign * h) for sign in (-1, 1)) / (2 * h**2)

    # No direct g vertex. Eliminate the quartic part by Richardson
    # extrapolation. Subtracting total electron energies in the independent
    # solve loses ~4 decimal digits, amplified by opposite electron paths.
    reference = (4 * even(0.025) - even(0.05)) / 3
    np.testing.assert_allclose(paths.sum(0), reference, rtol=1e-8, atol=2e-15)
    if not static:
        np.testing.assert_array_equal(paths[1:], 0.0)
    if not optical:
        np.testing.assert_array_equal(paths[:2], 0.0)


@pytest.mark.parametrize("angle", [119, 165])
def test_leading_terms_match_production_and_complex_mean_derivative(angle):
    x = medium.line(angle=angle)
    base, _, real, loss = medium.direct(x)
    ei = np.hypot(M_E_EV, np.linalg.norm(x.pi))
    ef = ei - x.energy
    v = x.pi / ei
    g, k = x.g, x.k
    cr, ci, ur, ui = emission_coupling_tables(x.crystal, [x.hkl], [x.energy], x.b_z, True)
    chi, u_over_m = complex(cr[0, 0], ci[0, 0]), complex(ur[0, 0], ui[0, 0])
    leading = []
    for e in np.eye(3):
        pxr, cbs = _quantum_line_factors(
            HBARC_EV_ANG / M_E_EV,
            ei / M_E_EV,
            v @ g,
            k @ v,
            k @ g,
            g @ g,
            k @ k,
            v @ e,
            g @ e,
            k @ e,
        )
        leading.append(
            chi * float(_to_cpu(pxr)) / (g @ g + 2 * k @ g) + u_over_m * float(_to_cpu(cbs))
        )
    np.testing.assert_allclose(base, x.project(np.array(leading)), rtol=1e-11, atol=1e-16)

    mean = complex(chi_0(x.crystal, x.energy)).conjugate()
    j = (x.pi + x.pf) / (ei + ef)

    def virtual(eps):
        return np.linalg.solve(_maxwell(k + g, x.omega, eps), -(x.omega**2) * j)

    def missing(t, increment):
        eps_real = 1 + t * increment.real
        return chi * x.project(virtual(1 + t * increment) - eps_real * virtual(eps_real))

    # Symmetric difference, contrast below 2e-5. Both the truncation and
    # the roundoff in the two solves are small on the scale of the increments.
    for increment, expected in ((mean.real, real), (1j * mean.imag, loss)):
        step = 0.01
        derivative = (missing(step, increment) - missing(-step, increment)) / (2 * step)
        np.testing.assert_allclose(derivative, expected, rtol=1e-8, atol=1e-15)

    # At zero contrast the complex and real 3x3 solves can round differently.
    # Allow O(n * eps * cond) per solve on the unprojected vacuum field scale.
    condition = np.linalg.cond(_maxwell(k + g, x.omega))
    scale = abs(chi) * np.linalg.norm(virtual(1.0))
    roundoff = 2 * j.size * np.finfo(float).eps * condition * scale
    np.testing.assert_allclose(missing(0.0, mean), 0.0, rtol=0, atol=roundoff)


@pytest.mark.parametrize("coincident", [False, True])
def test_outgoing_site_pole_and_longitudinal_contact(coincident):
    radius = 9.0
    # A coincident quadrature node is removable after pole subtraction.
    node = np.polynomial.legendre.leggauss(32)[0][3]
    omega = radius * (1 + node) / 2 if coincident else 0.67
    fg = np.array([0.1, -0.4, 0.2])
    # Isotropic unit weight gives angular average (p^2/3-omega^2) I in
    # the numerator. Polynomial division leaves one logarithm and a residue.
    log = np.log((radius - omega) / (radius + omega))
    exact = (
        4 * np.pi * (radius**3 / 9 - 2 * omega**2 / 3 * (radius + omega / 2 * (log + 1j * np.pi)))
    )
    got = medium.continuum(omega, fg, radius, 8, lambda p: 1.0)
    np.testing.assert_allclose(got, exact * fg, rtol=2e-14)
    with pytest.raises(ValueError, match="enclose"):
        medium.continuum(omega, fg, omega, 8, lambda p: 1.0)


def test_full_recoil_gap_and_whole_line_rejection():
    p = np.array([3.0, 0.0, 0.0]) * HBARC_EV_ANG
    step = np.array([0.0, 2.0, 0.0]) * HBARC_EV_ANG
    assert p @ step == 0
    assert medium.gap(p, step) < 0  # v.step=0 still has recoil
    with pytest.raises(medium.Resonance, match="electron"):
        medium.gap(p, -2 * p)
    with pytest.raises(medium.Resonance, match="photon"):
        medium.field(np.array([1.0, 0.0, 0.0]), 1.0, np.ones(3))
    rejected = medium.evaluate(medium.line(), radius=24.0)
    assert rejected.mix[1] > 3.0
    assert rejected.lattice is None and rejected.smooth is None and rejected.dressed is None


def test_symmetric_cutoff_and_emission_convention():
    x = medium.line("wte2", roll=41.5)
    rows, a = medium.pairs(x, 6.0)
    np.testing.assert_array_equal(rows[::-1], x.hkl - rows)
    assert not np.any(np.all(rows == 0, axis=1))
    sample = rows[:: max(1, len(rows) // 10)]
    ca, ua = medium.vertices(x, sample, sample @ x.basis)
    cr, ci, ur, ui = emission_coupling_tables(x.crystal, sample, [x.energy], x.b_z, True)
    np.testing.assert_allclose(ca, (cr + 1j * ci).ravel(), rtol=2e-12, atol=1e-15)
    np.testing.assert_allclose(ua / M_E_EV, (ur + 1j * ui).ravel(), rtol=2e-12, atol=1e-16)
    assert np.max(np.linalg.norm(a, axis=1)) <= 6.0


def test_nondispersive_vertices_even_for_edge_prone_elements():
    x = medium.line("mos2")
    # No residual anomalous factors on the direct g leg in this comparison.
    base, _, real, loss = medium.direct(x, dispersive=False)
    chi, _ = medium.vertices(x, x.hkl[None], x.g[None], dispersive=False)
    _, fg, _, _ = medium.direct(x)
    bare = chi_0(x.crystal, x.energy, False)
    np.testing.assert_allclose(real, -bare * chi[0] * x.project(fg), rtol=1e-13)
    np.testing.assert_array_equal(loss, 0.0)
    assert np.linalg.norm(base) > 0.0


def test_hbn_convergence_and_orientation_dependence():
    x = medium.line(roll=41.5)
    coarse = medium.evaluate(x, radius=32.0, order=12)
    fine = medium.evaluate(x, screen_first=True)
    # Below 0.01 ppm in every term on the measured cutoff ladder.
    np.testing.assert_allclose(coarse.lattice, fine.lattice, rtol=0, atol=0.01)
    assert fine.cutoff == 40.0
    assert fine.dressed == pytest.approx(fine.smooth + fine.lattice[-1])
    assert fine.dressed > 0 > medium.evaluate(medium.line(roll=23.0)).dressed
    assert medium.evaluate(x, dispersive=False).mean[1] == 0.0


@pytest.mark.parametrize("angle,reference", [(119, -7051.77486089), (165, -8183.61083303)])
def test_hbn_single_site_against_gaussian_angular_integral(angle, reference):
    """Independent #2185 verification. Expand the atomic fits into Gaussians,
    do the angular integrals with modified spherical Bessel functions and
    integrate the radial Cauchy principal value adaptively. See the ledger.
    """
    x = medium.line(roll=50.25, angle=angle)
    base, fg, _, _ = medium.direct(x)
    site = medium.self_field(x, fg, 40.0, 16)
    # Allow 0.001 ppm for tabulation and quadrature differences, well below
    # the 0.01 ppm cutoff resolution of the orientation comparison.
    assert medium.ppm(base, site) == pytest.approx(reference, abs=0.001)


def test_mean_limit_and_joint_weak_coupling(monkeypatch):
    """The homogeneous limit is separate from the joint weak-field limit."""
    x = medium.line(roll=50.25)
    base, _, _, _ = medium.direct(x)
    ref = medium.evaluate(x, radius=24.0, order=8)
    monkeypatch.setattr(medium, "chi_0", lambda *_: 0j)
    no_mean, _, real, loss = medium.direct(x)
    np.testing.assert_array_equal(no_mean, base)
    np.testing.assert_array_equal([real, loss], 0.0)

    # Scale the dielectric and the static potential together at fixed kinematics.
    # The relative interference then has one power left of the common scale.
    factor = 1.0e-3
    monkeypatch.setattr(medium, "chi_0", lambda *args: factor * chi_0(*args))
    monkeypatch.setattr(medium, "R_E_ANG", factor * medium.R_E_ANG)
    monkeypatch.setattr(medium, "E2_EV_ANG", factor * medium.E2_EV_ANG)
    weak = medium.evaluate(x, radius=24.0, order=8)
    np.testing.assert_allclose(medium.direct(x)[0], factor * base, rtol=1.0e-13)
    np.testing.assert_allclose(weak.mean, factor * ref.mean, rtol=1.0e-13)
    np.testing.assert_allclose(weak.lattice, factor * ref.lattice, rtol=1.0e-11)


def test_standard_strong_mixing_stops_at_the_partial_norm():
    x = medium.line("nbte2", 1, 60.0, 90.0, 45.0, 135.0)
    result = medium.evaluate(x, radius=56.0, order=20, screen_first=True)
    assert result.cutoff == 9.0
    assert result.mix[0] > 1.0
    assert np.isfinite(result.mean).all()
    assert result.smooth is None and result.dressed is None
