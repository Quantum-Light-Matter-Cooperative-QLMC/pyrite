"""Lindblad scattering kernels for planar channeling (cr-lindblad-jump-operators)."""

from dataclasses import replace

import numpy as np
import pytest
import xraydb
from scipy import integrate

from pyrite.materials.atomic import Z_TABLE
from pyrite.materials.channeling import ChannelingDataError, planar_profile, potential
from pyrite.materials.channeling.thermal import thermal_site
from pyrite.materials.crystal import (
    CRYSTALS,
    HBARC_EV_ANG,
    M_E_EV,
    R_E_ANG,
    _direct_lattice_vectors,
)
from pyrite.montecarlo.channeling import (
    decoherence_rate,
    electronic_channels,
    electronic_kernel,
    longitudinal_kinematics,
    tds_kernel,
)
from pyrite.montecarlo.channeling import operators as op
from pyrite.montecarlo.channeling.flux_weights import _element_densities
from pyrite.montecarlo.channeling.operators import (
    _kinematics,
    _site_densities,
    _tds_diagonal,
    _transverse_covariances,
)
from pyrite.montecarlo.transport.shell_gos import (
    shell_gos_moments,
    windowed_shell_gos_moments,
)
from pyrite.montecarlo.transport.shell_rates import catalog_shell_oscillators

ENERGY_EV = 17e6
BOHR_ANG = 0.529177210544
SMALL = {"n_cells": 4, "max_order": 8}


@pytest.fixture(scope="module")
def si110():
    return planar_profile("silicon", (1, 1, 0), 293.15)


@pytest.fixture(scope="module")
def tds(si110):
    return tds_kernel(si110, ENERGY_EV, **SMALL)


@pytest.fixture(scope="module")
def electronic(si110):
    return electronic_kernel(si110, ENERGY_EV, **SMALL)


def _electron_factor(element, s):
    """Relativistic Mott--Bethe ``f^e(s)`` [angstrom] with ``f0`` normalized to ``Z`` at ``s = 0``.

    Independent of the kernel code: International Tables Vol. C §4.3,
    ``f^e = gamma (Z - f_x(s)) / (8 pi^2 a0 s^2)``, with ``f_x`` beyond the
    Waasmaier--Kirfel range ``s > 6`` decaying as ``s^-4``.
    """
    gamma, _ = longitudinal_kinematics(ENERGY_EV)
    z = Z_TABLE[element]
    s = np.maximum(np.asarray(s, dtype=float), 0.02 / (4 * np.pi))
    fx = xraydb.f0(element, np.minimum(s, 6.0).ravel()).reshape(s.shape)
    fx = fx * z / xraydb.f0(element, [0.0])[0]
    fx = np.where(s > 6.0, fx * (6.0 / s) ** 4, fx)
    return gamma * (z - fx) / (8 * np.pi**2 * BOHR_ANG * s**2)


def _wavelength_ang():
    pc = np.sqrt(ENERGY_EV * (ENERGY_EV + 2 * M_E_EV))
    return 2 * np.pi * HBARC_EV_ANG / pc


# ---- anchors: absorptive potential ------------------------------------------


def test_mean_tds_rate_is_pennycook_jesson_cross_section(si110, tds):
    # Pennycook & Jesson (1991); Mendis, Acta Cryst. A80, 178 (2024), Eqs. 8-9:
    # dsigma/dOmega = |f^e|^2 (1 - exp(-2 B s^2)), 1/lambda = N sigma.
    # Small-angle-exact solid angle: dOmega = 8 pi lambda^2 s ds.
    b = si110.b_factors_ang2["Si"]
    lam = _wavelength_ang()

    def integrand(log_s):
        s = np.exp(log_s)
        return s * s * _electron_factor("Si", s) ** 2 * -np.expm1(-2 * b * s * s)

    sigma = 8 * np.pi * lam**2 * integrate.quad(integrand, np.log(1e-5), np.log(1e3), limit=400)[0]
    density = len(CRYSTALS["silicon"]["basis"]) / CRYSTALS["silicon"]["V_cell"]
    assert tds.diagonal_coefficients[0].real == pytest.approx(density * sigma, rel=2e-3)


@pytest.mark.parametrize("harmonic", [1, 2, 3])
def test_tds_absorptive_harmonics_are_hall_hirsch(si110, tds, harmonic):
    # Hall & Hirsch (1965); Bird & King (1990): the absorptive Fourier
    # coefficient is n_G 4 lambda^2 int d^2s f^e(|s + s_G/2|) f^e(|s - s_G/2|)
    # [exp(-B s_G^2) - exp(-2 B s^2 - B s_G^2 / 2)], with s = q / 4 pi.
    b = si110.b_factors_ang2["Si"]
    s_g = harmonic * si110.g_inv_ang / (4 * np.pi)
    lam = _wavelength_ang()

    def radial(log_s):
        s = np.exp(log_s)

        def angular(phi):
            cross = s * s_g * np.cos(phi)
            base = s * s + 0.25 * s_g * s_g
            ket = _electron_factor("Si", np.sqrt(base + cross))
            bra = _electron_factor("Si", np.sqrt(np.maximum(base - cross, 0.0)))
            return ket * bra

        ring = integrate.quad(angular, 0.0, np.pi, limit=100, epsrel=1e-6)[0] * 2
        bracket = np.exp(-b * s_g * s_g) - np.exp(-2 * b * s * s - 0.5 * b * s_g * s_g)
        return s * s * ring * bracket

    breaks = np.log([0.5 * s_g, s_g, 2 * s_g])
    edges = np.concatenate([[np.log(1e-4)], breaks, [np.log(1e3)]])
    value = sum(
        integrate.quad(radial, lo, hi, limit=100, epsrel=1e-6)[0]
        for lo, hi in zip(edges, edges[1:], strict=False)
    )
    density = _site_densities(si110, harmonic)["Si"][2 * harmonic]
    expected = density * 4 * lam**2 * value
    assert tds.diagonal_coefficients[harmonic] == pytest.approx(expected, rel=2e-3, abs=1e-12)


def test_absorptive_potential_scales_as_inverse_velocity(si110):
    slow = tds_kernel(si110, 2e6, n_cells=2, max_order=2)
    fast = tds_kernel(si110, 50e6, n_cells=2, max_order=2)
    x = np.linspace(0.0, si110.period_ang, 7)
    _, beta_slow = longitudinal_kinematics(2e6)
    _, beta_fast = longitudinal_kinematics(50e6)
    ratio = slow.absorptive_potential_eV(x) / fast.absorptive_potential_eV(x)
    np.testing.assert_allclose(ratio, beta_fast / beta_slow, rtol=1e-12)


def test_tds_absorption_peaks_on_planes(si110, tds):
    x = np.linspace(0.0, si110.period_ang, 64, endpoint=False)
    w = tds.absorptive_potential_eV(x)
    assert np.all(w > 0.0)
    assert np.argmax(w) == 0  # wells, and atoms, sit at x = 0
    assert w[0] / w[32] > 100.0


# ---- kernel structure --------------------------------------------------------


def test_site_densities_reproduce_profile_nuclear_density(si110):
    sites = _site_densities(si110, 6)
    smeared = sum(
        density[6:]
        * np.exp(-si110.b_factors_ang2[el] * (np.arange(7) * si110.g_inv_ang / (4 * np.pi)) ** 2)
        for el, density in sites.items()
    )
    np.testing.assert_allclose(smeared, si110.nuclear_density[:7], rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("name", ["tds", "electronic"])
def test_kernels_are_hermitian_and_positive_semidefinite(request, name):
    kernel = request.getfixturevalue(name).momentum_kernel
    np.testing.assert_allclose(kernel, np.conj(np.swapaxes(kernel, 1, 2)), atol=0.0)
    eigen = np.array([np.linalg.eigvalsh(block) for block in kernel])
    assert eigen.min() >= -1e-12 * eigen.max()


@pytest.mark.parametrize("name", ["tds", "electronic"])
def test_cell_kernel_is_position_space_form(request, name, si110):
    kernel = request.getfixturevalue(name)
    cells = kernel.cell_kernel(24)
    x = np.arange(24) * si110.period_ang / 24
    np.testing.assert_allclose(np.diagonal(cells[0]).real, kernel.kept_diagonal(x), rtol=1e-10)
    # C(x', x) = C(x, x')*: K[-j] = K[j]^dagger.
    mirrored = np.conj(np.swapaxes(cells[(-np.arange(kernel.n_cells)) % kernel.n_cells], 1, 2))
    np.testing.assert_allclose(cells, mirrored, atol=1e-12 * np.abs(cells).max())
    with pytest.raises(ValueError, match="n_grid"):
        kernel.cell_kernel(2 * kernel.max_order + 1)


def test_kept_band_converges_to_full_diagonal(si110, tds):
    x = np.linspace(0.0, si110.period_ang, 128, endpoint=False)
    coarse = tds.kept_diagonal(x).mean() / tds.diagonal(x).mean()
    wide = tds_kernel(si110, ENERGY_EV, n_cells=4, max_order=24)
    fine = wide.kept_diagonal(x).mean() / wide.diagonal(x).mean()
    assert coarse < fine <= 1.0
    assert fine > 0.99


def test_kernels_add(tds, electronic, si110):
    total = tds + electronic
    x = np.linspace(0.0, si110.period_ang, 5)
    np.testing.assert_allclose(total.diagonal(x), tds.diagonal(x) + electronic.diagonal(x))
    assert total.label == "tds+electronic"
    with pytest.raises(ValueError, match="share"):
        tds + tds_kernel(si110, ENERGY_EV, n_cells=2, max_order=8)


# ---- electronic channels -----------------------------------------------------


def test_electronic_channels_integrate_to_penelope_moments():
    oscillators = catalog_shell_oscillators("silicon")
    channels = electronic_channels(oscillators, ENERGY_EV)
    per_electron = 1e16 / oscillators.electrons_per_formula
    moments = shell_gos_moments(oscillators, ENERGY_EV)
    for k in range(len(oscillators.oscillators)):
        ridge = np.sqrt(
            channels.distant_qmax_inv_ang[k] ** 2 - channels.distant_qmin_inv_ang[k] ** 2
        )
        if ridge == 0.0:
            continue
        one = replace(
            channels,
            distant_ang2=np.where(
                np.arange(channels.distant_ang2.size) == k, channels.distant_ang2, 0.0
            ),
        )
        value = integrate.quad(
            lambda q, one=one: 2 * np.pi * q * one.distant(q),
            0.0,
            ridge,
            points=[channels.distant_qmin_inv_ang[k]],
            limit=200,
        )[0]
        assert value == pytest.approx(moments.distant_longitudinal[k, 0] * per_electron, rel=1e-6)
    # Close collisions mapped onto q_perp: (hbar c q)^2 = 2 mc^2 W (1 - W/E).
    w_top = 0.25 * ENERGY_EV
    q_top = float(channels.close_transfer(w_top))
    breaks = channels.close_transfer(channels.close_lower_eV)
    edges = np.unique(np.concatenate([[breaks.min()], breaks, [q_top]]))
    close = sum(
        integrate.quad(lambda q: 2 * np.pi * q * channels.close(q), lo, hi, limit=200)[0]
        for lo, hi in zip(edges, edges[1:], strict=False)
    )
    window = windowed_shell_gos_moments(oscillators, ENERGY_EV, 0.0, w_top)
    assert close == pytest.approx(window.close[:, 0].sum() * per_electron, rel=1e-6)


@pytest.mark.parametrize("shape", ["scalar", "matrix", "empty"])
def test_electronic_support_masks_preserve_shell_edges(shape):
    channels = electronic_channels(catalog_shell_oscillators("silicon"), ENERGY_EV)
    ridge = np.sqrt(channels.distant_qmax_inv_ang**2 - channels.distant_qmin_inv_ang**2)
    edges = np.concatenate(
        [
            ridge,
            channels.close_transfer(channels.close_lower_eV),
            [channels.close_transfer(ENERGY_EV / 2)],
        ]
    )
    q = np.concatenate(
        [np.geomspace(1e-4, 1e5, 30), edges, np.nextafter(edges, 0.0), np.nextafter(edges, np.inf)]
    )
    if shape == "scalar":
        q = np.asarray(0.2)
    elif shape == "matrix":
        q = np.stack([q, -q])
    else:
        q = np.empty((2, 0))
    # Original all-point formulas, including points just outside every
    # shell/kinematic boundary, must agree exactly with support filtering.
    q2 = q[..., None] ** 2 + channels.distant_qmin_inv_ang**2
    recoil = np.sqrt(HBARC_EV_ANG**2 * q2 + M_E_EV**2) - M_E_EV
    distant = channels.distant_ang2 / (np.pi * q2 * (1.0 + recoil / M_E_EV))
    distant = np.where(q2 <= channels.distant_qmax_inv_ang**2, distant, 0.0).sum(axis=-1)
    x = 2.0 * (HBARC_EV_ANG * q) ** 2 / (M_E_EV * ENERGY_EV)
    valid = x < 1.0
    root = np.sqrt(np.where(valid, 1.0 - x, 1.0))
    loss = (HBARC_EV_ANG * q) ** 2 / (M_E_EV * (1.0 + root))
    jacobian = HBARC_EV_ANG**2 / (2.0 * M_E_EV * root)
    close = np.where(valid, channels.close_loss(loss) * jacobian / np.pi, 0.0)
    np.testing.assert_array_equal(channels.distant(q), distant)
    np.testing.assert_array_equal(channels.close(q), close)


@pytest.mark.parametrize("total_energy", [1.87e6, 5.70e6])
def test_silicon_plasmon_angular_transfer_matches_bethe_disk(si110, monkeypatch, total_energy):
    # PENELOPE-2024 Eq. 3.104, p126: independent delta-oscillator oracle
    # with measured Si inputs f=4, W=16.7 eV. The q_min angle is not an
    # rms kick: the Bethe disk's logarithmic tail reaches q_perp ~2.09/A.
    energy = total_energy - M_E_EV
    beta = np.sqrt(1.0 - (M_E_EV / total_energy) ** 2)
    momentum = np.sqrt(energy * (energy + 2 * M_E_EV)) / HBARC_EV_ANG
    loss = 16.7
    outgoing = np.sqrt((energy - loss) * (energy - loss + 2 * M_E_EV)) / HBARC_EV_ANG
    qmin = (2 * loss * total_energy - loss**2) / (HBARC_EV_ANG**2 * (momentum + outgoing))
    ridge = np.sqrt(loss * (loss + 2 * M_E_EV) / HBARC_EV_ANG**2 - qmin**2)
    strength = 2 * np.pi * R_E_ANG**2 * M_E_EV / beta**2 * (4 / 14) / loss
    density = 14 * 8 / CRYSTALS["silicon"]["V_cell"]

    def radial(q):
        q2 = q**2 + qmin**2
        return 2 * density * strength * q / (q2 * np.sqrt(1 + (HBARC_EV_ANG / M_E_EV) ** 2 * q2))

    threshold = si110.g_inv_ang / 2
    rate = integrate.quad(radial, 0.0, ridge, points=[qmin], epsabs=1e-13)[0]
    moment = integrate.quad(
        lambda q: radial(q) * q**2 / (2 * momentum**2), 0.0, ridge, epsabs=1e-16
    )[0]
    high = integrate.quad(
        lambda q: radial(q) * (2 / np.pi) * np.arccos(threshold / q),
        threshold,
        ridge,
        epsabs=1e-13,
    )[0]

    def valence_only(oscillators, kinetic):
        channels = electronic_channels(oscillators, kinetic)
        return replace(
            channels,
            distant_ang2=np.where(
                np.arange(channels.distant_ang2.size) == 0, channels.distant_ang2, 0
            ),
            close_ang2_eV=np.zeros_like(channels.close_ang2_eV),
        )

    monkeypatch.setattr(op, "electronic_channels", valence_only)
    flat = replace(si110, electron_density=np.array([density], dtype=complex))
    kernel = electronic_kernel(flat, energy, n_cells=128, max_order=2)
    weights = np.einsum("rii->ri", kernel.momentum_kernel).real
    transfer = (np.arange(128)[:, None] / 128 + kernel.orders[None, :]) * si110.g_inv_ang
    orders = np.floor(transfer / si110.g_inv_ang + 0.5).astype(int)
    # 0.2% covers Cartesian ridge quadrature plus finite-bin momentum
    # quantization, matching the existing independent kernel-oracle budget.
    assert weights.sum() == pytest.approx(rate, rel=2e-3)
    assert (weights * (transfer / momentum) ** 2).sum() == pytest.approx(moment, rel=2e-3)
    assert weights[np.abs(orders) >= 1].sum() == pytest.approx(high, rel=2e-3)


def test_uniform_density_gives_pure_momentum_diffusion(si110):
    flat = replace(si110, electron_density=si110.electron_density[:1].copy())
    kernel = electronic_kernel(flat, ENERGY_EV, **SMALL)
    off = kernel.momentum_kernel - np.einsum("rii->ri", kernel.momentum_kernel)[..., None] * np.eye(
        kernel.orders.size
    )
    assert np.abs(off).max() < 1e-12 * np.abs(kernel.momentum_kernel).max()


def test_diamond_catalog_oscillators_give_finite_electronic_kernel():
    # Egerton & Whelan (1974) valence plasmon enters the shell oscillators;
    # electronic decoherence is positive but below TDS (Gouanere energy).
    diamond = planar_profile("diamond", (1, 1, 0), 293.15)
    kernel = electronic_kernel(diamond, 80.23e6, **SMALL)
    assert np.isfinite(kernel.momentum_kernel).all()
    rate = decoherence_rate(diamond, 80.23e6, [1e-3, 2e-3])
    assert np.all(rate.electronic > 0.0)
    assert np.all(rate.electronic < rate.tds)


# ---- decoherence diagnostic --------------------------------------------------


def test_decoherence_rate_limits(si110, tds, electronic):
    rate = decoherence_rate(si110, ENERGY_EV, [0.0, 1e-3, 2e-3, 1e5])
    assert rate.total[0] == pytest.approx(0.0, abs=1e-15)
    # Soft limit: Gamma ~ Delta^2 ln(1/Delta); the Coulomb log comes from the
    # 1/q^4 Rutherford tails (point nucleus, close collisions).
    for part in (rate.tds, rate.electronic):
        assert 3.0 < part[2] / part[1] < 4.0
    # Far limit: every jump decoheres, so Gamma -> mean loss rate.
    assert rate.tds[-1] == pytest.approx(tds.diagonal_coefficients[0].real, rel=1e-3)
    assert rate.electronic[-1] == pytest.approx(electronic.diagonal_coefficients[0].real, rel=1e-4)
    np.testing.assert_allclose(rate.total, rate.tds + rate.electronic)


@pytest.mark.parametrize(
    ("delta", "reference"), [(1.92, 6.40792e-5), (3.0, 6.38278e-5), (5.0, 6.37912e-5)]
)
def test_tds_decoherence_rate_matches_converged_reference(si110, delta, reference):
    # Reference: fresh-context verifier's dense quadrature of the same Hankel
    # integral (docs/validation/channeling/cr-lindblad-jump-operators.md).
    assert decoherence_rate(si110, ENERGY_EV, [delta]).tds[0] == pytest.approx(reference, rel=2e-5)


def test_tds_decoherence_rate_matches_cell_kernel(si110):
    # Position-space route: Gamma(j d) = <C(x, x)> - <Re C(x, x + j d)>, with the
    # full mean loss and the kept-band cell kernel at offset j.
    kernel = tds_kernel(si110, ENERGY_EV, n_cells=8, max_order=24)
    cells = kernel.cell_kernel(80)
    for j in (1, 2):
        expected = kernel.diagonal_coefficients[0].real - np.diagonal(cells[j]).real.mean()
        got = decoherence_rate(si110, ENERGY_EV, [j * si110.period_ang]).tds[0]
        assert got == pytest.approx(expected, rel=1e-3)


# ---- anisotropic TDS (#535) -------------------------------------------------

MOS2_TILTED = ((1, 0, 1), (0, 1, 0))  # plane and beam with an S_xy cross term


@pytest.fixture(scope="module")
def mos2_tilted():
    return planar_profile("mos2", MOS2_TILTED[0], 295.0)


def _uniaxial_block(element, normal, y):
    # Independent of the profile: S_ij = u_b delta_ij + (u_c - u_b)(c.e_i)(c.e_j).
    u_b, u_c = {"Mo": (0.0048, 0.0077), "S": (0.0038, 0.0049)}[element]
    cx, cy = normal[2], y[2]  # catalog frame: c along z
    return (u_b + (u_c - u_b) * cx**2, (u_c - u_b) * cx * cy, u_b + (u_c - u_b) * cy**2)


def test_transverse_covariance_follows_plane_and_beam(mos2_tilted):
    basal = planar_profile("mos2", (0, 0, 1), 295.0)
    # Basal planes: x = c and the basal block is isotropic, so no beam is needed.
    got = _transverse_covariances(basal)
    assert got["Mo"] == pytest.approx((0.0077, 0.0, 0.0048), abs=1e-15)
    assert got["S"] == pytest.approx((0.0049, 0.0, 0.0038), abs=1e-15)
    prism = planar_profile("mos2", (1, 0, 0), 295.0)
    with pytest.raises(ChannelingDataError, match="beam_uvw"):
        _transverse_covariances(prism)
    with pytest.raises(ValueError, match="parallel"):
        _transverse_covariances(prism, (2, 1, 0))  # [210] is the (100) normal
    # Beam along c leaves the basal displacement transverse; a basal beam
    # exposes u_c along y.
    along_c = _transverse_covariances(prism, (0, 0, 1))["Mo"]
    assert along_c == pytest.approx((0.0048, 0.0, 0.0048), abs=1e-15)
    basal_beam = _transverse_covariances(prism, (1, 2, 0))["Mo"]
    assert basal_beam == pytest.approx((0.0048, 0.0, 0.0077), abs=1e-15)
    # Oblique plane: cross term, and S_xx is the profile's plane-normal B.
    normal = mos2_tilted.normal
    beam = _direct_lattice_vectors(CRYSTALS["mos2"]["lattice"])[1].copy()  # [010]
    beam -= normal * (beam @ normal)
    y = np.cross(normal, beam / np.linalg.norm(beam))
    got = _transverse_covariances(mos2_tilted, MOS2_TILTED[1])
    for element in ("Mo", "S"):
        assert got[element] == pytest.approx(_uniaxial_block(element, normal, y), rel=1e-12)
        assert got[element][0] == pytest.approx(
            mos2_tilted.b_factors_ang2[element] / (8 * np.pi**2)
        )
        assert abs(got[element][1]) > 1e-4 * got[element][0]


def test_anisotropic_tds_kernel_is_positive_and_matches_decoherence(mos2_tilted):
    _plane, beam = MOS2_TILTED
    with pytest.raises(ChannelingDataError, match="beam_uvw"):
        tds_kernel(mos2_tilted, ENERGY_EV, **SMALL)
    kernel = tds_kernel(mos2_tilted, ENERGY_EV, n_cells=8, max_order=24, beam_uvw=beam)
    for block in kernel.momentum_kernel:
        np.testing.assert_allclose(block, block.conj().T, atol=1e-15)
        assert np.linalg.eigvalsh(block).min() > -1e-12 * np.abs(block).max()
    # Position-space route of the jump kernel (with the +-q_y average) against
    # the Bessel-series Gamma of decoherence_rate.
    cells = kernel.cell_kernel(80)
    for j in (1, 2):
        expected = kernel.diagonal_coefficients[0].real - np.diagonal(cells[j]).real.mean()
        got = decoherence_rate(mos2_tilted, ENERGY_EV, [j * mos2_tilted.period_ang], beam_uvw=beam)
        assert got.tds[0] == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize(
    ("delta", "reference"), [(0.3, 1.9416176e-4), (1.0, 2.1518548e-4), (5.0, 2.1392400e-4)]
)
def test_anisotropic_decoherence_rate_matches_polar_quadrature(mos2_tilted, delta, reference):
    # Reference: direct 2D polar quadrature of (1/(2 pi hbar v)^2) sum_s n_s
    # int d^2q v^2 (1 - e^{-q.S.q})(1 - cos(q_x Delta)) (2048 angles, 40-node
    # Gauss panels in |q|), no Bessel series; written for #535, not fresh context.
    got = decoherence_rate(mos2_tilted, ENERGY_EV, [delta], beam_uvw=MOS2_TILTED[1])
    assert got.tds[0] == pytest.approx(reference, rel=2e-5)


@pytest.mark.parametrize(
    ("delta", "reference"), [(0.1, 9.765012e-4), (1.0, 2.0144784e-3), (3.0735, 1.9825127e-3)]
)
def test_basal_decoherence_budget_matches_polar_quadrature(delta, reference):
    # quantum-decoherence-budget MoS2(001) cell at 30 keV (#1071): the phi = 0
    # Bessel-series branch (S = diag(u_c, u_b), no beam). Reference: direct 2D
    # polar quadrature of (1/(2 pi hbar v)^2) sum_s n_s int d^2q v^2
    # (1 - e^{-q.S.q})(1 - cos(q_x Delta)) with xraydb Mott--Bethe potentials
    # (4096 angles, 40-node Gauss panels on 240 log-q intervals, 1e-4..1e4 / A).
    basal = planar_profile("mos2", (0, 0, 1), 295.0)
    assert decoherence_rate(basal, 3.0e4, [delta]).tds[0] == pytest.approx(reference, rel=2e-5)


def test_anisotropic_mean_loss_depends_only_on_eigenvalues(mos2_tilted):
    # G = 0: C(x, x) averages v(|q|)^2 (1 - e^{-q.S.q}) over the plane, which is
    # invariant under rotating S; the G != 0 harmonics are not.
    hbar_v = _kinematics(ENERGY_EV)
    sites = _site_densities(mos2_tilted, 4)
    tilted = _transverse_covariances(mos2_tilted, MOS2_TILTED[1])
    rotated = {}
    for element, (sxx, sxy, syy) in tilted.items():
        low, high = np.linalg.eigvalsh([[sxx, sxy], [sxy, syy]])
        rotated[element] = (high, 0.0, low)
    a = _tds_diagonal(mos2_tilted, sites, tilted, hbar_v, 4)
    b = _tds_diagonal(mos2_tilted, sites, rotated, hbar_v, 4)
    assert a[0].real == pytest.approx(b[0].real, rel=1e-6)
    assert abs(a[1] / b[1] - 1.0) > 1e-3


def test_graphite_tds_uses_class_phases_and_covariances():
    profile = planar_profile("hopg", (1, 0, 1), 295.0)
    beam = (0, 1, 0)
    kernel = tds_kernel(profile, ENERGY_EV, beam_uvw=beam, n_cells=5, max_order=2)
    # Direct Hall–Hirsch polar integral, with 512 angles and separate 2b/2c
    # weights (see graphite validation write-up). The first harmonic has
    # contributions from 2c only. Allow for tabulation and quadrature error.
    assert kernel.diagonal_coefficients[:3] == pytest.approx(
        [4.490880341e-5, -1.736459931e-5j, 7.123924741e-6], rel=2e-4
    )
    # The 2c-only adjacent-order jump at residue 1, from an independent
    # sixteen-node quadrature over that transfer bin.
    assert kernel.momentum_kernel[1, kernel.max_order + 1, kernel.max_order] == pytest.approx(
        -6.611045480e-7j, rel=2e-4
    )
    assert np.linalg.eigvalsh(kernel.momentum_kernel).min() > -1e-15
    densities = _element_densities(profile, 4)
    assert densities.keys() == {"C"}
    np.testing.assert_allclose(densities["C"], profile.nuclear_density[:5], atol=1e-15)


def test_graphite_equal_class_limit_is_bitwise_element_path(monkeypatch):
    # Substitute the same reported mean for each class. The potential and
    # scattering must reduce to the element path, including summation order.
    site = thermal_site("hopg", "C", site_class="reflection_mean")
    monkeypatch.setattr(potential, "thermal_site", lambda *_args, **_kw: site)
    equal_classes = planar_profile("hopg", (1, 0, 1), 295.0)
    monkeypatch.setattr(
        potential, "planar_thermal_groups", lambda _crystal, basis: ("C",) * len(basis)
    )
    common = planar_profile("hopg", (1, 0, 1), 295.0)
    assert equal_classes.period_ang == common.period_ang
    assert equal_classes.b_factors_ang2 == common.b_factors_ang2
    for field in ("potential_eV", "nuclear_density", "electron_density"):
        np.testing.assert_array_equal(getattr(equal_classes, field), getattr(common, field))
    kwargs = {"beam_uvw": (0, 1, 0), **SMALL}
    resolved = tds_kernel(equal_classes, ENERGY_EV, **kwargs)
    reference = tds_kernel(common, ENERGY_EV, **kwargs)
    np.testing.assert_array_equal(resolved.momentum_kernel, reference.momentum_kernel)
    np.testing.assert_array_equal(resolved.diagonal_coefficients, reference.diagonal_coefficients)


def test_anisotropic_tds_recovers_isotropic_limit(si110):
    # A vanishing tilted anisotropy through the cross-term path converges to
    # the isotropic Si kernel at first order.
    a2 = si110.b_factors_ang2["Si"] / (8 * np.pi**2)
    c = np.array([1.0, 2.0, 0.5]) / np.linalg.norm([1.0, 2.0, 0.5])
    reference = tds_kernel(si110, ENERGY_EV, **SMALL)
    for eps in (1e-3, 1e-4):
        profile = replace(
            si110,
            thermal_projected=True,
            covariances_ang2={"Si": a2 * (np.eye(3) + eps * np.outer(c, c))},
        )
        kernel = tds_kernel(profile, ENERGY_EV, beam_uvw=(1, -1, 1), **SMALL)
        error = np.abs(kernel.momentum_kernel - reference.momentum_kernel).max()
        assert error < 2.0 * eps * np.abs(reference.momentum_kernel).max()
        assert kernel.diagonal_coefficients[:4] == pytest.approx(
            reference.diagonal_coefficients[:4], rel=2.0 * eps
        )
        rate = decoherence_rate(profile, ENERGY_EV, [0.5, 3.0], beam_uvw=(1, -1, 1))
        base = decoherence_rate(si110, ENERGY_EV, [0.5, 3.0])
        assert rate.tds == pytest.approx(base.tds, rel=2.0 * eps)
