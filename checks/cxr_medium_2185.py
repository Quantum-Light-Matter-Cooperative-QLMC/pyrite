"""Conditional nonresonant PXR/CBS amplitudes for #2185 (CPU, FP64).

Run with pixi run --locked python -m checks.cxr_medium_2185.
Compute one central ray per line, without trajectories or finite-slab weights.
See docs/validation/radiation-physics/cxr-nonresonant-multiwave.md for the
derivation and the limits of the two optical models. No scorer defaults change.

Validation: cxr-nonresonant-multiwave
"""

import argparse
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from pyrite.campaign.geometry import crystal_params
from pyrite.materials import CATALOG
from pyrite.materials.atomic import Z_TABLE, cromer_mann_f0, henke_dispersion
from pyrite.materials.crystal import (
    CRYSTALS,
    E2_EV_ANG,
    HBARC_EV_ANG,
    HC_EV_ANG,
    M_E_EV,
    R_E_ANG,
    _orientation_R,
    _reciprocal_basis,
    chi_0,
)
from pyrite.materials.recoil import recoil_resonance_eV
from pyrite.montecarlo.geometry import tilted_geometry

# A first-order side component with norm 0.2 already has 4% squared weight.
# This screen can reject a line, never certify the Born series or a ppm error.
MAX_MIXING = 0.2
MAX_TRANSFER = 24 * np.pi  # Waasmaier--Kirfel s <= 6 inverse Angstrom
ROUND_OFF = 64 * np.finfo(float).eps


def dot(a, b):
    return np.sum(a * b, axis=-1)


@dataclass(frozen=True)
class Line:
    """One reflection in the sample frame. Wavevectors in inverse Angstrom,
    photon energy in eV, electron momenta times c in eV, B in Angstrom^2.
    """

    crystal: str
    hkl: np.ndarray
    basis: np.ndarray
    energy: float
    n: np.ndarray
    g: np.ndarray
    k: np.ndarray
    pi: np.ndarray
    pf: np.ndarray
    b_perp: float
    b_z: float

    @property
    def omega(self):
        return self.energy / HBARC_EV_ANG

    @property
    def volume(self):
        return CRYSTALS[self.crystal]["V_cell"]

    @property
    def scale(self):
        """Vacuum wavelength factor of Feranchuk et al. (2000) Eq. (3).
        For a fixed cell it falls as the inverse photon energy squared.

        Validation: cxr-nonresonant-multiwave
        """
        return -R_E_ANG * (HC_EV_ANG / self.energy) ** 2 / (np.pi * self.volume)

    def dw(self, q):
        """Independent Gaussian displacements, as in Feranchuk et al. (2000)
        Eq. (3), with axial B. D(0) = 1. Transverse B is a scenario for h-BN.

        Validation: cxr-nonresonant-multiwave
        """
        exponent = self.b_perp * dot(q[..., :2], q[..., :2]) + self.b_z * q[..., 2] ** 2
        return np.exp(-exponent / (4 * np.pi) ** 2)

    def project(self, x):
        return x - (x @ self.n)[..., None] * self.n


def line(
    crystal="hbn", ell=2, kev=20.0, angle=119.0, tilt=17.0, azimuth=130.0, roll=0.0, b_perp=None
):
    """Vacuum recoil root for (00l) at the given angles in degrees.

    Shi et al. (2024) Eq. (6), transfer -g. The regular missing quadratic
    coefficient uses the zero-contrast kinematics. At zero recoil the root
    is v.g/(1-v.n). The experiment uses only (001)-normal static lattices.

    Validation: cxr-nonresonant-multiwave
    """
    spec = CATALOG.crystal(crystal)
    if not spec.surface_hkl or any(spec.surface_hkl[:2]) or CRYSTALS[crystal].get("bonding_dF"):
        raise ValueError("requires a (00l) surface and independent-atom factors")
    lattice = CRYSTALS[crystal]["lattice"]
    rotation = _orientation_R(lattice, None, np.deg2rad(roll), surface_hkl=spec.surface_hkl)
    basis = _reciprocal_basis(lattice) @ rotation.T
    hkl = np.array([0, 0, ell])
    g = hkl @ basis
    beam, n = tilted_geometry(*np.deg2rad([angle, tilt, azimuth]))
    kinetic = kev * 1000
    energy = float(recoil_resonance_eV(kinetic, beam, g, n))
    k = energy / HBARC_EV_ANG * n
    pi = np.sqrt(kinetic * (kinetic + 2 * M_E_EV)) * beam
    pf = pi - HBARC_EV_ANG * (g + k)
    bz = spec.B_ang2
    return Line(crystal, hkl, basis, energy, n, g, k, pi, pf, bz if b_perp is None else b_perp, bz)


def energy(p):
    """Free electron energy in eV (Shi et al. 2024 Eq. 6). At rest it is mc^2.

    Validation: cxr-nonresonant-multiwave
    """
    return np.sqrt(M_E_EV**2 + dot(p, p))


def current(p, r):
    """Spinless current of `cbs-amplitude` (Shi et al. 2024 SI S12-S15
    with convective vertices). At p=r it is the velocity in units of c.

    Validation: cxr-nonresonant-multiwave
    """
    return (p + r) / (energy(p) + energy(r))[..., None]


class Resonance(ValueError):
    """The whole line requires degenerate perturbation theory."""


def gap(p, step):
    """Rationalized E(p)-E(p+step) in eV, either electron leg.

    Free intermediate states as in Shi et al. (2024) SI S12-S15. Reduces to
    -v.step at small recoil, retaining -step^2 in the numerator at v.step=0.

    Validation: cxr-nonresonant-multiwave
    """
    d = -dot(2 * p + step, step) / (energy(p) + energy(p + step))
    if np.any(np.abs(d) <= ROUND_OFF * energy(p)):
        raise Resonance("electron diffraction pole")
    return d


def detuning(p, omega):
    """Transverse Maxwell eigenvalue in vacuum. Zero on the photon shell.

    Validation: cxr-nonresonant-multiwave
    """
    den = dot(p, p) - omega**2
    if np.any(np.abs(den) <= ROUND_OFF * omega**2):
        raise Resonance("photon diffraction pole")
    return den


def field(p, omega, j):
    """Vacuum -omega^2 M^-1 j, M=(p^2-omega^2)I-pp^T.

    Fourier Maxwell equation for an off-shell mode, retaining the longitudinal
    projector (eigenvalue +1). See `xray-in-medium-resonance`, #2185.

    Validation: cxr-nonresonant-multiwave
    """
    return (p * dot(p, j)[..., None] - omega**2 * j) / detuning(p, omega)[..., None]


def direct(x, dispersive=True):
    """Leading PXR + CBS, unprojected virtual field and two mean increments.

    Feranchuk et al. (2000) Eqs. (13)-(15), recoil currents of `cbs-amplitude`
    and Maxwell M(eps) from `xray-in-medium-resonance`. Real kinematics already
    include Re chi_0 in k^2. The two increments vanish at chi_0 = 0.

    Validation: cxr-nonresonant-multiwave
    """
    # Use the same dispersion switch on every vertex, including edge-prone atoms.
    chi_g, u_g = vertices(x, x.hkl[None], x.g[None], dispersive)
    chi, u = chi_g[0], u_g[0]
    q = x.k + x.g
    fg = field(q, x.omega, current(x.pi, x.pf))
    d = HBARC_EV_ANG * x.g
    pxr = chi * fg
    cbs = u * (current(x.pi - d, x.pf) / gap(x.pi, -d) + current(x.pi, x.pf + d) / gap(x.pf, d))
    mean = complex(chi_0(x.crystal, x.energy, dispersive)).conjugate()
    real = -mean.real * pxr
    loss = -1j * mean.imag * field(q, x.omega, pxr)
    return x.project(pxr + cbs), fg, x.project(real), x.project(loss)


def pairs(x, radius):
    """Ordered a+b=g, excluding 0 and g, with a symmetric spherical cutoff."""
    if not 0 < radius <= MAX_TRANSFER:
        raise ValueError("reciprocal cutoff outside f0 domain")
    lim = np.ceil(radius * np.linalg.norm(np.linalg.inv(x.basis), axis=0)).astype(int)
    rows = np.mgrid[tuple(slice(-n, n + 1) for n in lim)].reshape(3, -1).T
    a = rows @ x.basis
    b = (x.hkl - rows) @ x.basis
    take = np.maximum(dot(a, a), dot(b, b)) <= radius**2
    take &= (rows != 0).any(axis=1) & (rows != x.hkl).any(axis=1)
    return rows[take], a[take]


def sites(x, rows, dispersive):
    """Emission phase +h.R and f'-i f'' of `emission_coupling_tables`.
    For real scattering factors the two Friedel mates are conjugates.

    Validation: cxr-nonresonant-multiwave
    """
    basis = CRYSTALS[x.crystal]["basis"]
    for el in dict.fromkeys(el for el, _ in basis):
        phase = sum(np.exp(2j * np.pi * (rows @ r)) for z, r in basis if z == el)
        fp, fpp = henke_dispersion(el, x.energy) if dispersive else (0.0, 0.0)
        if not (np.isfinite(fp) and np.isfinite(fpp)):
            raise ValueError(f"{el} outside dispersion table at {x.energy:g} eV")
        yield el, phase, fp - 1j * fpp


def vertices(x, rows, a, dispersive=True):
    """Independent-atom optical chi and static +U in eV for nonzero transfers.

    Feranchuk et al. (2000) Eq. (3) and Poisson (`cbs-amplitude`). No bonding
    correction for the chosen catalog subset. Neutral point atoms with
    f0=Z give U=0, irrespective of anomalous dispersion.

    Validation: cxr-nonresonant-multiwave
    """
    g = np.linalg.norm(a, axis=1)
    optical = np.zeros(len(g), complex)
    electrostatic = np.zeros_like(optical)
    for el, phase, anomalous in sites(x, rows, dispersive):
        f0 = cromer_mann_f0(el, g)
        optical += phase * (f0 + anomalous)
        electrostatic += phase * (Z_TABLE[el] - f0)
    dw = x.dw(a)
    return x.scale * dw * optical, 4 * np.pi * E2_EV_ANG / x.volume * dw * electrostatic / g**2


def mixing(x, a, ca, ua):
    """First side-wave norms from the two electron resolvents (Shi et al.,
    2024 SI S12-S15) and Maxwell spectral norm max(1, omega^2/|detuning|).
    All vanish at zero coupling. No individual pole is cut out.

    Validation: cxr-nonresonant-multiwave
    """
    step = HBARC_EV_ANG * a
    photon = ca * np.maximum(1.0, x.omega**2 / abs(detuning(x.k + a, x.omega)))
    return np.linalg.norm([ua / gap(x.pi, -step), ua / gap(x.pf, step), photon], axis=1)


def amplitudes(x, a, ca, cb, ua, ub, fg):
    """Ordered chi-chi, chi-U and U-U vector amplitudes, before projection.

    Second iteration of Fourier Maxwell and the two stationary electron
    legs of Shi et al. (2024) SI S12-S15 with convective currents. a+b=g,
    both nonzero, away from poles. Electron potential -U, static lattice,
    smooth local scalar susceptibility. At U=0 only the optical path remains.

    Validation: cxr-nonresonant-multiwave
    """
    p = x.k + a
    da = HBARC_EV_ANG * a
    db = HBARC_EV_ANG * (x.g - a)
    dg = HBARC_EV_ANG * x.g
    dia = gap(x.pi, -da)
    dib = gap(x.pi, -db)
    dfb = gap(x.pf, db)
    dig = gap(x.pi, -dg)
    dfg = gap(x.pf, dg)
    optical = -(ca * cb)[:, None] * field(p, x.omega, fg)
    source = current(x.pi - db, x.pf) / dib[:, None] + current(x.pi, x.pf + db) / dfb[:, None]
    mixed = -(ca * ub)[:, None] * field(p, x.omega, source)
    static = -(ua * ub)[:, None] * (
        current(x.pi - dg, x.pf) / (dig * dia)[:, None]
        + current(x.pi - da, x.pf + db) / (dia * dfb)[:, None]
        + current(x.pi, x.pf + dg) / (dfg * dfb)[:, None]
    )
    return np.array([v.sum(axis=0) for v in (optical, mixed, static)])


def continuum(omega, fg, radius, order, weight):
    """Integral of weight(p) F(p) fg over the ball, F=-omega^2 M^-1.

    Outgoing Maxwell resolvent, denominator p^2-omega^2-i0 in the emission
    convention. Integrate its principal value after subtracting the pole
    numerator. The imaginary residue vanishes if that numerator is zero.

    Validation: cxr-nonresonant-multiwave
    """
    if not 0 < omega < radius:
        raise ValueError("radial cutoff must enclose photon pole")
    z, wz = np.polynomial.legendre.leggauss(order)
    phi = np.pi * np.arange(2 * order) / order
    mu, phi = np.meshgrid(z, phi, indexing="ij")
    sine = np.sqrt(1 - mu**2)
    directions = np.stack([sine * np.cos(phi), sine * np.sin(phi), mu], axis=-1).reshape(-1, 3)
    dw = np.repeat(wz, 2 * order) * np.pi / order
    nodes, wr = np.polynomial.legendre.leggauss(4 * order)
    r = radius * (1 + nodes) / 2
    # The subtracted integrand is regular. Shift the quadrature if a node
    # coincides with the pole or would lose half the available digits.
    if np.min(np.abs(r - omega)) <= np.sqrt(np.finfo(float).eps) * omega:
        nodes, wr = np.polynomial.legendre.leggauss(4 * order + 1)
        r = radius * (1 + nodes) / 2
    radii = np.append(r, omega)
    p = radii[:, None, None] * directions
    numerator = p * dot(p, fg)[..., None] - omega**2 * fg
    y = np.sum((dw * weight(p))[..., None] * numerator, axis=1) * radii[:, None] ** 2
    smooth = (y[:-1] - y[-1]) / (r**2 - omega**2)[:, None]
    pv = radius / 2 * np.sum(wr[:, None] * smooth, axis=0)
    pole = y[-1] * (np.log((radius - omega) / (radius + omega)) + 1j * np.pi) / (2 * omega)
    return pv + pole


def self_field(x, fg, radius, order, dispersive=True):
    """Add back the single-site part of the negative optical iteration.

    Mishchenko et al. (2016) Eqs. (143),(148), assuming *dressed* sites and
    independent displacements. Remove the same physical site from the product
    of means, keeping copies in other cells. Zero for vanishing site response.

    Validation: cxr-nonresonant-multiwave
    """
    if radius + np.linalg.norm(x.k + x.g) > MAX_TRANSFER:
        raise ValueError("continuum exceeds f0 domain")

    def weight(p):
        a, b = p - x.k, x.k + x.g - p
        ma, mb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
        total = np.zeros(ma.shape, complex)
        for el, phase, anomalous in sites(x, x.hkl, dispersive):
            total += (
                phase * (cromer_mann_f0(el, ma) + anomalous) * (cromer_mann_f0(el, mb) + anomalous)
            )
        return total * x.dw(a) * x.dw(b)

    return x.scale**2 * x.volume / (2 * np.pi) ** 3 * continuum(x.omega, fg, radius, order, weight)


def ppm(base, change):
    """Linear interference in parts per million of the leading line.

    Expand the polarization sum of Feranchuk et al. (2000) Eqs. (13)-(15).
    Base is transverse and nonzero. A quadrature-phase rescaling gives zero.

    Validation: cxr-nonresonant-multiwave
    """
    norm2 = np.vdot(base, base).real
    if not np.isfinite(norm2) or norm2 <= 0:
        raise ValueError("requires a nonzero leading line")
    return 2e6 * np.real(change @ base.conj()) / norm2


@dataclass(frozen=True)
class Result:
    """Mean terms and optional quadratic lattice terms in intensity ppm."""

    cutoff: float
    count: int
    mix: np.ndarray
    mean: np.ndarray
    lattice: np.ndarray | None

    @property
    def smooth(self):
        return None if self.lattice is None else self.mean.sum() + self.lattice[:3].sum()

    @property
    def dressed(self):
        return None if self.lattice is None else self.mean.sum() + self.lattice.sum()


def evaluate(x, radius=40.0, order=16, dispersive=True, *, screen_first=False):
    """Compare two scalar optical models. Withhold all lattice terms if any
    first side-wave norm is large. Nested partial norms are lower bounds.
    The regular expansion of the Maxwell and electron systems in `amplitudes`
    reduces to the direct line under joint weak coupling.

    Validation: cxr-nonresonant-multiwave
    """
    base, fg, real, loss = direct(x, dispersive)
    mean = ppm(base, np.array([real, loss]))
    cutoffs = (9.0, radius) if screen_first and radius > 9 else (radius,)
    for cutoff in cutoffs:
        rows, a = pairs(x, cutoff)
        ca, ua = vertices(x, rows, a, dispersive)
        try:
            mix = mixing(x, a, ca, ua)
        except Resonance:
            return Result(cutoff, len(a), np.full(3, np.inf), mean, None)
        if max(mix) > MAX_MIXING:
            return Result(cutoff, len(a), mix, mean, None)

    # Rows are lexicographic and the cutoff is symmetric. Reversal gives b=g-a.
    paths = amplitudes(x, a, ca, ca[::-1], ua, ua[::-1], fg)
    single = self_field(x, fg, radius, order, dispersive)
    return Result(cutoff, len(a), mix, mean, ppm(base, np.vstack([paths, single])))


def roll_screen():
    """Electron mixing for h-BN (002) on a quarter-degree grid over 60 degrees.

    Counter-rotating both momenta preserves the free lengths and evaluates
    the gaps of `mixing` at each crystal roll. Zero roll leaves them unchanged.

    Validation: cxr-nonresonant-multiwave
    """
    x = line()
    rows, a = pairs(x, 32.0)
    _, u = vertices(x, rows, a)
    # Hold the lattice fixed and counter-rotate each electron momentum.
    rolls = np.deg2rad(np.arange(0.0, 60.0, 0.25))
    c, s = np.cos(rolls), np.sin(rolls)
    norms = []
    for p, sign in ((x.pi, -1), (x.pf, 1), (line(angle=165).pf, 1)):
        step = sign * HBARC_EV_ANG * a
        px, py, pz = p
        momenta = np.column_stack([px * c + py * s, py * c - px * s, np.full_like(c, pz)])
        values = []
        for p_rot in momenta:
            try:
                values.append(np.linalg.norm(u / gap(p_rot, step)))
            except Resonance:
                values.append(np.inf)
        norms.append(values)
    return np.max(norms, axis=0)


def report(label, x, **kwargs):
    result = evaluate(x, **kwargs)
    print(
        label,
        f"{x.energy:.4f}",
        f"{result.cutoff:g}",
        result.count,
        *(f"{v:.6f}" for v in [*result.mix, *result.mean]),
        end=" ",
    )
    if result.lattice is None:
        print("- - - - withheld withheld")
    else:
        print(*(f"{v:.6f}" for v in [*result.lattice, result.smooth, result.dressed]))


def hbn():
    print("ell angle roll B_perp dispersion order", COLUMNS)
    bz = CATALOG.crystal("hbn").B_ang2
    for angle in (119, 165):
        for ell in (2, 4, 6, 8):
            x = line(ell=ell, angle=angle, roll=50.25)
            for radius, order in ((24, 8), (32, 12), (40, 16), (48, 20)):
                report(f"{ell} {angle} 50.25 {bz} yes {order}", x, radius=radius, order=order)
        for roll in (0, 23, 41.5):
            report(f"2 {angle} {roll} {bz} yes 16", line(angle=angle, roll=roll))
        report(f"2 {angle} 50.25 {bz} no 16", line(angle=angle, roll=50.25), dispersive=False)
        for bp in (bz / 2, bz / 4):
            for radius, order in ((56, 20), (64, 24)):
                report(
                    f"2 {angle} 41.5 {bp} yes {order}",
                    line(angle=angle, roll=41.5, b_perp=bp),
                    radius=radius,
                    order=order,
                )
    m = roll_screen()
    print("002 rolls, minimum joint electron norm", m.min(), "of", len(m))
    print("counts <=0.1, <=0.2, >=1", (m <= 0.1).sum(), (m <= MAX_MIXING).sum(), (m >= 1).sum())


def standard():
    """One (00l) central ray for each standard material and beam energy."""
    angle = CATALOG.profile_detector("standard")["observation_angle_deg"]
    print("material keV ell", COLUMNS)
    for name in CATALOG.profile_materials("standard"):
        params = crystal_params(name)
        ell = min(i for h, k, i in params["hkl_list"] if h == k == 0 and i > 0)
        for kev in CATALOG.material(name).scan.energy_keV:
            x = line(params["crystal"], ell, kev, angle, 45.0, 135.0)
            report(f"{name} {kev:g} {ell}", x, radius=56.0, order=20, screen_first=True)


def timing():
    """Warm each arm once, then alternate the order of the two-line workloads."""
    rays = [line(angle=angle, roll=50.25) for angle in (119, 165)]
    arms = (direct, evaluate)
    for rep in range(6):
        for arm in reversed(arms) if rep % 2 else arms:
            start = perf_counter()
            for x in rays:
                arm(x)
            elapsed = perf_counter() - start
            if rep:
                print(rep, arm.__name__, f"{1000 * elapsed:.4f}", "ms")


COLUMNS = (
    "photon_eV cutoff pairs mix_i mix_f mix_ph real_ppm loss_ppm "
    "chi_chi_ppm chi_U_ppm UU_ppm site_ppm smooth_ppm dressed_ppm"
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--standard", action="store_true", help="one ray per standard material and energy"
    )
    mode.add_argument(
        "--timing", action="store_true", help="compare two h-BN rays before and after summation"
    )
    args = parser.parse_args()
    if args.standard:
        standard()
    elif args.timing:
        timing()
    else:
        hbn()
