"""Planar continuum potential and densities for electron channeling.

Averaging the crystal potential over a crystal plane keeps only the Fourier
components whose reciprocal vectors are normal to it. For a plane with
coprime Miller indices ``(hkl)`` and harmonics ``n (hkl)``, the electron's
potential energy is

``U(x) = sum_{n != 0} U_n exp(i n g x)``, with
``U_n = -(4 pi e^2 / (V g_n^2)) sum_j (Z_j - f_j(g_n)) exp(-i 2 pi n hkl . R_j)
exp(-B_j s_n^2)``,

where ``g_n = n |g_hkl|``, ``s_n = g_n / (4 pi)``, ``f_j`` is the X-ray form
factor and ``B_j`` the site Debye--Waller factor. The bracket is the
Mott--Bethe electron scattering factor, ``f^e = (Z - f) / (8 pi^2 a0 s^2)``,
written in the potential normalization (Andersen et al. 1983; the CBS
coupling of :func:`pyrite.materials.crystal.U_g`, with the opposite sign
because the electron charge is ``-e``). Wells therefore sit **on** the
atomic planes. ``U_0`` (the mean inner potential) is set to zero: it shifts all
transverse levels equally and enters only surface refraction.

Only the energy-independent form factor ``f0`` enters; the anomalous X-ray
terms describe photon absorption, not the electrostatic potential.

``x`` is the coordinate along the reciprocal plane normal, measured from the
unit-cell origin, in angstroms.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from math import gcd

import numpy as np

from ..atomic import Z_TABLE, cromer_mann_f0
from ..crystal import (
    CRYSTALS,
    E2_EV_ANG,
    _direct_lattice_vectors,
    bonding_charge_correction,
    reciprocal_g_vector,
)
from .thermal import (
    ChannelingDataError,
    ThermalGroup,
    UniaxialThermalSite,
    planar_thermal_groups,
    thermal_group_element,
    thermal_site,
)

# Waasmaier--Kirfel f0 fits are valid to s = sin(theta)/lambda = 6 / angstrom.
F0_S_MAX_INV_ANG = 6.0
_EXTINCTION_RTOL = 1e-9


@dataclass(frozen=True)
class PlanarProfile:
    """Fourier description of a planar continuum potential.

    Attributes
    ----------
    crystal
        Catalog crystal key, or a descriptive label for synthetic profiles.
    hkl
        Coprime Miller indices of the plane family.
    period_ang
        True period of the planar potential [angstrom]: the coprime plane
        spacing divided by the greatest common divisor of non-extinct harmonics.
    potential_eV
        Complex Fourier coefficients ``U_m`` [eV] of the electron potential
        energy for ``m = 0..M`` in units of ``2 pi / period_ang``. ``U_0 = 0``;
        ``U_{-m} = conj(U_m)``.
    nuclear_density
        Fourier coefficients of the thermally smeared nuclear number density
        [1/angstrom^3]; element 0 is the mean atom density.
    electron_density
        Fourier coefficients of the thermally smeared atomic electron density
        [electrons/angstrom^3]; element 0 is the mean electron density.
    temperature_K
        Crystal temperature [K] of the thermal smearing.
    b_factors_ang2
        Site Debye--Waller ``B`` at ``temperature_K``, keyed by element or
        ``(element, site_class)`` for distinct covariances. When
        ``thermal_projected`` is true it is ``8 pi^2 n.U.n`` along the plane
        normal ``n`` only, not an isotropic ``B``.
    thermal_projected
        True when any element's ``B`` is the plane-normal projection of an
        anisotropic displacement; transverse scattering then needs
        ``covariances_ang2`` and a beam direction.
    covariances_ang2
        Cartesian displacement covariance ``U`` [angstrom^2] by thermal group in the
        frame of the catalog direct-lattice vectors; ``None`` when every
        element is isotropic (``U = B / 8 pi^2 I``).
    normal
        Unit reciprocal plane normal ``g / |g|`` in that frame: the direction
        of ``x``.
    """

    crystal: str
    hkl: tuple[int, int, int]
    period_ang: float
    potential_eV: np.ndarray
    nuclear_density: np.ndarray
    electron_density: np.ndarray
    temperature_K: float
    b_factors_ang2: dict[ThermalGroup, float]
    thermal_projected: bool = False
    covariances_ang2: dict[ThermalGroup, np.ndarray] | None = None
    normal: np.ndarray | None = None

    @property
    def g_inv_ang(self) -> float:
        """Fundamental reciprocal period ``2 pi / period_ang`` [1/angstrom]."""
        return 2.0 * np.pi / self.period_ang

    def potential(self, x_ang):
        """Return the real electron potential energy ``U(x)`` [eV].

        Validation: cr-planar-continuum-potential
        """
        return _synthesize(self.potential_eV, self.g_inv_ang, x_ang)

    def nuclear(self, x_ang):
        """Return the nuclear number density ``n(x)`` [1/angstrom^3]."""
        return _synthesize(self.nuclear_density, self.g_inv_ang, x_ang)

    def electrons(self, x_ang):
        """Return the atomic electron density ``rho_e(x)`` [1/angstrom^3]."""
        return _synthesize(self.electron_density, self.g_inv_ang, x_ang)

    def extrema(self, n_grid: int = 2048) -> tuple[float, float]:
        """Return ``(min U, max U)`` [eV] over one period.

        The difference is the planar well depth; the maximum is the barrier
        that separates bound from free transverse states. Cached per profile
        and ``n_grid``: eigensolves call this once per Bloch ``k``.
        """
        cache = self.__dict__.setdefault("_extrema", {})
        if n_grid not in cache:
            x = np.linspace(0.0, self.period_ang, n_grid, endpoint=False)
            u = self.potential(x)
            cache[n_grid] = (float(u.min()), float(u.max()))
        return cache[n_grid]


def _synthesize(coefficients: np.ndarray, g: float, x_ang):
    x = np.asarray(x_ang, dtype=float)
    m = np.arange(1, coefficients.size)
    phase = np.exp(1j * g * np.multiply.outer(x, m))
    value = coefficients[0].real + 2.0 * (phase @ coefficients[1:]).real
    return value if np.ndim(x_ang) else float(value)


def _coprime(hkl) -> tuple[int, int, int]:
    if len(hkl) != 3 or any(int(v) != v for v in hkl):
        raise ValueError("hkl must be three integers")
    indices = tuple(int(v) for v in hkl)
    if indices == (0, 0, 0):
        raise ValueError("hkl must be nonzero")
    divisor = reduce(gcd, (abs(v) for v in indices))
    h, k, idx_l = (v // divisor for v in indices)
    return h, k, idx_l


def planar_profile(
    crystal: str,
    hkl,
    temperature_K: float = 293.15,
    *,
    s_max_inv_ang: float = F0_S_MAX_INV_ANG,
    bonding_charge: bool = True,
) -> PlanarProfile:
    """Return the thermally averaged planar continuum profile of a catalog crystal.

    Parameters
    ----------
    crystal
        Catalog crystal key with channeling thermal data.
    hkl
        Miller indices of the plane family; reduced to coprime form. Extinct
        harmonics are detected numerically and set the true period.
    temperature_K
        Crystal temperature [K].
    s_max_inv_ang
        Highest ``s = g / (4 pi)`` kept [1/angstrom]; defaults to the validity
        limit of the form-factor fits.
    bonding_charge
        Add the measured bonding-charge correction ``dF`` of
        :func:`pyrite.materials.crystal.bonding_charge_correction` to ``f`` in
        every harmonic (``U_n`` and the electron density), smeared with the
        site ``B``; ``False`` gives the independent-atom potential.

    Returns
    -------
    PlanarProfile
        Potential and density Fourier coefficients on the true period.

    Raises
    ------
    ChannelingDataError
        If any basis element lacks channeling thermal data.

    Validation: cr-planar-continuum-potential, cr-mott-bethe-factor,
    bonding-charge-structure-factors
    """
    return _planar_profile_from_info(
        crystal,
        CRYSTALS[crystal],
        hkl,
        temperature_K,
        s_max_inv_ang=s_max_inv_ang,
        bonding_charge=bonding_charge,
    )


def _planar_profile_from_info(
    crystal: str,
    info,
    hkl,
    temperature_K: float,
    *,
    s_max_inv_ang: float,
    bonding_charge: bool,
) -> PlanarProfile:
    """Build :func:`planar_profile` from an explicit registry-style cell ``info``.

    ``crystal`` still keys thermal rows and bonding-charge corrections; ``info``
    supplies the lattice, basis and cell volume (e.g. a strained copy).
    """
    basis = info["basis"]
    volume = float(info["V_cell"])
    hkl_c = _coprime(hkl)
    g_vec, g_prim = reciprocal_g_vector(hkl_c, info["lattice"])
    groups = planar_thermal_groups(crystal, basis)
    b_factors, covariances = _normal_b_factors(
        crystal, info["lattice"], g_vec, dict.fromkeys(groups), temperature_K
    )
    groups = _merge_equal_covariances(groups, b_factors, covariances)

    n_max = max(1, int(np.floor(4.0 * np.pi * s_max_inv_ang / g_prim)))
    n = np.arange(n_max + 1)
    g_n = n * g_prim
    s_n = g_n / (4.0 * np.pi)
    positions = np.array([r for _, r in basis], dtype=float)
    phases = np.exp(-2j * np.pi * np.outer(n, positions @ np.asarray(hkl_c, float)))

    potential = np.zeros(n.size, dtype=complex)
    nuclear = np.zeros(n.size, dtype=complex)
    electrons = np.zeros(n.size, dtype=complex)
    projected = [(thermal_group_element(group), b_factors[group]) for group in groups]
    for el, b_factor in sorted(set(projected)):
        mask = np.array([site == (el, b_factor) for site in projected])
        site_sum = phases[:, mask].sum(axis=1) * np.exp(-b_factor * s_n**2)
        f0 = np.empty(n.size)
        f0[0] = Z_TABLE[el]
        f0[1:] = cromer_mann_f0(el, g_n[1:])
        nuclear += site_sum
        electrons += site_sum * f0
        with np.errstate(divide="ignore", invalid="ignore"):
            potential[1:] += (Z_TABLE[el] - f0[1:]) / g_n[1:] ** 2 * site_sum[1:]
    if bonding_charge:
        _add_bonding_charge(crystal, hkl_c, n, g_n, s_n, groups, b_factors, potential, electrons)
    potential *= -4.0 * np.pi * E2_EV_ANG / volume
    nuclear /= volume
    electrons /= volume

    scale = max(np.abs(potential[1:]).max(), 1e-300)
    live = [int(m) for m in n[1:] if abs(potential[m]) > _EXTINCTION_RTOL * scale]
    step = reduce(gcd, live) if live else 1
    keep = n[::step]
    return PlanarProfile(
        crystal=crystal,
        hkl=hkl_c,
        period_ang=float(2.0 * np.pi / (step * g_prim)),
        potential_eV=potential[keep],
        nuclear_density=nuclear[keep],
        electron_density=electrons[keep],
        temperature_K=float(temperature_K),
        b_factors_ang2=b_factors,
        thermal_projected=covariances is not None,
        covariances_ang2=covariances,
        normal=g_vec / g_prim,
    )


def _merge_equal_covariances(groups, b_factors, covariances):
    """Reuse the element summation when all its class tensors are identical."""
    if covariances is None:
        return groups
    by_element: dict[str, list[tuple[str, str]]] = {}
    for group in covariances:
        if isinstance(group, tuple):
            by_element.setdefault(group[0], []).append(group)
    merged: dict[ThermalGroup, ThermalGroup] = {}
    for element, keys in by_element.items():
        first = keys[0]
        if all(np.array_equal(covariances[first], covariances[key]) for key in keys[1:]):
            b_factors[element] = b_factors[first]
            covariances[element] = covariances[first]
            for key in keys:
                del covariances[key]
                del b_factors[key]
                merged[key] = element
    return tuple(merged.get(group, group) for group in groups)


def _add_bonding_charge(crystal, hkl_c, n, g_n, s_n, groups, b_factors, potential, electrons):
    """Add ``dF(-n hkl)`` (this module's ``exp(-i g.R)`` convention) to the planar sums in place.

    ``f -> f + dF`` in the electron density and ``Z - f -> Z - f - dF`` in the
    potential accumulator, smeared with the basis-mean Debye--Waller factor.

    Validation: bonding-charge-structure-factors
    """
    debye = np.mean([np.exp(-b_factors[group] * s_n**2) for group in groups], axis=0)
    for m in n[1:]:
        delta = bonding_charge_correction(crystal, [-int(m) * v for v in hkl_c]) * debye[m]
        if delta:
            electrons[m] += delta
            potential[m] -= delta / g_n[m] ** 2


def _is_hexagonal(lattice) -> bool:
    if lattice["system"] == "hexagonal":
        return True
    angles = (lattice.get("alpha"), lattice.get("beta"), lattice.get("gamma"))
    return (
        lattice["system"] == "general"
        and np.isclose(lattice["a"], lattice["b"])
        and np.allclose(angles, (90.0, 90.0, 120.0))
    )


def _normal_b_factors(crystal, lattice, g_vec, groups, temperature_K):
    """Return each group's ``B`` along the plane normal and, if anisotropic, every ``U``.

    The Debye--Waller factor of a Fourier component ``g`` is
    ``exp(-g.U.g / 2) = exp(-B_n s^2)`` with ``B_n = 8 pi^2 n.U.n`` and
    ``n = g / |g|``, so a uniaxial site enters the planar sum exactly through
    its plane-normal projection. The covariances (``None`` when all elements
    are isotropic) feed the transverse scattering kernels.

    Validation: cr-uniaxial-thermal-projection
    """
    b_factors: dict[ThermalGroup, float] = {}
    covariances: dict[ThermalGroup, np.ndarray] = {}
    c_axis = None
    for group in groups:
        el = thermal_group_element(group)
        site = thermal_site(crystal, el, site_class=group[1] if isinstance(group, tuple) else None)
        if not isinstance(site, UniaxialThermalSite):
            b_factors[group] = site.b_factor(temperature_K)
            covariances[group] = b_factors[group] / (8.0 * np.pi**2) * np.eye(3)
            continue
        if c_axis is None:
            # Judged on the unstrained cell: a basal-plane biaxial strain breaks a == b.
            if not _is_hexagonal(CRYSTALS[crystal]["lattice"]):
                raise ChannelingDataError(f"{crystal}: uniaxial thermal rows need a hexagonal cell")
            c_axis = _direct_lattice_vectors(lattice)[2]
            cos2_c = float(
                np.dot(g_vec, c_axis) ** 2 / (np.dot(g_vec, g_vec) * np.dot(c_axis, c_axis))
            )
        b_factors[group] = site.b_factor_along(cos2_c, temperature_K)
        covariances[group] = site.covariance(c_axis, temperature_K)
    return b_factors, (covariances if c_axis is not None else None)
