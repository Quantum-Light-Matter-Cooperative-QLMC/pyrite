"""Quasi-static lattice strain and tilt ensembles (research input, #1340).

For acoustic drives of a few GHz or less an electron crosses a thin crystal in
femtoseconds to picoseconds, so it sees a frozen, locally uniform lattice: a
local plane tilt ``delta_psi`` and a homogeneous strain ``epsilon``. The
observable is then the incoherent ensemble average of the unstrained response
at ``(psi + delta_psi, a0 (1 + epsilon))`` over the beam spot.

A sinusoidal drive of amplitude ``a`` gives the arcsine law
``p(x) = 1 / (pi sqrt(a^2 - (x - x0)^2))``; Gauss--Chebyshev nodes
``x_k = x0 + a cos((2k - 1) pi / (2n))`` with equal weights ``1/n`` integrate
it exactly for responses polynomial of degree ``<= 2n - 1``. A Gaussian
(static mosaic-like) distribution uses Gauss--Hermite nodes.

Everything here is a research input: it never mutates the catalog
``CRYSTALS`` registry or a loaded :class:`MaterialCatalog`, and no production
default reads it. See ``docs/research/physics/strain-acoustic-modulation-1058.md``.

Validation: strain-quasi-static-ensemble
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .catalog import MaterialCatalog, load_material_catalog
from .crystal import _direct_lattice_vectors, _orientation_R, reciprocal_g_vector

__all__ = [
    "LatticeStrain",
    "LineEnsemble",
    "QuasiStaticDistribution",
    "line_energy_ensemble",
    "strain_lattice",
    "strained_catalog",
    "strained_planar_profile",
]

_ANGLE_SNAP_DEG = 1e-9


@dataclass(frozen=True)
class LatticeStrain:
    """Homogeneous lattice strain applied to a crystal cell.

    Parameters
    ----------
    strain
        Dimensionless strain ``epsilon``. Isotropic when ``normal_hkl`` is
        ``None``: every cell length scales by ``1 + epsilon``.
    normal_hkl
        Miller indices of the plane whose normal is the biaxial axis. The
        in-plane strain is ``epsilon``; the strain along the normal is
        ``normal_ratio * epsilon``.
    normal_ratio
        Required with ``normal_hkl``. For an elastically isotropic film,
        ``-2 nu / (1 - nu)`` (see :meth:`biaxial`).

    Notes
    -----
    Fractional coordinates are kept (no internal relaxation); thermal ``B``
    factors and bonding-charge corrections keep their unstrained values.

    Validation: strain-quasi-static-ensemble
    """

    strain: float
    normal_hkl: tuple[int, int, int] | None = None
    normal_ratio: float | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.strain) or self.strain <= -1.0:
            raise ValueError("strain must be finite and greater than -1")
        if self.normal_hkl is None:
            if self.normal_ratio is not None:
                raise ValueError("normal_ratio needs normal_hkl")
            return
        hkl = tuple(int(v) for v in self.normal_hkl)
        if len(hkl) != 3 or hkl == (0, 0, 0) or tuple(self.normal_hkl) != hkl:
            raise ValueError("normal_hkl must be three integers, not all zero")
        object.__setattr__(self, "normal_hkl", hkl)
        if self.normal_ratio is None or not np.isfinite(self.normal_ratio):
            raise ValueError("biaxial strain needs a finite normal_ratio")
        if self.normal_ratio * self.strain <= -1.0:
            raise ValueError("normal strain must be greater than -1")

    @classmethod
    def biaxial(cls, strain: float, normal_hkl, poisson_ratio: float) -> LatticeStrain:
        """Biaxial in-plane ``strain`` with the isotropic-elastic normal response.

        The free normal strain of a film under equal in-plane stress is
        ``-2 nu / (1 - nu)`` times the in-plane strain.
        """
        if not -1.0 < poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must lie in (-1, 0.5)")
        return cls(strain, tuple(normal_hkl), -2.0 * poisson_ratio / (1.0 - poisson_ratio))

    def with_strain(self, strain: float) -> LatticeStrain:
        """Same mode at a different in-plane (or isotropic) strain."""
        return replace(self, strain=float(strain))

    @property
    def is_zero(self) -> bool:
        return self.strain == 0.0


def strain_lattice(
    lattice: Mapping[str, str | float], strain: LatticeStrain
) -> tuple[Mapping[str, str | float], float]:
    """Return the strained lattice mapping and the cell-volume factor ``det F``.

    Isotropic strain scales ``a, b, c`` and keeps the system and angles, so
    zero strain returns bitwise-equal parameters. Biaxial strain applies
    ``F = I + eps (I - n n) + eps_n n n`` to the direct vectors (``n`` the unit
    reciprocal normal of ``normal_hkl``) and returns a ``"general"`` cell. That
    cell is rebuilt in the canonical frame (``a1`` along ``x``), a rigid
    rotation of ``F a_i``: harmless for ``|g|`` and planar profiles, but a
    sample-frame orientation must undo it (see :func:`line_energy_ensemble`).

    Validation: strain-quasi-static-ensemble
    """
    if strain.is_zero:
        return lattice, 1.0
    eps = float(strain.strain)
    if strain.normal_hkl is None:
        scaled = dict(lattice)
        for key in ("a", "b", "c"):
            if key in scaled:
                scaled[key] = float(scaled[key]) * (1.0 + eps)
        return MappingProxyType(scaled), (1.0 + eps) ** 3
    deform = _deformation(lattice, strain)
    a1, a2, a3 = (deform @ v for v in _direct_lattice_vectors(lattice))
    lengths = [float(np.linalg.norm(v)) for v in (a1, a2, a3)]
    original = _cell_angles(_direct_lattice_vectors(lattice))
    angles = []
    for new, old in zip(_cell_angles((a1, a2, a3)), original, strict=True):
        angles.append(old if abs(new - old) < _ANGLE_SNAP_DEG else new)
    strained = {"system": "general", "a": lengths[0], "b": lengths[1], "c": lengths[2]}
    strained.update(zip(("alpha", "beta", "gamma"), angles, strict=True))
    return MappingProxyType(strained), float(np.linalg.det(deform))


def _deformation(lattice, strain: LatticeStrain) -> NDArray:
    """Biaxial ``F`` in the construction frame of ``lattice``."""
    assert strain.normal_hkl is not None and strain.normal_ratio is not None
    eps = float(strain.strain)
    g_vec, g_mag = reciprocal_g_vector(strain.normal_hkl, lattice)
    n = g_vec / g_mag
    return (1.0 + eps) * np.eye(3) + (strain.normal_ratio * eps - eps) * np.outer(n, n)


def _biaxial_roll_deg(base: MaterialCatalog, crystal_key: str, strain: LatticeStrain) -> float:
    """Sample-frame roll about the slab normal introduced by the ``"general"`` rebuild.

    A pure stretch maps a reciprocal vector ``g`` to ``F^-1 g`` (``F``
    symmetric). When the slab normal is an eigenvector of ``F`` (biaxial
    normal along or perpendicular to the cut) the stretch keeps the slab
    normal; the rebuilt cell is oriented by the cut alone, so its sample frame
    is rolled by ``delta`` about ``+z``: ``g_code = R_z(delta) g_pure``. An
    oblique normal would rotate the slab normal itself and is refused.
    """
    if strain.is_zero or strain.normal_hkl is None:
        return 0.0
    spec = base.crystals[crystal_key]
    lattice0 = spec.lattice
    lattice1, _ = strain_lattice(lattice0, strain)
    frame0 = _orientation_R(lattice0, spec.beam_uvw, 0.0, surface_hkl=spec.surface_hkl)
    frame1 = _orientation_R(lattice1, spec.beam_uvw, 0.0, surface_hkl=spec.surface_hkl)
    if frame0 is None or frame1 is None or spec.surface_hkl is None:
        raise ValueError("biaxial line ensembles need a crystal with a declared cut")
    normal, normal_mag = reciprocal_g_vector(strain.normal_hkl, lattice0)
    cut, cut_mag = reciprocal_g_vector(spec.surface_hkl, lattice0)
    cosine = abs(float(np.dot(normal, cut))) / (normal_mag * cut_mag)
    if min(cosine, 1.0 - cosine) > 1e-9:
        raise ValueError("biaxial normal_hkl must lie along or normal to the slab normal (cut)")
    # The roll is an azimuth about the slab normal (+z of the sample frame), so
    # the probe must have the largest in-plane part there. ``F`` keeps the slab
    # plane invariant, so ``F^-1`` keeps that part non-zero.
    probes = [reciprocal_g_vector(h, lattice0)[0] for h in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    index = int(np.argmax([np.hypot(*(frame0 @ g)[:2]) for g in probes]))
    hkl = tuple(int(i == index) for i in range(3))
    pure = frame0 @ np.linalg.solve(_deformation(lattice0, strain), probes[index])
    code = frame1 @ reciprocal_g_vector(hkl, lattice1)[0]
    scale = np.linalg.norm(pure)
    if abs(pure[2] - code[2]) > 1e-9 * scale or abs(np.hypot(*pure[:2]) - np.hypot(*code[:2])) > (
        1e-9 * scale
    ):
        raise ValueError("biaxial normal_hkl must lie along or normal to the slab normal (cut)")
    cross = pure[0] * code[1] - pure[1] * code[0]
    return float(np.degrees(np.arctan2(cross, pure[0] * code[0] + pure[1] * code[1])))


def _cell_angles(vectors) -> tuple[float, float, float]:
    a1, a2, a3 = vectors

    def angle(u, v):
        cosine = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
        return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

    return angle(a2, a3), angle(a1, a3), angle(a1, a2)


def _strained_registry_info(info: Mapping, strain: LatticeStrain) -> Mapping:
    lattice, factor = strain_lattice(info["lattice"], strain)
    return {**info, "lattice": lattice, "V_cell": float(info["V_cell"]) * factor}


def strained_catalog(
    catalog: MaterialCatalog, crystal_key: str, strain: LatticeStrain
) -> MaterialCatalog:
    """Return a catalog copy whose ``crystal_key`` cell carries ``strain``.

    Volume and number densities follow ``det F``; ``catalog`` is unchanged.
    Zero strain returns ``catalog`` itself. A biaxial copy is rebuilt in the
    canonical frame, so its sample-frame in-plane directions are rolled about
    the cut normal; :func:`line_energy_ensemble` undoes that roll.

    Validation: strain-quasi-static-ensemble
    """
    if crystal_key not in catalog.crystals:
        raise ValueError(f"unknown catalogue crystal {crystal_key!r}")
    if strain.is_zero:
        return catalog
    spec = catalog.crystals[crystal_key]
    lattice, factor = strain_lattice(spec.info.lattice, strain)
    info = replace(
        spec.info,
        lattice=lattice,
        V_cell=float(spec.info.V_cell) * factor,
        composition=tuple((el, float(n) / factor) for el, n in spec.info.composition),
    )
    crystals = dict(catalog.crystals)
    crystals[crystal_key] = replace(spec, info=info)
    return replace(catalog, crystals=MappingProxyType(crystals))


def strained_planar_profile(
    crystal: str,
    hkl,
    strain: LatticeStrain,
    temperature_K: float = 293.15,
    *,
    s_max_inv_ang: float | None = None,
    bonding_charge: bool = True,
):
    """Planar continuum profile of ``crystal`` on a strained cell.

    Equals :func:`pyrite.materials.channeling.planar_profile` bitwise at zero
    strain. The ``CRYSTALS`` registry is read, never written.

    Validation: strain-quasi-static-ensemble
    """
    from .channeling.potential import F0_S_MAX_INV_ANG, _planar_profile_from_info
    from .crystal import CRYSTALS

    return _planar_profile_from_info(
        crystal,
        _strained_registry_info(CRYSTALS[crystal], strain),
        hkl,
        temperature_K,
        s_max_inv_ang=F0_S_MAX_INV_ANG if s_max_inv_ang is None else s_max_inv_ang,
        bonding_charge=bonding_charge,
    )


@dataclass(frozen=True)
class QuasiStaticDistribution:
    """Frozen distribution of one local lattice variable (tilt [rad] or strain).

    Parameters
    ----------
    offset
        DC value ``x0`` (static tilt or strain).
    amplitude
        Arcsine half range ``a`` (sinusoidal drive) or Gaussian RMS.
    shape
        ``"arcsine"`` (Gauss--Chebyshev nodes) or ``"gaussian"``
        (Gauss--Hermite nodes).

    Validation: strain-quasi-static-ensemble
    """

    offset: float = 0.0
    amplitude: float = 0.0
    shape: Literal["arcsine", "gaussian"] = "arcsine"

    def __post_init__(self) -> None:
        if not (np.isfinite(self.offset) and np.isfinite(self.amplitude)):
            raise ValueError("offset and amplitude must be finite")
        if self.amplitude < 0.0:
            raise ValueError("amplitude must be nonnegative")
        if self.shape not in ("arcsine", "gaussian"):
            raise ValueError("shape must be 'arcsine' or 'gaussian'")

    def nodes(self, n: int, *, even: bool = False) -> tuple[NDArray, NDArray]:
        """Return quadrature ``(values, weights)``; weights sum to one.

        ``n`` responses are evaluated. With ``even=True`` the response is
        declared even about ``offset == 0``: the nonnegative half of the
        ``2n``-point rule is used with doubled weights, giving the accuracy of
        ``2n`` nodes for ``n`` evaluations. An odd part is then *not* cancelled,
        so only declare it for a response that is truly even. Zero amplitude
        returns the single node ``offset`` with weight one.
        """
        if int(n) != n or n < 1:
            raise ValueError("n must be a positive integer")
        n = int(n)
        if self.amplitude == 0.0:
            return np.array([float(self.offset)]), np.array([1.0])
        if even and self.offset != 0.0:
            raise ValueError("even folding needs a zero offset")
        order = 2 * n if even else n
        if self.shape == "arcsine":
            unit = np.cos((2 * np.arange(1, order + 1) - 1) * np.pi / (2 * order))
            weights = np.full(order, 1.0 / order)
        else:
            unit, weights = np.polynomial.hermite_e.hermegauss(order)
            weights = weights / np.sqrt(2.0 * np.pi)
        if even:
            keep = unit > 0.0
            unit, weights = unit[keep], 2.0 * weights[keep]
        return self.offset + self.amplitude * unit, weights


@dataclass(frozen=True)
class LineEnsemble:
    """Line energies of one reflection over a tilt x strain ensemble.

    ``energies_eV[i, j]`` is the line at tilt node ``i`` and strain node ``j``;
    ``weights`` is their outer product. ``aligned_eV`` is the unperturbed line.
    NaN members (no resonance) carry ``lost_weight`` and are excluded from the
    moments and :meth:`spectrum`; if every member is NaN, those are NaN too.
    """

    tilt_rad: NDArray
    tilt_weights: NDArray
    strain: NDArray
    strain_weights: NDArray
    energies_eV: NDArray
    aligned_eV: float
    weights: NDArray = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "weights", np.outer(self.tilt_weights, self.strain_weights))

    @property
    def lost_weight(self) -> float:
        return float(self.weights[~np.isfinite(self.energies_eV)].sum())

    def _finite(self):
        ok = np.isfinite(self.energies_eV)
        w = self.weights[ok]
        if w.size == 0:
            return np.array([np.nan]), np.array([1.0])
        return self.energies_eV[ok], w / w.sum()

    @property
    def mean_eV(self) -> float:
        e, w = self._finite()
        return float(w @ e)

    @property
    def rms_eV(self) -> float:
        """Ensemble standard deviation of the line energy."""
        e, w = self._finite()
        return float(np.sqrt(w @ (e - w @ e) ** 2))

    def spectrum(self, photon_energy_eV, width_eV: float) -> NDArray:
        """Unit-area line shape [1/eV]: Gaussians of RMS ``width_eV`` at the members.

        Multiply by a line yield to get a spectrum; the intensity is held
        constant across the ensemble (kinematic, one reflection).
        """
        if not width_eV > 0.0:
            raise ValueError("width_eV must be positive")
        e, w = self._finite()
        x = np.asarray(photon_energy_eV, dtype=float)
        z = (x[..., None] - e) / width_eV
        return np.exp(-0.5 * z**2) @ w / (np.sqrt(2.0 * np.pi) * width_eV)


def line_energy_ensemble(
    material: str,
    beam_energy_eV: float,
    *,
    tilt: QuasiStaticDistribution | None = None,
    strain: QuasiStaticDistribution | None = None,
    strain_mode: LatticeStrain | None = None,
    n_tilt: int = 8,
    n_strain: int = 4,
    tilt_deg: float = 0.0,
    tilt_azim_deg: float = 0.0,
    theta_obs_deg: float = 90.0,
    phi_obs_deg: float = 0.0,
    hkl: Sequence[int] | None = None,
    catalog: MaterialCatalog | str | Path | None = None,
    recoil: bool = True,
) -> LineEnsemble:
    """Return PXR or CBS line energies over a quasi-static tilt/strain ensemble.

    Each member is :func:`pyrite.materials.emission.photon_energies` at sample
    polar tilt ``tilt_deg + delta_psi`` (``delta_psi`` from ``tilt``, in rad)
    on a cell strained by ``strain_mode.with_strain(epsilon)`` (``epsilon``
    from ``strain``). ``theta_obs_deg = 0`` with a reflection in the slab
    plane gives forward planar CBS (``delta E / E = delta_psi cot psi``);
    a detector at 90 deg gives PXR (``delta E / E = -cot(theta_B) delta_psi``
    and ``-epsilon`` for isotropic strain; for a reflection along the cut,
    ``theta_B = 90 deg - tilt_deg``). Geometry inputs are scalars.

    Parameters
    ----------
    tilt, strain
        Distributions of the local tilt [rad] and strain; ``None`` is none.
    strain_mode
        Strain geometry; default isotropic. Its own ``strain`` is ignored. A
        biaxial normal must lie along the crystal's cut (a strained film) or
        normal to it; members keep the unstrained sample-frame directions up
        to the stretch (pure stretch, no rebuild roll).
    n_tilt, n_strain
        Quadrature orders (evaluations).
    tilt_deg, tilt_azim_deg, theta_obs_deg, phi_obs_deg, hkl, recoil
        As :func:`~pyrite.materials.emission.photon_energies`.
    catalog
        Loaded catalogue or path; ``None`` resolves the configured catalogue.

    Validation: strain-quasi-static-ensemble
    """
    from .emission import photon_energies

    base = (
        catalog
        if isinstance(catalog, MaterialCatalog)
        else load_material_catalog(None if catalog is None else Path(catalog))
    )
    if material not in base.materials:
        raise ValueError(f"unknown catalogue material {material!r}")
    crystal_key = base.materials[material].crystal_key
    mode = LatticeStrain(0.0) if strain_mode is None else strain_mode
    tilt_nodes, tilt_w = (tilt or QuasiStaticDistribution()).nodes(n_tilt)
    strain_nodes, strain_w = (strain or QuasiStaticDistribution()).nodes(n_strain)

    def lines(tilts, cat: MaterialCatalog, roll_deg: float):
        return photon_energies(
            material,
            beam_energy_eV,
            tilt_deg=tilts,
            tilt_azim_deg=tilt_azim_deg + roll_deg,
            theta_obs_deg=theta_obs_deg,
            phi_obs_deg=phi_obs_deg + roll_deg,
            hkl=hkl,
            catalog=cat,
            recoil=recoil,
        )[0]

    energies = np.empty((tilt_nodes.size, strain_nodes.size))
    for j, eps in enumerate(strain_nodes):
        member = mode.with_strain(eps)
        strained = strained_catalog(base, crystal_key, member)
        # Undo the rebuild roll: R_tilt(T, a) R_z(d) = R_z(d) R_tilt(T, a - d), and a
        # lab roll about the beam is absorbed by the detector azimuth.
        roll = _biaxial_roll_deg(base, crystal_key, member)
        energies[:, j] = lines(tilt_deg + np.degrees(tilt_nodes), strained, roll)
    aligned = lines(tilt_deg, base, 0.0)
    return LineEnsemble(tilt_nodes, tilt_w, strain_nodes, strain_w, energies, float(aligned))
