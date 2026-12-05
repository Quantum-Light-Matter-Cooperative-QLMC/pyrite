"""
materials.crystal

General-purpose X-ray crystallography / diffraction primitives, shared by the
Monte-Carlo pipeline (montecarlo, sweep, the detector forward models) and the
Feranchuk-Spence analytic checks (src/pyrite/validation/feranchuk_spence.py). Nothing here is
specific to the Feranchuk amplitude framework -- it is the reusable layer above
materials.atomic:

  * physical constants (hc, hbar c, alpha, m_e, r_e),
  * lattice geometry: direct/reciprocal vectors, |g| for any crystal system,
  * the catalog-backed crystal database (CIF -> CATALOG -> CRYSTALS),
  * Debye-Waller, structure factor S(g), and the polarizability / crystal-
    potential Fourier components chi_g (PXR) and U_g (CBS),
  * the g=0 susceptibility chi_0 and the complex refractive index
    n = sqrt(1 + chi_0) it defines,
  * photoabsorption length from Henke f2, and the coherent+incoherent
    scattering term that completes the narrow-beam attenuation coefficient,
  * dominant_reflections (rank reflection families by |S| e^{-W} / g^2),
  * _rotation_between and _orientation_R (shared crystal-cut rotations).

Units: energies eV, lengths Angstrom, angles radians.

Crystal structures are projected from the immutable material catalog into the
mapping-style ``CRYSTALS`` compatibility registry. Depends on materials.atomic
(cromer_mann_f0, atomic_form_factor, henke_dispersion, Z_TABLE).
"""

from types import MappingProxyType

import numpy as np

from .._util.kernel_backend import kernel_backend
from ._cif import (
    crystals_crystal_to_crystal_info as crystals_crystal_to_crystal_info,
)
from ._cif import load_crystal_from_cif as load_crystal_from_cif
from ._identity import reduce_indices
from ._native_reflections import coupling_tables, group_reflections, reflection_families
from ._native_reflections import reciprocal_g_vectors as reciprocal_g_vectors
from ._structure_factors import (
    _native_chi_inputs,
    _native_crystal_math,
    _native_debye_inputs,
    _native_float,
    _native_structure_factor,
    _packed_bonding_table,
    bonding_corrections,
)
from .atomic import (
    Z_TABLE,
    atomic_form_factor,
    cromer_mann_f0,
    henke_dispersion,
)

# ---- constants --------------------------------------------------------------
HC_EV_ANG = 12398.4198  # h c [eV*Angstrom]
HBARC_EV_ANG = 1973.269804  # hbar c [eV*Angstrom]
ALPHA_FS = 1.0 / 137.035999
M_E_EV = 510998.95  # electron rest energy [eV]
HBAR2_2M_EV_ANG2 = HBARC_EV_ANG**2 / (2.0 * M_E_EV)  # hbar^2 / (2 m_e) [eV*Angstrom^2]
R_E_ANG = 2.8179403e-5  # classical electron radius [Angstrom]
E2_EV_ANG = ALPHA_FS * HBARC_EV_ANG  # e^2 (Gaussian) = alpha hbar c = 14.3996 [eV*Angstrom]

# Elements whose edges fall in the soft-x-ray band -> force Chantler correction.
# xraydb edge energies confirm that the 350--3500 eV catalog line grids cross
# Fe L (707--845 eV), Bi M4/M5/M3 (2580--3177 eV), Re M (1883--2932 eV),
# and Ta M (1735--2708 eV), in addition to the previously reviewed elements.
_EDGE_PRONE = {"P", "Si", "Fe", "Ge", "Mo", "Nb", "Se", "Te", "Ta", "Re", "Bi"}


# ---- lattice geometry --------------------------------------------------------
def _native_lattice_args(lattice):
    system = lattice["system"]
    axes = (
        {
            "cubic": "a",
            "tetragonal": "ac",
            "orthorhombic": "abc",
            "hexagonal": "ac",
            "general": "abc",
        }.get(system)
        if type(system) is str
        else None
    )
    if axes is None:
        return None
    lengths = tuple(lattice[axis] if axis in axes else 0.0 for axis in "abc")
    angles = (
        tuple(lattice[angle] for angle in ("alpha", "beta", "gamma"))
        if system == "general"
        else (90.0, 90.0, 90.0)
    )
    # Other dtypes, singular cells and extreme lengths keep NumPy's promotion
    # and exceptional arithmetic.
    if all(
        _native_float(x) and 0.0 < x < 1e100
        for x, axis in zip(lengths, "abc", strict=True)
        if axis in axes
    ) and all(_native_float(x) and 0.0 < x < 180.0 for x in angles):
        return system, lengths, angles
    return None


def _direct_lattice_vectors(lattice):
    """
    Direct lattice vectors (a1, a2, a3) [Angstrom] from a lattice dict:
        {"system": "cubic",       "a": a}
        {"system": "tetragonal",  "a": a, "c": c}
        {"system": "orthorhombic","a": a, "b": b, "c": c}
        {"system": "hexagonal",   "a": a, "c": c}
        {"system": "general",     "a": a, "b": b, "c": c,
         "alpha": alpha, "beta": beta, "gamma": gamma}   # angles in DEGREES
    """
    if _native_crystal_math() and (args := _native_lattice_args(lattice)) is not None:
        from pyrite import _native

        return tuple(np.asarray(row) for row in _native.materials_direct_lattice_vectors(*args))
    sysname = lattice["system"]
    if sysname == "cubic":
        a = lattice["a"]
        return (
            np.array([a, 0.0, 0.0]),
            np.array([0.0, a, 0.0]),
            np.array([0.0, 0.0, a]),
        )
    if sysname == "tetragonal":
        a, c = lattice["a"], lattice["c"]
        return (
            np.array([a, 0.0, 0.0]),
            np.array([0.0, a, 0.0]),
            np.array([0.0, 0.0, c]),
        )
    if sysname == "orthorhombic":
        a, b, c = lattice["a"], lattice["b"], lattice["c"]
        return (
            np.array([a, 0.0, 0.0]),
            np.array([0.0, b, 0.0]),
            np.array([0.0, 0.0, c]),
        )
    if sysname == "hexagonal":
        a, c = lattice["a"], lattice["c"]
        # standard hexagonal: gamma = 120 deg between a1 and a2
        return (
            np.array([a, 0.0, 0.0]),
            np.array([-a / 2.0, a * np.sqrt(3) / 2.0, 0.0]),
            np.array([0.0, 0.0, c]),
        )
    if sysname == "general":
        a, b, c = lattice["a"], lattice["b"], lattice["c"]
        al = np.radians(lattice["alpha"])
        be = np.radians(lattice["beta"])
        ga = np.radians(lattice["gamma"])
        a1 = np.array([a, 0.0, 0.0])
        a2 = np.array([b * np.cos(ga), b * np.sin(ga), 0.0])
        cx = c * np.cos(be)
        cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
        cz = np.sqrt(max(c**2 - cx**2 - cy**2, 0.0))
        return a1, a2, np.array([cx, cy, cz])
    raise ValueError(f"unknown crystal system '{sysname}'")


def _cross3(u, v):
    """Cross product for plain 3-vectors (much faster than np.cross)."""
    # Other shapes or element dtypes use the original indexing and arithmetic.
    if _native_crystal_math() and all(
        type(vec) is np.ndarray
        and vec.shape == (3,)
        and vec.dtype == np.float64
        and np.all(np.isfinite(vec))
        for vec in (u, v)
    ):
        from pyrite import _native

        return np.asarray(_native.materials_cross3(tuple(u), tuple(v)))
    return np.array(
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    )


_RECIP_BASIS_CACHE = {}


def _reciprocal_basis(lattice):
    """Rows are b1, b2, b3 [1/Angstrom]; cached per lattice (hot path)."""
    key = tuple(sorted(lattice.items()))
    args = _native_lattice_args(lattice) if _native_crystal_math("blas_dot") else None
    if args is not None:
        key = ("rust", key)
    B = _RECIP_BASIS_CACHE.get(key)
    if B is None:
        if args is not None:
            from pyrite import _native

            B = np.asarray(_native.materials_reciprocal_basis(*args))
        else:
            a1, a2, a3 = _direct_lattice_vectors(lattice)
            V = np.dot(a1, _cross3(a2, a3))
            B = 2.0 * np.pi * np.array([_cross3(a2, a3), _cross3(a3, a1), _cross3(a1, a2)]) / V
        _RECIP_BASIS_CACHE[key] = B
    return B


def reciprocal_g_vector(hkl, lattice):
    """Return a reciprocal-lattice vector for any crystal system.

    Parameters
    ----------
    hkl
        Three Miller indices.
    lattice
        Lattice mapping containing cell lengths in angstroms and angles in
        degrees.

    Returns
    -------
    g_vec, g_mag
        Three-vector and scalar magnitude in inverse angstroms. The convention
        is ``|g| = 2*pi/d_hkl``.
    """
    hkl = np.asarray(hkl, dtype=float)
    # The binding accepts one finite triple; NumPy also supports batches.
    if (
        _native_crystal_math("blas_dot", "blas_gemv")
        and hkl.shape == (3,)
        and np.all(np.isfinite(hkl))
        and (args := _native_lattice_args(lattice)) is not None
    ):
        from pyrite import _native

        vector, magnitude = _native.materials_reciprocal_g_vector(tuple(hkl), *args)
        return np.asarray(vector), np.float64(magnitude)
    g_vec = hkl @ _reciprocal_basis(lattice)
    return g_vec, np.linalg.norm(g_vec)


# ---- catalog-backed crystal database ---------------------------------------
def load_crystals(catalog=None):
    """Project CIF-backed catalog crystals into mapping-style physics entries."""
    if catalog is None:
        from .catalog import _get_default_catalog

        catalog = _get_default_catalog()
    return {
        key: {
            "lattice": spec.lattice,
            "basis": spec.basis,
            "V_cell": spec.V_cell,
            "mosaic_fwhm_deg": spec.mosaic_fwhm_deg,
            "bonding_dF": _bonding_table(spec),
            "bonding_source": _bonding_source(spec),
            "texture": spec.texture,
            "texture_axis_hkl": spec.cut if spec.texture == "fiber" else None,
        }
        for key, spec in catalog.crystals.items()
    }


def _bonding_table(spec):
    """Static bonding-charge corrections of a catalog crystal, keyed by integer ``hkl``."""
    record = getattr(spec, "measured_structure_factors", None)
    if record is None:
        return MappingProxyType({})
    lattice = spec.lattice
    table = bonding_corrections(
        record,
        lattice,
        spec.basis,
        g_of=lambda hkl: reciprocal_g_vector(hkl, lattice)[1],
        f0_of=cromer_mann_f0,
    )
    return MappingProxyType(dict(table))


def _bonding_source(spec):
    """Canonical JSON of a crystal's measured structure-factor record, or ``None``.

    Built from the catalog's decimal inputs only, so identity digests are
    bit-stable across platforms; derived floats (``exp``/``sin``) are not.
    """
    import dataclasses
    import json

    record = getattr(spec, "measured_structure_factors", None)
    if record is None:
        return None
    return json.dumps(dataclasses.asdict(record), sort_keys=True, default=list)


#: Generation of the measured low-order structure-factor model (#1177). It joins
#: dataset and case identities only when a referenced crystal carries measured
#: structure factors, so every other material keeps its historical digest.
#: v2 (#1189): catalog ``B_ang2`` moves to the primary room-temperature values
#: (Si 0.46 -> 0.4632, diamond 0.21 -> 0.1379 A^2). Dataset crystallography omits
#: ``B_ang2``, so the bump re-keys Si/diamond datasets; case keys hash it already.
#: Validation: debye-waller-catalog-provenance
STRUCTURE_FACTOR_MODEL = "measured-low-order-v2"


def structure_factor_marker(crystals):
    """Identity marker for the bonding-charge data of ``crystals``, or ``None``.

    ``None`` when no listed crystal carries measured structure factors;
    otherwise :data:`STRUCTURE_FACTOR_MODEL` plus a digest of every such
    crystal's catalog record (measured values, source ``B``, origin,
    convention), so a data change re-keys checkpoints. Derivation changes bump
    :data:`STRUCTURE_FACTOR_MODEL`. The record, not the derived floats, is
    hashed so the digest is identical on every platform.

    Validation: bonding-charge-structure-factors
    """
    import hashlib
    import json

    payload = {}
    for key in sorted({str(c) for c in crystals if c is not None}):
        source = CRYSTALS.get(key, {}).get("bonding_source")
        if source:
            payload[key] = source
    if not payload:
        return None
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return f"{STRUCTURE_FACTOR_MODEL}/{digest}"


def bonding_charge_correction(crystal, hkl):
    """Return the static bonding-charge correction ``dF(G)`` [electrons/cell].

    The measured-minus-independent-atom structure factor of
    :mod:`pyrite.materials._structure_factors`, before thermal smearing, in the
    ``S(g) = sum F exp(+i g.R)`` convention of :func:`structure_factor`. Zero
    for crystals without measured structure factors and for unlisted or
    non-integer ``hkl``. Callers multiply it by their own Debye--Waller factor.
    It is real-symmetric: ``dF(-G) = conj(dF(G))``.

    Validation: bonding-charge-structure-factors
    """
    table = CRYSTALS[crystal].get("bonding_dF")
    if not table:
        return 0.0 + 0.0j
    values = np.asarray(hkl, dtype=float)
    key = tuple(int(v) for v in np.rint(values))
    # Keep Python's integer conversion and its errors for NaN/inf. The native
    # lookup takes a triple and only int64 keys.
    if (
        kernel_backend() == "rust"
        and values.shape == (3,)
        and all(-(2**63) <= v < 2**63 for v in key)
    ):
        from pyrite import _native

        return _native.materials_bonding_charge_correction(
            tuple(values), *_packed_bonding_table(table)
        )
    if not np.array_equal(values, key):
        return 0.0 + 0.0j
    return complex(table.get(key, 0.0))


CRYSTALS = load_crystals()


# ---- kinematics -------------------------------------------------------------
def beta_from_Ee(Ee_eV):
    # Other dtypes and extreme or negative energies retain NumPy/Python
    # promotion, overflow and division semantics.
    if _native_crystal_math() and _native_float(Ee_eV) and 0 <= Ee_eV < 1e150:
        from pyrite import _native

        return np.float64(_native.materials_beta_from_Ee(Ee_eV))
    g = 1.0 + Ee_eV / M_E_EV
    return np.sqrt(1.0 - 1.0 / g**2)


def g_mag(d_ang):
    """|g| = 2 pi / d  [1/Angstrom]."""
    # Keep the reference's division behavior for zero and non-float64 inputs.
    if kernel_backend() == "rust" and _native_float(d_ang) and abs(d_ang) >= 1e-300:
        from pyrite import _native

        return (np.float64 if type(d_ang) is np.float64 else float)(_native.materials_g_mag(d_ang))
    return 2.0 * np.pi / d_ang


# ---- structure & Debye-Waller ----------------------------------------------
def debye_waller(g_invang, B_ang2):
    """Amplitude Debye-Waller factor exp(-W), W = B (sin(theta)/lambda)^2
    = B (g/4pi)^2, for a tabulated B-factor [Angstrom^2] (B = 8 pi^2 <u_x^2>).
    Intensities carry exp(-2W) = the square of this.

    Validation: structure-factor
    """
    # The binding takes scalar float64 inputs. Arrays and other dtypes keep
    # NumPy broadcasting and promotion.
    if _native_crystal_math() and _native_debye_inputs(g_invang, B_ang2):
        from pyrite import _native

        return np.float64(_native.materials_debye_waller(g_invang, B_ang2))
    s = g_invang / (4.0 * np.pi)
    return np.exp(-B_ang2 * s**2)


def _atom_F(element, g, photon_E_eV, use_henke):
    """
    Per-atom form factor policy: complex Henke-corrected f0+f'+if'' for
    edge-prone elements (or when use_henke is set), else non-resonant
    Cromer-Mann f0 per Eq. (3). Always returns complex.
    """
    if use_henke or element in _EDGE_PRONE:
        return atomic_form_factor(element, g, photon_E_eV)
    return cromer_mann_f0(element, g) + 0.0j


def _basis_F(basis, g, photon_E_eV, use_henke):
    """Form factor per basis atom, computed once per unique element."""
    cache = {}
    for el, _ in basis:
        if el not in cache:
            cache[el] = _atom_F(el, g, photon_E_eV, use_henke)
    return [cache[el] for el, _ in basis]


def structure_factor(
    crystal, hkl, photon_E_eV, B_ang2=0.0, use_henke=False, *, bonding_charge=True
):
    """Return the crystal structure factor and reciprocal magnitude.

    Implements ``S(g) = sum_i F_i(g) exp(i*g.R_i) exp(-W_i)`` from Eq. (3).
    ``F_i`` is non-resonant ``f0`` unless ``use_henke`` enables anomalous
    corrections.

    Parameters
    ----------
    crystal
        Catalog crystal key.
    hkl
        Three Miller indices.
    photon_E_eV
        Photon energy in eV.
    B_ang2
        Isotropic Debye--Waller ``B`` factor in square angstroms.
    use_henke
        Include anomalous energy-dependent corrections.
    bonding_charge
        Add the measured bonding-charge correction
        :func:`bonding_charge_correction` (thermally smeared with the same
        ``B``) when the crystal carries measured structure factors; ``False``
        gives the pure independent-atom sum.

    Returns
    -------
    structure_factor, g_mag
        Complex structure factor in electron units and reciprocal magnitude in
        inverse angstroms.

    Validation: structure-factor

    Validation: debye-waller-catalog-provenance

    Validation: bonding-charge-structure-factors
    """
    info = CRYSTALS[crystal]
    hkl = np.asarray(hkl, dtype=float)
    _, g = reciprocal_g_vector(hkl, info["lattice"])
    dwf = debye_waller(g, B_ang2)
    basis = info["basis"]
    factors = _basis_F(basis, g, photon_E_eV, use_henke)
    if _native_crystal_math("blas_dot", "numpy_complex_mul") and type(bonding_charge) is bool:
        correction = (lambda: bonding_charge_correction(crystal, hkl)) if bonding_charge else None
        amplitude = _native_structure_factor(hkl, basis, factors, g, B_ang2, correction)
        if amplitude is not None:
            return amplitude, g
    S = 0.0 + 0.0j
    for (_el, R), F in zip(basis, factors, strict=False):
        phase = np.exp(1j * 2.0 * np.pi * np.dot(hkl, R))
        S += F * phase * dwf
    if bonding_charge:
        S = S + bonding_charge_correction(crystal, hkl) * dwf
    return S, g


# ---- couplings: chi_g (PXR) and U_g (CBS) ----------------------------------
def chi_g(crystal, hkl, photon_E_eV, B_ang2=0.0, use_henke=False, *, bonding_charge=True):
    """Return the polarizability Fourier component from Feranchuk Eq. (3).

    With the Debye--Waller factor already included in ``S(g)`` by
    :func:`structure_factor`,

        chi_g = -(4 pi e^2 / m omega^2) * S(g) / V.

    In the direct electron-density form with classical electron radius r_e:

        chi_g = - r_e lambda^2 / (pi V_cell) * S(g)     [dimensionless]

    Assumes the kinematic, independent-atom susceptibility convention used by
    Feranchuk--Spence (2000). An extinct reflection has ``S(g) -> 0`` and hence
    ``chi_g -> 0``; at high photon energy, ``chi_g`` falls as ``lambda**2``.

    Parameters
    ----------
    crystal, hkl
        Catalog crystal key and three Miller indices.
    photon_E_eV
        Scalar or array photon energy in eV.
    B_ang2
        Isotropic Debye--Waller ``B`` factor in square angstroms.
    use_henke
        Include anomalous energy-dependent form-factor corrections.
    bonding_charge
        Include measured bonding-charge corrections (see
        :func:`structure_factor`).

    Returns
    -------
    complex or numpy.ndarray
        Dimensionless complex polarizability on the photon-energy shape.

    Validation: pxr-amplitude
    """
    S, _ = structure_factor(
        crystal, hkl, photon_E_eV, B_ang2, use_henke, bonding_charge=bonding_charge
    )
    if _native_crystal_math() and _native_chi_inputs(S, photon_E_eV, CRYSTALS[crystal]["V_cell"]):
        from pyrite import _native

        amplitude = complex(S) if np.isscalar(S) else S
        result = _native.materials_chi_g(amplitude, photon_E_eV, CRYSTALS[crystal]["V_cell"])
        return np.complex128(result) if np.isscalar(photon_E_eV) else result
    lam = HC_EV_ANG / photon_E_eV  # wavelength [Angstrom]
    return -R_E_ANG * lam**2 / (np.pi * CRYSTALS[crystal]["V_cell"]) * S


def chi_0(crystal, photon_E_eV, use_henke=True):
    """Return the g=0 (bulk mean) polarizability of the unit cell.

    This is :func:`chi_g` evaluated at ``g = 0``, where the Debye-Waller factor
    ``exp(-B s^2)`` and every basis phase ``exp(i 2 pi hkl . R)`` reduce to 1,
    so the structure factor collapses to the forward-scattering sum over the
    cell:

        S(0)  = sum_i (f1_i + i f2_i),   f1 = Z + f',  f2 = f''
        chi_0 = - r_e lambda^2 / (pi V_cell) * S(0)     [dimensionless]

    The forward form factors use the Henke convention ``f1 = Z + f'`` taken
    from ``Z_TABLE`` and ``henke_dispersion``, not ``cromer_mann_f0(el, 0)``,
    so that this shares one normalization with :func:`optical_constants` and
    :func:`absorption_length_ang` exactly rather than to within the
    Cromer-Mann ``f0(0) ~ Z`` fit residual.

    ``use_henke`` defaults to True here, unlike :func:`chi_g`: the dispersive
    ``f'`` is the entire content of the real refractive correction, and
    dropping it would leave only the non-resonant Thomson term.

    Assumes the same kinematic, independent-atom susceptibility convention as
    :func:`chi_g`, and a homogeneous medium on the scale of the photon
    wavelength (bulk response; interface/Fresnel effects are not included).

    Limiting case: with ``f' = f'' = 0``, ``chi_0 -> -r_e lambda^2 Z_cell /
    (pi V_cell)``, purely real and negative, giving the textbook Thomson
    ``n = 1 - delta`` with ``delta = r_e lambda^2 n_e / (2 pi)``.

    Out-of-range energies propagate NaN from ``henke_dispersion``, consistent
    with the rest of the module.

    Validation: xray-chi-zero
    """
    info = CRYSTALS[crystal]
    E = np.asarray(photon_E_eV, dtype=float)
    forward_F = {}
    for el, _R in info["basis"]:
        if el in forward_F:
            continue
        if use_henke:
            fp, fpp = henke_dispersion(el, E)
            forward_F[el] = (Z_TABLE[el] + fp) + 1j * fpp
        else:
            forward_F[el] = np.full(E.shape, float(Z_TABLE[el]), dtype=complex)
    S = np.zeros(E.shape, dtype=complex)
    for el, _R in info["basis"]:
        S = S + forward_F[el]
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = HC_EV_ANG / E  # wavelength [Angstrom]
        return -R_E_ANG * lam**2 / (np.pi * info["V_cell"]) * S


def refractive_index(crystal, photon_E_eV, use_henke=True):
    """Complex X-ray refractive index of a catalog crystal.

    From the Maxwell dispersion relation in a homogeneous dielectric,
    ``k^2 = (1 + chi_0) omega^2``, so

        n(E) = sqrt(1 + chi_0(E)) ~ 1 - delta - i beta

    with the module-wide ``n = 1 - delta - i beta`` convention of
    :func:`optical_constants` (time factor ``exp(+i omega t)``, matching the
    coherent propagation phase ``exp{i[omega t - k.r]}`` used by the spectrum
    kernels). The square root is taken exactly rather than linearized; the two
    agree to O(chi_0^2) ~ 1e-10 in the X-ray regime, but the exact form is what
    the in-medium wavevector is defined from.

    Because ``|chi_0| << 1``, ``delta ~ -Re(chi_0)/2`` is typically 1e-5..1e-3;
    it is small per Angstrom but accumulates over micron-scale trajectories,
    which is precisely the effect this is here to track.

    Limiting case: ``chi_0 -> 0`` (vacuum, or photon energy far above all
    edges) gives ``n -> 1`` and every in-medium expression collapses to its
    vacuum form.

    Validation: xray-refractive-index
    """
    return np.sqrt(1.0 + chi_0(crystal, photon_E_eV, use_henke))


def composition_refractive_decrement(composition, photon_E_eV, use_henke=True):
    """Real decrement ``delta = 1 - Re n`` of a homogeneous composition.

    The forward polarizability of :func:`chi_0`, with the unit-cell sum
    replaced by atomic number densities:

        chi_0 = - r_e lambda^2 / pi * sum_i n_i (f1_i + i f2_i),
        delta = 1 - Re sqrt(1 + chi_0),

    ``composition`` is ``[(element, n_i [1/Angstrom^3]), ...]``, the layer
    format of ``materials.attenuation._stack_tau``. Same Henke convention
    ``f1 = Z + f'`` and the same exact square root as
    :func:`refractive_index`; ``use_henke=False`` keeps only ``Z``.

    Limiting case: a composition with ``n_i = N_i / V_cell`` from a crystal's
    basis reproduces ``1 - Re refractive_index(crystal)`` to rounding (the
    per-site sum is regrouped per element).

    Validation: xray-layered-escape-phase
    """
    E = np.asarray(photon_E_eV, dtype=float)
    S = np.zeros(E.shape, dtype=complex)
    for el, n_i in composition:
        if use_henke:
            fp, fpp = henke_dispersion(el, E)
            S = S + float(n_i) * ((Z_TABLE[el] + fp) + 1j * fpp)
        else:
            S = S + float(n_i) * float(Z_TABLE[el])
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = HC_EV_ANG / E
        chi = -R_E_ANG * lam**2 / np.pi * S
    return 1.0 - np.sqrt(1.0 + chi).real


def U_g(crystal, hkl, photon_E_eV, B_ang2=0.0, use_henke=False, *, bonding_charge=True):
    """Return the crystal-potential Fourier component for CBS coupling.

    Implements Eq. (4), folded with the inverse-volume factor of Eq. (14) and
    one electron charge: ``e*U_g/V = 4*pi*e**2*sum_i(exp(i*g*R_i) *``
    ``(Z_i-f0_i(g))/g**2 * exp(-W))/V``. The result is in eV; divide by
    ``m_e*c**2`` for the dimensionless Eq. (14) coupling.

    ``U_g`` is the Fourier component of the static screened electrostatic
    (Mott--Bethe) potential, so it uses the Cromer--Mann ``f0`` only. The
    anomalous ``f'(E)``/``f''(E)`` belong to the photon-scattering
    susceptibility :func:`chi_g`, not to the potential, and never enter here.

    Parameters
    ----------
    crystal, hkl
        Catalog crystal key and three Miller indices.
    photon_E_eV
        Scalar or array photon energy in eV.
    B_ang2
        Isotropic Debye--Waller ``B`` factor in square angstroms.
    use_henke
        Accepted for signature parity with :func:`chi_g`; ignored, because the
        static potential carries no anomalous correction.
    bonding_charge
        Replace ``f0`` by ``f0 + dF`` (:func:`bonding_charge_correction`) when the
        crystal carries measured structure factors: the bonding charge screens
        the nuclei like the atomic electrons do.

    Returns
    -------
    complex or numpy.ndarray
        Crystal-potential Fourier component in eV.

    Validation: cbs-amplitude

    Validation: debye-waller-catalog-provenance

    Validation: bonding-charge-structure-factors
    """
    info = CRYSTALS[crystal]
    hkl = np.asarray(hkl, dtype=float)
    _, g = reciprocal_g_vector(hkl, info["lattice"])
    dwf = debye_waller(g, B_ang2)
    acc = 0.0 + 0.0j
    for el, R in info["basis"]:
        phase = np.exp(1j * 2.0 * np.pi * np.dot(hkl, R))
        acc += phase * (Z_TABLE[el] - cromer_mann_f0(el, g)) / g**2 * dwf
    if bonding_charge:
        acc = acc - bonding_charge_correction(crystal, hkl) / g**2 * dwf
    result = 4.0 * np.pi * E2_EV_ANG * acc / info["V_cell"]
    # The static CBS coupling is energy-independent, but callers still receive
    # one value per requested energy so it can share the chi_g tabulation/
    # interpolation path.
    if np.ndim(photon_E_eV):
        return np.broadcast_to(result, np.shape(photon_E_eV))
    return result


def reflection_coupling_tables(
    crystal, hkl_list, photon_E_eV, B_ang2=0.0, use_henke=False, xp=np, *, bonding_charge=True
):
    """Tabulate :func:`chi_g` and ``U_g/m_e`` for several reflections at once.

    ``chi_g`` is linear in the per-atom form factor
    ``F_i(g, E) = f0_i(g) + f'_i(E) + i f''_i(E)`` (or ``f0_i(g)`` alone when
    no anomalous correction applies), and ``f'``/``f''`` depend only on the
    element and energy. ``U_g`` is the static potential and uses ``f0`` only.
    Grouping the basis by element,

        S(g, E) = DWF(g) [c_g + sum_el P_el(g) (f'_el(E) + i f''_el(E))]
        acc(g)  = DWF(g)/g**2 a_g

    with ``P_el(g) = sum_{i in el} exp(i 2 pi hkl.R_i)``,
    ``c_g = sum_el P_el f0_el(g)`` and ``a_g = sum_el P_el (Z_el - f0_el(g))``.
    Then ``chi_g = -r_e lambda**2 S / (pi V_cell)`` and
    ``U_g/m_e = 4 pi e**2 acc / (V_cell m_e c**2)``, exactly as
    :func:`chi_g`/:func:`U_g`. The anomalous tables are read once per element
    for every reflection, and the per-energy arithmetic runs on ``xp`` (CuPy on
    a GPU), in float64. Only summation order differs from the per-atom
    functions, so results agree to float64 rounding; NaN outside the
    Chantler range propagates the same way.

    Parameters
    ----------
    crystal
        Catalog crystal key.
    hkl_list
        Sequence of three Miller indices per reflection.
    photon_E_eV
        One-dimensional photon energies in eV.
    B_ang2
        Isotropic Debye--Waller ``B`` factor in square angstroms.
    use_henke
        Include anomalous corrections for every element (edge-prone elements
        always carry them).
    xp
        Array module for the energy arithmetic.
    bonding_charge
        Add the measured bonding-charge correction ``dF`` to ``c_g`` and
        subtract it from ``a_g``, exactly as :func:`chi_g`/:func:`U_g`.

    Returns
    -------
    chi_re, chi_im, u_re, u_im
        ``(N_hkl, N_E)`` float64 ``xp`` arrays: dimensionless ``chi_g`` and
        dimensionless ``U_g/m_e``.

    Validation: line-reflection-coupling-tables, bonding-charge-structure-factors
    """
    info = CRYSTALS[crystal]
    basis = info["basis"]
    E_host = np.asarray(photon_E_eV, dtype=np.float64)
    E = xp.asarray(E_host)
    dispersive = {}
    for el, _R in basis:
        if el not in dispersive and (use_henke or el in _EDGE_PRONE):
            fp, fpp = henke_dispersion(el, E_host)
            dispersive[el] = (xp.asarray(fp), xp.asarray(fpp))
    tables = coupling_tables(info, hkl_list, E, B_ang2, dispersive, bonding_charge, xp)
    if tables is not None:
        return tables
    chi_scale = -R_E_ANG * (HC_EV_ANG / E) ** 2 / (np.pi * info["V_cell"])
    u_scale = 4.0 * np.pi * E2_EV_ANG / info["V_cell"] / M_E_EV
    # Per-reflection scalars on the host, then whole-table array operations.
    # Each element follows the row fill's operation order, preserving its bits
    # without issuing several device operations per reflection (#1200).
    n_hkl = len(hkl_list)
    dwf = np.empty(n_hkl)
    u_coef = np.empty(n_hkl)
    c_parts = np.empty((2, n_hkl))
    a_parts = np.empty((2, n_hkl))
    w_parts = {el: np.empty((2, n_hkl)) for el in dispersive}
    for i, hkl in enumerate(hkl_list):
        hkl = np.asarray(hkl, dtype=float)
        _, g = reciprocal_g_vector(hkl, info["lattice"])
        dwf[i] = debye_waller(g, B_ang2)
        u_coef[i] = u_scale * (dwf[i] / g**2)
        weights = {}
        for el, R in basis:
            weights[el] = weights.get(el, 0.0) + np.exp(1j * 2.0 * np.pi * np.dot(hkl, R))
        c = sum(w * cromer_mann_f0(el, g) for el, w in weights.items())
        a = sum(w * (Z_TABLE[el] - cromer_mann_f0(el, g)) for el, w in weights.items())
        if bonding_charge:
            delta = bonding_charge_correction(crystal, hkl)
            c, a = c + delta, a - delta
        c_parts[:, i] = np.real(c), np.imag(c)
        a_parts[:, i] = np.real(a), np.imag(a)
        for el in w_parts:
            w_parts[el][:, i] = weights[el].real, weights[el].imag
    shape = (n_hkl, E.size)
    s_re = xp.empty(shape, dtype=np.float64)
    s_im = xp.empty(shape, dtype=np.float64)
    s_re[...] = xp.asarray(c_parts[0])[:, None]
    s_im[...] = xp.asarray(c_parts[1])[:, None]
    # Elements in basis order, as the per-row weights dict iterated them.
    for el in dict.fromkeys(el for el, _ in basis):
        if el not in dispersive:
            continue
        fp, fpp = (v[None, :] for v in dispersive[el])
        w_re, w_im = (xp.asarray(v)[:, None] for v in w_parts[el])
        term = w_re * fp
        term -= w_im * fpp
        s_re += term
        term = w_im * fp
        term += w_re * fpp
        s_im += term
        del term
    # chi_scale * (dwf * s); IEEE products commute, so in place is exact.
    dwf_d = xp.asarray(dwf)[:, None]
    for s in (s_re, s_im):
        s *= dwf_d
        s *= chi_scale[None, :]
    u_tables = []
    for part in a_parts:
        u = xp.empty(shape, dtype=np.float64)
        u[...] = xp.asarray(u_coef * part)[:, None]
        u_tables.append(u)
    return s_re, s_im, u_tables[0], u_tables[1]


def emission_coupling_tables(crystal, hkl_list, photon_E_eV, B_ang2=0.0, use_henke=False, xp=np):
    """Couplings for the line resonant on ``g(hkl)``, in the kernels' phase convention.

    The line ``omega = v.g / (1 - n_hat.v)`` emits ``k = k0 - g`` from a
    virtual photon ``k0`` with ``omega = k0.v``: its momentum transfer is
    ``-g``. In this module's ``exp(+i omega t)`` convention, where
    ``f' + i f''`` (``f'' > 0``) and ``S(q) = sum F exp(+i q.R)`` is the
    amplitude for transfer ``q``, that line couples to ``chi(-hkl)`` and
    ``U(-hkl)``. The spectrum kernels sum the conjugate field,
    ``exp{i[omega t - (k + g).r]}``, so the coefficients they need are

        conj(chi(-hkl)),  conj(U(-hkl)) = U(hkl).

    ``U`` carries no ``f''`` and is unchanged. ``conj(chi(-hkl))`` equals
    ``chi(hkl)`` with ``f''`` negated: it differs from ``chi(hkl)`` in modulus
    only for a noncentrosymmetric crystal with ``f'' != 0`` (Bijvoet pairs).
    With ``f'' = 0`` the returned tables equal :func:`reflection_coupling_tables`
    at ``+hkl`` exactly.

    Returns ``(chi_re, chi_im, u_re, u_im)`` as :func:`reflection_coupling_tables`.

    Validation: line-energy-dispersion
    """
    mates = [-np.asarray(hkl, dtype=float) for hkl in hkl_list]
    chi_re, chi_im, u_re, u_im = reflection_coupling_tables(
        crystal, mates, photon_E_eV, B_ang2, use_henke, xp=xp
    )
    # In-place negation is exact and keeps no second copy per table.
    xp.negative(chi_im, out=chi_im)
    xp.negative(u_im, out=u_im)
    return chi_re, chi_im, u_re, u_im


# ---- absorption length ------------------------------------------------------
def absorption_length_ang(element, photon_E_eV, number_density_per_ang3):
    """
    Return the Beer-Lambert intensity attenuation length in Angstrom.

    Starting from ``I(z) = I(0) exp(-mu z)`` and the Henke imaginary
    refractive-index coefficient
    ``beta = r_e lambda**2 n f2 / (2 pi)``, this uses
    ``mu = 2 k beta = 2 r_e lambda n f2`` with ``k = 2 pi / lambda``.
    The assumptions are a homogeneous elemental medium, passive attenuation,
    and positive photon energy in the tabulated Henke range. For compounds,
    inverse lengths add through ``sum_i n_i f2_i``. As ``n`` or ``f2`` tends
    to zero, ``mu`` tends to zero and the returned length diverges.

    Outside the Chantler table range, including at the wide bremsstrahlung
    grid's 0 eV bin, ``henke_dispersion`` returns NaN and this function
    therefore returns NaN. Downstream ``nan_to_num`` policy handles those
    out-of-domain bins. The ``errstate`` guard only suppresses the associated
    divide-by-zero and invalid-value warnings; the derivation above applies to
    positive energies inside the tabulated range.

    Parameters
    ----------
    element
        Element symbol.
    photon_E_eV
        Scalar or array photon energy in eV.
    number_density_per_ang3
        Element number density in atoms per cubic angstrom.

    Returns
    -------
    numpy.ndarray
        Beer--Lambert intensity attenuation length in angstroms, shaped like
        ``photon_E_eV``.

    Validation: absorption-length
    """
    _, f2 = henke_dispersion(element, photon_E_eV)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = HC_EV_ANG / photon_E_eV
        beta_idx = R_E_ANG * lam**2 / (2.0 * np.pi) * number_density_per_ang3 * f2
        k = 2.0 * np.pi / lam
        mu = 2.0 * k * beta_idx  # 1/Angstrom
        return 1.0 / mu


def crystal_absorption_length_ang(crystal, photon_E_eV):
    """
    Beer--Lambert attenuation length [Angstrom] of a catalog crystal, summing
    the inverse lengths of its basis elements.

    `absorption_length_ang` is elemental; its own docstring states the compound
    rule, that inverse lengths add through ``sum_i n_i f2_i``. This applies that
    rule to a `CRYSTALS` entry, taking each element's number density from the
    basis occupancy of the unit cell, ``n_i = N_i / V_cell``. For a
    single-element crystal it reduces exactly to the elemental call at
    ``n = len(basis) / V_cell``.

    Out-of-range energies propagate NaN from `henke_dispersion`, as in the
    elemental function.

    Parameters
    ----------
    crystal
        Key into `CRYSTALS`.
    photon_E_eV
        Scalar or array photon energy in eV.

    Returns
    -------
    numpy.ndarray
        Attenuation length in angstroms, shaped like ``photon_E_eV``.

    Validation: absorption-length
    """
    info = CRYSTALS[crystal]
    counts: dict[str, int] = {}
    for element, _ in info["basis"]:
        counts[element] = counts.get(element, 0) + 1
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_mu = sum(
            1.0 / absorption_length_ang(element, photon_E_eV, n_sites / info["V_cell"])
            for element, n_sites in counts.items()
        )
        return 1.0 / inv_mu


# ---- complex refractive index (grazing-incidence optics) --------------------
def optical_constants(element, photon_E_eV, number_density_per_ang3):
    """
    Complex refractive index n = 1 - delta - i*beta of a material, from the
    element's Henke/Chantler anomalous scattering factors f'(E), f''(E)
    (`atomic_form_factors.henke_dispersion`), the Henke convention
    f1 = Z + f' (forward-scattering factor):

        delta(E) = (r_e lambda^2 / 2 pi) * n_atomic * f1(E),   f1 = Z + f'(E)
        beta(E)  = (r_e lambda^2 / 2 pi) * n_atomic * f2(E)

    Standard result, e.g. Als-Nielsen & McMorrow, "Elements of Modern X-ray
    Physics" 2nd ed., Ch. 3 (index of refraction from the atomic scattering
    factor); equivalently Attwood & Sakdinawat, "X-Rays and Extreme Ultraviolet
    Radiation" 2nd ed., Ch. 3. Same r_e, lambda, 2*pi normalization as this
    module's `absorption_length_ang`, whose `beta_idx` IS this beta -- that
    function's mu = 2 k beta is the textbook absorption coefficient, so
    beta computed here reproduces it exactly (limiting-case cross-check).

    element : str element symbol.
    photon_E_eV : float or array, photon energy [eV].
    number_density_per_ang3 : float, atomic number density [1/Angstrom^3].

    Returns (delta, beta), each shaped like photon_E_eV. Out-of-range energies
    (see henke_dispersion) return NaN, consistent with the rest of the module.

    Limiting case: f2 -> 0 (far from any edge, fully non-absorbing idealization)
    gives beta -> 0, the lossless dielectric limit used by `Grating.reflectivity`'s
    total-external-reflection / power-law-falloff checks.

    Validation: grazing-optical-constants
    """
    fp, f2 = henke_dispersion(element, photon_E_eV)
    f1 = Z_TABLE[element] + fp
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = HC_EV_ANG / np.asarray(photon_E_eV, float)  # wavelength [Angstrom]
        pref = R_E_ANG * lam**2 / (2.0 * np.pi) * number_density_per_ang3
        delta = pref * f1
        beta = pref * f2
    return delta, beta


# ---- crystal orientation ----------------------------------------------------
def _rotation_between(u_hat, t_hat):
    """Minimal rotation matrix R such that R @ u_hat = t_hat (unit vectors)."""
    c = float(np.dot(u_hat, t_hat))
    axis = _cross3(u_hat, t_hat)
    s = np.linalg.norm(axis)
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        # antiparallel: 180 deg about any axis perpendicular to u_hat
        tmp = np.array([1.0, 0.0, 0.0]) if abs(u_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = _cross3(u_hat, tmp)
        axis /= np.linalg.norm(axis)
        K = np.array(
            [
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ]
        )
        return np.eye(3) + 2.0 * K @ K
    axis = axis / s
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _orientation_R(
    lattice,
    beam_uvw,
    azimuth_rad,
    recip_miscut_rad: tuple[float, float] | None = None,
    surface_hkl: tuple[int, int, int] | None = None,
):
    """Orient a crystal cut onto sample +z, then apply a right-handed roll.

    Source: reciprocal-lattice geometry and Rodrigues rotation. A direct
    ``beam_uvw`` axis and a reciprocal ``surface_hkl`` normal are mutually
    exclusive. Assumes unit sample +z is the slab normal. In an orthogonal
    one-axis cell both cut spellings give the same rotation; with no cut,
    azimuth, or miscut the construction-frame default returns ``None``.

    Validation: surface-hkl-orientation
    """
    if beam_uvw is not None and surface_hkl is not None:
        raise ValueError("beam_uvw and surface_hkl are mutually exclusive")

    R = None
    if beam_uvw is not None:
        u, v, w = np.asarray(beam_uvw, dtype=float)
        a1, a2, a3 = _direct_lattice_vectors(lattice)
        axis = u * a1 + v * a2 + w * a3
        R = _rotation_between(axis / np.linalg.norm(axis), np.array([0.0, 0.0, 1.0]))
    elif surface_hkl is not None:
        axis, axis_norm = reciprocal_g_vector(surface_hkl, lattice)
        R = _rotation_between(axis / axis_norm, np.array([0.0, 0.0, 1.0]))
    if azimuth_rad:
        ca, sa = np.cos(azimuth_rad), np.sin(azimuth_rad)
        Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
        R = Rz if R is None else Rz @ R
    if recip_miscut_rad is not None:
        mp, ma = recip_miscut_rad
        if mp:
            st, ct = np.sin(mp), np.cos(mp)
            miscut_dir = np.array([st * np.cos(ma), st * np.sin(ma), ct])
            R_miscut = _rotation_between(np.array([0.0, 0.0, 1.0]), miscut_dir)
            R = R_miscut if R is None else R_miscut @ R
    return R


# ---- reflection ranking -----------------------------------------------------
def _reflection_families(crystal, E_ref_eV, B_ang2, use_henke, g_max_invang, *, rounded_key=None):
    """Reflections with ``|g| <= g_max`` grouped as symmetry families.

    Members share ``(|g|, |S(g)| exp(-W) / g^2)`` to rounding, the
    space-group-free grouping of :func:`dominant_reflections`. Returns
    ``{(|g|, metric): [(h, k, l), ...]}``.

    Fiber texture retains only integer multiples of the primitive reciprocal
    surface axis, before applying thermal factors. An invertible reciprocal
    basis preserves collinearity: h B parallel a B iff h parallel a. Assumes
    uniform grain azimuths and the catalog's axial coherent-line model; an
    absent texture leaves the full single-crystal enumeration unchanged.
    Source/limits: docs/physics/materials/reflection-selection.md#fiber-texture
    (fiber candidate domain); basal axis gives (00l), either axis sign agrees.

    Validation: reflection-yield-tolerance-selector
    """
    info = CRYSTALS[crystal]
    args = (info, E_ref_eV, B_ang2, use_henke, g_max_invang)
    if (fams := reflection_families(*args, rounded_key=rounded_key)) is not None:
        return fams
    B = _reciprocal_basis(info["lattice"])
    if info.get("texture") == "fiber":
        axis = np.asarray(reduce_indices(info["texture_axis_hkl"]), dtype=float)
        count = int(np.floor(g_max_invang / np.linalg.norm(axis @ B)))
        hkl = np.arange(-count, count + 1)[:, None] * axis
    else:
        a_vecs = _direct_lattice_vectors(info["lattice"])
        # exact per-axis index bounds: |h_i| <= g_max |a_i| / 2 pi
        nmax = [int(np.floor(g_max_invang * np.linalg.norm(a) / (2.0 * np.pi))) for a in a_vecs]
        grids = np.meshgrid(*(np.arange(-n, n + 1) for n in nmax), indexing="ij")
        hkl = np.column_stack([G.ravel() for G in grids]).astype(float)
    g_vec = hkl @ B
    g_mag = np.linalg.norm(g_vec, axis=1)
    keep = (g_mag > 1e-9) & (g_mag <= g_max_invang)
    hkl, g_mag = hkl[keep], g_mag[keep]

    # |S(g)| with the per-element form-factor policy, vectorized over hkl
    dwf = debye_waller(g_mag, B_ang2)
    F_el = {}
    for el in {el for el, _ in info["basis"]}:
        F_el[el] = _atom_F(el, g_mag, E_ref_eV, use_henke)
    S = np.zeros(g_mag.shape, dtype=complex)
    for el, R_frac in info["basis"]:
        S += F_el[el] * np.exp(2j * np.pi * (hkl @ R_frac)) * dwf
    metric = np.abs(S) / g_mag**2

    return group_reflections(hkl, g_mag, metric)


def dominant_reflections(
    crystal,
    n_families=4,
    E_ref_eV=1000.0,
    B_ang2=0.0,
    use_henke=False,
    g_max_invang=8.0,
    representatives_only=False,
):
    """
    Automatically select the strongest reflection FAMILIES of a crystal,
    Zhai-style (their Table 5 keeps the four planes of largest ``abs(chi_g)``
    per crystal). Ranking by coupling does not bound the omitted line yield.
    On the #642 scenes, against a reference converged at ``|g| <= 30`` 1/Angstrom,
    four families miss 61 % (Si 300 keV) and 78 % (MoS2 on Si, 30 keV) of the
    0.5--10 keV incoherent line yield (#1143, #1173). Weak high-order lines are
    numerous, and their resonance ``E ~ v.g`` is low wherever ``g`` is nearly
    transverse to the beam.

    Enumerates reciprocal vectors with ``abs(g) <= g_max_invang`` and ranks by
    ``abs(S(g))*exp(-W)/g**2``, which is proportional to ``abs(chi_g)`` at each
    reflection's own line
    energy (omega_res scales with g, and chi ~ S/omega^2). Symmetry-
    equivalent members are grouped by identical reciprocal magnitudes and metrics -- no explicit
    space-group code needed -- and ALL members of the top n_families are
    returned as a sorted list of (h, k, l) tuples (including Friedel mates).
    Set ``representatives_only`` to return one deterministic member per ranked
    family, useful when each family should appear once in a visualization.

    Catalog fiber texture restricts candidates to reciprocal vectors parallel
    to its surface axis before ranking: HOPG and pyrolytic h-BN use only (00l).

    Parameters
    ----------
    crystal
        Catalog crystal key.
    n_families
        Maximum number of ranked symmetry families.
    E_ref_eV
        Reference photon energy in eV for anomalous form factors.
    B_ang2
        Isotropic Debye--Waller ``B`` factor in square angstroms.
    use_henke
        Include anomalous form-factor corrections.
    g_max_invang
        Maximum reciprocal-vector magnitude in inverse angstroms.
    representatives_only
        Return one deterministic member per family instead of all mates.

    Returns
    -------
    list of tuple
        Miller-index triples ordered by decreasing family strength.

    Notes
    -----
    The ranking metric ``abs(S) exp(-W) / g**2`` is also, up to an ``O(1)``
    geometric factor, the photon Born parameter ``D`` of each reflection, so
    weaker (higher-order) families are more kinematic. The scope of the line
    model for high-order sets is ledgered separately.

    Validation: cxr-high-order-kinematic-scope
    """
    fams = _reflection_families(crystal, E_ref_eV, B_ang2, use_henke, g_max_invang)
    ranked = sorted(fams.items(), key=lambda kv: -kv[0][1])

    out = []
    for (_, m), members in ranked[:n_families]:
        if m < 1e-9 * ranked[0][0][1]:
            break  # forbidden/negligible families
        ordered = sorted(members)
        out.extend([ordered[-1]] if representatives_only else ordered)
    return out


KINEMATIC_DYN_LIMIT = 1e-2
KINEMATIC_EXTINCTION_RATIO_LIMIT = 1.0


def kinematic_validity(
    photon_E_eV: float,
    chi_abs: float,
    detuning_inv_ang2: float,
    thickness_ang: float,
    absorption_length_ang: float,
) -> dict[str, float | bool]:
    """Photon-side Born screening parameters, with lengths in angstroms.

    Source: Feranchuk et al. (2000), photon eigenmode reproduced in
    Zhai et al. (2025), SI Eq. (3),
    coupling ``omega**2 |chi_g| / |k_g**2 - omega**2|``; two-beam exchange
    scale from the resonant coupled-wave rate ``omega |chi_g| / 2``.
    Here ``omega = E / (hbar c)`` is an inverse length, not a frequency.
    Assumes a homogeneous crystal, scalar unit-polarization coupling and
    vacuum photon detuning. This ports the offline audit; it is a screening
    diagnostic, not a dynamical-diffraction solver or an error bound.

    ``dyn >= 0.01`` flags photon mixing; ``extinction_ratio <= 1`` flags a
    thickness/absorption path long enough for Bragg exchange. These are
    separate diagnostics; a runtime warning requires both. The latter does
    not establish that a reflection is on Bragg. Mosaic domain sizes, electron channeling,
    recoil, scattered trajectories and refracted photon directions are
    outside this envelope. Thresholds are audit policy, not paper constants.

    Limits: zero coupling gives dyn=0 and infinite extinction length;
    zero thickness gives infinite extinction ratio; exact zero detuning
    with nonzero coupling gives infinite dyn. Positive infinity is allowed
    for absorption length (no absorption); all other inputs must be finite.

    Validation: kinematic-validity-envelope
    """
    values = (photon_E_eV, chi_abs, detuning_inv_ang2, thickness_ang)
    if not all(np.isfinite(v) for v in values):
        raise ValueError("kinematic validity inputs must be finite")
    if photon_E_eV <= 0 or chi_abs < 0 or thickness_ang < 0:
        raise ValueError("energy must be positive; coupling and thickness nonnegative")
    if np.isnan(absorption_length_ang) or absorption_length_ang <= 0:
        raise ValueError("absorption length must be positive")
    omega = photon_E_eV / HBARC_EV_ANG
    detuning = abs(detuning_inv_ang2)
    dyn = (
        0.0 if chi_abs == 0 else (float("inf") if detuning == 0 else omega**2 * chi_abs / detuning)
    )
    extinction = float("inf") if chi_abs == 0 else 2.0 / (omega * chi_abs)
    effective = min(thickness_ang, absorption_length_ang)
    ratio = float("inf") if effective == 0 else extinction / effective
    return {
        "dyn": float(dyn),
        "extinction_length_ang": float(extinction),
        "absorption_length_ang": float(absorption_length_ang),
        "extinction_ratio": float(ratio),
        "photon_mixing": bool(dyn >= KINEMATIC_DYN_LIMIT),
        "extinction_reachable": bool(ratio <= KINEMATIC_EXTINCTION_RATIO_LIMIT),
    }
