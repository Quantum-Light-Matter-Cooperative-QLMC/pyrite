"""NumPy-side lookups and dispatch for the Rust crystal reflection kernels."""

import numpy as np

from ._structure_factors import _native_crystal_math, _native_float, _packed_bonding_table

_COUPLING_SITES = ("blas_dot", "blas_gemv", "numpy_complex_mul", "numpy_exp", "numpy_scalar_square")
_POTENTIAL_SITES = _COUPLING_SITES
_FAMILY_SITES = (
    "blas_dot",
    "blas_gemv",
    "blas_gemm",
    "numpy_complex_mul",
    "numpy_exp",
    "numpy_complex_abs",
    "numpy_complex_rhs_elision",
)


def _basis_inputs(basis):
    elements = tuple(dict.fromkeys(el for el, _ in basis))
    element_ids = {el: i for i, el in enumerate(elements)}
    positions = np.asarray([p for _, p in basis], dtype=np.float64).reshape(-1, 3)
    indices = np.asarray([element_ids[el] for el, _ in basis], dtype=np.int64)
    return elements, positions, indices


def reflection_potentials(key, hkls, B_ang2, *, bonding_charge=True):
    """Return batched reciprocal magnitudes and scalar `U_g` values, or defer."""
    if (
        not isinstance(hkls, (list, tuple, np.ndarray))
        or not _native_float(B_ang2)
        or not _native_crystal_math(*_POTENTIAL_SITES)
    ):
        return None
    try:
        hkl = np.asarray(hkls)
    except (TypeError, ValueError):
        return None
    if hkl.ndim != 2 or hkl.shape[1] != 3 or hkl.dtype.kind not in "iuf":
        return None
    hkl = np.ascontiguousarray(hkl, dtype=np.float64)
    if not hkl.size or not np.isfinite(hkl).all():
        return None

    from numba import get_num_threads

    from pyrite import _native

    from . import crystal

    info = crystal.CRYSTALS[key]
    g = _native.materials_reflection_magnitudes(hkl, crystal._reciprocal_basis(info["lattice"]))
    if not ((g >= 1e-150) & (g < 1e150)).all() or (
        B_ang2 < 0 and -B_ang2 * (float(g.max()) / (4 * np.pi)) ** 2 > 700
    ):
        return None
    elements, positions, indices = _basis_inputs(info["basis"])
    # xraydb accumulates its coefficients in the same order for every |g|.
    # The calibrated exp site covers the vector call and scalar reference.
    factors = [(float(crystal.Z_TABLE[el]), crystal.cromer_mann_f0(el, g)) for el in elements]
    bonding = None
    if bonding_charge:
        table = info.get("bonding_dF")
        bonding = (
            _packed_bonding_table(table)
            if table
            else (np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.complex128))
        )
    return g, _native.materials_reflection_potentials(
        hkl,
        g,
        positions,
        indices,
        factors,
        B_ang2,
        info["V_cell"],
        4.0 * np.pi * crystal.E2_EV_ANG,
        bonding,
        threads=get_num_threads(),
    )


def coupling_tables(info, hkl_list, energy, B_ang2, dispersive, bonding_charge, xp):
    if (
        xp is not np
        or energy.ndim != 1
        or not _native_float(B_ang2)
        or not _native_crystal_math(*_COUPLING_SITES)
    ):
        return None
    try:
        hkl = np.ascontiguousarray(hkl_list, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if hkl.shape != (len(hkl_list), 3) or not np.all(np.isfinite(hkl)):
        return None

    from pyrite import _native

    from . import crystal

    basis = crystal._reciprocal_basis(info["lattice"])
    g_mag = _native.materials_reflection_magnitudes(hkl, basis)
    elements, positions, indices = _basis_inputs(info["basis"])
    factors = [
        (float(crystal.Z_TABLE[el]), crystal.cromer_mann_f0(el, g_mag), dispersive.get(el))
        for el in elements
    ]
    bonding = None
    if bonding_charge:
        table = info.get("bonding_dF")
        bonding = (
            _packed_bonding_table(table)
            if table
            else (np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.complex128))
        )
    return tuple(
        _native.materials_reflection_coupling_tables(
            hkl,
            g_mag,
            positions,
            indices,
            factors,
            np.ascontiguousarray(energy),
            B_ang2,
            info["V_cell"],
            bonding,
        )
    )


def reflection_families(info, E_ref_eV, B_ang2, use_henke, g_max_invang, *, rounded_key=None):
    if (
        not _native_float(B_ang2)
        or not _native_float(g_max_invang)
        or g_max_invang < 0
        or not _native_crystal_math(*_FAMILY_SITES)
    ):
        return None

    from pyrite import _native

    from . import crystal

    lattice = info["lattice"]
    basis = crystal._reciprocal_basis(lattice)
    if info.get("texture") == "fiber":
        axis = np.asarray(crystal.reduce_indices(info["texture_axis_hkl"]), dtype=np.float64)
        hkl, g_mag = _native.materials_reflection_candidates(basis, g_max_invang, axis=axis)
    else:
        direct = np.asarray(crystal._direct_lattice_vectors(lattice))
        hkl, g_mag = _native.materials_reflection_candidates(basis, g_max_invang, direct=direct)
    elements, positions, indices = _basis_inputs(info["basis"])
    factors = [crystal._atom_F(el, g_mag, E_ref_eV, use_henke) for el in elements]
    if any(factor.dtype != np.complex128 or factor.shape != g_mag.shape for factor in factors):
        return None
    packed = np.column_stack(factors) if factors else np.empty((g_mag.size, 0), dtype=complex)
    metric = _native.materials_reflection_metrics(hkl, g_mag, positions, indices, packed, B_ang2)
    if rounded_key is None:
        return group_reflections(hkl, g_mag, metric)
    return group_reflections(hkl, g_mag, metric, rounded_key=rounded_key)


def reciprocal_g_vectors(hkls, lattice):
    """Reciprocal-lattice vectors of many reflections at once.

    Returns an ``(N, 3)`` float64 array whose row ``i`` is bit-identical to
    the ``g_vec`` of :func:`~pyrite.materials.crystal.reciprocal_g_vector` for
    ``hkls[i]``: under the native gate one ``pyrite._native`` call projects
    every row with the same per-row operations the scalar binding performs
    (``materials_reflection_vectors``), and every other input keeps the
    per-row loop.

    Parameters
    ----------
    hkls
        Sequence of three Miller indices per reflection.
    lattice
        Lattice mapping containing cell lengths in angstroms and angles in
        degrees.

    Returns
    -------
    numpy.ndarray
        ``(N, 3)`` reciprocal-lattice vectors in inverse angstroms.
    """
    from . import crystal

    if not isinstance(hkls, np.ndarray):
        hkls = list(hkls)
    if len(hkls) == 0:
        return np.empty((0, 3), dtype=float)
    try:
        hkl = np.asarray(hkls, dtype=float)
    except (TypeError, ValueError):
        hkl = None
    if (
        hkl is not None
        and hkl.ndim == 2
        and hkl.shape[1] == 3
        and np.all(np.isfinite(hkl))
        and _native_crystal_math("blas_dot", "blas_gemv")
        and crystal._native_lattice_args(lattice) is not None
    ):
        from pyrite import _native

        return np.ascontiguousarray(
            _native.materials_reflection_vectors(
                np.ascontiguousarray(hkl), crystal._reciprocal_basis(lattice)
            )
        )
    return np.array([crystal.reciprocal_g_vector(hkl, lattice)[0] for hkl in hkls])


def group_reflections(hkl, g_mag, metric, *, rounded_key=None):
    """Group symmetry mates by rounded magnitude and metric in enumeration order."""
    # Whole-array conversion gives the same Python floats and ints as the
    # per-element ``float``/``int`` (``astype`` truncates toward zero like
    # ``int`` on the finite indices), so keys and their order are unchanged.
    rows = np.asarray(hkl).astype(np.int64).tolist()
    gs = np.asarray(g_mag).tolist()
    ms = np.asarray(metric).tolist()
    fams = {}
    setdefault = fams.setdefault
    if rounded_key is None:
        for row, g, m in zip(rows, gs, ms, strict=True):
            setdefault((round(g, 6), round(m, 9)), []).append(tuple(row))
    else:
        for row, g, m in zip(rows, gs, ms, strict=True):
            setdefault(rounded_key(g, m), []).append(tuple(row))
    return fams
