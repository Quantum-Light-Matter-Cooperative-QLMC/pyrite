"""Rust dispatch of the channeling-emission numerics.

Under ``PYRITE_KERNEL_BACKEND=rust`` the emission helpers of :mod:`.emission`
route to their ``pyrite._native`` twins. The quantum-channeling family holds
its twins to bounded parity (per-quantity bounds documented beside each
test); a twin that reaches a build-dependent rounding site routes only where
:func:`pyrite._util.kernel_backend.native_rounding_verified` reproduces it.
Each helper falls back to the NumPy/SciPy reference otherwise, so
:mod:`.emission` keeps its reference code unchanged.
"""

import numpy as np
from scipy.special import wofz


def faddeeva(z):
    """``w(z) = exp(-z^2) erfc(-i z)`` on a complex128 array.

    The Rust twin of :func:`scipy.special.wofz` follows the SciPy build's
    fused multiply-adds, so it routes only where the ``scipy`` rounding site
    is reproduced; elsewhere, and under ``numba``, SciPy evaluates it.
    """
    from ..._util.kernel_backend import kernel_backend, native_rounding_verified

    if kernel_backend() == "rust" and native_rounding_verified("scipy"):
        from pyrite._native import special_wofz

        return special_wofz(np.asarray(z, order="C"))
    return wofz(z)


def rate_members(catalog):
    """Pack block indices and member columns into one CSR layout per catalog."""
    offsets = np.empty(catalog.size + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum([len(lower) for lower, _, _ in catalog.members], out=offsets[1:])
    columns = tuple(
        np.concatenate([member[i] for member in catalog.members], dtype=dtype)
        if catalog.members
        else np.empty(0, dtype=dtype)
        for i, dtype in enumerate((np.int64, np.int64, np.complex128))
    )
    return np.ascontiguousarray(catalog.block, dtype=np.int64), offsets, *columns


def catalog_pack(catalog):
    """Cache the line-member and line-group CSR arrays together."""
    groups = catalog.groups
    sizes = np.array([group.lines.size for group in groups], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(sizes)))
    matrix_offsets = np.concatenate(([0], np.cumsum(sizes**2)))

    def flatten(name, dtype):
        return (
            np.concatenate([getattr(group, name).ravel() for group in groups], dtype=dtype)
            if groups
            else np.empty(0, dtype=dtype)
        )

    members = flatten("lines", np.int64)
    exponents = np.empty(len(groups))
    for i, group in enumerate(groups):
        strength = catalog.strength_per_ang[group.lines]
        exponents[i] = np.dot(strength, catalog.gamma_exponent[group.lines]) / strength.sum()
    return rate_members(catalog), (
        offsets,
        matrix_offsets,
        members,
        catalog.kind[members].astype(np.int64),
        flatten("amplitude", np.complex128),
        flatten("eigenvalues", np.complex128),
        flatten("right", np.complex128),
        flatten("left", np.complex128),
        np.array([group.hbar_v_eV_ang for group in groups], dtype=float),
        exponents,
    )


def rates(catalog, rho):
    """Return all line rates in one native call, or ``None`` under ``numba``."""
    from ..._util.kernel_backend import kernel_backend

    if kernel_backend() != "rust":
        return None
    from numba import get_num_threads

    from pyrite import _native

    return _native.quantum_emission_rates(
        np.ascontiguousarray(rho, dtype=np.complex128),
        *catalog._native_pack[0],
        threads=get_num_threads(),
    )


def kind_spectra(catalog, energies, yields, denom, kinematic, sigma_gamma_rel):
    """Assemble the three spectra where native SciPy rounding is verified."""
    from ..._util.kernel_backend import kernel_backend, native_rounding_verified

    if kernel_backend() != "rust" or not native_rounding_verified("scipy"):
        return None
    from numba import get_num_threads

    from pyrite import _native

    threads = get_num_threads()
    modes = _native.quantum_emission_modes(
        *catalog._native_pack[1],
        np.ascontiguousarray(yields, dtype=float) if catalog.groups else np.empty(0),
        denom,
        kinematic,
        sigma_gamma_rel,
        threads=threads,
    )
    line, capture, free_free = _native.quantum_emission_kind_spectra(
        energies.ravel(), *modes, threads=threads
    )
    return (
        line.reshape(energies.shape),
        capture.reshape(energies.shape),
        free_free.reshape(energies.shape),
    )


def _spectrum_modes(catalog, yields, denom, kinematic, sigma_gamma_rel):
    """Pack lab-frame group modes and the weights of the emitting kinds."""
    offsets = np.empty(len(catalog.groups) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum([group.lines.size for group in catalog.groups], out=offsets[1:])
    masks = np.empty(len(catalog.groups), dtype=np.int64)
    centre = np.empty(offsets[-1])
    hwhm = np.empty_like(centre)
    sigma = np.empty_like(centre)
    weights = np.zeros((centre.size, 3), dtype=np.complex128)
    yields = np.asarray(yields)
    for i, group in enumerate(catalog.groups):
        sl = slice(offsets[i], offsets[i + 1])
        members = group.lines
        kinds = catalog.kind[members]
        group_yields = yields[members]
        mode_centre, mode_hwhm, weight = group.modes(group_yields)
        centre[sl] = mode_centre / denom
        hwhm[sl] = mode_hwhm / denom
        strength = catalog.strength_per_ang[members]
        exponent = float(np.dot(strength, catalog.gamma_exponent[members]) / strength.sum())
        sigma[sl] = np.abs(centre[sl] * (kinematic + exponent)) * float(sigma_gamma_rel)
        if np.all(kinds == kinds[0]):
            kind = int(kinds[0])
            masks[i] = 1 << kind
            weights[sl, kind] = weight
        else:
            masks[i] = 0
            for kind in np.unique(kinds):
                masks[i] |= 1 << int(kind)
                weights[sl, kind] = group.modes(group_yields, emitting=kinds == kind)[2]
    return offsets, masks, centre, hwhm, sigma, weights.ravel()


def coherence_entries(solver, pairs, by_pair):
    """The jump entries of every line group's generator; ``None`` under ``numba``.

    Under ``rust`` one native call evaluates ``<f_k'|J(|f_k><i_k|)|i_k'>`` for
    every group column ``k`` and member block ``k'``. A single-entry density
    has one source block ``b``, so the FFT round trip along the cell axis
    reduces to a circular shift of ``Kc = ifft(cell_kernel, axis=0)``, and
    each entry is one ``n_grid^2`` bilinear form instead of a full jump.
    Returns ``{key: (members, columns) matrix}`` without the diagonal
    detuning and loss terms.
    """
    from ..._util.kernel_backend import kernel_backend

    if kernel_backend() != "rust" or not by_pair:
        return None
    from numba import get_num_threads

    from pyrite import _native

    ops = solver._operators(restricted=False)
    keys = list(by_pair)
    counts = np.array([len(by_pair[k]) for k in keys], dtype=np.int64)
    blocks_of = [[pairs[j]["block"] for j in by_pair[k]] for k in keys]
    flat = _native.quantum_coherence_transfer(
        np.ascontiguousarray(ops.to_grid),
        np.ascontiguousarray(ops.from_grid),
        np.ascontiguousarray(ops.keep),
        np.ascontiguousarray(np.fft.ifft(ops.cell_kernel, axis=0)),
        solver._scale / float(solver.n_grid) ** 2,
        np.repeat(np.array([k[1] for k in keys], dtype=np.int64), counts),
        np.repeat(np.array([k[0] for k in keys], dtype=np.int64), counts),
        np.array([b for blocks in blocks_of for b in blocks], dtype=np.int64),
        np.concatenate(([0], np.cumsum(np.repeat(counts, counts)))).astype(np.int64),
        np.array([b for blocks in blocks_of for _ in blocks for b in blocks], dtype=np.int64),
        threads=get_num_threads(),
    )
    # The native entries come in (column, member) order; the generator is
    # indexed [member, column], as the reference fills matrix[:, col].
    starts = np.concatenate(([0], np.cumsum(np.square(counts))))
    return {
        key: np.ascontiguousarray(flat[start : start + m * m].reshape(m, m).T)
        for key, start, m in zip(keys, starts[:-1], counts, strict=True)
    }


def block_transitions(
    solver,
    block,
    initial_ok,
    final_ok,
    bound,
    shifted,
    gamma_step,
    relative_cut,
    block_dipoles,
    free_free_floor,
):
    """Build and cut the lowering transitions of a block on the Rust backend."""
    from ..._util.kernel_backend import kernel_backend

    if kernel_backend() != "rust" or not isinstance(
        relative_cut, (float, int, np.floating, np.integer)
    ):
        return None
    from numba import get_num_threads

    from pyrite import _native

    from ...materials.crystal import HBARC_EV_ANG
    from .dipole import ALPHA_FS, C_ANG_PER_S, _beta, _denominator

    gamma = float(solver.basis.gamma)
    states = np.flatnonzero(initial_ok)
    constants = (
        gamma,
        float(_beta(gamma)),
        HBARC_EV_ANG,
        ALPHA_FS,
        C_ANG_PER_S,
        float(_denominator(gamma, 0.0)),
        free_free_floor,
        float(np.log1p(gamma_step) - np.log1p(-gamma_step)),
    )
    transitions = _native.quantum_planar_transitions(
        solver.basis.energies[block, states],
        final_ok[states],
        bound[states],
        block_dipoles(solver, block, states).ravel(),
        shifted[0][block, states],
        shifted[1][block, states],
        constants,
        relative_cut,
        threads=get_num_threads(),
    )
    return [
        dict(
            block=block,
            kind=kind,
            upper=int(states[a]),
            lower=int(states[b]),
            delta=delta,
            amp=amp,
            rate=rate,
            exponent=exponent,
        )
        for a, b, kind, amp, (delta, rate, exponent) in transitions
    ]


def cluster_rows(pairs, order, tolerance):
    """Cluster sorted transitions and build the line-member lists on the host."""
    from ..._util.kernel_backend import kernel_backend

    if kernel_backend() != "rust" or (
        tolerance is not None and not isinstance(tolerance, (float, int, np.floating, np.integer))
    ):
        return None
    from numba import get_num_threads

    from pyrite import _native

    ordered = [pairs[j] for j in order]
    clusters = _native.quantum_planar_clusters(
        np.array([(r["block"], r["lower"]) for r in ordered], dtype=np.int64).ravel(),
        np.array([(r["delta"], r["rate"], r["exponent"], r["hwhm"]) for r in ordered]).ravel(),
        tolerance,
        threads=get_num_threads(),
    )
    rows = []
    for start, end, representative, (delta, hwhm, max_hwhm, exponent, strength) in clusters:
        strongest = ordered[representative]
        items = ordered[start:end]
        rows.append(
            dict(
                strongest,
                delta=delta,
                hwhm=hwhm,
                max_hwhm=max_hwhm,
                exponent=exponent,
                strength=strength,
                members=(
                    np.array([item["lower"] for item in items]),
                    np.array([item["upper"] for item in items]),
                    np.array([item["amp"] for item in items], dtype=complex),
                ),
            )
        )
    return rows
