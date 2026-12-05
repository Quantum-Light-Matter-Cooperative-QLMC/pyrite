"""Rust dispatch for the planar Bloch basis and CPU density-matrix solver."""

from functools import partial

import numpy as np

from ..._util.kernel_backend import kernel_backend


def _native_bloch_inputs(orders, potential):
    if not isinstance(orders, np.ndarray) or orders.dtype.kind != "i":
        return None
    if not isinstance(potential, np.ndarray) or kernel_backend() != "rust":
        return None
    return np.ascontiguousarray(orders, dtype=np.int64), np.ascontiguousarray(
        potential, dtype=np.complex128
    )


def native_bloch_hamiltonian(orders, potential, g, kinetic_scale, kappa):
    """Return the native plane-wave Hamiltonian, if selected."""
    inputs = _native_bloch_inputs(orders, potential)
    if inputs is None:
        return None

    from pyrite import _native

    return _native.quantum_bloch_hamiltonian(*inputs, g, kinetic_scale, kappa)


def native_bloch_basis(orders, potential, g, kinetic_scale, kappa):
    """Return the native eigenvalues and eigenvectors for the NumPy Bloch grid."""
    inputs = _native_bloch_inputs(orders, potential)
    if inputs is None or not isinstance(kappa, np.ndarray):
        return None

    from numba import get_num_threads

    from pyrite import _native

    return _native.quantum_bloch_basis(
        *inputs,
        g,
        kinetic_scale,
        np.ascontiguousarray(kappa, dtype=np.float64),
        threads=get_num_threads(),
    )


def native_hermitian_eigh(matrix):
    """Return the native Hermitian eigendecomposition of one matrix, if selected."""
    if not isinstance(matrix, np.ndarray) or kernel_backend() != "rust":
        return None

    from numba import get_num_threads

    from pyrite import _native

    return _native.quantum_hermitian_eigh(
        np.ascontiguousarray(matrix, dtype=np.complex128), threads=get_num_threads()
    )


def native_hermitian_eigvalsh(matrix):
    """Return the native Hermitian eigenvalues only of one matrix, if selected."""
    if not isinstance(matrix, np.ndarray) or kernel_backend() != "rust":
        return None

    from numba import get_num_threads

    from pyrite import _native

    return _native.quantum_hermitian_eigvalsh(
        np.ascontiguousarray(matrix, dtype=np.complex128), threads=get_num_threads()
    )


def native_hermitian_eigh_batch(matrices, want_vectors):
    """Return the native batched Hermitian eigensolve, if selected.

    ``matrices`` is a ``(count, n, n)`` complex128 batch and ``want_vectors``
    its ``(count,)`` bool flags; under ``rust`` the problems are solved
    concurrently in one call, each bit-identical to the single-matrix native
    call. Returns ``(energies, vectors)`` or ``None`` under ``numba``.
    """
    if (
        not isinstance(matrices, np.ndarray)
        or matrices.ndim != 3
        or not isinstance(want_vectors, np.ndarray)
        or kernel_backend() != "rust"
    ):
        return None

    from numba import get_num_threads

    from pyrite import _native

    return _native.quantum_hermitian_eigh_batch(
        np.ascontiguousarray(matrices, dtype=np.complex128),
        np.ascontiguousarray(want_vectors, dtype=bool),
        threads=get_num_threads(),
    )


def native_axial_orbitals(states, levels, x, y, inside):
    """Return the native orbital synthesis of every level, if selected.

    ``x``/``y`` are the grid sample coordinates about the string and
    ``inside`` the Wigner-Seitz mask; under ``rust`` the states of every
    level are synthesized in one parallel call. Returns the list of
    ``(n_states, nx, ny)`` arrays or ``None`` under ``numba``.
    """
    if kernel_backend() != "rust":
        return None
    offsets = np.zeros(len(levels) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(level.states) for level in levels])
    # The native synthesis reads level i as states offsets[i]:offsets[i + 1];
    # any other numbering keeps the reference.
    if any(
        tuple(level.states) != tuple(range(lo, hi))
        for level, lo, hi in zip(levels, offsets[:-1], offsets[1:], strict=True)
    ):
        return None

    from numba import get_num_threads

    from pyrite import _native

    gx, gy = states.profile.g_inv_ang
    kx = states.k_inv_ang[0] + states.orders[:, 0] * gx
    ky = states.k_inv_ang[1] + states.orders[:, 1] * gy
    return _native.quantum_axial_orbitals(
        np.ascontiguousarray(x, dtype=np.float64),
        np.ascontiguousarray(y, dtype=np.float64),
        np.ascontiguousarray(inside, dtype=bool),
        np.ascontiguousarray(kx, dtype=np.float64),
        np.ascontiguousarray(ky, dtype=np.float64),
        # Only the levels' columns: copying all n_basis columns cost more than
        # the synthesis.
        np.ascontiguousarray(states.coefficients[:, : offsets[-1]], dtype=np.complex128),
        offsets,
        states.profile.area_ang2,
        threads=get_num_threads(),
    )


def native_propagators(basis, loss, dz, hbar_v, scale):
    """Return native no-jump propagators for the host Bloch basis, if selected."""
    if kernel_backend() != "rust":
        return None

    from numba import get_num_threads

    from pyrite import _native

    return _native.quantum_density_propagators(
        np.ascontiguousarray(basis.energies),
        np.ascontiguousarray(basis.vectors),
        np.ascontiguousarray(basis.subspace),
        np.ascontiguousarray(loss),
        dz,
        hbar_v,
        scale,
        threads=get_num_threads(),
    )


def native_density_steps(basis, ops, xp, backend):
    """Select a NumPy CPU stepper, with `n_steps=1` as an overridable default."""
    if backend != "cpu" or xp is not np or kernel_backend() != "rust":
        return None

    from numba import get_num_threads

    from pyrite import _native

    key = "restricted_native_stepper"
    if key not in basis.operators:
        basis.operators[key] = _native.QuantumDensityStepper(
            np.ascontiguousarray(ops.active, dtype=np.int64),
            np.ascontiguousarray(ops.rest, dtype=np.int64),
            np.ascontiguousarray(ops.keep),
            np.ascontiguousarray(ops.to_grid),
            np.ascontiguousarray(ops.from_grid),
            np.ascontiguousarray(ops.rest_grid),
            np.ascontiguousarray(ops.loss),
            np.ascontiguousarray(ops.cell_kernel),
            np.ascontiguousarray(ops.wave_gram),
        )
    return partial(basis.operators[key].steps, n_steps=1, threads=get_num_threads())
