"""Fused host kernel for the measured line-axis ``stop`` search (#1270).

:func:`.cxr_seeds.resonance_population_stop_eV` sums, block by block, every
line's ``mass * sincsq_upper_tail_bound(width, stop - energy)`` over the lines
with a finite positive mass. NumPy forms that product through about ten full
temporaries per block and trial stop; :func:`tail_products` writes the same
products in one pass. Each product uses the operations, operand dtypes and
order of the NumPy expression, so the values are bit-identical, and the caller
keeps NumPy's pairwise ``sum`` over the compacted products, so block sums are
unchanged too.

:func:`block_tail_sums` returns sums in block order, keeping the caller's
running total in the same order. The default kernel releases the GIL so
blocks can run concurrently. The optional Ferrite qualifier borrows arrays
under the GIL and preserves each block's NumPy sum.
"""

import numpy as np
from numba import njit

from ..._native_cpu import load_native_cpu
from ..._util.env import env_value

_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))


@njit(cache=True, nogil=True)
def _tail_products_kernel(energy, weight, width, stop, out):
    pi_squared = np.pi**2
    count = 0
    for index in range(energy.size):
        mass = weight[index] * width[index]
        if not (np.isfinite(mass) and mass > 0.0):
            continue
        distance = np.float64(stop - energy[index])
        bound = 1.0
        if distance > 0.0:
            bound = np.float64(width[index]) / (pi_squared * distance)
            if bound > 1.0:
                bound = 1.0
        out[count] = np.float64(mass) * bound
        count += 1
    return count


def _tail_products_numpy(energy, weight, width, stop, out):
    from .cxr_seeds import sincsq_upper_tail_bound

    mass = weight * width
    keep = np.isfinite(mass) & (mass > 0.0)
    products = mass[keep] * sincsq_upper_tail_bound(width[keep], stop - energy[keep])
    out[: products.size] = products
    return int(products.size)


def tail_products(energy, weight, width, stop, out):
    """Compacted ``mass * tail bound`` of one block's kept lines at ``stop``.

    Equals ``mass[keep] * sincsq_upper_tail_bound(width[keep], stop -
    energy[keep])`` with ``mass = weight * width`` and ``keep`` its finite
    positive entries: ``mass`` and ``stop - energy`` in the arrays' own dtypes
    (``stop`` cast as NumPy casts a Python float, NEP 50), the bound and
    product in float64. Fills the float64 ``out[:count]`` in block order and
    returns ``count``. Blocks whose arrays are not float32 or float64 take the
    NumPy expression itself.

    Validation: line-grid-resonance-bandwidth
    """
    arrays = (energy, weight, width)
    if any(array.dtype not in _FLOATS for array in arrays):
        return _tail_products_numpy(energy, weight, width, stop, out)
    return int(_tail_products_kernel(energy, weight, width, energy.dtype.type(stop), out))


def _qualified_tail_products():
    native = load_native_cpu(force=env_value("PYRITE_FERRITE_POPULATION_TAIL") == "1")
    if native is None:
        return tail_products
    kernels = {
        dtype: getattr(native, f"population_tail_products_{name}", None)
        for dtype, name in zip(_FLOATS, ("f32", "f64"), strict=True)
    }
    if not all(callable(kernel) for kernel in kernels.values()):
        raise RuntimeError(
            "PYRITE_FERRITE_POPULATION_TAIL=1 requires a pyrite-ferrite wheel "
            "with population-tail kernels."
        )

    def products(energy, weight, width, stop, out):
        dtype = energy.dtype
        arrays = (energy, weight, width)
        kernel = kernels.get(dtype)
        if callable(kernel) and all(
            a.dtype == dtype and a.ndim == 1 and a.flags.c_contiguous and a.flags.aligned
            for a in arrays
        ):
            return kernel(*arrays, stop, out)
        return tail_products(*arrays, stop, out)

    return products


def block_tail_sums(blocks, stop, pool=None):
    """Per-block ``sum(mass * tail bound)`` at ``stop``, in block order.

    ``blocks`` are ``(energy, weight, width)`` triples; ``pool`` (an executor)
    maps them concurrently. Each sum is NumPy's pairwise sum of the block's
    compacted products, zero for a block without kept lines.

    Validation: line-grid-resonance-bandwidth
    """
    products = _qualified_tail_products()

    def one(block):
        out = np.empty(block[0].size)
        count = products(*block, stop, out)
        return float(out[:count].sum()) if count else 0.0

    return list(map(one, blocks) if pool is None else pool.map(one, blocks))
