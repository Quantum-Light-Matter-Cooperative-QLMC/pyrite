"""Reflection-batched construction of the line chi/U coupling tables (#1167).

The tables are ``(N_hkl, N_tab)`` and independent of the segment chunk, so
thousands of reflections on an edge-resolved grid reach gigabytes. Building
them in reflection batches straight into the REAL outputs keeps the float64
transient near :data:`TABLE_BATCH_BYTES`; rows are independent and the cast is
elementwise, so the result is bit-identical to one unbatched call.
"""

import numpy as np

from ...._backend import REAL, xp
from ...._util.env import env_value

#: Float64 working-set cap of one tabulation batch.
TABLE_BATCH_BYTES = 256 << 20
# Keep the same conservative batch bound for packed tables and the
# temporary products of the two complex dispersion terms.
_BATCH_TABLES = 6


def _batch_rows(n_hkl, n_tab):
    return min(int(n_hkl), max(1, TABLE_BATCH_BYTES // (_BATCH_TABLES * 8 * max(1, n_tab))))


def _compact_potential(n_tab):
    strided = xp is np or getattr(xp, "__name__", "") == "cupy"
    return strided and n_tab > 1 and env_value("PYRITE_FERRITE_CXR") != "1"


def fill_tables_in_batches(build, hkl_list, n_tab):
    """Fill four ``(N_hkl, n_tab)`` REAL tables from ``build(hkl_batch, compact)``.

    ``build`` returns chi and static U, each split into real and imaginary
    parts. U has one value per reflection. NumPy and CuPy elementwise
    gathers index broadcast views with their strides. The coherent device
    prologue reads one column directly. Ferrite needs packed rows.

    Validation: line-reflection-coupling-tables
    """
    n_hkl = len(hkl_list)
    compact = _compact_potential(n_tab)
    widths = (n_tab, n_tab, 1, 1) if compact else (n_tab,) * 4
    out = tuple(xp.empty((n_hkl, width), dtype=REAL) for width in widths)
    step = max(1, _batch_rows(n_hkl, n_tab))
    for i0 in range(0, n_hkl, step):
        i1 = min(i0 + step, n_hkl)
        for dst, table in zip(out, build(hkl_list[i0:i1], compact), strict=True):
            dst[i0:i1] = table
    if compact:
        re, im, u_re, u_im = out
        return re, im, xp.broadcast_to(u_re, re.shape), xp.broadcast_to(u_im, im.shape)
    return out


def line_table_values(n_hkl, n_tab):
    """Stored values for either accumulation route."""
    width = 1 if _compact_potential(n_tab) else n_tab
    return 2 * int(n_hkl) * (int(n_tab) + int(width))


def line_table_bytes(n_hkl, n_tab, itemsize):
    """Device budget for retained output plus one float64 construction batch."""
    n_tab = max(1, int(n_tab))
    return (
        line_table_values(n_hkl, n_tab) * int(itemsize)
        + _BATCH_TABLES * 8 * _batch_rows(n_hkl, n_tab) * n_tab
    )


#: Table bytes one measured-selection line call may hold, at the backend's
#: precision. Fixed rather than read from the device budget so that a
#: selection's chunking, hence its float summation order, is the same on every
#: device of a backend (#1200). Measured on the #642 Si 300 keV automatic axis
#: (3.6e5 tabulation points, CUDA): 128 / 256 / 512 reflections per call took
#: 43.6 / 37.5 / 34.8 s, with device peaks near 1.15 x the tables.
SELECTION_CALL_TABLE_BYTES = 2 << 30

#: Bounds on reflections per selection call. Fewer calls amortise the per-call
#: prologue and bin-mean flush; the floor keeps a very wide axis from
#: degenerating into single-reflection calls.
SELECTION_CALL_REFLECTIONS = (64, 8192)


def selection_reflections_per_call(n_tab, itemsize=None):
    """Reflections per measured-selection line call for ``n_tab`` tabulation points.

    Keep the original four-row charge even with compact U: changing the
    call boundaries would regroup selection sums. The largest count whose
    four table rows of ``itemsize`` bytes (``REAL``
    by default) fit :data:`SELECTION_CALL_TABLE_BYTES`, clamped to
    :data:`SELECTION_CALL_REFLECTIONS`. It depends on the case, the axis and
    the backend precision, never on the device memory; admission against the
    device budget is separate.
    """
    if itemsize is None:
        itemsize = np.dtype(REAL).itemsize
    lo, hi = SELECTION_CALL_REFLECTIONS
    per_reflection = 4 * int(itemsize) * max(1, int(n_tab))
    return int(min(hi, max(lo, SELECTION_CALL_TABLE_BYTES // per_reflection)))
