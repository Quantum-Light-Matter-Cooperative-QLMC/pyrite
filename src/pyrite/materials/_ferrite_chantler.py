"""Private paired Chantler evaluation for reflection-table memo misses."""

import platform
import sys
from collections.abc import Callable
from functools import lru_cache

import numpy as np

from .._native_cpu import load_native_cpu
from .._util.env import env_value
from ._xraydb import xraydb_locked, xraydb_module

_ELEMENTS = ("Cu", "Mo", "S")
_MAX_QUERIES = 16_384
type Dispersion = tuple[np.ndarray, np.ndarray]
type Table = tuple[np.ndarray, np.ndarray, np.ndarray]
type Kernel = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Dispersion]


def _supported_runtime() -> bool:
    # The archive's unfused FITPACK and scalar libm are admitted only on the
    # measured runtime, and only after comparing the actual loaded libraries.
    if sys.platform != "linux" or platform.machine() != "x86_64":
        return False
    import scipy

    xraydb = xraydb_module()
    return (
        platform.libc_ver() == ("glibc", "2.43")
        and np.__version__ == "2.5.5"
        and scipy.__version__ == "1.18.1"
        and xraydb.__version__ == "4.6.2"
    )


@lru_cache(maxsize=1)
def _kernel() -> Kernel | None:
    if not _supported_runtime():
        return None
    try:
        native = load_native_cpu(force=True)
    except RuntimeError:
        return None
    kernel = getattr(native, "materials_chantler_f1f2", None)
    return kernel if callable(kernel) else None


def _decoded_table(element: str) -> Table:
    with xraydb_locked() as xraydb:
        database = xraydb.get_xraydb()
        (row,) = database.get_cache("Chantler", column="element", value=element)
        nodes = np.array(database.unpack(row.energy), dtype=np.float64, copy=True)
        f1 = np.array(database.unpack(row.f1), dtype=np.float64, copy=True)
        f2 = np.array(database.unpack(row.f2), dtype=np.float64, copy=True)
    for array in (nodes, f1, f2):
        array.flags.writeable = False
    return nodes, f1, f2


def _calibrates(element: str, table: Table, kernel: Kernel) -> bool:
    nodes, f1, f2 = table
    if (
        nodes.ndim != 1
        or nodes.size < 5
        or f1.shape != nodes.shape
        or f2.shape != nodes.shape
        or not all(np.isfinite(array).all() for array in table)
        or not np.all(np.diff(nodes) > 0.0)
        or nodes[0] <= 0.0
        or np.any(f2 < 0.0)
    ):
        return False
    # Test both short and vector-sized inputs, including off-knot queries to
    # expose FITPACK contraction and the log/interp/exp rounding.
    knots = nodes[1:-1]
    with xraydb_locked() as xraydb:
        known = xraydb.xray_edges(element).values()
    edges = [edge.energy for edge in known if nodes[0] < edge.energy < min(nodes[-1], 1e6)]
    probes = np.unique(
        np.r_[
            knots,
            np.nextafter(edges, 0.0),
            np.nextafter(edges, np.inf),
            0.5 * (knots[1::3] + knots[:-1:3]),
        ]
    )
    probes = probes[(probes > nodes[0]) & (probes < min(nodes[-1], 1e6))]
    for query in (probes[:: max(1, probes.size // 9)], probes):
        with xraydb_locked() as xraydb:
            want1 = np.asarray(xraydb.f1_chantler(element, query.copy()))
            want2 = np.asarray(xraydb.f2_chantler(element, query.copy()))
        got1, got2 = kernel(np.ascontiguousarray(query), *table)
        if want1.tobytes() != got1.tobytes() or want2.tobytes() != got2.tobytes():
            return False
    return True


@lru_cache(maxsize=len(_ELEMENTS))
def _qualified_table(element: str, kernel: Kernel) -> Table | None:
    try:
        table = _decoded_table(element)
        return table if _calibrates(element, table, kernel) else None
    except (AttributeError, LookupError, TypeError, ValueError):
        return None


def reflection_dispersion(element: str, energy: np.ndarray) -> Dispersion | None:
    if env_value("PYRITE_FERRITE_CHANTLER") != "1" or element not in _ELEMENTS:
        return None
    from .._backend import BACKEND

    if BACKEND.name != "cpu" or not 1 <= energy.size <= _MAX_QUERIES or energy.max() > 1e6:
        return None
    kernel = _kernel()
    if kernel is None or (table := _qualified_table(element, kernel)) is None:
        return None
    try:
        return kernel(energy, *table)
    except ValueError:
        # The existing provider owns exceptional inputs and their error semantics.
        return None
