"""Per-layer table reads shared by the lockstep and per-electron CPU cores.

The lockstep core receives ragged per-layer lists; the per-electron cores get
the same tables packed into ``(n_layers, max_elements)`` arrays
(:func:`.batching.pack_layer_tables`). A packed read indexes in place: a row
view per step increfs the table's shared meminfo, an atomic every producer
thread hits (#2013). The overloads pick the read by type at compile time and
return the same values either way.
"""

from __future__ import annotations

from numba import types
from numba.extending import overload
from numba.typed import List


def typed_layer_rows(rows):
    """Ragged per-layer lists as Numba typed lists for the lockstep cores.

    Reflected Python lists are deprecated as Numba arguments; a typed list
    indexes the same ragged rows.
    """
    return tuple(List(row) for row in rows)


def layer_cell(table, layer, index):
    """``table[layer][index]``; packed arrays read in place under Numba."""
    return table[layer][index]


def layer_row(table, layer, count):
    """The first ``count`` entries of ``table``'s row ``layer``."""
    return table[layer][:count]


@overload(layer_cell, inline="always")
def _layer_cell(table, layer, index):
    if isinstance(table, types.Array) and table.ndim == 2:
        return lambda table, layer, index: table[layer, index]
    return lambda table, layer, index: table[layer][index]


@overload(layer_row, inline="always")
def _layer_row(table, layer, count):
    if isinstance(table, types.Array) and table.ndim == 2:
        return lambda table, layer, count: table[layer, :count]
    return lambda table, layer, count: table[layer][:count]
