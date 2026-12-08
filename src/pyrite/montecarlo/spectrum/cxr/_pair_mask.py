"""Compact CPU FP64 incoherent node-grid pairs inside one reduction block."""

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ...._backend import REAL
from ...._util.env import env_value
from .._escape_pruning import _policy_for
from ._cpu_reduce import numpy_backend

# Job 17692 found gains through 60% occupancy and a crossover near 65% (#1716).
MAX_KEEP_FRACTION: float | None = 0.60
# Qualification switch for #1856. The shipped scorer brackets before admission.
BRACKET_SURVIVORS = False


@dataclass
class PackedPairs:
    block: Any
    tables: Any


def eligible(st, bt, native):
    req = st.request
    return (
        (native is None or env_value("PYRITE_FERRITE_CXR_MASK") == "1")
        and numpy_backend()
        and REAL == np.float64
        and not req.coherent
        and req.temporal is None
        and bt.ES.ndim == 2
        and st.bin_edges is None
        and "attribute" not in (req.truncation_audit or {})
        and _policy_for("cxr-incoherent") is None
    )


def prepare(st, bt, blk, bracket, native, limit):
    """Retain at most one reduction unit, or return None for an empty mask."""
    if limit is None or not eligible(st, bt, native):
        return blk, bt, bracket
    count = np.count_nonzero(blk.keep)
    if not count:
        return None
    if count > limit * blk.keep.size:
        return blk, bt, bracket
    return pack_pairs(bt, blk, bracket)


def pack_pairs(bt, blk, bracket):
    # C-order nonzero preserves the dense reducer's segment-major, reflection-minor order.
    rows, cols = np.nonzero(blk.keep)

    def column(values):
        return np.broadcast_to(values, blk.keep.shape)[rows, cols, None]

    packed = replace(
        blk,
        sb=blk.sb.start + rows,
        # These fields are used by dense/coherent consumers only.
        denom=None,
        L_esc=None,
        v_dot_kg=None,
        vx=column(blk.vx),
        vy=column(blk.vy),
        vz=column(blk.vz),
        slope=column(blk.slope),
        gamma=column(blk.gamma),
        t_L=column(blk.t_L),
        omega_res=column(blk.omega_res),
        detuning=column(blk.detuning),
        k_dot_g=column(blk.k_dot_g),
        k_dot_v=column(blk.k_dot_v),
        vdg=column(blk.vdg),
        k_mag=column(blk.k_mag),
        delta=column(blk.delta),
        E_res=column(blk.E_res),
        keep=np.ones((rows.size, 1), dtype=bool),
    )
    tables = replace(
        bt,
        N_g=1,
        g2=bt.g2[0, cols, None],
        WM=bt.WM[0, cols, None],
        ES=bt.ES[cols, None, :],
        EP=bt.EP[cols, None, :],
        G_DOT_ES=bt.G_DOT_ES[cols, None],
        G_DOT_EP=bt.G_DOT_EP[cols, None],
        ROW_TABLE=bt.ROW_TABLE[cols, None],
    )
    return packed, tables, None if bracket is None else tuple(column(a) for a in bracket)
