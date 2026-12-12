"""Bounded, single-transfer segment staging for the thread-fed scorer (#2013)."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from ...transport._scorer_host_claims import allocate_scorer_upload
from ._position_twins import F64_TWINS

# Beyond this use the existing chunked ring. Do not pin arbitrarily large
# transport outputs or force the device to find a huge contiguous allocation.
_PACK_LIMIT = 64 << 20

# These names in host_pass._assemble_result denote the same immutable
# scoring inputs. Cutoff and escape transforms replace fields in new mappings.
# Never coalesce other columns (in particular the unrounded position twins).
_ROW_ALIASES = {"E_start_keV": "E_keV", "t_start_ang": "t_ang", "electron_id": "elec_id"}


@dataclass(frozen=True, slots=True)
class _RowFacts:
    energy: Any
    electron: Any
    owner: Any
    flight: Any
    minimum: float
    last: int
    unique: bool


def _owner(rows):
    track = rows.get("track_id")
    return rows.get("elec_id") if track is None else track


def _strict_flights(rows):
    """A cheap sufficient proof for electron-major transport, never a guess."""
    flight, owner = rows.get("flight_id"), _owner(rows)
    if flight is None or owner is None:
        return False
    return bool(
        np.all((owner[1:] > owner[:-1]) | ((owner[1:] == owner[:-1]) & (flight[1:] > flight[:-1])))
    )


def single_row_flights(rows):
    facts = rows.get("_packed_row_facts")
    return (
        facts is not None
        and facts.unique
        and facts.owner is _owner(rows)
        and facts.flight is rows["flight_id"]
    )


def full_population(rows, limit):
    """A global electron limit can exceed the entire current shard."""
    facts = rows.get("_packed_row_facts")
    return facts is not None and facts.electron is rows["elec_id"] and facts.last < limit


def keep_all(rows, cutoff, limit):
    """Can we skip the mask/gather? The stopping solve still runs.

    Check object identity because subsetting, strata, and layer remapping
    can copy metadata while replacing the arrays it describes.
    """
    facts = rows.get("_packed_row_facts")
    return (
        facts is not None
        and facts.energy is rows["E_keV"]
        and facts.minimum >= cutoff
        and (limit is None or full_population(rows, limit))
    )


def _layout(rows, keys, real):
    layout = {}
    stop = 0
    for key in keys:
        src = rows.get(key)
        if src is None:
            continue
        if (
            not isinstance(src, np.ndarray)
            or src.dtype.kind not in "fbiu"
            or not src.dtype.isnative
        ):
            return {}, 0
        dtype = np.dtype(real) if src.dtype.kind == "f" and key not in F64_TWINS else src.dtype
        start = (stop + 15) & ~15
        stop = start + src.size * dtype.itemsize
        layout[key] = (start, stop, dtype, src.shape)
    return layout, stop


def pack_rows(rows, keys, xp, real):
    """Replace host fields with typed views of one device allocation.

    Only called with active scorer claims. NumPy casts directly into pinned
    storage, including the non-flushing FP64 -> FP32 conversion. The claims
    retain the allocation through the block's existing fence, including on
    exceptions. No per-field CuPy upload events or extra wait are required.
    Preserve exact transport aliases only when both names are being staged.
    """
    if not hasattr(getattr(xp, "cuda", None), "alloc_pinned_memory"):
        return False
    keys = tuple(keys)
    aliases = {
        alias: source
        for alias, source in _ROW_ALIASES.items()
        if alias in keys
        and source in keys
        and rows.get(alias) is not None
        and rows[alias] is rows.get(source)
    }
    layout, size = _layout(rows, (key for key in keys if key not in aliases), real)
    if not size or size > _PACK_LIMIT or len(layout) + len(aliases) < 2:
        return False
    # Use a bounded set of pool sizes even when every block has a different
    # row count. Charge the whole bin, but transfer only occupied bytes.
    capacity = 1 << (size - 1).bit_length()
    buffer = allocate_scorer_upload(capacity, xp.cuda.alloc_pinned_memory)
    host = np.frombuffer(buffer, dtype=np.uint8, count=size)
    fields = {}
    for key, (start, stop, dtype, shape) in layout.items():
        view = host[start:stop].view(dtype).reshape(shape)
        np.copyto(view, rows[key])
        fields[key] = view
    device = xp.empty(size, dtype=xp.uint8)
    device.set(host, stream=xp.cuda.get_current_stream())
    for key, (start, stop, dtype, shape) in layout.items():
        rows[key] = device[start:stop].view(dtype).reshape(shape)
    for alias, source in aliases.items():
        rows[alias] = rows[source]
    if "E_keV" in fields and "elec_id" in fields and fields["E_keV"].size:
        rows["_packed_row_facts"] = _RowFacts(
            rows["E_keV"],
            rows["elec_id"],
            _owner(rows),
            rows.get("flight_id"),
            float(fields["E_keV"].min()),
            int(fields["elec_id"].max()),
            _strict_flights(fields),
        )
    return True
