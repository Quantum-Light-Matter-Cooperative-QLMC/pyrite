"""Select terminal and scoreable photon rows from CUDA continuation scratch."""

from functools import cache

import numpy as np

from .events import EVENT_CUTOFF, EVENT_EXIT_TOP

# One warp per history. The ballot and lane-prefix population count preserve
# chronological order within each lane without materializing a dense mask.
_SOURCE = r"""
extern "C" __global__ void photon_slots(
    const long long* __restrict__ counts,
    const signed char* __restrict__ event,
    const double* __restrict__ energy,
    const long long histories,
    const long long quantum,
    const double floor,
    const int first_terminal,
    const int last_terminal,
    long long* __restrict__ slots,
    long long* __restrict__ kept)
{
    const long long history = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (history >= histories) return;
    const unsigned int lane = threadIdx.x % 32;
    const unsigned int preceding = (1u << lane) - 1u;
    const long long begin = history * quantum;
    const long long rows = counts[history];
    long long selected = 0;
    for (long long base = 0; base < rows; base += 32) {
        const long long offset = base + lane;
        const long long slot = begin + offset;
        bool keep = false;
        if (offset < rows) {
            const int kind = event[slot];
            keep = energy[slot] >= floor || (kind >= first_terminal && kind <= last_terminal);
        }
#if defined(__HIP_PLATFORM_AMD__)
        /* Keep this 32-lane group's bits from the HIP wavefront ballot. */
        const unsigned int mask = (unsigned int)(__ballot(keep) >> (__lane_id() & 32u));
#else
        const unsigned int mask = __ballot_sync(0xffffffffu, keep);
#endif
        if (keep) slots[begin + selected + __popc(mask & preceding)] = slot;
        selected += __popc(mask);
    }
    if (lane == 0) kept[history] = selected;
}
"""


@cache
def _kernel(cp):
    return cp.RawKernel(_SOURCE, "photon_slots")


def select_slots(cp, counts, quantum, events, energies, floor):
    """Per-lane compacted scratch indices and the number retained in each lane."""
    lanes = counts.size
    slots = cp.empty(lanes * quantum, dtype=cp.int64)
    kept = cp.empty_like(counts)
    _kernel(cp)(
        ((lanes + 3) // 4,),
        (128,),
        (
            counts,
            events,
            energies,
            np.int64(lanes),
            np.int64(quantum),
            np.float64(floor),
            np.int32(EVENT_EXIT_TOP),
            np.int32(EVENT_CUTOFF),
            slots,
            kept,
        ),
    )
    return slots, kept


def _validate_photon_row_retention(t, config, lut):
    p, c = t.inputs, t.controls
    requested = p.per_electron_config.continuation
    floor = None if requested is None else requested._photon_score_floor_eV
    if floor is None:
        return
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("a photon retention floor must be finite and positive")
    unsupported = (
        config.continuation is None,
        c.transport_core != "cuda",
        lut,
        p.energy_model != "midpoint",
        not c.radiative_mode,
        c.shell_mode,
        not p.keep_segments_on_device,
        p._complete_hard_photons,
        p._secondary is not None,
        p._cone_split is not None,
        p.groove is not None,
        requested._row_sink is not None,
    )
    if any(unsupported):
        raise ValueError(
            "photon row retention requires device-resident exact CUDA midpoint primary "
            "continuation with radiative transport and deferred direction completion"
        )
