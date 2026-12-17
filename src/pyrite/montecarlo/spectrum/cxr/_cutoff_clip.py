"""Population cutoff clip of transported segment rows.

A radiation population with a higher energy floor than transport reapplies
the transport core's stopping rule to its rows; a smaller background
population is selected in the same gather (#1958).
"""

import numpy as np

from ...._backend import REAL, _to_cpu, xp
from ...._device_constants import case_array
from ...transport import (
    _BS_PREFACTOR,
    _LN2,
    _MC2_KEV,
    TRANSPORT_ELEMENTS,
    SegmentEvent,
    _element_crossover_keV,
    beta_from_keV,
)
from ...transport._photon_geometry import PhotonGeometry, layer_compositions
from ._kernels import _SEG_ARRAYS, _RowStager
from ._packed_rows import keep_all
from ._position_twins import shorten_position_twin, stage_row, with_position_twins


def _spliced_stopping_magnitude_xp(E_eval, layer_index, layer_compositions):
    """Spliced |dE/ds| [keV/Ang] per row at the given evaluation energy.

    This is the device-array twin of
    ``transport.spliced_stopping_keV_per_ang``: the rows here may live on
    the GPU, so it cannot delegate to the host helper. It must stay in step
    with it -- ``test_stopping_mirrors_agree`` pins the two together.

    Validation: relativistic-bethe-stopping
    """
    tau = E_eval / REAL(_MC2_KEV)
    gamma = REAL(1.0) + tau
    beta_sq = REAL(1.0) - REAL(1.0) / (gamma * gamma)
    f_minus = (
        REAL(1.0)
        - beta_sq
        + (tau * tau / REAL(8.0) - (REAL(2.0) * tau + REAL(1.0)) * REAL(_LN2)) / (gamma * gamma)
    )

    stopping = xp.zeros_like(E_eval)
    for index, comp in enumerate(layer_compositions):
        joy_luo_total = xp.zeros_like(E_eval)
        bs_total = xp.zeros_like(E_eval)
        for element, n_i in comp:
            params = TRANSPORT_ELEMENTS[element]
            Z = REAL(params["Z"])
            J = REAL(params["J_keV"])
            k = REAL(0.731 + 0.0688 * np.log10(float(Z)))
            coeff = REAL((n_i / 0.602214076) * float(Z))
            E_cross = REAL(
                _element_crossover_keV(
                    element, float(Z), float(params["A"]), float(params["J_keV"])
                )
            )
            I_rel = J / REAL(_MC2_KEV)
            use_bs = E_eval >= E_cross
            joy_luo_total += xp.where(
                use_bs, REAL(0.0), coeff * xp.log(REAL(1.166) * (E_eval + k * J) / J)
            )
            bs_total += xp.where(
                use_bs,
                coeff
                * (xp.log(tau * tau * (tau + REAL(2.0)) / (REAL(2.0) * I_rel * I_rel)) + f_minus),
                REAL(0.0),
            )
        # magnitude: callers divide an energy drop by it
        layer_stopping = (
            REAL(7.85e-4) / E_eval * joy_luo_total + REAL(_BS_PREFACTOR) / beta_sq * bs_total
        )
        stopping = xp.where(layer_index == index, layer_stopping, stopping)
    return stopping


def _sbethe_stopping_magnitude_xp(E_eval, layer_index, stopping_tables):
    """Positive SBETHE stopping magnitude [keV/Ang] per segment layer.

    Log-log interpolates the prepared per-layer tables the transport carried on
    the segment mapping, so a post-transport cutoff re-solve divides by the same
    stopping the transport core applied. ``xp.interp`` clamps out-of-domain
    energies to the endpoint nodes, matching the kernel's endpoint clamp."""
    stopping = xp.zeros_like(E_eval)
    for index, (log_energy, log_stopping) in enumerate(stopping_tables):
        layer_stopping = xp.exp(
            xp.interp(
                xp.log(E_eval),
                case_array(xp, log_energy, REAL),
                case_array(xp, log_stopping, REAL),
            )
        )
        stopping = xp.where(layer_index == index, layer_stopping, stopping)
    return stopping


def _background_population_limit(electron_limit):
    """The clip's ``population_limit`` for a scorer keeping ``elec_id < electron_limit``.

    Applied whenever a limit is given (#1958): streamed transport blocks carry
    global ids with a block-local ``Ne``, so ``Ne`` cannot tell whether a block
    lies past the limit. At equal counts the extra comparison costs nothing
    measurable.
    """
    return None if electron_limit is None else int(electron_limit)


def _scored_population(segments, electron_limit):
    """Scored electron count and the clip's background selection (#1958)."""
    Ne = segments["Ne"] if electron_limit is None else electron_limit
    if isinstance(Ne, bool) or int(Ne) <= 0:
        raise ValueError("electron_limit/segments['Ne'] must be a positive integer")
    return Ne, _background_population_limit(electron_limit)


def _select_cutoff_rows(segments, E_cut_keV, population_limit):
    """Select once. Packed host bounds often prove the entire block survives."""
    if keep_all(segments, REAL(E_cut_keV), population_limit):
        return dict(segments)
    seg_E = xp.asarray(segments["E_keV"], dtype=REAL)
    keep = seg_E >= REAL(E_cut_keV)
    if population_limit is not None:
        keep &= xp.asarray(segments["elec_id"]) < int(population_limit)
    # Gather with an explicit index, NOT with the boolean mask. CuPy has to know
    # the survivor COUNT to size a boolean-mask result, and reads it back to the
    # host to find out -- a blocking device->host sync for EVERY key, i.e. one
    # stalled queue per segment array per call. Resolving the mask to an index
    # once pays that readback a single time and then gathers with a known output
    # size. Same survivors in the same order, so the selection is bit-for-bit
    # what the mask produced. Measured on remote-host (RTX 5080, hopg Ne=450, 3 cases
    # after warmup): this line alone was 6.89 ms/case -- the single largest cost
    # in the spectrum phase -- and the phase went 23.9 -> 17.8 ms/case, with
    # blocking device->host syncs 46 -> 19 per case and kernel launches 471 ->
    # 366. Keep it an index; reverting to `out[key][keep]` restores the stall.
    keep_idx = xp.nonzero(keep)[0]
    # Transport normally supplies host rows. Select those BEFORE uploading:
    # staging the entire row and then gathering allocates both full and selected
    # device arrays (over 1 GB per vector field in the 20k-primary #278 run).
    # Reuse one host index for every host field; device-resident rows keep the
    # existing device gather. Stage after selection to retain the same REAL
    # conversion and non-flushing FP64-to-FP32 cast.
    host_idx = None
    out = dict(with_position_twins(segments))
    out.pop("_packed_row_facts", None)
    with _RowStager() as stage:
        for key in _SEG_ARRAYS:
            if key in out:
                row = out[key]
                if isinstance(row, np.ndarray):
                    if host_idx is None:
                        host_idx = _to_cpu(keep_idx)
                    out[key] = stage_row(key, row[host_idx], stage)
                else:
                    out[key] = stage_row(key, row, stage)[keep_idx]
    return out


def _clip_segments_to_cutoff(
    segments, E_cut_keV, composition, layers=None, *, population_limit=None
):
    """Clip terminal material flights to a population-specific energy floor.
    Validation: segment-escape-average

    Transport may be shared by radiation populations with different cutoffs.
    Reapply the transport core's stopping rule here so a higher-cutoff consumer
    cannot recover radiation from the lower-cutoff tail. Segment start time and
    energy remain unchanged; length and midpoint are shortened from the original
    start point.

    Rows carrying ``E_end_keV`` came from ``energy_model="midpoint"``, so the
    truncation distance solves ``E_end == E_cut`` under that rule (as the
    transport core does) and the shortened flight's end/representative state is
    reconstructed exactly rather than dropped. Frozen rows keep the historical
    left-endpoint solve bit-for-bit.

    The solve uses the SBETHE tables the transport attached as
    ``stopping_tables`` when they are present, and falls back to the
    Joy-Luo/Berger-Seltzer reference splice only for segments transported
    without tables (the explicit reference path).

    ``population_limit`` additionally keeps only rows with
    ``elec_id < population_limit`` in the same index gather (#1958). Every
    clip step is row-local, so this equals clipping all rows and filtering
    afterwards, row for row and bit for bit, without gathering, staging or
    solving the stopping power of histories the caller would discard."""
    if E_cut_keV is None:
        return segments

    out = _select_cutoff_rows(segments, E_cut_keV, population_limit)
    E = xp.asarray(out["E_keV"], dtype=REAL)
    old_L = xp.asarray(out["L_ang"], dtype=REAL)
    layer_index = xp.asarray(out["layer"])
    compositions = [composition] if layers is None else layer_compositions(layers)

    stopping_tables = segments.get("stopping_tables")
    if isinstance(layers, PhotonGeometry) and stopping_tables is not None:
        # The preselected emitter can carry its own single transport table
        # even when passive occurrences precede it in the optical columns.
        if len(stopping_tables) == 1:
            layer_index = xp.zeros_like(layer_index)
        elif len(stopping_tables) != len(compositions):
            raise ValueError("expected one source table or one stopping table per occurrence")

    def _stopping_at(E_eval):
        if stopping_tables is not None:
            return _sbethe_stopping_magnitude_xp(E_eval, layer_index, stopping_tables)
        return _spliced_stopping_magnitude_xp(E_eval, layer_index, compositions)

    midpoint_rows = "E_end_keV" in out and "E_repr_keV" in out
    E_cut = REAL(E_cut_keV)
    if midpoint_rows:
        E_repr_cut = REAL(0.5) * (E + E_cut)
        cutoff_L = (E - E_cut) / _stopping_at(E_repr_cut)
    else:
        cutoff_L = (E - E_cut) / _stopping_at(E)
    new_L = xp.minimum(old_L, xp.maximum(REAL(0.0), cutoff_L))
    direction = xp.asarray(out["v_hat"], dtype=REAL)
    old_mid = xp.asarray(out["r_mid"], dtype=REAL)
    start = old_mid - REAL(0.5) * old_L[:, None] * direction
    out["L_ang"] = new_L
    out["r_mid"] = start + REAL(0.5) * new_L[:, None] * direction
    shorten_position_twin(out, old_L, new_L, direction)
    if midpoint_rows:
        # A clipped flight is a shorter flight, so the transported end state no
        # longer describes it -- but the clip rule above is the transport core's
        # own cutoff solve, whose end state is E_cut by construction.
        shortened = new_L < old_L
        if "event_kind" in out:
            # The consumer's floor is now the end event of every row it
            # shortened or whose successor it dropped (E_end below the floor).
            floored = shortened | (xp.asarray(out["E_end_keV"], dtype=REAL) < E_cut)
            if "hard_W_keV" in out:
                # A hard collision that drops the primary below this
                # consumer's floor ends its last surviving row as well.
                post = xp.asarray(out["E_end_keV"], dtype=REAL) - xp.asarray(
                    out["hard_W_keV"], dtype=REAL
                )
                floored = floored | (post < E_cut)
            out["event_kind"] = xp.where(
                floored, np.int8(SegmentEvent.CUTOFF), xp.asarray(out["event_kind"])
            ).astype(xp.int8)
        out["E_end_keV"] = xp.where(shortened, E_cut, xp.asarray(out["E_end_keV"], dtype=REAL))
        out["E_repr_keV"] = xp.where(
            shortened, E_repr_cut, xp.asarray(out["E_repr_keV"], dtype=REAL)
        )
        if "t_end_ang" in out:
            t_start = xp.asarray(out["t_start_ang"], dtype=REAL)
            t_end_clipped = t_start + new_L / beta_from_keV(E_repr_cut)
            out["t_end_ang"] = xp.where(
                shortened, t_end_clipped, xp.asarray(out["t_end_ang"], dtype=REAL)
            )
    return out
