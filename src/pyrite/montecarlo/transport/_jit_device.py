"""Device-side constants and helpers for the CUDA transport kernels.

Every name here is either a typed scalar constant or a
``@jit.rawkernel(device=True)`` helper called from the two rawkernels in
:mod:`pyrite.montecarlo.transport._jit_kernel`. They live in their own module
only to keep each file readable; the split is source-level and changes no
arithmetic.

Calling these across the module boundary is safe: ``cupyx.jit`` transpiles a
called device function through ``inspect.getclosurevars`` on *that function*,
so the constants below resolve against this module's globals no matter which
module the calling kernel is defined in.

Like its siblings, this module imports ``cupy`` at module scope, so it must
stay out of the package ``__init__`` and be reached only through deferred,
function-local imports.

Validation: sbethe-corrected-stopping
"""

import cupy as xp
import numpy as np
from cupyx.jit import _cuda_types, _internal_types

from .._cupy_jit import jit
from ..geometry import X_MAX, X_MIN, Y_MAX, Y_MIN, Z_MAX, Z_MIN

F64_ZERO = np.float64(0.0)
F64_HALF = np.float64(0.5)
F64_ONE = np.float64(1.0)
F64_TWO = np.float64(2.0)
F64_TEN = np.float64(10.0)
F64_EPS = np.float64(1e-6)
F64_INF = np.float64(np.inf)
F64_PI = np.float64(np.pi)
F64_GROOVE_REL_EPS = np.float64(1.0e-12)
F64_GROOVE_BAND_TOL = np.float64(32.0 * np.finfo(np.float64).eps)

U64_ZERO = np.uint64(0)
U64_ONE = np.uint64(1)
SM64_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
SM64_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
SM64_MIX2 = np.uint64(0x94D049BB133111EB)
SM64_S27 = np.uint64(27)
SM64_S30 = np.uint64(30)
SM64_S31 = np.uint64(31)
SM64_S11 = np.uint64(11)
U53_SCALE = np.float64(1.0 / 9007199254740992.0)

I32_ZERO = np.int32(0)
I32_ONE = np.int32(1)
I32_TWO = np.int32(2)
I32_THREE = np.int32(3)
I32_NEG_ONE = np.int32(-1)

# The side-exit test below is a range check, so it relies on the four lateral
# faces being contiguous and below the two z faces.
assert (X_MIN, X_MAX, Y_MIN, Y_MAX, Z_MIN, Z_MAX) == (0, 1, 2, 3, 4, 5)
FACE_NONE = np.int32(-1)
FACE_X_MIN = np.int32(X_MIN)
FACE_X_MAX = np.int32(X_MAX)
FACE_Y_MIN = np.int32(Y_MIN)
FACE_Y_MAX = np.int32(Y_MAX)
FACE_Z_MIN = np.int32(Z_MIN)
FACE_Z_MAX = np.int32(Z_MAX)

I8_CUTOFF_STOPPED = np.int8(0)
I8_BACKSCATTERED = np.int8(1)
I8_TRANSMITTED = np.int8(2)
I8_SIDE = np.int8(3)
I8_STEP_LIMITED = np.int8(4)
I8_NOT_ENTERED = np.int8(5)
I8_SUSPENDED = np.int8(6)  # continuation yield (#789)
I8_CONE_KILLED = np.int8(7)
I8_GROOVE_OK = np.int8(-1)
I8_GROOVE_EVENT_LIMIT = np.int8(8)
I8_GROOVE_ZERO_LENGTH = np.int8(9)


@jit.rawkernel(device=True)
def _store_segment_row(
    slot, segment_offset, step_length_ang, midpoints,
    position_x, position_y, position_z, direction_x, direction_y, direction_z,
    energy_keV, start_time_ang, electron_index, layer_index,
    end_energy_keV, end_time_ang, flight_id, substep_id, segment_event,
    seg_dir, seg_mid, seg_len, seg_E, seg_t0, seg_id, seg_lay,
    seg_E_end, seg_t_end, seg_flight, seg_substep, seg_event,
):  # fmt: skip
    """Write the shared flight columns to a slot chosen by the transport kernel."""
    seg_dir[segment_offset] = direction_x
    seg_dir[segment_offset + I32_ONE] = direction_y
    seg_dir[segment_offset + I32_TWO] = direction_z
    seg_mid[segment_offset] = position_x + F64_HALF * step_length_ang * direction_x
    seg_mid[segment_offset + I32_ONE] = position_y + F64_HALF * step_length_ang * direction_y
    seg_mid[segment_offset + I32_TWO] = position_z + F64_HALF * step_length_ang * direction_z
    seg_len[slot] = step_length_ang
    seg_E[slot] = energy_keV
    seg_t0[slot] = start_time_ang
    seg_id[slot] = electron_index
    seg_lay[slot] = layer_index
    if midpoints:
        seg_E_end[slot] = end_energy_keV
        seg_t_end[slot] = end_time_ang
        seg_flight[slot] = flight_id
        seg_substep[slot] = substep_id
        seg_event[slot] = segment_event


@jit.rawkernel(device=True)
def _smooth_path_increment(length, vx, vy, vz, nx, ny, nz, width):
    """Frozen #1901 proxy on the clipped, pre-event material row."""
    cosine = vx * nx + vy * ny + vz * nz
    cosine = xp.maximum(-F64_ONE, xp.minimum(F64_ONE, cosine))
    return length * xp.exp2((cosine - F64_ONE) / width)


@jit.rawkernel(device=True)
def _remaining_depth(depth, consumed):
    """Retain the unspent optical depth, clipping negative roundoff at zero."""
    remaining = depth - consumed
    if remaining < F64_ZERO:
        remaining = F64_ZERO
    return remaining


@jit.rawkernel(device=True)
def _save_continuation(
    offset, integers, counters, depths, step, flight, substep,
    elastic_draw, hard_draw, radiative_draw, elastic_depth, hard_depth, radiative_depth,
):  # fmt: skip
    """Checkpoint the round-independent flight identity and open random streams."""
    integers[offset] = step
    integers[offset + I32_ONE] = flight
    integers[offset + I32_TWO] = substep
    counters[offset] = elastic_draw
    counters[offset + I32_ONE] = hard_draw
    counters[offset + I32_TWO] = radiative_draw
    depths[offset] = elastic_depth
    depths[offset + I32_ONE] = hard_depth
    depths[offset + I32_TWO] = radiative_depth


@jit.rawkernel(device=True)
def _load_continuation(offset, integers, counters, depths):
    """Restore what ``_save_continuation`` checkpointed, in the same order."""
    return (
        integers[offset], integers[offset + I32_ONE], integers[offset + I32_TWO],
        counters[offset], counters[offset + I32_ONE], counters[offset + I32_TWO],
        depths[offset], depths[offset + I32_ONE], depths[offset + I32_TWO],
    )  # fmt: skip


@jit.rawkernel(device=True)
def _store_path_statistics(path_sum, path_rows, index, total, segment_count):
    """Persist the path proxy by block-wide index so it spans continuation rounds."""
    path_sum[index] = total
    path_rows[index] += np.int64(segment_count)


F64_ONE_OVER_511 = 1 / np.float64(510.99895)
# Berger-Seltzer / ICRU-37 constants, mirroring montecarlo.transport.
F64_MC2_KEV = np.float64(510.99895)
F64_BS_PREFACTOR = np.float64(1.535e-6)
F64_LN2 = np.float64(0.6931471805599453)
F64_JL_PREFACTOR = np.float64(7.85e-4)
F64_JL_166 = np.float64(1.166)
F64_EIGHT = np.float64(8.0)

# Urban energy-loss fluctuation sampler (slice C) / straggling stream (slice
# D), duplicated from montecarlo.transport for the same reason
# _splitmix64/_stream_uniform/_dEds_packed are: this file has no import of
# that module, so host and device provably address the same arithmetic only
# by transcription, not by sharing code. Mirrors
# transport._URBAN_STREAM_SALT/_URBAN_E0_KEV/_URBAN_E2_KEV_PER_Z2/
# _URBAN_RATE/_URBAN_POISSON_CHUNK_MAX exactly.
URBAN_STREAM_SALT = np.uint64(0xD6E8FEB86659FD93)
URBAN_E0_KEV = np.float64(1.0e-2)
URBAN_E2_KEV_PER_Z2 = np.float64(1.0e-2)
URBAN_RATE = np.float64(0.55)
URBAN_POISSON_CHUNK_MAX = np.float64(64.0)


class _MulRN(_internal_types.BuiltinFunc):
    def __call__(self, left, right):
        """Emit an FP64 product that cannot contract into a CUDA FMA."""
        return super().__call__()

    def call(self, env, left, right):
        left = _internal_types.Data.init(left, env)
        right = _internal_types.Data.init(right, env)
        return _internal_types.Data(
            f"__dmul_rn({left.code}, {right.code})", _cuda_types.Scalar(np.dtype("float64"))
        )


# Contracting the dot products can turn a parallel ray's zero rate into a
# residual. Contracting the intersection math can change a facet predicate
# at the peak or valley. Match the CPU navigator's separate rounding here.
_groove_mul = _MulRN()


@jit.rawkernel(device=True)
def _splitmix64(x):
    x = (x ^ (x >> SM64_S30)) * SM64_MIX1
    x = (x ^ (x >> SM64_S27)) * SM64_MIX2
    return x ^ (x >> SM64_S31)


@jit.rawkernel(device=True)
def _stream_uniform(key, counter):
    """Draw ``counter`` of stream ``key``, in [0, 1).

    Integer-only until the final scaling, and the shifted value is below 2**53,
    so the conversion to double is exact and matches the host bit-for-bit.
    """
    z = _splitmix64(key + SM64_GOLDEN * (counter + U64_ONE))
    return (z >> SM64_S11) * U53_SCALE


@jit.rawkernel(device=True)
def _groove_surface_depth(x, spacing, depth, st, ct):
    u = xp.fmod(x, spacing)
    if u < F64_ZERO:
        u += spacing
    tan_tp = st / ct
    if u <= depth * tan_tp:
        return u / tan_tp
    return (spacing - u) * tan_tp


@jit.rawkernel(device=True)
def _groove_transition(qx, qz, dx, dz, spacing, depth, st, ct, eps, signed_rate):
    delta_x, delta_z = _groove_mul(eps, dx), _groove_mul(eps, dz)
    before_x, before_z = qx - delta_x, qz - delta_z
    after_x, after_z = qx + delta_x, qz + delta_z
    before = before_z >= _groove_surface_depth(before_x, spacing, depth, st, ct)
    after = after_z >= _groove_surface_depth(after_x, spacing, depth, st, ct)
    if before == after and F64_ZERO < qz and qz < depth:
        return signed_rate > F64_ZERO, signed_rate < F64_ZERO
    return before and not after, not before and after


@jit.rawkernel(device=True)
def _first_surface_event(px, pz, dx, dz, spacing, depth, st, ct, transition_code):
    """Mirror groove._first_surface_event_scalar_numba using FP64 geometry.

    Validation: blazed-groove-geometry
    """
    eps = max(F64_GROOVE_BAND_TOL * spacing, F64_GROOVE_REL_EPS * spacing)
    band_tol = F64_GROOVE_BAND_TOL * max(spacing, depth)
    if dz == F64_ZERO:
        if pz < F64_ZERO or pz > depth:
            return F64_INF
        band_start, band_end = eps, F64_INF
    else:
        s_at_zero = -pz / dz
        s_at_depth = (depth - pz) / dz
        band_start = max(eps, min(s_at_zero, s_at_depth))
        band_end = max(s_at_zero, s_at_depth)
        if band_end <= eps:
            return F64_INF

    best = F64_INF
    for family in range(I32_TWO):
        if family == I32_ZERO:
            nx, nz = ct, -st
            plane_spacing, exit_rate_sign = spacing * ct, F64_ONE
        else:
            nx, nz = st, ct
            plane_spacing, exit_rate_sign = spacing * st, -F64_ONE
        rate = _groove_mul(nx, dx) + _groove_mul(nz, dz)
        if rate == F64_ZERO:
            continue
        origin = _groove_mul(nx, px) + _groove_mul(nz, pz)
        transformed = (origin + _groove_mul(band_start, rate)) / plane_spacing
        # Keep the index as a double: floor and ceil are integral values,
        # and their product with plane_spacing is computed in FP64.
        floor_index, ceil_index = xp.floor(transformed), xp.ceil(transformed)
        for base_choice in range(I32_TWO):
            base = floor_index if base_choice == I32_ZERO else ceil_index
            for offset in range(I32_NEG_ONE, I32_TWO):
                s = (_groove_mul(base + offset, plane_spacing) - origin) / rate
                if s <= eps or s > band_end or s >= best:
                    continue
                qx, qz = px + _groove_mul(s, dx), pz + _groove_mul(s, dz)
                if qz < -band_tol or qz > depth + band_tol:
                    continue
                is_exit, is_entry = _groove_transition(
                    qx, qz, dx, dz, spacing, depth, st, ct, eps, exit_rate_sign * rate
                )
                if transition_code == I32_ZERO:
                    accept = is_exit or is_entry
                elif transition_code == I32_ONE:
                    accept = is_exit
                else:
                    accept = is_entry
                if accept:
                    best = s
    return best


@jit.rawkernel(device=True)
def _positive_prism_distance(position, direction, lower, upper):
    # Select the face first so opposite directions share one FP64 division.
    if direction == F64_ZERO:
        return F64_INF
    face = lower if direction < F64_ZERO else upper
    distance = (face - position) / direction
    return distance if distance > F64_ZERO else F64_INF


@jit.rawkernel(device=True)
def _first_prism_exit(px, py, pz, dx, dy, dz, bottom, top, width, height):
    """Nearest positive face, with x before y before z on ties."""
    half_width, half_height = F64_HALF * width, F64_HALF * height
    tx = _positive_prism_distance(px, dx, -half_width, half_width)
    ty = _positive_prism_distance(py, dy, -half_height, half_height)
    tz = _positive_prism_distance(pz, dz, bottom, top)
    if tx <= ty and tx <= tz and tx < F64_INF:
        return tx, FACE_X_MIN if dx < F64_ZERO else FACE_X_MAX
    if ty <= tz and ty < F64_INF:
        return ty, FACE_Y_MIN if dy < F64_ZERO else FACE_Y_MAX
    if tz < F64_INF:
        return tz, FACE_Z_MIN if dz < F64_ZERO else FACE_Z_MAX
    return F64_INF, FACE_NONE


@jit.rawkernel(device=True)
def _groove_reentry(sx, sy, sz, dx, dy, dz, spacing, depth, st, ct, finite, width, height, z_total):
    """Race the next entry against the finite prism, with lateral faces first on ties."""
    entry = _first_surface_event(sx, sz, dx, dz, spacing, depth, st, ct, I32_TWO)
    if finite == I32_ONE:
        face_distance, face = _first_prism_exit(
            sx, sy, sz, dx, dy, dz, F64_ZERO, z_total, width, height
        )
        if face < FACE_Z_MIN and face_distance < entry:
            return F64_INF, True
    return entry, False


@jit.rawkernel(device=True)
def _advance_groove_vacuum(
    pos, clock, electron, entry, dx, dy, dz, spacing, energy, rows, slot, write_row
):
    """Record the vacuum leg and restore the phase space just inside the facet."""
    at = electron * I32_THREE
    sx, sy, sz = pos[at], pos[at + I32_ONE], pos[at + I32_TWO]
    ex = sx + _groove_mul(entry, dx)
    ey = sy + _groove_mul(entry, dy)
    ez = sz + _groove_mul(entry, dz)
    if write_row:
        rows[slot, 0] = sx
        rows[slot, 1] = sy
        rows[slot, 2] = sz
        rows[slot, 3] = ex
        rows[slot, 4] = ey
        rows[slot, 5] = ez
        rows[slot, 6] = energy
        rows[slot, 7] = clock[electron]
    clock[electron] += entry / _beta_from_keV(energy)
    eps = max(F64_TWO * F64_GROOVE_BAND_TOL * spacing, F64_TWO * F64_GROOVE_REL_EPS * spacing)
    pos[at] = ex + _groove_mul(eps, dx)
    pos[at + I32_ONE] = ey + _groove_mul(eps, dy)
    pos[at + I32_TWO] = ez + _groove_mul(eps, dz)


@jit.rawkernel(device=True)
def _advance_groove_surface(
    pos, clock, electron, dx, dy, dz, spacing, depth, st, ct,
    finite, width, height, z_total, energy, rows, base, cap,
    vac_count, surface_count, zero_count, step, max_steps, short_fragment,
):  # fmt: skip
    at = electron * I32_THREE
    sx, sy, sz = pos[at], pos[at + I32_ONE], pos[at + I32_TWO]
    entry, side = _groove_reentry(
        sx, sy, sz, dx, dy, dz, spacing, depth, st, ct, finite, width, height, z_total
    )
    terminal = not xp.isfinite(entry) and not side
    error = I8_GROOVE_OK
    if xp.isfinite(entry):
        _advance_groove_vacuum(
            pos, clock, electron, entry, dx, dy, dz, spacing, energy,
            rows, base + vac_count, vac_count < cap,
        )  # fmt: skip
        vac_count += I32_ONE
        surface_count += I32_ONE
        step -= I32_ONE  # The re-entry fragment is uncharged.
        if surface_count > max_steps:
            error = I8_GROOVE_EVENT_LIMIT
    zero_count = zero_count + I32_ONE if short_fragment else I32_ZERO
    if error == I8_GROOVE_OK and zero_count >= I32_TWO:
        error = I8_GROOVE_ZERO_LENGTH
    return step, vac_count, surface_count, zero_count, terminal, side, error


@jit.rawkernel(device=True)
def _cutoff_solve_idle(lazy, bound, E_keV, E_cut_keV, step_ang):
    """True when the midpoint cutoff solve provably cannot truncate this row.

    Device twin of ``_jit_cutoff_bound.cutoff_solve_idle`` (#841, #2123); the
    proof and the per-layer ``bound`` are that module's.
    """
    delta = E_keV - E_cut_keV
    if lazy == I32_TWO:
        # Mixed tables have a factor-of-two margin for this FP64 product.
        return delta > bound * step_ang
    return lazy == I32_ONE and delta > F64_ZERO and delta / bound > step_ang


@jit.rawkernel(device=True)
def _beta_from_keV(E_i):
    lorentz_factor = F64_ONE + E_i * F64_ONE_OVER_511
    inverse_gamma_squared = F64_ONE / (lorentz_factor * lorentz_factor)
    return (F64_ONE - inverse_gamma_squared) ** F64_HALF


@jit.rawkernel(device=True)
def _rate_mott(E_i, mott_numer, mott_denom1, mott_denom2):
    """Browning total elastic cross section [cm^2] times number density."""
    sqrt_energy_keV = xp.sqrt(E_i)
    return mott_numer / (E_i + mott_denom1 * sqrt_energy_keV + mott_denom2 / sqrt_energy_keV)


@jit.rawkernel(device=True)
def _alpha_sr_joy(sr_joy_numer, E_keV):
    return sr_joy_numer / E_keV


@jit.rawkernel(device=True)
def _sr_energy_factor(E_i):
    ratio = (E_i + np.float64(511.0)) / (E_i + np.float64(1024.0))
    return ratio * ratio


@jit.rawkernel(device=True)
def _rate_sr(E_i, energy_factor, sr_rate_over_joy, sr_joy_numer):
    return sr_rate_over_joy / (E_i + sr_joy_numer) * energy_factor


@jit.rawkernel(device=True)
def _dEds_packed(L_Js, L_ks, L_coeffs, L_E_cross, row, n_el, E_i):
    """Spliced Joy--Luo/Berger--Seltzer stopping over one layer's element row.

    The midpoint rule needs ``dE/ds`` at three energies per flight, so the
    element loop is a device function here rather than inlined as it was under
    the frozen rule. Each element switches at its own crossover, exactly as in
    ``transport._dEds_spliced_packed_scalar`` -- this must stay bit-comparable
    with the CPU cores, so the arithmetic is written in the same order.

    No density-effect term: the CPU twin carries a ``delta`` parameter that every
    call site passes ``0.0``, and ``x - 0.0`` is exactly ``x``, so the two agree
    bit-for-bit today. Whoever lands the density effect (checklist B) has to add
    it *here* as well, which is the one place the shared signature does not force.

    Validation: relativistic-bethe-stopping
    """
    tau = E_i / F64_MC2_KEV
    gamma = F64_ONE + tau
    beta_sq = F64_ONE - F64_ONE / (gamma * gamma)
    f_minus = (
        F64_ONE
        - beta_sq
        + (tau * tau / F64_EIGHT - (F64_TWO * tau + F64_ONE) * F64_LN2) / (gamma * gamma)
    )

    joy_luo_total = F64_ZERO
    bethe_stopping_sum = F64_ZERO
    element_index = I32_ZERO
    while element_index < n_el:
        mean_excitation_keV = L_Js[row + element_index]
        stopping_coefficient = L_coeffs[row + element_index]
        if E_i < L_E_cross[row + element_index]:
            k = L_ks[row + element_index]
            joy_luo_total += stopping_coefficient * xp.log(
                F64_JL_166 * (E_i + k * mean_excitation_keV) / mean_excitation_keV
            )
        else:
            reduced_excitation_energy = mean_excitation_keV / F64_MC2_KEV
            bethe_stopping_sum += stopping_coefficient * (
                xp.log(
                    tau
                    * tau
                    * (tau + F64_TWO)
                    / (F64_TWO * reduced_excitation_energy * reduced_excitation_energy)
                )
                + f_minus
            )
        element_index += I32_ONE
    return -F64_JL_PREFACTOR / E_i * joy_luo_total - F64_BS_PREFACTOR / beta_sq * bethe_stopping_sum


@jit.rawkernel(device=True)
def _dEds_sbethe(L_logE, L_logS, row, count, E_i, hint):
    """Log-log interpolate one flattened SBETHE stopping-table row.

    The host entry point has already checked the table domain. Endpoint clamps
    therefore cover only roundoff at the validated 1 keV and 1 GeV bounds.

    Validation: sbethe-corrected-stopping
    """
    log_e = xp.log(E_i)
    last = count - I32_ONE
    # Keep the upper node of the previous query. Recheck against this
    # layer's grid, including the original left-sided tie rule at knots.
    upper = hint
    if not (
        hint > I32_ZERO
        and hint <= last
        and L_logE[row + hint - I32_ONE] < log_e
        and log_e < L_logE[row + hint]
    ):
        if log_e <= L_logE[row]:
            return -xp.exp(L_logS[row]), I32_ONE
        if log_e >= L_logE[row + last]:
            return -xp.exp(L_logS[row + last]), last
        lower_idx = I32_ZERO
        upper = last
        while lower_idx < upper:
            mid_idx = (lower_idx + upper) // I32_TWO
            if L_logE[row + mid_idx] < log_e:
                lower_idx = mid_idx + I32_ONE
            else:
                upper = mid_idx
    lower = upper - I32_ONE
    log_e_lower = L_logE[row + lower]
    fraction = (log_e - log_e_lower) / (L_logE[row + upper] - log_e_lower)
    log_stopping = L_logS[row + lower] + fraction * (L_logS[row + upper] - L_logS[row + lower])
    return -xp.exp(log_stopping), upper


@jit.rawkernel(device=True)
def _urban_stream_key(stream_key):
    """Per-electron straggling key. Mirrors transport._urban_stream_key_scalar."""
    return _splitmix64(stream_key ^ URBAN_STREAM_SALT)


@jit.rawkernel(device=True)
def _urban_flight_key(urban_key, flight, substep):
    """Per-``(flight, substep)`` straggling key.

    Mirrors transport._urban_flight_key_scalar: a 32/32 bit pack of
    ``(flight, substep)`` re-hashed through the same SplitMix64 finalizer.
    ``flight``/``substep`` arrive as ``uint64`` already (cast at the call
    site from the kernel's ``int32`` counters), matching the host's
    ``np.uint64(flight) << 32`` packing.
    """
    combined = (flight << np.uint64(32)) + substep
    return _splitmix64(urban_key + SM64_GOLDEN * combined)


@jit.rawkernel(device=True)
def _urban_ionisation(u, T_up):
    """Inverse CDF of the ``1/E^2`` continuum on ``[E_0, T_up]`` [keV].

    Mirrors transport._urban_ionisation_keV.
    """
    return URBAN_E0_KEV / (F64_ONE - u * (T_up - URBAN_E0_KEV) / T_up)


@jit.rawkernel(device=True)
def _dEds_spliced_element(J, k, coeff, E_cross, E_i):
    """One element's contribution to the spliced stopping power [keV/Ang].

    Mirrors transport._dEds_spliced_element_scalar (one loop body of
    ``_dEds_packed`` above, without the row accumulation): the Urban sampler
    needs each element's own ``C_i = |dE/dx|_i``, not the layer total.
    """
    tau = E_i / F64_MC2_KEV
    gamma = F64_ONE + tau
    beta_sq = F64_ONE - F64_ONE / (gamma * gamma)
    if E_i < E_cross:
        return -F64_JL_PREFACTOR / E_i * coeff * xp.log(F64_JL_166 * (E_i + k * J) / J)
    f_minus = (
        F64_ONE
        - beta_sq
        + (tau * tau / F64_EIGHT - (F64_TWO * tau + F64_ONE) * F64_LN2) / (gamma * gamma)
    )
    reduced_excitation_energy = J / F64_MC2_KEV
    return (
        -F64_BS_PREFACTOR
        / beta_sq
        * coeff
        * (
            xp.log(
                tau
                * tau
                * (tau + F64_TWO)
                / (F64_TWO * reduced_excitation_energy * reduced_excitation_energy)
            )
            + f_minus
        )
    )


@jit.rawkernel(device=True)
def _urban_poisson(lam, key, counter):
    """Poisson count with mean ``lam`` drawn from ``(key, counter...)``.

    Mirrors transport._urban_poisson_scalar: bounded-rate inverse-CDF chunks,
    one uniform each, summed by Poisson additivity. Device functions return one
    value, so the caller advances its own counter by the chunk count
    ``_urban_poisson_chunks(lam)``.
    """
    n = I32_ZERO
    if lam > F64_ZERO:
        chunks = np.int32(xp.ceil(lam / URBAN_POISSON_CHUNK_MAX))
        chunk_lam = lam / np.float64(chunks)
        chunk = I32_ZERO
        while chunk < chunks:
            u = _stream_uniform(key, counter + np.uint64(chunk))
            p = xp.exp(-chunk_lam)
            cdf = p
            k = I32_ZERO
            while u >= cdf:
                k += I32_ONE
                p = p * chunk_lam / np.float64(k)
                next_cdf = cdf + p
                if next_cdf <= cdf:
                    break
                cdf = next_cdf
            n += k
            chunk += I32_ONE
    return n


@jit.rawkernel(device=True)
def _urban_poisson_chunks(lam):
    """Uniforms :func:`_urban_poisson` consumes for mean ``lam``."""
    chunks = U64_ZERO
    if lam > F64_ZERO:
        chunks = np.uint64(xp.ceil(lam / URBAN_POISSON_CHUNK_MAX))
    return chunks


@jit.rawkernel()
def _stage_urban_levels(Z, J, levels, size):
    """Precompute the candidate two-level solution for each material element."""
    i = jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x
    if i < size:
        z = Z[i]
        e2 = URBAN_E2_KEV_PER_Z2 * z * z
        f2 = F64_ZERO
        e1 = J[i]
        if z > F64_TWO:
            f2 = F64_TWO / z
            e1 = xp.exp((xp.log(e1) - f2 * xp.log(e2)) / (F64_ONE - f2))
        levels[3 * i] = e1
        levels[3 * i + 1] = e2
        levels[3 * i + 2] = f2


@jit.rawkernel(device=True)
def _urban_sample_compound(
    L_urban_levels,
    L_Js,
    L_ks,
    L_coeffs,
    L_E_cross,
    row,
    n_el,
    E_j,
    step_j,
    stopping_scale,
    flight_key,
):
    """Urban collision loss of one layer row over ``step_j`` [keV, positive].

    Mirrors transport._urban_sample_compound_keV / _urban_sample_element_keV /
    _urban_channels_scalar / _urban_levels_scalar / _urban_poisson_scalar: one
    independent Bragg-additive draw per element with its own ``C_i``, scaled by
    ``stopping_scale``, from ``(flight_key, counter)`` with the counter starting
    at 0 for every ``(flight, substep)``. Shared by the exact and LUT kernels so
    both sample the same law in the same draw order.

    Validation: energy-loss-straggling
    """
    counter = U64_ZERO
    loss = F64_ZERO
    tau_u = E_j / F64_MC2_KEV
    gamma_u = F64_ONE + tau_u
    beta_sq_u = F64_ONE - F64_ONE / (gamma_u * gamma_u)
    two_mc2_bg2_u = F64_TWO * F64_MC2_KEV * tau_u * (tau_u + F64_TWO)
    T_up_u = F64_HALF * E_j
    element_index = I32_ZERO
    while element_index < n_el:
        Jc = L_Js[row + element_index]
        Cc = (
            -_dEds_spliced_element(
                Jc,
                L_ks[row + element_index],
                L_coeffs[row + element_index],
                L_E_cross[row + element_index],
                E_j,
            )
            * stopping_scale
        )

        valid_u = T_up_u > URBAN_E0_KEV and Cc > F64_ZERO
        L_I_u = F64_ZERO
        if valid_u:
            L_I_u = xp.log(two_mc2_bg2_u / Jc) - beta_sq_u
            valid_u = L_I_u > F64_ZERO

        dE_elem = F64_ZERO
        if not valid_u:
            dE_elem = Cc * step_j
        else:
            # Levels (transport._urban_levels_scalar): the K-shell channel
            # E_2 = 10 Z^2 eV re-solves to f_1=1, E_1=I whenever it is
            # inadmissible, which keeps <dE> = C s exact rather than
            # overshooting under a naive clamp.
            level = I32_THREE * (row + element_index)
            E_2_u = L_urban_levels[level + I32_ONE]
            f_2_u = L_urban_levels[level + I32_TWO]
            f_1_u = F64_ONE
            E_1_u = Jc
            L_1_u = L_I_u
            sigma_2_u = F64_ZERO
            soft_u = Cc * (F64_ONE - URBAN_RATE) / L_I_u
            if f_2_u > F64_ZERO and E_2_u < T_up_u:
                L_2_u = xp.log(two_mc2_bg2_u / E_2_u) - beta_sq_u
                if L_2_u > F64_ZERO:
                    E_1_cand = L_urban_levels[level]
                    L_1_cand = xp.log(two_mc2_bg2_u / E_1_cand) - beta_sq_u
                    if L_1_cand > F64_ZERO:
                        f_1_u = F64_ONE - f_2_u
                        E_1_u = E_1_cand
                        L_1_u = L_1_cand
                        sigma_2_u = soft_u * (f_2_u / E_2_u) * L_2_u
            sigma_1_u = soft_u * (f_1_u / E_1_u) * L_1_u
            sigma_3_u = (
                Cc
                * URBAN_RATE
                * (T_up_u - URBAN_E0_KEV)
                / (URBAN_E0_KEV * T_up_u * xp.log(T_up_u / URBAN_E0_KEV))
            )

            lam1 = sigma_1_u * step_j
            dE_elem += np.float64(_urban_poisson(lam1, flight_key, counter)) * E_1_u
            counter = counter + _urban_poisson_chunks(lam1)
            lam2 = sigma_2_u * step_j
            dE_elem += np.float64(_urban_poisson(lam2, flight_key, counter)) * E_2_u
            counter = counter + _urban_poisson_chunks(lam2)
            # n_3, then its continuum quanta: exact inverse CDF of the 1/E^2
            # spectrum, one uniform each (transport._urban_sample_element_keV).
            lam3 = sigma_3_u * step_j
            n3 = _urban_poisson(lam3, flight_key, counter)
            counter = counter + _urban_poisson_chunks(lam3)
            kq = I32_ZERO
            while kq < n3:
                dE_elem += _urban_ionisation(_stream_uniform(flight_key, counter), T_up_u)
                counter = counter + U64_ONE
                kq += I32_ONE

        loss += dE_elem
        element_index += I32_ONE
    return loss


@jit.rawkernel(device=True)
def _lut_lerp_at(table, row_base, lut_n_energy, lut_log_E_min, lut_inv_dlogE, E_i):
    """Interpolate a flattened LUT row at an arbitrary energy.

    The frozen path indexes the grid once per flight and reuses the index for
    every table, so it stays inlined. The midpoint rule evaluates the same
    tables at the cutoff, predictor, and midpoint energies, which needs the
    clamped index lookup as a callable. Same arithmetic as the host
    ``_lut_index_frac_scalar`` / ``_lut_lerp_2d`` pair -- including the branch
    order, which tests the upper clamp first so a non-finite coordinate lands on
    the lower clamp instead of ``int(energy_coordinate)``; ``row_base`` is ``L * lut_n_energy``
    for a per-layer table and zero for a 1-D one.
    """
    energy_coordinate = (xp.log(E_i) - lut_log_E_min) * lut_inv_dlogE
    last_index = lut_n_energy - I32_ONE
    if energy_coordinate >= last_index:
        lower_idx = last_index - I32_ONE
        fraction = F64_ONE
    elif energy_coordinate > F64_ZERO:
        lower_idx = np.int32(energy_coordinate)
        fraction = energy_coordinate - lower_idx
    else:
        lower_idx = I32_ZERO
        fraction = F64_ZERO
    table_offset = row_base + lower_idx
    lower_value = table[table_offset]
    return lower_value + fraction * (table[table_offset + I32_ONE] - lower_value)


@jit.rawkernel(device=True)
def _interp_mott_log_alpha(logE_eV, logE_flat, logA_flat, start, length):
    """Linear interpolation with ``np.interp`` endpoint clamping."""
    first = start
    last = start + length - I32_ONE
    if logE_eV <= logE_flat[first]:
        return logA_flat[first]
    if logE_eV >= logE_flat[last]:
        return logA_flat[last]

    lower_idx = first
    upper_idx = last
    while upper_idx - lower_idx > I32_ONE:
        mid_idx = (lower_idx + upper_idx) // I32_TWO
        if logE_flat[mid_idx] <= logE_eV:
            lower_idx = mid_idx
        else:
            upper_idx = mid_idx

    x0 = logE_flat[lower_idx]
    x1 = logE_flat[upper_idx]
    y0 = logA_flat[lower_idx]
    y1 = logA_flat[upper_idx]
    return y0 + (logE_eV - x0) * (y1 - y0) / (x1 - x0)


@jit.rawkernel(device=True)
def _elsepa_invert_row(cdf, pdf, mu, n_mu, guide, guide_cells, row, xi):
    """Exact inversion of one piecewise-linear angular density.

    Device port of :func:`pyrite.montecarlo.transport.scattering._elsepa_invert_row`
    and its guided panel search ``_elsepa_panel`` on ``(rows, n_mu)`` and
    ``(rows, guide_cells + 1)`` tables flattened C-order.
    """
    base = row * n_mu
    guide_base = row * (guide_cells + I32_ONE)
    scaled_xi = xi * np.float64(guide_cells)
    guide_cell = I32_ZERO
    if scaled_xi >= np.float64(guide_cells):
        guide_cell = guide_cells - I32_ONE
    elif scaled_xi > F64_ZERO:
        guide_cell = np.int32(scaled_xi)
    lower_idx = guide[guide_base + guide_cell]
    upper_idx = guide[guide_base + guide_cell + I32_ONE] + I32_ONE
    while upper_idx - lower_idx > I32_ONE:
        mid_idx = (lower_idx + upper_idx) // I32_TWO
        if cdf[base + mid_idx] <= xi:
            lower_idx = mid_idx
        else:
            upper_idx = mid_idx
    mu_width = mu[lower_idx + I32_ONE] - mu[lower_idx]
    lower_pdf = pdf[base + lower_idx]
    upper_pdf = pdf[base + lower_idx + I32_ONE]
    interval_probability = xi - cdf[base + lower_idx]
    scaled_lower_pdf = mu_width * lower_pdf
    discriminant = (
        scaled_lower_pdf * scaled_lower_pdf
        + F64_TWO * mu_width * (upper_pdf - lower_pdf) * interval_probability
    )
    if discriminant < F64_ZERO:
        discriminant = F64_ZERO
    inversion_denominator = scaled_lower_pdf + xp.sqrt(discriminant)
    interval_fraction = F64_ZERO
    if inversion_denominator > F64_ZERO:
        interval_fraction = F64_TWO * interval_probability / inversion_denominator
    if interval_fraction < F64_ZERO:
        interval_fraction = F64_ZERO
    if interval_fraction > F64_ONE:
        interval_fraction = F64_ONE
    return mu[lower_idx] + interval_fraction * mu_width


@jit.rawkernel(device=True)
def _elsepa_invert_tail(ccdf, pdf, mu, n_mu, guide, guide_cells, row, tail):
    """:func:`_elsepa_invert_row` from the tail ``t = 1 - xi`` on ``ccdf = 1 - cdf``.

    The same panel, guide window and stable root, with the comparison
    ``cdf <= xi`` written ``ccdf >= t`` and the panel mass ``xi - cdf`` written
    ``ccdf - t``; ``xi`` in guide cell ``j`` is ``t`` in
    ``(1 - (j + 1) / cells, 1 - j / cells]``. In exact arithmetic it returns the
    same ``mu``. Only the FP32 twin of :func:`_elsepa_quantile_mu` calls it
    (#1013): a binary32 ``t`` and ``ccdf`` keep relative precision at the top of
    the law, where ``xi`` and ``cdf`` near 1 resolve only ``2^-24``.

    Validation: gpu-mixed-precision-tables
    """
    base = row * n_mu
    guide_base = row * (guide_cells + I32_ONE)
    scaled_tail = tail * np.float64(guide_cells)
    guide_cell = guide_cells - I32_ONE
    if scaled_tail >= np.float64(guide_cells):
        guide_cell = I32_ZERO
    elif scaled_tail > F64_ZERO:
        guide_cell = guide_cells - I32_ONE - np.int32(scaled_tail)
    lower_idx = guide[guide_base + guide_cell]
    upper_idx = guide[guide_base + guide_cell + I32_ONE] + I32_ONE
    while upper_idx - lower_idx > I32_ONE:
        mid_idx = (lower_idx + upper_idx) // I32_TWO
        if ccdf[base + mid_idx] >= tail:
            lower_idx = mid_idx
        else:
            upper_idx = mid_idx
    mu_width = mu[lower_idx + I32_ONE] - mu[lower_idx]
    lower_pdf = pdf[base + lower_idx]
    upper_pdf = pdf[base + lower_idx + I32_ONE]
    interval_probability = ccdf[base + lower_idx] - tail
    scaled_lower_pdf = mu_width * lower_pdf
    discriminant = (
        scaled_lower_pdf * scaled_lower_pdf
        + F64_TWO * mu_width * (upper_pdf - lower_pdf) * interval_probability
    )
    if discriminant < F64_ZERO:
        discriminant = F64_ZERO
    inversion_denominator = scaled_lower_pdf + xp.sqrt(discriminant)
    interval_fraction = F64_ZERO
    if inversion_denominator > F64_ZERO:
        interval_fraction = F64_TWO * interval_probability / inversion_denominator
    if interval_fraction < F64_ZERO:
        interval_fraction = F64_ZERO
    if interval_fraction > F64_ONE:
        interval_fraction = F64_ONE
    return mu[lower_idx] + interval_fraction * mu_width


#: ``I32_ONE`` in the FP32 twins (``_jit_precision.TWIN_CONSTANTS``), where
#: :func:`_elsepa_quantile_mu` inverts from the tail; the FP64 build folds the
#: branch away.
ELSEPA_TAIL_INVERSION = I32_ZERO


@jit.rawkernel(device=True)
def _elsepa_quantile_mu(cdf, pdf, mu, n_mu, guide, guide_cells, row, fraction, xi):
    """``ln E`` geometric quantile mix of the inversions on rows ``row`` and ``row + 1``.

    The ``mu`` that :func:`pyrite.montecarlo.transport.scattering._sample_cos_theta_elsepa`
    maps to ``cos(theta) = 1 - 2 mu``: ``mu0 * exp(f * ln(mu1 / mu0))``, the end
    node at ``f`` 0 or 1, and ``0`` when a node quantile is ``0``
    (:func:`pyrite.montecarlo.transport.scattering._geometric_quantile_mix`).
    ``xi`` is the FP64 deviate in both builds. The FP32 twin forms its tail
    ``1 - xi`` in FP64, rounds that to binary32, and inverts it on ``cdf``,
    which the mixed launch fills with the complementary CDF ``1 - cdf`` (#1013).

    Validation: gpu-mixed-precision-tables
    Validation: elsepa-elastic-sampling
    """
    if ELSEPA_TAIL_INVERSION == I32_ONE:
        tail = np.float64(F64_ONE - xi)
        mu0 = _elsepa_invert_tail(cdf, pdf, mu, n_mu, guide, guide_cells, row, tail)
        mu1 = _elsepa_invert_tail(cdf, pdf, mu, n_mu, guide, guide_cells, row + I32_ONE, tail)
    else:
        mu0 = _elsepa_invert_row(cdf, pdf, mu, n_mu, guide, guide_cells, row, xi)
        mu1 = _elsepa_invert_row(cdf, pdf, mu, n_mu, guide, guide_cells, row + I32_ONE, xi)
    mixed = mu1
    if fraction <= F64_ZERO:
        mixed = mu0
    elif fraction < F64_ONE:
        if mu0 > F64_ZERO and mu1 > F64_ZERO:
            mixed = mu0 * xp.exp(fraction * xp.log(mu1 / mu0))
        else:
            mixed = F64_ZERO
    return mixed


@jit.rawkernel(device=True)
def _searchsorted_right(bounds, x, n):
    lower_idx = I32_ZERO
    upper_idx = n
    while lower_idx < upper_idx:
        mid_idx = (lower_idx + upper_idx) // I32_TWO
        if bounds[mid_idx] <= x:
            lower_idx = mid_idx + I32_ONE
        else:
            upper_idx = mid_idx
    return lower_idx
