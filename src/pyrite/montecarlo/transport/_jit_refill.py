"""Finite, lane-local CUDA continuation refill (#2010).

CuPy JIT requires positional arguments (no star expansion). Keep this adapter
in lockstep with the exact kernel ABI. The worker calls that same specialized
body as a device function, including its normal between-step yield and all
per-history state updates. Only the first three arguments change meaning.
"""

import numpy as np

I32_ZERO = np.int32(0)
I32_ONE = np.int32(1)


def refill_kernel(jit, transport):
    """Wrap one specialized exact continuation device function."""

    @jit.rawkernel()
    def _refill_kernel(
        tickets, workers, cap, stream_key, alive, max_steps, n_layers, internal_bounds,
        elastic_model_code_arg, energy_model_code_arg, max_dE_frac, z_total,
        finite_footprint_arg, width_ang, height_ang, clock, pos, dirs, E_cut_by_electrons,
        L_Js, L_urban_levels, L_ks, L_coeffs, L_E_cross, L_ncm3, L_sr_rate_over_joy, L_mott_numer,
        L_mott_denom1, L_mott_denom2, L_sr_joy_numer,
        sbethe_on_arg, L_sbethe_n, L_sbethe_logE, L_sbethe_logS, sbethe_width,
        L_nel, max_el, L_top, L_bot,
        mott_has_table, mott_start, mott_len, mott_logE_flat, mott_logA_flat,
        el_start, el_len, el_logE, el_log_rate, el_cdf, el_pdf, el_mu, el_n_mu, el_guide,
        el_guide_cells, E_keV,
        seg_dir, seg_mid, seg_len, seg_E, seg_t0, seg_id, seg_lay, seg_E_end, seg_t_end,
        seg_flight, seg_substep, seg_event, seg_count, exit_code,
        straggle_on_arg, stragg_dE,
        inelastic_on_arg, il_keys, il_cutoff_eV, il_n, il_logE, il_rate, il_omega2, il_width,
        il_nch, il_max_ch, il_ch_rate, il_ch_U, il_ch_W, il_ch_branch, il_ch_code,
        seg_hard_W, seg_hard_ch, sec_on_arg, seg_hard_dir,
        rad_on_arg, rad_keys, rad_cutoff_eV, rad_nel, rad_nt, rad_z, rad_ncm3, rad_incident,
        rad_nominal, rad_top, rad_chi, rad_plasma, rad_max_el, rad_max_t, rad_n_red,
        seg_rad_k, seg_rad_Z,
        cont_on_arg, cont_slots, cont_i32, cont_u64, cont_f64,
        mixed_on_arg, mix_c2, mix_limit, mix_hf, mix_t1, mix_t2, mix_state,
        sp_cap, sp_policy, sp_count, sp_killed, sp_rows, sp_lineage,
        groove_spacing, groove_depth, groove_st, groove_ct, vacuum_rows, vacuum_count, cont_groove,
        offsets, cursor,
    ):  # fmt: skip
        lane = np.int32(jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x)
        if lane >= workers:
            return
        # Reserve the first wave without atomics. Each further claim is
        # unique, so even zero-row misses have a finite amount of work.
        ticket = lane
        base = lane * cap
        left = cap
        while ticket < tickets:
            offsets[ticket] = base
            transport(
                ticket, base, left, stream_key, alive, max_steps, n_layers, internal_bounds,
                elastic_model_code_arg, energy_model_code_arg, max_dE_frac, z_total,
                finite_footprint_arg, width_ang, height_ang, clock, pos, dirs, E_cut_by_electrons,
                L_Js, L_urban_levels, L_ks, L_coeffs, L_E_cross, L_ncm3, L_sr_rate_over_joy, L_mott_numer,
                L_mott_denom1, L_mott_denom2, L_sr_joy_numer,
                sbethe_on_arg, L_sbethe_n, L_sbethe_logE, L_sbethe_logS, sbethe_width,
                L_nel, max_el, L_top, L_bot,
                mott_has_table, mott_start, mott_len, mott_logE_flat, mott_logA_flat,
                el_start, el_len, el_logE, el_log_rate, el_cdf, el_pdf, el_mu, el_n_mu, el_guide,
                el_guide_cells, E_keV,
                seg_dir, seg_mid, seg_len, seg_E, seg_t0, seg_id, seg_lay, seg_E_end, seg_t_end,
                seg_flight, seg_substep, seg_event, seg_count, exit_code,
                straggle_on_arg, stragg_dE,
                inelastic_on_arg, il_keys, il_cutoff_eV, il_n, il_logE, il_rate, il_omega2, il_width,
                il_nch, il_max_ch, il_ch_rate, il_ch_U, il_ch_W, il_ch_branch, il_ch_code,
                seg_hard_W, seg_hard_ch, sec_on_arg, seg_hard_dir,
                rad_on_arg, rad_keys, rad_cutoff_eV, rad_nel, rad_nt, rad_z, rad_ncm3, rad_incident,
                rad_nominal, rad_top, rad_chi, rad_plasma, rad_max_el, rad_max_t, rad_n_red,
                seg_rad_k, seg_rad_Z,
                cont_on_arg, cont_slots, cont_i32, cont_u64, cont_f64,
                mixed_on_arg, mix_c2, mix_limit, mix_hf, mix_t1, mix_t2, mix_state,
                sp_cap, sp_policy, sp_count, sp_killed, sp_rows, sp_lineage,
                groove_spacing, groove_depth, groove_st, groove_ct, vacuum_rows, vacuum_count, cont_groove,
            )  # fmt: skip
            emitted = np.int32(seg_count[ticket])
            left -= emitted
            if left == I32_ZERO or workers == tickets:
                return
            # A suspended history always consumed all remaining room.
            # Never draw another ID if that would leave it no space.
            base += emitted
            ticket = jit.atomic_add(cursor, I32_ZERO, I32_ONE)

    return _refill_kernel
