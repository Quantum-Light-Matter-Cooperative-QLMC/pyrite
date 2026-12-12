//! Private PyRITE CPU extension. The binding approach comes from Ferrite
//! commit 061da137324ce077e2d108e1075ac501777c3e58 (crates/pyrite-py/src/lib.rs).
//!
//! Detached kernels must own their input data or use storage whose lifetime and
//! immutability are enforced for the duration of the call. NumPy read-only
//! borrows alone do not qualify.
//!
//! Any imported Rayon helper must run width-one work inline with serial
//! iterators. This lets independent outer workers use their own CPU allocation
//! without funneling through the archive's cached single-worker pool. Verify
//! concurrent progress at the adopting call site.

mod bin_mean;
mod continuum_grid;
mod continuum_refinement;
mod si_sensor;

use pyo3::prelude::*;
mod arrays;
mod attenuation;
mod brem_cpu_fused;
mod chantler;
mod compton_profiles;
mod cone_split;
mod continuation;
mod crystal;
mod cutoff_bound;
mod detector_gaussian;
mod detector_graded;
mod dielectric_radiative;
mod electron_batch;
mod electron_copy;
mod elsepa;
mod flight_oracle;
mod formation;
mod fourier_node_sums;
mod grid_diagnostics;
mod groove;
mod grouped_formation;
mod lattice_share;
mod laue_modes;
mod line_interp;
mod line_recoil;
mod mixed_elastic;
mod moment_lookup;
mod node_window;
mod numpy_rng;
mod peaks;
mod photon;
mod photon_navigation;
mod polarization;
mod population_tail;
mod quantum;
mod reduced_energy;
mod resonance;
mod rng;
mod segment_transmission;
mod tabulated_efficiency;
mod thermal;
mod transport;
mod window_plan;

mod prism_exit;

/// Return the version of the private interface understood by this extension.
#[pyfunction]
fn abi_version() -> u32 {
    1
}

#[pymodule(gil_used = true)]
fn _pyrite_ferrite(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<quantum::QuantumAxialStep>()?;
    cone_split::register(module)?;
    continuation::register(module)?;
    numpy_rng::register(module)?;
    module.add_function(wrap_pyfunction!(chantler::materials_chantler_f1f2, module)?)?;
    module.add_function(wrap_pyfunction!(abi_version, module)?)?;
    module.add_function(wrap_pyfunction!(
        quantum::quantum_coherence_transfer,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(quantum::quantum_hermitian_eigh, module)?)?;
    module.add_function(wrap_pyfunction!(
        quantum::quantum_hermitian_eigvalsh,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        laue_modes::spectrum_host_laue_modes,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(brem_cpu_fused::brem_accumulate, module)?)?;
    module.add_function(wrap_pyfunction!(
        brem_cpu_fused::_brem_dispatch_probe,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        detector_gaussian::detector_gaussian_filter,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        detector_graded::detector_graded_kernel,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        detector_graded::detector_graded_outside_mass,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(attenuation::materials_stack_tau, module)?)?;
    module.add_function(wrap_pyfunction!(si_sensor::si_poisson_expected, module)?)?;
    module.add_function(wrap_pyfunction!(
        si_sensor::timepix_split_fractions,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(line_interp::line_bracket, module)?)?;
    module.add_function(wrap_pyfunction!(
        line_interp::line_bracket_bucketed,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(line_interp::line_bracket_spans, module)?)?;
    module.add_function(wrap_pyfunction!(line_interp::line_gather, module)?)?;
    module.add_function(wrap_pyfunction!(line_interp::line_gather_parallel, module)?)?;
    module.add_function(wrap_pyfunction!(resonance::line_bracket_fused, module)?)?;
    module.add_function(wrap_pyfunction!(
        line_recoil::spectrum_host_line_recoil_terms,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        polarization::spectrum_host_polarization_terms,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(bin_mean::spectrum_near_far_bins, module)?)?;
    // Older ABI-1 wheels have only the serial binding without a thread budget.
    module.add(
        "spectrum_near_far_bins_parallel",
        module.getattr("spectrum_near_far_bins")?,
    )?;
    module.add_function(wrap_pyfunction!(
        window_plan::spectrum_host_window_plan,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        node_window::spectrum_sincsq_window_reduce,
        module
    )?)?;
    peaks::register(module)?;
    photon_navigation::register(module)?;
    module.add_function(wrap_pyfunction!(
        population_tail::population_tail_products_f32,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        population_tail::population_tail_products_f64,
        module
    )?)?;
    photon::register(module)?;
    compton_profiles::register(module)?;
    module.add_function(wrap_pyfunction!(
        reduced_energy::bremslib_sub_nodes,
        module
    )?)?;
    cutoff_bound::register(module)?;
    module.add_function(wrap_pyfunction!(
        dielectric_radiative::dielectric_cell_moments_batch,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        moment_lookup::radiative_table_moments_batch,
        module
    )?)?;
    crystal::register(module)?;
    module.add_function(wrap_pyfunction!(
        mixed_elastic::mixed_elastic_batch,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        continuum_grid::continuum_geometric_nodes,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        grouped_formation::spectrum_grouped_formation_reduce,
        module
    )?)?;
    continuum_refinement::register(module)?;
    grid_diagnostics::register(module)?;
    module.add_function(wrap_pyfunction!(rng::stream_keys, module)?)?;
    module.add_function(wrap_pyfunction!(rng::daughter_keys, module)?)?;
    module.add_function(wrap_pyfunction!(rng::keyed_uniforms, module)?)?;
    module.add_function(wrap_pyfunction!(rng::counter_normals, module)?)?;
    module.add_function(wrap_pyfunction!(elsepa::elsepa_rate_batch, module)?)?;
    module.add_function(wrap_pyfunction!(elsepa::elsepa_cosine_batch, module)?)?;
    module.add_function(wrap_pyfunction!(prism_exit::first_prism_exit, module)?)?;
    module.add_function(wrap_pyfunction!(
        groove::groove_first_surface_batch,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(groove::groove_reentry_batch, module)?)?;
    module.add_function(wrap_pyfunction!(
        flight_oracle::transport_first_flight,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        flight_oracle::transport_material_history,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        flight_oracle::transport_hard_collision,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        flight_oracle::transport_hard_photon,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        flight_oracle::transport_electron_history,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        electron_batch::transport_electron_batch,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        electron_batch::electron_scratch_row_bytes,
        module
    )?)?;
    module.add(
        "transport_electron_elastic_models",
        ("sr", "mott", "elsepa"),
    )?;
    module.add("transport_electron_mixed_elastic", true)?;
    module.add("transport_electron_cone_split", true)?;
    module.add_function(wrap_pyfunction!(transport::stopping_sbethe_packed, module)?)?;
    module.add_function(wrap_pyfunction!(
        transport::stopping_spliced_packed,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        transport::urban_sample_compound_batch,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        formation::spectrum_host_formation_factor,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        fourier_node_sums::spectrum_node_sum_blocks,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        segment_transmission::spectrum_host_mean_transmission,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        segment_transmission::spectrum_host_piece_mean_transmission,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        lattice_share::spectrum_host_kernel_at_t,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        lattice_share::spectrum_host_share_profiles,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        lattice_share::spectrum_host_share_integrals,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        lattice_share::spectrum_host_share_theta_delta,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(thermal::materials_debye_integral, module)?)?;
    module.add_function(wrap_pyfunction!(thermal::materials_debye_b_factor, module)?)?;
    module.add_function(wrap_pyfunction!(
        tabulated_efficiency::detectors_tabulated_call,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        tabulated_efficiency::detectors_tabulated_covers,
        module
    )?)?;
    Ok(())
}
