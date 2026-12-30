"""Versioned JSONL evidence records emitted by standalone validation checks."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Literal, cast

SCHEMA_REVISION = 1
Verdict = Literal["pass", "fail", "skip"]

CHECK_LEDGER_IDS: Final[dict[str, tuple[str, ...]]] = {
    "checks/faddegon_pb/paired.py": (),  # #1042 air-removal diagnostic
    "checks/faddegon_pb/pilot.py": ("faddegon-lead-bremsstrahlung",),
    "checks/faddegon_pb/production.py": (),  # #1042 production-spectrum comparison
    "checks/local_dose/compare.py": ("electron-local-dose",),
    "checks/mev_full_track/finite_foil.py": ("finite-foil-soft-radiation",),
    "checks/mev_full_track/flight_coherence.py": (),  # #440 fixed-energy pilot, no validation gate
    "checks/mev_full_track/model_audit.py": (
        "e146-response",
        "high-energy-full-track",
        "sbethe-corrected-stopping",
        "seltzer-berger-partition",
        "high-energy-brem-angular",
    ),
    "checks/mev_full_track/patch_brem_model.py": (),  # #440 external model selection
    "checks/photon_full_track/filter_feedback.py": (),  # #2063 per-shard capture only
    "checks/photon_full_track/filter_replay.py": ("photon-named-filter-feedback",),
    "checks/w_transport_tails/capture_pyrite.py": (),
    "checks/w_transport_tails/merge.py": (),
    "checks/w_transport_tails/numerical.py": (),
    "checks/w_transport_tails/projection_audit.py": (),
    "checks/w_transport_tails/reduce.py": (),
    "checks/w_transport_tails/replay.py": (),
    "checks/w_transport_tails/replay_summary.py": (),
    "checks/w_transport_tails/summarize.py": (),
    "checks/cleo/figure_2.py": (),  # #1041 plots archived measurements only
    "checks/cxr_aperture_411.py": (),  # #411 angular acceptance comparison
    "checks/cxr_batch_411.py": (),  # #411 paired CPU FOM diagnostic
    "checks/cxr_boundary_contract_411.py": (),  # #411 synthetic bookkeeping, no physics claim
    "checks/cxr_crossings_2078.py": (),  # #2078 counterexample only
    "checks/cxr_detector_2080.py": ("cxr-photon-detector-estimator",),
    "checks/cxr_flight_sampling_411.py": (),  # #411 escaped sampling diagnostic
    "checks/cxr_interface_411.py": (),  # #411 one-flight exit field, no physics claim
    "checks/cxr_intrinsic_feedback_2079.py": (
        "cxr-internal-source-coarse-graining",
        "cxr-intrinsic-event-feedback",
    ),
    "checks/cxr_medium_2185.py": ("cxr-nonresonant-multiwave",),
    "checks/cxr_filter_first_collision_411.py": (),  # #411 research diagnostic, no physics claim
    "checks/cleo/precision-timing/pruned_scene.py": (),  # #1041 timing only
    "checks/geant4_performance/absorbing_accuracy.py": (),  # #1601 accuracy reference, no claim
    "checks/geant4_performance/absorbing_plan.py": (),  # #1601 planning only
    "checks/geant4_performance/geant4_spectral.py": (),  # #1663 tally adapter, no claim
    "checks/geant4_performance/compare_forward_spectra.py": (),  # #1666 pilot figure only
    "checks/geant4_performance/review_forward_profiles.py": (),  # #1666 archived profiles
    "checks/geant4_performance/spectral_tally.py": (),  # #1663 tally reader and merge
    "checks/beam_entry_rqmc_1898.py": (),  # #1898 fixed-budget pilot
    "checks/code_duplication.py": (),  # #1467 code-health report, no physics claim
    "checks/geant4_performance/benchmark_pilot.py": (),  # #1661 engineering smoke only
    "checks/equal_precision/egsnrc_campaign.py": (),  # #1661 NIST workflow and retry audit
    "checks/geant4_performance/generate_convergence_table.py": (),  # #1041 retained generation only
    "checks/geant4_performance/prepare_convergence_resources.py": (),  # #1041 planning only
    "checks/geant4_performance/summarize_convergence_pilot.py": (),  # #1041 planning only
    "checks/geant4_performance/benchmark_spectral_covariance.py": (),  # #1665 CPU benchmark
    "checks/geant4_performance/audit_primary_pairing.py": (),  # #1041 planning only
    "checks/geant4_performance/amend_convergence_design.py": (),  # #1041 planning only
    "checks/native_cpu_audit.py": (),  # #1432 performance inventory, no physics claim
    "checks/native_cpu_audit/cxr_mask_1716.py": (),  # #1716 CPU pair masking experiment
    "checks/native_cpu_audit/cxr_prep_1690.py": (),  # #1690 CPU attribution
    "checks/native_cpu_audit/transport_attribution.py": (),  # #1693 performance attribution
    "checks/native_cpu_audit/shard_routes_1961.py": (),  # #1961 performance comparison
    "checks/gpu_fast_math_1463.py": (),  # #1463 device fast-math arms, no physics claim
    "checks/ferrite_gpu/score_case.py": (),  # #1864 coherent scoring performance
    "checks/ferrite_gpu/fourier_recurrence.py": (),  # #1870 Fourier reduction performance
    "checks/axial_source_performance.py": (),  # #1154 research measurements only
    "checks/defaults_spectral_gate_642.py": (),
    "checks/inelastic_cutoff_flights_1208.py": (),  # #1208 diagnostic, no physics claim
    "checks/gpu_feeding_probe.py": (),
    "checks/cpu_algorithms/compare.py": (),  # CPU work and accuracy diagnostic
    "checks/cpu_algorithms/explore.py": (),  # Offline measurement viewer
    "checks/gpu_algorithms/compare.py": (),  # GPU work and accuracy diagnostic
    "checks/gpu_algorithms/explore.py": (),  # Offline measurement viewer
    "checks/gpu_algorithms/workloads.py": (),  # Unmodified GPU reference deployment
    "checks/cxr_launch_2008/replay.py": (),  # #2008 CUDA scoring benchmark
    "checks/free_threaded_lanes.py": (),  # #2013 engineering trial
    "checks/_lane_trace.py": (),
    "checks/independent_pipeline_probe.py": (),  # #1631 pipeline benchmark, no physics claim
    "checks/cxr_selection_profile_1200.py": (),  # #1200 performance profile, no physics claim
    "checks/cxr_fp64_reuse.py": (),  # Paired CXR performance screen, no physics claim
    "checks/cxr_layer_escape_reuse.py": (),  # Layered CXR performance screen, no physics claim
    "checks/cxr_tab_grid_1201.py": (),  # #1201 table-mesh comparison, no physics claim
    "checks/node_support_window_1191.py": (),  # frozen replay qualification, not independent validation
    # Optimization comparison is a study diagnostic, not an independent physics claim.
    "checks/pxr_optimization.py": (),
    # #610 capture-policy benchmark: engineering evidence, not a physics claim.
    "checks/pyrite_issue610_overlap_benchmark.py": (),
    "checks/density_propagate_benchmark.py": (),
    "checks/transition_radiation_cpu_benchmark.py": (),  # #1881 CPU benchmark
    # #278 / #286 measurement diagnostics: they record grid error, accuracy vs electron
    # count and per-flush cost as study evidence, not as an independent physics claim.
    # Continuum benchmark diagnostics: engineering evidence, no physics verdict.
    "checks/continuum_grid_convergence.py": (),
    "checks/line_cost_286.py": (),
    "checks/line_grid_candidates_286.py": (),
    "checks/line_policy_286.py": (),
    "checks/line_setup_support_286.py": ("line-tabulation-nan-ceiling",),
    "checks/detector_cone_variance_reduction.py": (),
    "checks/detector_cone_policy.py": (),
    "checks/detector_cone_unbiasedness.py": (),
    "checks/detector_cone_acceptance_379.py": (),
    "checks/detector_cone_fom_379.py": (),
    "checks/detector_cone_grid_1851.py": (),
    "checks/detector_cone_pilot_1851.py": (),
    "checks/detector_cone_stage3_1533.py": (),
    "checks/detector_cone_conditional_1533.py": (),
    "checks/detector_cone_screen_2117.py": (),
    "checks/hard_brem_suffix_1902.py": (),
    "checks/detector_escape_gate_1902.py": (),
    "checks/hard_brem_admission_2087.py": (),
    "checks/hard_brem_math_2087.py": (),
    "checks/weighted_descendant_cost_1571.py": (),
    "checks/weighted_mosaic_1638.py": (),
    "checks/transport_core_parity_1618.py": (),  # #1618 measurement; verdict in ledger text
    # #879 fixed-population spectral/timing diagnostics, not a physics claim.
    "checks/line_roulette_spectral_gate_879.py": (),
    "checks/line_roulette_independent_879.py": (),
    "checks/orientation_roulette_1535.py": (),
    "checks/orientation_importance_1535.py": (),  # Frozen joint orientation pilot
    "checks/orientation_observables_1535.py": (),  # Offline pilot analysis only
    "checks/orientation_widths_1535.py": (),  # Fixed-grid width diagnostics only
    "checks/roulette879_analysis.py": (),
    "checks/line_roulette_fom_879.py": (),
    "checks/line_roulette_blocks_879.py": (),
    "checks/line_roulette_mass_jitter_879.py": (),
    "checks/line_roulette_tail_879.py": (),
    "checks/line_roulette_screen_1534.py": (),
    "checks/line_roulette_stopping_1534.py": (),
    # #875 launch-shape timing diagnostic: bitwise-identity and timing, no physics claim.
    "checks/launch_retune_875.py": (),
    # #916 FP64-pipe profile: ncu source counters and line-info identity, no physics claim.
    "checks/fp64_pipe_916.py": (),
    "checks/brem_source_comparison.py": ("brem-source-comparison",),
    # Fused band scoring diagnostics (#938): performance/parity evidence only.
    "checks/brem_primary_band_benchmark.py": (),
    "checks/sb85_eta_small_kappa_fit.py": ("bremslib-electron-electron",),
    "checks/coherent_flat_omission.py": ("coherent-flat-term-omission",),
    "checks/coherent_physical_population_remote.py": ("coherent-physical-bunch-population",),
    "checks/coherent_window_excluded_dispersion.py": ("coherent-line-grid-windowed-resolution",),
    "checks/coherent_transverse_coherence.py": ("transverse-bunch-form-factor",),
    "checks/collision_statistics_refinement.py": ("energy-controlled-propagation",),
    "checks/cross_reflection_coherence.py": ("cross-reflection-coherence",),
    "checks/fiber_paired_1480.py": (),  # #1480 research diagnostic, no ledger claim
    "checks/fiber_selector_1484.py": ("reflection-yield-tolerance-selector",),
    "checks/fiber_thermal_1480.py": (),  # #1480 research diagnostic, no ledger claim
    "checks/fiber_domain_structure_1485.py": (),  # #1485 research prototype, no ledger claim
    "checks/fiber_history_replay.py": (),
    "checks/fiber_history_automatic_bench.py": (),
    "checks/fiber_seed_qualification.py": (),
    "checks/fiber_joint_mosaic.py": (),
    "checks/fiber_randomized_rolls.py": (),
    "checks/pyrite_adaptive_tail_capture.py": (),
    "checks/test_fiber_history_native.py": (),
    "checks/test_fiber_randomized_rolls.py": (),
    "checks/fiber_nonbasal_cxr_1480.py": (
        "cxr-fiber-azimuthal-kinematics",
        "graphite-nonbasal-structure-factor",
    ),
    "checks/nonbasal_single_flight_1486.py": ("cxr-nonbasal-single-flight-yield",),
    "checks/abtem_channeling_oracle.py": ("cr-density-matrix-split-operator",),
    "checks/dans_diffraction_oracle.py": ("dans-diffraction-oracle",),
    "checks/kephart_occupation.py": ("cr-dechanneling-collapse",),
    # #522 transcribed Andersen et al. (1983) interband rates: comparison, no gate.
    "checks/andersen1983_interband.py": ("cr-lindblad-jump-operators",),
    # #1056 planar fibre research studies: model diagnostics, not exit-code gates.
    "checks/planar_fiber_study.py": ("cr-planar-fiber-unraveling", "cr-axial-fiber-return-deficit"),
    "checks/planar_fiber_budget.py": ("cr-planar-fiber-unraveling", "cr-axial-depth-calibration"),
    "checks/planar_fiber_spectrum.py": ("cr-planar-fiber-regression", "cr-line-shape"),
    # #1057 measured planar yields/widths: comparison record, no pass/fail gate.
    "checks/planar_line_anchors.py": ("cr-line-shape", "cr-yield-assembly"),
    "checks/channeling_handoff.py": ("cr-zone-handoff-accounting",),
    "checks/channeling_overflow.py": ("cr-planar-overflow-spectrum",),
    # #1055 ownership measurement: records ratios, without a pass/fail gate.
    "checks/planar_zone_row_cbs.py": (),
    "checks/channeling_detector_components.py": (),
    # #1148 measured omission of channeled-state PXR on planar zone rows: a report.
    "checks/channeling_zone_pxr_modulation.py": ("cr-planar-zone-pxr-modulation",),
    # #1178 measured GaAs (400) shell-ratio shapes (Nuchter & Sigle 1995).
    "checks/channeling_gaas_systematic_row.py": ("cr-zone-incoherent-flux-weight",),
    # #1198 the same measured shapes through the production runner, zone on/off.
    "checks/channeling_gaas_detector_on_off.py": ("cr-channeling-detector-components",),
    # #1148 measured second-order bound on the omitted zone-row angular spread.
    "checks/channeling_zone_angular_spread.py": ("cr-zone-row-angular-spread",),
    # Axial handoff research diagnostics are recorded in the ledger notes, not
    # as physical validation verdicts.
    "checks/axial_escape_accounting.py": (),
    "checks/axial_matching_study.py": (),
    "checks/axial_fiber_andersen.py": ("cr-axial-fiber-regression",),
    "checks/axial_fiber_angular_map.py": ("cr-axial-fiber-angular",),
    "checks/axial_fiber_source.py": ("cr-axial-fiber-regression",),
    "checks/axial_outgoing_convergence.py": ("cr-axial-fiber-return-deficit",),
    "checks/axial_outgoing_maps.py": ("cr-axial-zone-handoff-accounting",),
    "checks/axial_depth_calibration.py": ("cr-axial-depth-calibration",),
    "checks/axial_fiber_fates.py": ("cr-axial-zone-handoff-physical",),
    # #585 static screen: a screening record, not a support verdict.
    "checks/channeling_submev_axial_screen.py": (),
    "checks/channeling_submev_w001_entry.py": (),
    "checks/channeling_submev_w001_kinematics.py": (),
    # Hardware performance evidence accompanies the CUDA backend validation;
    # it does not add a separate pass/fail ledger claim.
    "checks/axial_mcwf_cuda.py": (),
    "checks/axial_energy_mcwf_cuda.py": (),
    # #344: scheduled orchestration and CPU/CUDA parity are engineering checks,
    # not independent physics evidence eligible for claim promotion.
    "checks/refresh_validation_evidence.py": (),
    "checks/scheduled_cuda_parity.py": (),
    # First-flight CUDA parity/timing is backend evidence, not a physics verdict.
    "checks/assembly_traversal.py": (),
    "checks/photon_first_flight_cuda.py": (),
    # Live streamed scoring memory/wall benchmark (#611): engineering evidence.
    "checks/streamed_scoring_memory.py": (),
    # Private thread-fed ROCm pipeline qualification (#1602).
    "checks/thread_pipeline_integration.py": (),
    "checks/thread_pipeline_native.py": (),
    "checks/thread_pipeline_prepare.py": (),
    # Production trajectory row and movement census (#1688).
    "checks/trajectory_movement.py": (),
    # Bin-mean reducer profile and A/B replay (#1003, #286): engineering evidence.
    "checks/cxr_bin_mean_profile_1003.py": (),
    # Fixed-line population/shape qualification (#944, #945, #1230): measurements.
    "checks/cxr_representation_944_945.py": (),
    "checks/line_sparse_near_286.py": (),
    # Characteristic vs continuum budget evaluation (#1006): engineering evidence.
    # Streamed-block sizing sweep (#907): engineering evidence.
    "checks/streamed_block_sizing.py": (),
    # Adaptive block size: wall, memory and stopping cost (#1252): engineering evidence.
    "checks/_fourier_probe.py": (),
    "checks/adaptive_block_size_1252.py": (),
    "checks/brem_band_profile_1567.py": (),
    "checks/brem_band_stages_1567.py": (),
    "checks/brem_band_absorption_1589.py": (),
    "checks/reflection_share_batch_1576.py": (),
    "checks/score_qualification_1567_1568.py": (),
    "checks/escape_pruning_profile_1568.py": (),
    "checks/absorption_pruning_production_1568.py": ("absorption-pruning-escape-bound",),
    "checks/absorption_pruning_budget_1570.py": ("absorption-pruning-escape-bound",),
    "checks/absorption_pruning_certificate_1939.py": ("absorption-pruning-escape-bound",),
    "checks/absorption_pruning_factorial_1939.py": ("absorption-pruning-escape-bound",),
    "checks/absorption_pruning_intervals_1939.py": (),
    "checks/absorption_pruning_layout_1939.py": (),
    "checks/absorption_pruning_requests_1939.py": (),
    "checks/absorption_pruning_adaptive_1939.py": (),
    "checks/absorption_pruning_families_1939.py": ("absorption-pruning-escape-bound",),
    "checks/absorption_pruning_reference_1939.py": (),
    "checks/cxr_absorption_rejection_1569.py": (),
    "checks/fp64_launch_geometry_1575.py": (),
    "checks/continuum_device_memory_1577.py": (),
    # GPU phase instrumentation overhead and capture window (#1623): engineering evidence.
    "checks/gpu_phases_1623.py": (),
    # Guarded mixed-precision fused BremsLib trials (#1616/#1625): engineering evidence.
    "checks/brem_mixed_precision.py": (),
    "checks/brem_rocm_aot_1724.py": (),
    # Exhaustive device accuracy of the FP32 escape primitives (#1634).
    "checks/fp32_escape_intrinsics_1634.py": ("fp32-escape-depth-admission",),
    # One-arm-per-process phase timing and profiler capture of those variants (#1625).
    "checks/brem_variant_profile_1625.py": (),
    # No-CXR continuum and characteristic scoring baselines (#1587): engineering evidence.
    "checks/no_cxr_scoring_1587.py": (),
    # Shared characteristic-scoring fixtures, CPU (#1691) and GPU band (#1692).
    "checks/characteristic_fixtures.py": (),
    # CPU characteristic attribution and cache scaling (#1691): engineering evidence.
    "checks/characteristic_cpu_attribution_1691.py": (),
    "checks/reflection_selection_subsample_1281.py": ("reflection-yield-tolerance-selector",),
    "checks/reflection_split_selection.py": (
        "detector-cone-variance-reduction",
        "reflection-yield-tolerance-selector",
    ),
    # Formerly pinned family share of the automatic selection (#1302).
    "checks/reference_pins_1302.py": ("reflection-yield-tolerance-selector",),
    # Streamed vs retained adaptive memory/wall/parity A/B (#1281): engineering evidence.
    "checks/streamed_adaptive_ab_1281.py": (),
    # Selected-set line-mass concentration and predicted roulette gain (#1295).
    "checks/line_roulette_selection_1295.py": (),
    # Device Fourier bin-mean reduction phase split (#1296): engineering evidence.
    "checks/fourier_driver_1481.py": (),
    "checks/fourier_device_1541.py": (),
    "checks/fourier_host_1540.py": (),
    "checks/fourier_mode_cap_1320.py": (),
    "checks/fourier_reduction_phases_1296.py": (),
    # Population-local Fourier CXR reduction reassessment (#1572): engineering evidence.
    "checks/population_support_fourier_1572.py": (),
    "checks/adaptive_decision_cadence_1253.py": ("adaptive-sample-size-stopping",),
    "checks/adaptive_tail_1254.py": ("adaptive-sample-size-stopping",),
    "checks/adaptive_tail_attribution_1254.py": ("adaptive-sample-size-stopping",),
    # Characteristic scoring setup/accumulate split (#1005): engineering evidence.
    "checks/characteristic_scoring_1005.py": (),
    "checks/characteristic_nsys_1005.py": (),
    "checks/characteristic_chunk_kernel_1455.py": (),
    "checks/characteristic_device_memory_1455.py": (),
    # Characteristic primary-band attribution (#1692): engineering evidence.
    "checks/characteristic_band_1692.py": (),
    "checks/cherenkov_rectangle_692.py": (
        "cherenkov-guided-spectrum",
        "cherenkov-joint-face-energy",
        "cherenkov-disk-feedback",
        "cherenkov-film-feedback",
        "cherenkov-bent-disk",
        "cherenkov-sommerfeld-plane",
        "cherenkov-disk-rectangle",
        "cherenkov-finite-disk",
        "cherenkov-joint-slab-field",
        "optical-instrument-observable",
    ),
    "checks/cherenkov_readout_692.py": (
        "cherenkov-joint-slab-field",
        "cherenkov-guided-spectrum",
        "cherenkov-joint-face-energy",
        "cherenkov-offset-disk",
        "cherenkov-disk-energy",
        "optical-instrument-observable",
    ),
    "checks/cherenkov_joint_692.py": (
        "cherenkov-joint-slab-field",
        "cherenkov-joint-face-energy",
        "cherenkov-guided-spectrum",
        "cherenkov-finite-disk",
        "cherenkov-offset-disk",
        "cherenkov-disk-energy",
    ),
    "checks/axial_mcwf_precision_cuda.py": (),
    "checks/axial_split_step_precision_cuda.py": (),
    "checks/axial_mcwf_return_flux.py": (),
    "checks/quantum_decoherence_budget.py": ("quantum-decoherence-budget",),
    "checks/recoil_in_crystal_527.py": ("line-recoil-in-crystal",),
    "checks/transverse_recoil_527.py": ("quantum-recoil-observability",),
    "checks/shi_2024_matrix_elements_1103.py": ("shi-2024-fig2-intensity-attribution",),
    "checks/quantum_cb_elements_1134.py": ("cbs-amplitude",),
    "checks/digitize_shi_2024_fig2_1103.py": ("shi-2024-fig2-intensity-attribution",),
    "checks/shaped_electron_1102.py": ("quantum-shaped-cxr-interference",),
    "checks/strain_ensemble_1058.py": ("strain-quasi-static-ensemble",),
    "checks/strained_superlattice_1342.py": ("cr-planar-strained-superlattice",),
    "checks/planar_exit_out_of_plane.py": (
        "cr-planar-exit-out-of-plane",
        "cr-planar-exit-angular",
    ),
    "checks/channeling_material_survey.py": (),
    "checks/channeling_submev_screen.py": (),
    "checks/channeling_submev_width.py": (),
    "checks/channeling_submev_slab.py": (),
    "checks/channeling_submev_current.py": (),
    "checks/channeling_submev_zone.py": (),
    "checks/channeling_submev_match.py": (),
    "checks/channeling_submev_joint.py": (),
    "checks/channeling_submev_amplitudes.py": (),
    "checks/channeling_submev_tail.py": (),
    "checks/channeling_submev_scattering.py": (),
    "checks/srd164_inner_shell_comparison.py": (),
    "checks/channeling_modulated_emission.py": ("channeling-modulated-incoherent-emission",),
    "checks/xraylib_cascade_oracle.py": ("characteristic-radiation",),
    "checks/detector_solid_angle_check.py": (
        "detector-eaglexo",
        "detector-line-broadening",
    ),
    "checks/elsepa_line_sensitivity.py": ("elsepa-elastic-sampling",),
    "checks/elsepa_interpolation_moments.py": ("elsepa-energy-mixture-moments",),
    "checks/elsepa_grid_convergence_1426.py": ("elsepa-elastic-sampling",),
    "checks/elsepa_interp_pair_1426.py": ("elsepa-elastic-sampling",),
    "checks/energy_loss_straggling_observables.py": ("energy-loss-straggling",),
    "checks/energy_step_convergence_matrix.py": ("energy-step-convergence",),
    "checks/feranchuk_check_script.py": ("closed-form-flux", "pxr-amplitude", "cbs-amplitude"),
    "checks/feranchuk_vs_zhai_check.py": ("closed-form-flux", "coherent-line-spectrum"),
    "checks/kinematic_validity_check.py": ("coherent-line-spectrum", "line-energy-dispersion"),
    "checks/line_window_backend_agreement.py": ("line-window-seeding",),
    "checks/longitudinal_coherence_regimes.py": (
        "longitudinal-quantum-bunching",
        "cr-recoil-line-energy",
    ),
    "checks/mosaic_mc_check.py": ("mosaic-analytic", "mosaic-mc"),
    "checks/multilayer_check.py": ("multilayer-stack", "self-absorption"),
    "checks/multilayer_slice3_check.py": ("multilayer-stack", "self-absorption"),
    "checks/multilayer_validation_check.py": ("multilayer-stack", "self-absorption"),
    "checks/transition_radiation_omission.py": ("tr-detected-omission-bound",),
    "checks/xray_cherenkov_588.py": (),  # #588 fitted research scans, no pass/fail gate
    "checks/xray_cherenkov_knulst.py": (),  # #2222 two-angle diagnostic, no calibration gate
    "checks/optical_response_cuda.py": ("optical-material-response",),
    "checks/optical_stack_cuda.py": ("optical-stack-fast-solver",),
    "checks/optical_transition_cuda.py": ("optical-planar-tr", "optical-ctr-population"),
    # #616 measured slit-DR screen: detector geometry is fitted, so no claim.
    "checks/castellano_slit_dr.py": (),
    # Decision evidence for the pixel angular-reconstruction policy (#23); v1
    # makes no ledgered reconstruction-accuracy claim, so it emits no records.
    "checks/pixel_reconstruction_oracle.py": (),
    # Sizing evidence for pair conversion (#275): magnitudes, no pass/fail
    # anchor, so it emits no records.
    "checks/orientation_draws_1899.py": (),  # #1899 fixed-budget pilot
    "checks/pair_conversion_yield.py": (),
    # Native-output/parser inventory (#276), not a transport-physics anchor.
    # Dispatch/runtime evidence (#485), not a transport-physics anchor.
    "checks/physics_adapter_overhead.py": (),
    # Unit-boundary conversion timing, without a physics-validation claim.
    "checks/unit_conversion_overhead.py": (),
    # Distributed orchestration evidence (#681), not a physics-validation claim.
    "checks/dask_execution_smoke.py": (),
    # Checkpoint storage performance (#612), without a physics-validation claim.
    "checks/checkpoint_selective_memory.py": (),
    "checks/checkpoint_sweep_memory.py": (),
    # Browser rendering and Map selection evidence for plotting backends (#622).
    "checks/plotly_browser_bench_622.py": (),
    "checks/plotly_map_pilot_622.py": (),
    # Viewer workload evidence for the trajectory backend decision (#205):
    # resource costs, not transport physics, so they emit no records.
    "checks/trajectory_paraview_probe.py": (),
    "checks/trajectory_viewer_benchmark.py": (),
    "checks/cxr_reduction_benchmark.py": (),
    # Exact CUDA transport kernel build/variant timing (#796, #827): bitwise-
    # matched performance evidence, no physics-validation claim.
    "checks/transport_kernel_builds.py": (),
    "checks/transport_kernel_variants.py": (),
    # Experimental model comparison is descriptive, with no pass/fail verdict.
    "checks/inner_shell_experiment_comparison.py": (),
    "checks/relaxation_references.py": (),
    "checks/shell_ionization_comparison.py": ("eedl-shell-ionization-comparison",),
    "checks/brem_angular_comparison.py": ("bremslib-angular-schiff",),
    "checks/radiation_error_estimator_calibration.py": ("radiation-error-estimators",),
    "checks/shell_secondary_transport_observables.py": ("shell-secondary-transport",),
    "checks/segment_escape_split_ladder.py": ("segment-escape-average",),
    "checks/shell_soft_hard_transport_observables.py": ("shell-soft-hard-transport",),
    "checks/soft_deflection_line_sensitivity.py": ("shell-soft-hard-transport",),
    "checks/soft_inelastic_deflection.py": ("shell-soft-hard-transport",),
    "checks/sinc_bin_integration.py": ("sinc-bin-integration",),
    "checks/substep_invariance.py": ("substep-radiation-invariance",),
    "checks/transport_core_goldens.py": ("electron-transport",),
    # Model sensitivity evidence (#339), without a measured-data pass/fail gate.
    "checks/zhai_hbn_energy_trend.py": (),
}
"""Maintained standalone-check to detailed-ledger claim mappings."""


def _valid_scalar(value: object) -> bool:
    """JSON numbers are finite and distinct from the boolean literals."""
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or isinstance(value, str) or type(value) is int


@dataclass(frozen=True)
class ValidationRecord:
    """One measured, reproducible automated-evidence result for a ledger claim."""

    ledger_id: str
    measured_value: float | str | None
    reference_value: float | str | None
    tolerance: float | str | None
    verdict: Verdict
    revision: str
    recorded_at: str
    check: str
    schema_revision: int = SCHEMA_REVISION

    @classmethod
    def create(
        cls,
        *,
        ledger_id: str,
        measured_value: float | str | None,
        reference_value: float | str | None,
        tolerance: float | str | None,
        verdict: Verdict,
        revision: str,
        check: str,
        recorded_at: str | None = None,
    ) -> ValidationRecord:
        """Build a record, using an explicit UTC timestamp when needed."""
        return cls(
            ledger_id,
            measured_value,
            reference_value,
            tolerance,
            verdict,
            revision,
            recorded_at or datetime.now(UTC).isoformat(),
            check,
        )

    @classmethod
    def from_json(cls, value: dict[str, object]) -> ValidationRecord:
        """Validate and decode one persisted JSONL object."""
        expected = {
            "ledger_id",
            "measured_value",
            "reference_value",
            "tolerance",
            "verdict",
            "revision",
            "recorded_at",
            "check",
            "schema_revision",
        }
        if (
            set(value) != expected
            or type(value["schema_revision"]) is not int
            or value["schema_revision"] != SCHEMA_REVISION
        ):
            raise ValueError("unsupported validation record schema")
        if value["verdict"] not in {"pass", "fail", "skip"}:
            raise ValueError("invalid validation record verdict")
        if not all(
            isinstance(value[field], str) and value[field]
            for field in ("ledger_id", "revision", "recorded_at", "check")
        ):
            raise ValueError("validation record requires non-empty identity fields")
        recorded_at = cast(str, value["recorded_at"])
        if datetime.fromisoformat(recorded_at).utcoffset() != timedelta(0):
            raise ValueError("validation record requires a UTC timestamp")
        scalar_fields = ("measured_value", "reference_value", "tolerance")
        if not all(_valid_scalar(value[field]) for field in scalar_fields):
            raise ValueError("validation record has invalid measured fields")
        return cls(
            ledger_id=cast(str, value["ledger_id"]),
            measured_value=cast(float | str | None, value["measured_value"]),
            reference_value=cast(float | str | None, value["reference_value"]),
            tolerance=cast(float | str | None, value["tolerance"]),
            verdict=cast(Verdict, value["verdict"]),
            revision=cast(str, value["revision"]),
            recorded_at=recorded_at,
            check=cast(str, value["check"]),
            schema_revision=cast(int, value["schema_revision"]),
        )


def write_records(path: Path, records: list[ValidationRecord]) -> None:
    """Replace a check's prior evidence atomically with deterministic JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(
        "".join(
            json.dumps(asdict(record), sort_keys=True, allow_nan=False) + "\n" for record in records
        ),
        encoding="utf-8",
    )
    staged.replace(path)


def verdict_for_exit(exit_code: int) -> Verdict:
    """Map explicit skips (2) and missing remote/cache prerequisites (75) to skip."""
    return "pass" if exit_code == 0 else "skip" if exit_code in {2, 75} else "fail"


def records_for_exit(check: str, exit_code: int, revision: str) -> list[ValidationRecord]:
    """Convert a standalone check process result into records for its claims."""
    try:
        ledger_ids = CHECK_LEDGER_IDS[check]
    except KeyError as exc:
        raise ValueError(f"no ledger mapping registered for {check}") from exc
    verdict = verdict_for_exit(exit_code)
    return [
        ValidationRecord.create(
            ledger_id=ledger_id,
            measured_value=None,
            reference_value=None,
            tolerance=None,
            verdict=verdict,
            revision=revision,
            check=check,
        )
        for ledger_id in ledger_ids
    ]


SYNC_STAMP_NAME: Final = ".pyrite-sync"
"""Code-identity stamp ``pyrite remote sync`` leaves in a synced checkout root."""


def _stamped_revision(root: Path) -> str | None:
    """Return the revision recorded by the last code sync into ``root``.

    ``pyrite remote sync`` unpacks an exported tree, not a repository, so on the
    box this stamp is the only revision evidence there is. A dirty payload is
    reported as ``<revision>-dirty``: the working tree it came from is not
    reproducible from that revision alone, and evidence must say so. A stamp
    whose own revision is unknown yields the payload digest instead, which at
    least identifies the exact code that ran.
    """
    try:
        lines = (root / SYNC_STAMP_NAME).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    fields: dict[str, str] = {}
    for line in lines:
        key, separator, value = line.partition(": ")
        if separator:
            fields[key.strip()] = value.strip()
    revision = fields.get("code_revision", "")
    digest = fields.get("code_digest", "")
    if revision and revision != "unknown":
        return f"{revision}-dirty" if fields.get("code_dirty") == "True" else revision
    return f"synced-{digest}" if digest else None


def _revision_for(root: Path) -> str:
    """Return ``root``'s git revision, or the revision its last code sync stamped.

    Only ask git at a checkout or worktree root. A pinned deployment may
    live inside another checkout whose HEAD has no bearing on the export.
    A real checkout can itself carry a stale sync stamp.
    """
    if not (root / ".git").exists():
        stamped = _stamped_revision(root)
        if stamped is None:
            raise RuntimeError(
                f"cannot determine source revision: {root} is not a git checkout and "
                f"carries no {SYNC_STAMP_NAME} stamp from pyrite remote sync"
            )
        return stamped
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"cannot determine git revision in {root}") from exc
    return result.stdout.strip()


def current_revision() -> str:
    """Return the checked-out source revision used to produce an evidence record.

    Falls back to the synced code stamp when the tree is not a git checkout, so
    evidence collected on the remote box carries a revision instead of crashing
    on ``git rev-parse``.
    """
    return _revision_for(Path(__file__).parents[3])


def read_record_file(path: Path) -> tuple[ValidationRecord, ...]:
    """Read one producer's JSONL file, reporting the offending line on failure."""
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            records.append(ValidationRecord.from_json(json.loads(line)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"malformed validation record {path}:{line_number}") from exc
    return tuple(records)


def read_records(root: Path) -> tuple[ValidationRecord, ...]:
    """Read every JSONL check-evidence file in deterministic path order."""
    return tuple(
        record for path in sorted(root.glob("*.jsonl")) for record in read_record_file(path)
    )
