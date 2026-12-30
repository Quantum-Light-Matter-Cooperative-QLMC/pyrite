"""Authoritative test-suite inventory and path ownership, independent of the CLI."""

import fnmatch
from pathlib import Path, PurePosixPath

from pyrite.devtools import repo_root
from pyrite.devtools.errors import AgentToolingError
from pyrite.devtools.suite_inventory import ONLINE_SHARDS, ONLINE_SPLIT_SHARDS
from pyrite.devtools.suite_inventory import PRIMARY_TEST_SUITE_NAMES as PRIMARY_TEST_SUITE_NAMES

ROOT = repo_root()

TEST_SUITE_PATTERNS = {
    "packaging": (
        "dev/test_agent_tooling.py",
        "cli/test_contract.py",
        "cli/test_reference.py",
        "detectors/test_package.py",
        "dev/test_dev.py",
        "dev/test_doc_blocks.py",
        "materials/test_materials_package.py",
        "montecarlo/test_exports.py",
        "plots/test_exports.py",
        "results/test_exports.py",
    ),
    "apps": (
        "notebooks/analysis_app/test_app.py",
        "notebooks/analysis_app/test_analyze.py",
        "notebooks/analysis_app/test_export.py",
        "check/test_app.py",
        "plots/test_material_comparison.py",
        "plots/test_penetration_views.py",
        "plots/test_plotly_detectors.py",
        "plots/test_plotly_material_comparison.py",
        "plots/test_plotly_spectra.py",
        "plots/test_plotly_spectra_compare.py",
        "plots/test_plotly_sweeps.py",
        "notebooks/test_design.py",
        "plots/test_plotly_trajectories.py",
        "plots/test_render_*.py",
        "notebooks/test_scan_app.py",
        "notebooks/test_split_apps.py",
        "notebooks/test_trace_app.py",
        "plots/test_trajectories.py",
        "materials/test_validation_background.py",
        "notebooks/test_viewer.py",
    ),
    "cli": (
        "checkpoint/test_archive.py",
        "cli/test_blaze.py",
        "materials/test_catalog_startup_errors.py",
        "check/test_config.py",
        "checkpoint/test_cli.py",
        "checkpoint/test_gc.py",
        "cli/test_*.py",
        "energy-grid/test_cli.py",
        "scan/test_local_dashboard.py",
        "montecarlo/test_output_noise.py",
        "remote/test_remote_command_*.py",
        "remote/test_click.py",
        "scan/test_scan_*.py",
        "checkpoint/test_slim.py",
    ),
    # Genuine cross-directory exceptions to TEST_SUITE_DIRECTORIES.
    "transport": ("montecarlo/test_cone_split.py", "montecarlo/test_cone_split_weights.py"),
    "quantum": ("montecarlo/channeling/test_channeling_bloch.py",),
    "channeling": ("materials/test_channeling_*.py",),
}

# Directory-owned suites (#854): every module below one of these directories
# belongs to its suite, so a new module needs no edit here. TEST_SUITE_PATTERNS
# entries (first match) win over directories; ``core`` owns the rest.
TEST_SUITE_DIRECTORIES = {
    "montecarlo/transport": "transport",
    "montecarlo/collisions": "transport-collisions",
    "montecarlo/cascades": "transport-cascades",
    "montecarlo/runner": "transport-runner",
    "montecarlo/spectrum": "spectrum",
    "montecarlo/coherent": "spectrum-coherent",
    "montecarlo/brem": "spectrum-brem",
    "montecarlo/channeling": "channeling",
    "montecarlo/quantum": "quantum",
    "energy-grid": "energy-grid",
    "materials": "materials",
    "xsgen": "xsgen",
}

INTEGRATION_TESTS = (
    "notebooks/analysis_app/test_app.py",
    "cli/test_contract.py",
    "materials/test_materials_package.py",
    "montecarlo/test_exports.py",
    "remote/test_remote_command_successful.py",
    "results/test_exports.py",
    "scan/test_run.py",
    "scan/test_sweep.py",
)
# Modules holding ``identity_pin`` tests (#1316); the ``identity-pins`` suite runs
# only those tests (``-m identity_pin``). ``--update-pins`` re-mints every pin.
IDENTITY_PIN_TESTS = (
    "campaign/test_channeling_section.py",
    "detectors/test_acceptance.py",
    "materials/test_profiles.py",
    "montecarlo/runner/test_case.py",
    "scan/test_adaptive_api.py",
)

# Existing test functions, not duplicate implementations. All their parametrizations
# run. A missing/renamed required function must fail the compatibility lane.
COMPATIBILITY_ANCHORS = {
    "compiled-transport": (
        "montecarlo/runner/test_block_transport.py::test_runner_blocks_equal_fixed_n_spectra",
        "montecarlo/collisions/test_mixed_elastic.py::test_zero_c1_is_bitwise_detailed_transport",
    ),
    "collision-rng": (
        "montecarlo/runner/test_block_transport.py::"
        "test_counter_uniforms_match_an_independent_reference",
        "montecarlo/collisions/test_straggling_rng_plumbing.py::"
        "test_straggle_dE_keV_reproduces_from_seed_electron_flight",
    ),
    "positron-cascade": (
        "montecarlo/cascades/test_positron_cascade.py::"
        "test_positrons_are_launched_transported_and_energy_closes",
        "montecarlo/cascades/test_positron_annihilation.py::"
        "test_cascade_annihilation_is_reproducible",
    ),
    "coherent-cxr": (
        "montecarlo/coherent/test_coherent_emission.py::"
        "test_batched_coherent_matches_legacy_per_hkl_reference",
    ),
    "fiber-cxr": (
        "montecarlo/spectrum/test_fiber_model_1480.py::test_real_kernel_is_sixty_degree_periodic",
    ),
    "fourier": (
        "montecarlo/spectrum/test_fourier_host.py::test_jit_near_far_matches_the_numpy_bin_mean",
        "montecarlo/spectrum/test_fourier_host.py::"
        "test_host_reduction_matches_exact_bin_means_and_reference",
    ),
    "bremsstrahlung": (
        "montecarlo/brem/test_brem_primary_band.py::test_band_primary_parity_and_moments",
    ),
    "characteristic": (
        "montecarlo/spectrum/test_characteristic.py::"
        "test_fused_shell_interpolation_is_bitwise_the_per_shell_chain",
        "montecarlo/spectrum/test_characteristic.py::"
        "test_prepared_line_cache_is_reused_across_blocks_and_directions",
    ),
    "planar-channeling": (
        "montecarlo/quantum/test_channeling_planar_fiber_regression.py::"
        "test_without_scattering_the_planar_source_is_the_exact_regression",
    ),
    "axial-channeling": (
        "montecarlo/quantum/test_axial_propagation.py::test_mcwf_matches_direct_seeded_solver",
        "montecarlo/runner/test_physics_baseline.py::test_seeded_channeling_output_baseline",
    ),
    "variance-reduction": (
        "montecarlo/test_cone_split.py::test_primaries_follow_the_analog_streams_until_cone_entry",
        "montecarlo/test_cone_split.py::test_history_sums_and_weighted_statistics",
    ),
    "adaptive-precision": (
        "scan/test_adaptive_api.py::"
        "test_early_stop_preserves_requested_case_and_matches_realized_fixed_n",
    ),
    "jit-cache": (
        "test_jit_cache.py::test_native_numba_cache_hits_and_invalidates_across_processes",
        "test_jit_cache.py::test_transport_core_cache_key_is_stable_across_processes",
    ),
    "process-execution": (
        "scan/test_run.py::test_run_cases_forwards_per_case_directions",
        "execution/test_dask_processes.py::test_real_process_worker_publishes_once_and_recovers",
        "montecarlo/runner/test_history_shards.py::test_sharded_run_equals_one_fixed_n_run",
        "montecarlo/runner/test_stream_overlap.py::test_overlap_matches_serial_counts",
    ),
    "checkpoint": (
        "checkpoint/test_io.py::test_dump_load_preserves_container_kinds_nulls_and_numpy_dtypes",
        "checkpoint/test_io.py::test_legacy_omitted_elastic_model_keeps_mott",
        "checkpoint/test_selective_load.py::test_selected_legacy_and_transfer_frames",
        "scan/test_run.py::test_run_sweep_resume_skips_cached_cases",
    ),
    "crystal-native": (
        "materials/test_crystallography.py::test_load_crystal_from_cif_expands_non_p1_symmetry",
        "materials/test_crystallography.py::test_structure_factor_finite_nonzero",
    ),
    "configuration": (
        "montecarlo/runner/test_case.py::test_case_process_pickle_preserves_absent_keys",
        "scan/test_adaptive_api.py::test_precision_roundtrips_json_and_process_pickle",
        "test_paths.py::test_platform_cache_and_data_use_pyrite",
        "montecarlo/runner/test_cxr_source_run.py::"
        "test_cxr_off_continuum_equals_lines_on_without_lattice_correction",
    ),
    "imports-cli": (
        "test_root_namespace.py::test_root_discovery_and_metadata_do_not_resolve_domain_exports",
        "cli/test_lazy_imports.py::test_root_cli_does_not_load_physics",
        "cli/test_lazy_imports.py::test_material_catalog_works_with_selective_imports",
        "cli/test_lazy_imports.py::test_remote_facade_resolves_original_objects",
        "cli/test_lazy_imports.py::test_numerics_vocabulary_matches_typed_model",
        "cli/test_catalog_listing.py::test_listing_matches_editor_without_using_it",
    ),
}
PYTHON_NEXT_ANCHORS = (
    "cli/test_lazy_imports.py::test_python315_help_and_list_defer_implementation",
)
# Numerical/compiled route sample; other compatibility anchors cover host boundaries.
KERNEL_FAMILIES = (
    "compiled-transport",
    "collision-rng",
    "positron-cascade",
    "coherent-cxr",
    "fiber-cxr",
    "fourier",
    "bremsstrahlung",
    "characteristic",
    "planar-channeling",
    "axial-channeling",
    "variance-reduction",
    "adaptive-precision",
    "jit-cache",
)


def compatibility_nodes(
    *, python_next: bool = False, kernels_only: bool = False
) -> tuple[str, ...]:
    """Required function selectors; version-specific checks are additive."""
    families = KERNEL_FAMILIES if kernels_only else COMPATIBILITY_ANCHORS
    nodes = tuple(node for family in families for node in COMPATIBILITY_ANCHORS[family])
    if python_next and not kernels_only:
        return (*nodes, *PYTHON_NEXT_ANCHORS)
    return nodes


def _anchor_modules(nodes: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sorted({node.split("::", 1)[0] for node in nodes}))


#: Cross-domain samples: they overlap the primary partition.
SAMPLED_TEST_SUITES = {
    "integration": INTEGRATION_TESTS,
    "identity-pins": IDENTITY_PIN_TESTS,
    "python-compat": _anchor_modules(compatibility_nodes(python_next=True)),
    "kernel-smoke": _anchor_modules(compatibility_nodes(kernels_only=True)),
}
#: Marker expressions that narrow a sampled suite to its owned tests.
SUITE_MARKERS = {
    "identity-pins": "identity_pin",
    "python-compat": "python_compat",
    "kernel-smoke": "kernel_smoke",
}
TEST_SUITE_NAMES = (*PRIMARY_TEST_SUITE_NAMES, *SAMPLED_TEST_SUITES)


def test_files_for_suite(name: str, root: Path = ROOT) -> list[Path]:
    """Return deterministic repository test paths for one documented suite.

    Primary domain suites partition every ``tests/**/test_*.py`` module once.
    ``core`` owns shared infrastructure and modules outside the named domains.
    ``integration`` intentionally samples public boundaries across domains, and
    ``identity-pins`` the modules holding identity pins; the full
    ``pyrite-dev test`` gate remains unchanged.
    """
    tests_dir = root / "tests"
    files = sorted(tests_dir.rglob("test_*.py"))
    if name in SAMPLED_TEST_SUITES:
        selected = [tests_dir / filename for filename in SAMPLED_TEST_SUITES[name]]
        missing = [path.name for path in selected if not path.is_file()]
        if missing:
            raise AgentToolingError(f"missing {name} tests: " + ", ".join(missing))
        return selected
    if name not in PRIMARY_TEST_SUITE_NAMES:
        raise AgentToolingError(f"unknown test suite {name!r}")

    return [path for path in files if test_suite_owner(path.relative_to(tests_dir)) == name]


def online_suite_paths(name: str, shard: str, paths: list[Path], root: Path = ROOT) -> list[Path]:
    """Partition online paths while preserving primary suite ownership."""
    if shard in ONLINE_SPLIT_SHARDS:
        owner, filenames = ONLINE_SPLIT_SHARDS[shard]
        selected = [root / "tests" / filename for filename in filenames]
        if owner != name or not selected or not set(selected).issubset(paths):
            raise AgentToolingError(f"invalid online test shard {shard!r} for {name!r}")
        return selected
    if name not in ONLINE_SHARDS.get(shard, ()) and shard != "data":
        raise AgentToolingError(f"invalid online test shard {shard!r} for {name!r}")
    excluded = {
        root / "tests" / filename
        for owner, filenames in ONLINE_SPLIT_SHARDS.values()
        if owner == name
        for filename in filenames
    }
    return [path for path in paths if path not in excluded]


def test_suite_owner(relative: str | Path) -> str:
    """Return the primary suite owning one ``tests/``-relative module path.

    Explicit patterns win (first match), then the deepest owning directory,
    then ``core``.
    """
    posix = Path(relative).as_posix()
    for candidate, patterns in TEST_SUITE_PATTERNS.items():
        if any(fnmatch.fnmatchcase(posix, pattern) for pattern in patterns):
            return candidate
    for parent in PurePosixPath(posix).parents:
        if (owner := TEST_SUITE_DIRECTORIES.get(parent.as_posix())) is not None:
            return owner
    return "core"
