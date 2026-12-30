"""Dependency-free primary test inventory and GitHub Actions matrix policy.

Executable directly on the CI runner before installing any environment.
"""

import json
import os
from pathlib import Path

PRIMARY_TEST_SUITE_NAMES = (
    "core",
    "packaging",
    "apps",
    "cli",
    "quantum",
    "channeling",
    "spectrum-coherent",
    "spectrum-brem",
    "spectrum",
    "transport-cascades",
    "transport-collisions",
    "transport-runner",
    "transport",
    "energy-grid",
    "materials",
    "xsgen",
)

CI_ENVIRONMENTS = ("default", "py314")
REFERENCE_ENVIRONMENT = "default"
# Keep measured JIT-disabled shard budgets; unassigned new suites go to data.
ONLINE_SHARDS = {
    "collisions": ("transport-collisions", "transport-cascades"),
    "transport": ("transport",),
    "runner": ("transport-runner",),
    "spectrum": ("spectrum", "spectrum-coherent", "spectrum-brem"),
    "channeling": ("channeling", "quantum"),
    "core": ("core",),
}

# Weekly run 52119722685 timed out. The slow rehearsal 52782561420 measures
# the shorter replays. Group those by suite in one pytest invocation. Keep the
# slow reference calculations separate from the rest of their parent suite.
# Run 52802850685 left spectrum at 33 min and spectrum-grids at 8 min.
# Place the full-scale Fourier reductions alongside the grid controls.
# Compiled jobs still use the full primary suites.
ONLINE_SPLIT_SHARDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "collisions-mixed": (
        "transport-collisions",
        (
            "montecarlo/collisions/test_mixed_elastic.py",
            "montecarlo/collisions/test_straggling_remaining_cores.py",
        ),
    ),
    "core-heatmap": ("core", ("notebooks/test_angular_heatmap_app.py",)),
    "spectrum-grids": (
        "spectrum",
        (
            "montecarlo/spectrum/test_beam_energy_spread_grid.py",
            "montecarlo/spectrum/test_fourier_host.py",
            "montecarlo/spectrum/test_fourier_over_cap_retry.py",
            "montecarlo/spectrum/test_node_support_window.py",
            "montecarlo/spectrum/test_sinc_bin_integration.py",
        ),
    ),
    "transport-coupled": (
        "transport",
        (
            "montecarlo/transport/test_cylinder_boundary.py",
            "montecarlo/transport/test_photon_reentry.py",
            "montecarlo/transport/test_transport_core_parity_mev.py",
        ),
    ),
    "transport-replay": (
        "transport",
        (
            "montecarlo/transport/test_groove.py",
            "montecarlo/transport/test_history_fiber_checkpoint.py",
            "montecarlo/transport/test_streamed_adaptive.py",
            "montecarlo/transport/test_streamed_line_grid.py",
            "montecarlo/transport/test_streamed_selection.py",
        ),
    ),
    "runner-replay": (
        "transport-runner",
        (
            "montecarlo/runner/test_adaptive_cutoffs_cache.py",
            "montecarlo/runner/test_cone_split_recovery.py",
            "montecarlo/runner/test_fiber_adaptive_1503.py",
            "montecarlo/runner/test_reflection_selection_spectrum.py",
            "montecarlo/runner/test_shard_scoring.py",
        ),
    ),
    "runner-cone-split": (
        "transport-runner",
        ("montecarlo/runner/test_cone_split_option.py",),
    ),
}


def ci_matrices(*, full: bool = False) -> dict:
    """Return PR or full qualification matrices from the same suite inventory."""
    environments = list(CI_ENVIRONMENTS) if full else [REFERENCE_ENVIRONMENT]
    assigned = [suite for suites in ONLINE_SHARDS.values() for suite in suites]
    if len(assigned) != len(set(assigned)) or not set(assigned) <= set(PRIMARY_TEST_SUITE_NAMES):
        raise ValueError("invalid or duplicate online shard suite")
    if len(PRIMARY_TEST_SUITE_NAMES) != len(set(PRIMARY_TEST_SUITE_NAMES)):
        raise ValueError("duplicate primary suite")
    remainder = [suite for suite in PRIMARY_TEST_SUITE_NAMES if suite not in assigned]
    shards = [
        {"shard": shard, "suites": " ".join(suites)} for shard, suites in ONLINE_SHARDS.items()
    ]
    if remainder:
        shards.append({"shard": "data", "suites": " ".join(remainder)})
    shards.extend(
        {"shard": shard, "suites": suite} for shard, (suite, _) in ONLINE_SPLIT_SHARDS.items()
    )
    return {
        "focused": {
            "suite": [suite for suite in PRIMARY_TEST_SUITE_NAMES if suite != "quantum"],
            "environment": environments,
        },
        "quantum": {"environment": environments},
        "online": {"include": shards},
    }


def main() -> None:
    matrices = ci_matrices(full=os.environ.get("PYRITE_CI_FULL_MATRIX") == "true")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a", encoding="utf-8") as stream:
            stream.writelines(
                f"{name}={json.dumps(matrix, separators=(',', ':'))}\n"
                for name, matrix in matrices.items()
            )
    else:
        print(json.dumps(matrices, indent=2))


if __name__ == "__main__":
    main()
