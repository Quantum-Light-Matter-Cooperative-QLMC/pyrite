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
    "collisions": ("transport-collisions",),
    "transport": ("transport",),
    "runner": ("transport-runner",),
    "spectrum": (
        "transport-cascades",
        "spectrum",
        "spectrum-coherent",
        "spectrum-brem",
        "channeling",
        "quantum",
    ),
    "core": ("core",),
}

# Timed JIT-disabled runs 46052539664, 46590328382, 49361866896 and 50627873354
# identify these modules as the largest contributors to their shard runtimes.
# Compiled jobs still use the full primary suite.
ONLINE_SPLIT_SHARDS = {
    "spectrum-beam-spread": ("spectrum", "montecarlo/spectrum/test_beam_energy_spread_grid.py"),
    "spectrum-sinc-bin": ("spectrum", "montecarlo/spectrum/test_sinc_bin_integration.py"),
    "transport-selection": ("transport", "montecarlo/transport/test_streamed_selection.py"),
    "transport-line-grid": ("transport", "montecarlo/transport/test_streamed_line_grid.py"),
    "transport-streamed-adaptive": ("transport", "montecarlo/transport/test_streamed_adaptive.py"),
    "transport-groove": ("transport", "montecarlo/transport/test_groove.py"),
    "runner-selection": (
        "transport-runner",
        "montecarlo/runner/test_reflection_selection_spectrum.py",
    ),
    "runner-adaptive-cutoffs": (
        "transport-runner",
        "montecarlo/runner/test_adaptive_cutoffs_cache.py",
    ),
    "runner-cone-split": ("transport-runner", "montecarlo/runner/test_cone_split_option.py"),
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
