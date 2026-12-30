"""Manifest-driven coverage for experimental quantum reference objects."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUANTUM_PAGE = ROOT / "docs/reference/python-api/quantum.md"


def test_quantum_exports_are_experimental_and_documented():
    manifest = tomllib.loads((ROOT / "src/api-surface.toml").read_text(encoding="utf-8"))
    exports = manifest["package_exports"]["pyrite.quantum"]
    assert {declaration["status"] for declaration in exports.values()} == {"experimental"}
    # The lifecycle and persistence tables also describe the portable sources
    # and factories. Serialization support does not promise API stability.
    for name in ("quantum-api.md", "experimental-api.md"):
        page = QUANTUM_PAGE.parent.parent / name
        for row in page.read_text(encoding="utf-8").splitlines():
            if row.startswith("|") and "advanced-stable" in row.lower():
                symbols = set(re.findall(r"`(\w+)`", row))
                assert not symbols.intersection(exports), (name, row)
    portable = {
        name
        for name, declaration in exports.items()
        if declaration["target"].startswith(
            ("pyrite.quantum:", "pyrite.quantum.state:", "pyrite.montecarlo.channeling.states:")
        )
    }
    content = QUANTUM_PAGE.read_text(encoding="utf-8")
    portable_content, experimental_content = content.split(
        "## Experimental solvers and planar projection", maxsplit=1
    )
    pattern = r"^   pyrite\.quantum\.([A-Za-z_]\w*)$"
    all_listed = re.findall(pattern, content, re.MULTILINE)
    assert len(all_listed) == len(set(all_listed)), "duplicate canonical quantum API page"
    listed = re.findall(pattern, portable_content, re.MULTILINE)
    assert set(listed) == portable, (
        f"missing: {sorted(portable - set(listed))}; unexpected: {sorted(set(listed) - portable)}"
    )
    experimental = set(re.findall(pattern, experimental_content, re.MULTILINE))
    helpers = {
        "planar_profile",
        "axial_profile",
        "transverse_states",
        "axial_states",
        "AxialStates",
        "entry_populations",
        "longitudinal_kinematics",
        "line_energy_eV",
        "channeling_spectrum",
        "axial_line_catalog",
        "classical_exit_angles",
        "coherent_exit_distribution",
        "coherent_exit_sweep",
        "divergence_sweep_nodes",
        "coherent_axial_exit_map",
        "AxialExitMap",
        "axial_incidence_nodes",
        "planar_fiber_inputs",
        "unravel_fiber_outgoing",
        "M_E_EV",
    }
    assert experimental == {"ScatteringKernel", "electronic_kernel", "tds_kernel"} | helpers
    assert all(exports[name]["status"] == "experimental" for name in experimental)
    assert ":toctree: ../../_autosummary" in content


def test_existing_quantum_diagnostic_links_are_preserved():
    content = QUANTUM_PAGE.read_text(encoding="utf-8")
    assert "## Solver diagnostic contracts" in content
    for old_api in (
        "pyrite.montecarlo.channeling.spatial.spatial_density",
        "pyrite.montecarlo.channeling.axial_propagation.AxialPropagationConfig",
        "pyrite.montecarlo.channeling.axial_propagation.AxialPropagationResult",
        "pyrite.montecarlo.channeling.axial_propagation.propagate_axial",
    ):
        assert f"   {old_api}\n" in content
