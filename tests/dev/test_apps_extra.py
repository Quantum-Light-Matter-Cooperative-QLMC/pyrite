"""Keep marimo's optional tools scoped to the workflows that use them."""

import tomllib
from importlib.metadata import requires
from pathlib import Path

import pytest
from packaging.requirements import Requirement


@pytest.mark.parametrize("python_version", ["3.13", "3.14", "3.15"])
def test_apps_adds_only_marimo_and_widgets_to_plots(python_version: str) -> None:
    requirements = [Requirement(value) for value in requires("pyrite-mc") or []]

    def dependencies(extra: str) -> dict[str, set[str]]:
        env = {"extra": extra, "python_version": python_version}
        return {
            req.name: req.extras
            for req in requirements
            if req.marker is not None and req.marker.evaluate(env)
        }

    plots = dependencies("plots")
    assert {"matplotlib", "plotly"} <= plots.keys()
    assert dependencies("apps") == {**plots, "marimo": set(), "anywidget": set()}


def test_marimo_extras_are_scoped_to_the_docs_wasm_export() -> None:
    manifest = Path(__file__).resolve().parents[2] / "pyproject.toml"
    groups = tomllib.loads(manifest.read_text(encoding="utf-8"))["dependency-groups"]
    selected = {
        (group, extra)
        for group, requirements in groups.items()
        for value in requirements
        if isinstance(value, str) and (req := Requirement(value)).name == "marimo"
        for extra in req.extras
    }
    assert selected == {("docs", "sandbox")}
