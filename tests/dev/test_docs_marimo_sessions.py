"""Native capture/replay regression tests: small notebooks, no PyRITE simulations."""

import importlib.util
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import nbformat
import pytest


@pytest.fixture
def session_module(tmp_path, monkeypatch):
    path = Path(__file__).parents[2] / "docs/_notebooks.py"
    spec = importlib.util.spec_from_file_location("docs_notebooks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    docs = tmp_path / "docs"
    notebooks = docs / "notebooks"
    (notebooks / "fundamentals").mkdir(parents=True)
    monkeypatch.setattr(module, "DOCS", docs)
    monkeypatch.setattr(module, "NOTEBOOKS", notebooks)
    monkeypatch.setattr(module, "validate_source", lambda source: None)
    monkeypatch.setattr(module, "project_version", lambda: "test-version")
    monkeypatch.delenv("READTHEDOCS_GIT_COMMIT_HASH", raising=False)
    return module


SOURCE = r"""
import marimo

__generated_with = "0.26.0"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("# First\n\nOriginal prose.")
    return


@app.cell(hide_code=False)
def _():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([1, 2])
    fig
    return


if __name__ == "__main__":
    app.run()
""".lstrip()


def test_computational_fingerprint_is_conservative(session_module):
    fingerprint = session_module.session_computation_fingerprint
    assert fingerprint(SOURCE) == fingerprint(SOURCE.replace("Original prose", "Edited prose"))
    assert fingerprint(SOURCE) == fingerprint(SOURCE.replace("hide_code=False", "hide_code=True"))
    assert fingerprint(SOURCE) == fingerprint(SOURCE.replace("[1, 2]", "[1,2]"))
    assert fingerprint(SOURCE) != fingerprint(SOURCE.replace("[1, 2]", "[1, 3]"))
    assert fingerprint(SOURCE) != fingerprint(SOURCE.replace("hide_code=False", "disabled=True"))
    dynamic = SOURCE.replace('mo.md("# First', 'value = mo.md("# First')
    assert fingerprint(dynamic) != fingerprint(dynamic.replace("Original prose", "Edited prose"))
    assert fingerprint(SOURCE) != fingerprint(
        SOURCE.replace("@app.cell(hide_code=True)", "@app.cell(disabled=True)")
    )


def test_redirects_only_promoted_local_tutorials(session_module):
    module = session_module
    directory = module.NOTEBOOKS / "fundamentals"
    (directory / "first.marimo").write_text("{}")
    (directory / "second.ipynb").write_text("{}")
    page = module.DOCS / "guide.md"
    text = (
        "[First](notebooks/fundamentals/first.ipynb#heading)\n"
        "[Second](notebooks/fundamentals/second.ipynb)\n"
        "[Remote](https://example.com/first.ipynb)\n"
        "[Unrelated](first.ipynb)"
    )
    assert module.rewrite_tutorial_links(text, page) == text.replace(
        "fundamentals/first.ipynb#", "fundamentals/first.marimo#"
    )
    assert module.resolve_tutorial_page(directory / "first.ipynb") == directory / "first.marimo"
    assert module.resolve_tutorial_page(directory / "second.ipynb") == directory / "second.ipynb"


def test_session_publication_rolls_back(session_module, monkeypatch):
    module = session_module
    source = module.NOTEBOOKS / "first.py"
    page = module.NOTEBOOKS / "fundamentals/first.ipynb"
    page.write_bytes(b"legacy")
    session = module.session_path(source)
    session.parent.mkdir(parents=True)
    session.write_bytes(b"previous session")
    destination = page.with_suffix(".marimo")
    real_write = module.atomic_write_bytes

    def fail_on_descriptor(path, data):
        if path == destination:
            raise OSError("simulated write failure")
        real_write(path, data)

    monkeypatch.setattr(module, "atomic_write_bytes", fail_on_descriptor)
    with pytest.raises(OSError, match="simulated"):
        module.publish_session_files(page, source, {"schema": "test"}, b"new session")
    assert page.read_bytes() == b"legacy"
    assert session.read_bytes() == b"previous session"
    assert not destination.exists()


def test_real_session_export_and_offline_replay(session_module, tmp_path, monkeypatch):
    pytest.importorskip("marimo")
    pytest.importorskip("matplotlib")
    module = session_module
    source = module.NOTEBOOKS / "first.py"
    source.write_text(SOURCE)
    legacy = module.NOTEBOOKS / "fundamentals/first.ipynb"
    nbformat.write(
        nbformat.v4.new_notebook(metadata={"pyrite_docs": {"footer": "Next."}}), legacy
    )
    staging = tmp_path / "staging"
    staging.mkdir()
    staged = staging / source.name
    shutil.copyfile(source, staged)
    page = module.capture_session(source, legacy, staged, dict(os.environ, MPLBACKEND="Agg"))
    snapshot = module.session_path(source)
    original_capture = snapshot.read_bytes()
    assert page.suffix == ".marimo"
    assert not legacy.exists()
    assert json.loads(original_capture)["version"] == "1"
    assert module.page_location(source) == page
    original_descriptor = page.read_bytes()

    def no_execution(*args, **kwargs):
        pytest.fail("documentation build attempted subprocess execution")

    monkeypatch.setattr(module, "subprocess", SimpleNamespace(run=no_execution))
    # A real marimo session should render using the upstream converter and its
    # source visibility rules without a kernel or any subprocess.
    module.check_notebooks()
    notebook = module.read_published_page(legacy)
    assert module.output_contains_figure(notebook)
    assert "Original prose" in str(notebook.cells)
    assert module.MOLAB + source.name in str(notebook.cells)
    assert "Next." in str(notebook.cells)
    assert "Captured results" in str(notebook.cells)

    source.write_text(SOURCE.replace("Original prose", "Edited prose"))
    module.check_notebooks()
    notebook = module.read_published_page(page)
    assert "Edited prose" in str(notebook.cells)
    assert module.output_contains_figure(notebook)
    assert snapshot.read_bytes() == original_capture
    assert page.read_bytes() == original_descriptor

    source.write_text(SOURCE.replace("[1, 2]", "[1, 3]"))
    with pytest.raises(ValueError, match="stale native tutorial capture"):
        module.check_notebooks()
    source.write_text(SOURCE)
    snapshot.write_bytes(original_capture + b" ")
    with pytest.raises(ValueError, match="session digest mismatch"):
        module.check_notebooks()
    snapshot.write_bytes(original_capture)
    module.check_notebooks()

    # Sphinx must accept the custom source suffix, preserve the original HTML
    # docname, rebuild on source changes, and resolve old incoming links.
    pytest.importorskip("myst_nb")
    from io import StringIO

    from sphinx.application import Sphinx

    monkeypatch.setitem(__import__("sys").modules, "_notebooks", module)
    (module.DOCS / "conf.py").write_text(
        'extensions = ["myst_nb", "_notebooks"]\n'
        'project = "Session replay test"\n'
        'nb_execution_mode = "off"\n'
        'nb_custom_formats = {".marimo": "_notebooks.read_session_page"}\n'
        'myst_heading_anchors = 3\n'
    )
    (module.DOCS / "index.md").write_text(
        "# Index\n\n"
        "[Read the tutorial](notebooks/fundamentals/first.ipynb#first)\n\n"
        "```{toctree}\nnotebooks/fundamentals/first\n```\n"
    )
    output = tmp_path / "html"
    doctrees = tmp_path / "doctrees"
    # Use real Sphinx; no PyRITE execution is possible because subprocess.run
    # is still forbidden and the replay adapter only statically loads cells.
    status, warning = StringIO(), StringIO()
    app = Sphinx(
        str(module.DOCS),
        str(module.DOCS),
        str(output),
        str(doctrees),
        "html",
        status=status,
        warning=warning,
        warningiserror=True,
        freshenv=True,
    )
    app.build()
    assert app.statuscode == 0, warning.getvalue()
    assert (output / "notebooks/fundamentals/first.html").is_file()
    assert 'notebooks/fundamentals/first.html#first' in (output / "index.html").read_text()
    html = (output / "notebooks/fundamentals/first.html").read_text()
    assert "Original prose" in html
    assert "Captured results" in html
