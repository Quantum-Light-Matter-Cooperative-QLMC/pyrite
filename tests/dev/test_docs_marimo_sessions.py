"""Native capture/replay regression tests: small notebooks, no PyRITE simulations."""

import importlib.util
import json
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import nbformat
import pytest


def _grid_diagnostic(case, bound, budget="0.0001"):
    return (
        f"/tmp/pyrite/case_driver.py:985: CxrGridTruncationWarning: {case}: "
        "grid-ceiling tail bound: the line axis reaches the line-axis ceiling "
        f"3700 eV; line tails above it hold at most {bound} of the line yield "
        f"(an upper bound, not a measured loss), above the {budget} budget. "
        "The automatic ceiling loses the same tails; this is a grid diagnostic, "
        "not a sampling failure.\n"
        "  None if truncation_audit is None else check_cxr_truncation(case, truncation_audit)\n"
    )


def test_static_outputs_remove_only_inert_spinner_and_compact_grid_warnings(
    session_module,
):
    module = session_module
    widget = (
        "<div style='display: flex;gap: 0.5rem'>"
        "<marimo-ui-element object-id='Hbol-0'>"
        "<marimo-anywidget data-model-id='model'></marimo-anywidget>"
        "</marimo-ui-element></div>"
    )
    display = nbformat.v4.new_output
    first = _grid_diagnostic("first case", "0.000294")
    second = _grid_diagnostic("second case", "0.00028")
    unknown = "other.py:12: CxrGridTruncationWarning: unrelated warning variant\n"
    other = "other.py:13: UserWarning: retain me\n"
    nb = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_code_cell(
                'with mo.status.spinner(title="Setup"):\n    fetch_tables()',
                outputs=[display("display_data", data={"text/html": widget})],
            ),
            nbformat.v4.new_code_cell(
                "run_cases()",
                outputs=[
                    display("stream", name="stderr", text=first + other),
                    display("stream", name="stderr", text=second + unknown),
                    display("stream", name="stdout", text="results\n"),
                    display("display_data", data={"image/png": "iVBORw0KGgo="}),
                    display("display_data", data={"text/html": widget}),
                ],
            ),
            nbformat.v4.new_code_cell(
                'with mo.status.spinner(title="Plot"):\n    plot()',
                outputs=[display("display_data", data={"text/html": widget + "<svg></svg>"})],
            ),
        ]
    )
    module.suppress_model_warnings(nb)
    assert not nb.cells[0].outputs
    outputs = nb.cells[1].outputs
    assert len(outputs) == 6
    summary = outputs[0].text
    assert "2 grid-ceiling diagnostic(s)" in summary
    assert "0.000294" in summary and "0.0001" in summary
    assert "first case" in summary and "2.94×" in summary
    assert "not measured losses or sampling failures" in summary
    assert outputs[1].text == other and outputs[2].text == unknown
    assert outputs[3].text == "results\n"
    assert "image/png" in outputs[4].data
    assert outputs[5].data["text/html"] == widget
    assert "<svg>" in nb.cells[2].outputs[0].data["text/html"]
    original = nbformat.writes(nb)
    module.suppress_model_warnings(nb)
    assert nbformat.writes(nb) == original  # Replaying a legacy capture is idempotent.


def test_static_setup_widgets_without_spinner_and_legacy_mime_wrapper(session_module):
    from html import escape

    module = session_module
    widget = "<marimo-anywidget data-model-id='model'></marimo-anywidget>"
    native = f"<div><marimo-ui-element>{widget}</marimo-ui-element></div>"

    def legacy(content):
        payload = escape(json.dumps(escape(content)), quote=True)
        return (
            "<div><marimo-mime-renderer data-mime='&quot;text/markdown&quot;' "
            f"data-data='{payload}'></marimo-mime-renderer></div>"
        )

    setup = "import marimo as mo\nimport numpy as np"
    display = nbformat.v4.new_output
    for markup in (native, legacy(widget)):
        cell = nbformat.v4.new_code_cell(
            setup,
            outputs=[
                display("display_data", data={"text/html": markup}),
                display("display_data", data={"text/html": markup + "<p>Keep me</p>"}),
                display("display_data", data={"text/html": markup, "text/plain": "Keep me"}),
                display("display_data", data={"text/html": legacy("<p>Keep me</p>")}),
                display("stream", name="stdout", text="Keep me\n"),
            ],
        )
        nb = nbformat.v4.new_notebook(cells=[cell])
        expected = list(cell.outputs[1:])
        module.suppress_model_warnings(nb)
        assert nb.cells[0].outputs == expected


def test_legacy_tutorial_output_cleanup_is_render_only(session_module):
    module = session_module
    page = module.NOTEBOOKS / "fundamentals/first.ipynb"
    nb = nbformat.v4.new_notebook(
        metadata={"pyrite_docs": {}},
        cells=[
            nbformat.v4.new_code_cell(
                "run()",
                outputs=[
                    nbformat.v4.new_output(
                        "stream", name="stderr", text=_grid_diagnostic("case", "0.001")
                    )
                ],
            )
        ],
    )
    nbformat.write(nb, page)
    raw = page.read_text()
    text = [raw]
    app = SimpleNamespace(env=SimpleNamespace(doc2path=lambda _: str(page)))
    module.session_source_read(app, "notebooks/fundamentals/first", text)
    rendered = nbformat.reads(text[0], as_version=4)
    assert "1 grid-ceiling diagnostic(s)" in rendered.cells[0].outputs[0].text
    assert page.read_text() == raw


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
def _(mo):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([1, 2])
    mo.ui.matplotlib(ax)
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


def test_standalone_tutorial_links_stay_on_the_documentation_version(session_module):
    directory = session_module.NOTEBOOKS / "fundamentals"
    (directory / "first.marimo").write_text("{}")
    (session_module.DOCS / "models.md").write_text("# Models")
    latest = "https://pyrite.readthedocs.io/en/latest/"
    stable = "https://pyrite.readthedocs.io/en/stable/"
    links = (
        f"[Model]({latest}models.html#limits) [First]({latest}notebooks/fundamentals/first.html) "
        f"[Stable]({stable}models.html) [Demo]({latest}demo/index.html)"
    )
    assert session_module.rewrite_tutorial_links(links, directory / "next.marimo") == (
        "[Model](../../models.md#limits) [First](first.marimo) "
        f"[Stable]({stable}models.html) [Demo]({latest}demo/index.html)"
    )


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
    nbformat.write(nbformat.v4.new_notebook(metadata={"pyrite_docs": {"footer": "Next."}}), legacy)
    staging = tmp_path / "staging"
    staging.mkdir()
    staged = staging / source.name
    shutil.copyfile(source, staged)
    page = module.capture_session(source, legacy, staged, dict(os.environ, MPLBACKEND="Agg"))
    snapshot = module.session_path(source)
    original_capture = snapshot.read_bytes()
    assert not re.search(rb"marimo_\d+/", original_capture)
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
    assert b"<marimo-matplotlib " in original_capture
    assert "<marimo-matplotlib " not in str(notebook.cells)
    assert "image/png" in str(notebook.cells)
    assert "Original prose" in str(notebook.cells)
    assert module.MOLAB + source.name in str(notebook.cells)
    assert "Next." in str(notebook.cells)
    assert "Captured results" not in str(notebook.cells)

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
        "myst_heading_anchors = 3\n"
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
    assert "notebooks/fundamentals/first.html#first" in (output / "index.html").read_text()
    html = (output / "notebooks/fundamentals/first.html").read_text()
    assert "Original prose" in html
    assert "Captured results" not in html


def test_session_normalization_removes_per_run_marimo_noise(session_module):
    def capture(pid, uid):
        return (
            f'{{"text": "/tmp/marimo_{pid}/__marimo__cell_bkHC_.py:32: Warning\\n'
            f'/scratch/u/marimo_{pid}/__marimo__cell_vblA_.py:9: x", '
            f"\"html\": \"<marimo-ui-element object-id='lEQa-0' random-id='{uid}'>\"}}"
        ).encode()

    first = session_module.normalize_session(
        capture(265872, "6aaae3d2-9277-c3c2-8a9e-9ac5a089d545")
    )
    second = session_module.normalize_session(
        capture(287961, "c6912efe-f815-9e0e-3bb0-809679dfe4dd")
    )
    assert first == second
    assert not re.search(rb"marimo_\d+/", first)
    assert b"/marimo/__marimo__cell_bkHC_.py:32" in first
    assert json.loads(first)["html"].startswith("<marimo-ui-element object-id='lEQa-0'")


def test_session_normalization_strips_the_checkout_root(session_module):
    root = session_module.DOCS.parent
    raw = json.dumps({"text": f"{root}/src/pyrite/montecarlo/runner.py:9: Warning"}).encode()
    assert json.loads(session_module.normalize_session(raw))["text"] == (
        "src/pyrite/montecarlo/runner.py:9: Warning"
    )


def test_bulk_recapture_skips_only_current_captures(session_module, monkeypatch):
    module = session_module
    source = module.NOTEBOOKS / "first.py"
    source.write_text(SOURCE)
    session = module.session_path(source)
    session.parent.mkdir(parents=True)
    session.write_bytes(b"{}")
    monkeypatch.setattr(module.importlib.metadata, "version", lambda name: "0.26.1")
    descriptor = {
        "computation_sha256": module.session_computation_fingerprint(SOURCE),
        "backend": module.capture_backend(source),
        "marimo_version": "0.26.1",
        "pyrite_version": "test-version",
        "session_sha256": module.hashlib.sha256(b"{}").hexdigest(),
    }
    page = module.NOTEBOOKS / "fundamentals/first.marimo"
    page.write_text(json.dumps(descriptor))
    assert module.capture_is_current(source)
    source.write_text(SOURCE.replace("Original prose", "Edited prose"))
    assert module.capture_is_current(source)
    source.write_text(SOURCE.replace("[1, 2]", "[1, 3]"))
    assert not module.capture_is_current(source)
    source.write_text(SOURCE)
    for key, stale in (("marimo_version", "0.25.0"), ("pyrite_version", "0.0.0")):
        page.write_text(json.dumps(dict(descriptor, **{key: stale})))
        assert not module.capture_is_current(source)
    page.write_text(json.dumps(descriptor))
    session.write_bytes(b"{} ")
    assert not module.capture_is_current(source)
