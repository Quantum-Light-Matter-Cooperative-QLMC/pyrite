"""Sphinx configuration for the PyRITE documentation site.

Lightweight by design: MyST renders the existing Markdown design notes and
autosummary/autodoc pull the curated API from package docstrings. Build
with::

    pixi run -e docs sphinx-build -j auto -b html docs docs/_build/html

then open ``docs/_build/html/index.html``.
"""

import os
import sys
import tempfile

# Load small documentation-only extensions from this directory.
sys.path.insert(0, os.path.dirname(__file__))

# Keep autodoc imports deterministic and quiet without muting Sphinx warnings.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "pyrite-matplotlib"))

# Make the package importable for autodoc even from a non-installed checkout
# (every pixi environment also installs it editable).
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pyrite import __version__  # noqa: E402

# Catalog schema classes keep their historical public ``__module__`` for
# pickle compatibility. During this documentation process only, point Sphinx's
# source analyzer at the module that owns their definitions and annotated
# dataclass fields. The public autosummary entries remain ``pyrite.materials.*``.
from pyrite.materials import _schema as _materials_schema  # noqa: E402

for _name in (
    "MaterialConfigError",
    "CrystalInfo",
    "CrystalSpec",
    "MediumSpec",
    "ScanSpec",
    "LayerSpec",
    "MaterialValidationSpec",
    "MaterialSpec",
    "MaterialCatalog",
):
    getattr(_materials_schema, _name).__module__ = _materials_schema.__name__

# -- Project -----------------------------------------------------------------
project = "PyRITE"
author = "Alex Amador"
copyright = "2026, Alex Amador"
release = __version__
version = __version__

# -- Extensions --------------------------------------------------------------
extensions = [
    "_source_refs",  # checked links to current repository files and definitions
    "_warning_baseline",  # exact boundary around inherited autodoc parse debt
    "_marimo_demo",  # browser-only results demo embedded on the overview page
    "_tutorials",  # checked legacy static examples
    "_notebooks",  # validate checked native notebook captures (never execute)
    "matplotlib.sphinxext.plot_directive",  # native figures from maintained sources
    "sphinx_design",  # synchronized uv/pip installation tabs
    "myst_nb",  # MyST pages and exported Jupyter notebook cells/figures
    "sphinx.ext.autodoc",  # API docs from docstrings
    "sphinx.ext.autosummary",  # per-module summary tables + stub pages
    "sphinx.ext.napoleon",  # Google/NumPy docstring styles
    "sphinx.ext.viewcode",  # [source] links
    "sphinx.ext.mathjax",  # the docstrings carry LaTeX
    "sphinxcontrib.bibtex",  # one references.bib for every external source
]

from _source_refs import build_revision  # noqa: E402

source_repository = "https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite"
source_revision = build_revision(ROOT, f"v{release}")

# -- Bibliography ------------------------------------------------------------
# Single shared bibliography. Cite with ``{cite:t}`key``` / ``{cite:p}`key```;
# the rendered list is ``references.md``. ``label`` style keeps numeric marks
# stable regardless of which pages a build includes.
bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "unsrt"
bibtex_reference_style = "label"

# -- Autodoc / autosummary ---------------------------------------------------
autosummary_generate = True
autodoc_typehints = "description"
autodoc_member_order = "bysource"
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}
# CuPy is optional. Mock both namespaces so the docs build without a CUDA wheel
# or GPU and importing MC modules never touches a device. ``cli.__main__``
# executes Click on import and must never run during documentation inspection.
autodoc_mock_imports = ["cupy", "cupyx", "pyrite.cli.__main__"]

napoleon_google_docstring = True
napoleon_numpy_docstring = True

# -- MyST --------------------------------------------------------------------


myst_enable_extensions = [
    "alert",
    "amsmath",
    "attrs_inline",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "gfm_autolink",
    "html_admonition",
    "html_image",
    "linkify",
    "replacements",
    "smartquotes",
    "strikethrough",
    "substitution",
    "tasklist",
]

myst_heading_anchors = 3
myst_ref_domains = ["std"]
# Both legacy captures and native sessions contain outputs; never execute here.
nb_execution_mode = "off"
nb_custom_formats = {".marimo": "_notebooks.read_session_page"}

# Static tutorials render small committed outputs; never run transport in Sphinx.
plot_formats = [("png", 150), "svg"]
plot_html_show_formats = False
plot_html_show_source_link = False

# -- General -----------------------------------------------------------------
root_doc = "index"
numfig = True
numfig_format = {
    "figure": "Figure %s",
    "table": "Table %s",
    "code-block": "Listing %s",
    "section": "Section %s",
}
math_numfig = True
numfig_secnum_depth = 1
# Generated trees and temporary planning documents are not source documents.
# ADRs are part of the published architecture hierarchy. Agent plans live
# outside docs/.
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "*-plan.md",
    "development/pypi.md",  # Package index description
]

# -- HTML output -------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
templates_path = ["_templates"]
# Tutorial HTML is generated directly under the build output, beside static assets.
html_static_path = ["_static"]
html_sidebars = {"**": ["sidebar-collapse.html", "sidebar-sections.html"]}
html_title = "PyRITE"
BRANDING = ROOT / "src" / "pyrite" / "_assets" / "branding"
html_static_path = ["_static", str(BRANDING)]
html_css_files = ["branding.css", "sidebar.css"]
html_logo = str(BRANDING / "pyrite-wordmark.png")
html_favicon = str(BRANDING / "pyrite-favicon.ico")
# RTD supplies the preferred domain/version; Sphinx appends each document path.
html_baseurl = os.environ.get(
    "READTHEDOCS_CANONICAL_URL", "https://pyrite.readthedocs.io/en/latest/"
)


html_theme_options = {
    # Top-level navigation remains in the primary sidebar, rather than
    # duplicating it in the header and pushing search onto a second row.
    "navbar_center": [],
    "navbar_persistent": ["search-button-field"],
    "navbar_end": ["theme-switcher"],
    "navigation_depth": 4,
    "show_nav_level": 1,
    # Render only the active branch below the top-level sections. The full
    # tree (~1000 entries) made every page ~170 kB of sidebar and dominated
    # HTML write time, above all for the viewcode source pages.
    "collapse_navigation": True,
    "logo": {
        "alt_text": "PyRITE — Home",
        "image_light": "_static/pyrite-wordmark.png",
        "image_dark": "_static/pyrite-wordmark.png",
    },
}

html_context = {"brand_image_url": html_baseurl.rstrip("/") + "/_static/pyrite-social.png"}
