"""Publish cached marimo tutorials as native MyST-NB documents.

Only explicit regeneration executes simulations. Native session captures are
preferred for migrated tutorials; legacy ipynb pages remain readable until
individually promoted. Sphinx parses source and restores outputs without running
notebook cells or downloading tables. Legacy CUDA captures retain their previous
warning policy; native sessions fail closed on changed computational source.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize
import tomllib
import uuid
from pathlib import Path

from pyrite._util.extras import checkout_environment

DOCS = Path(__file__).resolve().parent
NOTEBOOKS = DOCS / "notebooks"
MOLAB = (
    "https://molab.marimo.io/github/Quantum-Light-Matter-Cooperative-QLMC/pyrite/"
    "blob/main/docs/notebooks/"
)
LEGACY_SCHEMA = "pyrite.myst-nb-tutorial.v1"
SCHEMA = "pyrite.myst-nb-tutorial.v2"
LEGACY_FINGERPRINT = "python-ast-pep723-v1"
FINGERPRINT = "python-ast-pep723-v2"
CAPTURE_BACKENDS = ("cpu", "cuda")
# PyRITE's own release pin; the version is provenance, like `pyrite_version`.
PYRITE_PIN = re.compile(r"^(pyrite-mc(?:\[([^\]]*)\])?)\s*==\s*[^;\s]+")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Per-run marimo artifacts that would otherwise make every recapture differ:
# each kernel compiles cells under a fresh `<tmp>/marimo_<pid>/` directory, and
# every UI element gets a random UUID beside its stable object id. Library
# warnings also name the checkout they ran from (a home or deployment path).
MARIMO_CELL_DIR = re.compile(r"(?:/[^/\s\"'\\]+)*/marimo_\d+/(?=__marimo__cell_)")
UI_RANDOM_ID = re.compile(r"object-id='([^']+)' random-id='[0-9a-f-]+'")


def normalize_session(raw):
    """Replace per-run marimo paths and UI ids before the session is hashed."""
    text = MARIMO_CELL_DIR.sub("/marimo/", raw.decode())
    text = text.replace(f"{DOCS.parent}/", "")
    text = UI_RANDOM_ID.sub(
        lambda match: (
            f"object-id='{match[1]}' random-id='{uuid.uuid5(uuid.NAMESPACE_URL, match[1])}'"
        ),
        text,
    )
    return text.encode()


def script_metadata(content):
    """Read script metadata from real comments, not lookalikes inside strings."""
    metadata = []
    block = None
    for token in tokenize.generate_tokens(io.StringIO(content).readline):
        if token.type != tokenize.COMMENT or token.start[1] != 0:
            continue
        comment = token.string
        if comment == "# /// script":
            if block is not None or metadata:
                raise ValueError("duplicate or nested script metadata")
            block = []
        elif block is not None:
            if comment == "# ///":
                metadata.append(tomllib.loads("\n".join(block)))
                block = None
            else:
                block.append(comment.removeprefix("#").removeprefix(" "))
    if block is not None:
        raise ValueError("unterminated script metadata")
    return metadata


def unpinned_metadata(content):
    """Script metadata with PyRITE's own release pin reduced to its name and extras."""
    metadata = script_metadata(content)
    for block in metadata:
        if "dependencies" in block:
            block["dependencies"] = [PYRITE_PIN.sub(r"\1", dep) for dep in block["dependencies"]]
    return metadata


def source_fingerprint(content, *, legacy=False):
    """Ignore Python formatting/comments, retaining prose and script dependencies.

    Releases rewrite every tutorial's ``pyrite-mc==X.Y.Z`` pin, so a version
    change alone never stales a capture; the legacy v1 form hashed the pin.
    """
    metadata = script_metadata(content) if legacy else unpinned_metadata(content)
    canonical = json.dumps(
        [ast.dump(ast.parse(content), include_attributes=False), metadata],
        sort_keys=True,
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def fingerprint(path):
    return source_fingerprint(path.read_text())


def legacy_source(source, expected):
    """Recover the exact captured source, never infer provenance from current code."""
    if digest(source) == expected:
        return source.read_text()
    relative = source.relative_to(DOCS.parent).as_posix()
    revisions = subprocess.run(
        ["git", "log", "--all", "--format=%H", "--", relative],
        cwd=DOCS.parent,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    for revision in revisions:
        content = subprocess.run(
            ["git", "show", f"{revision}:{relative}"],
            cwd=DOCS.parent,
            check=True,
            capture_output=True,
        ).stdout
        if hashlib.sha256(content).hexdigest() == expected:
            return content.decode()
    raise ValueError("captured source cannot be recovered from version control")


def migrate_hashes():
    """Upgrade proven equivalent legacy captures without running notebooks."""
    import nbformat

    rejected = []
    for source in sorted(NOTEBOOKS.glob("*.py")):
        page = page_location(source)
        if page.suffix == ".marimo":
            continue
        notebook = nbformat.read(page, as_version=4)
        metadata = notebook.metadata.get("pyrite_docs", {})
        schema = metadata.get("schema")
        if schema == SCHEMA and metadata.get("source_fingerprint") == FINGERPRINT:
            continue
        try:
            canonical = fingerprint(source)
            if schema == SCHEMA and metadata.get("source_fingerprint") == LEGACY_FINGERPRINT:
                # The v1 hash covers the current source exactly, pin included.
                current = source_fingerprint(source.read_text(), legacy=True)
                if metadata.get("source_fingerprint_sha256") != current:
                    raise ValueError(
                        "code, prose or script dependencies changed; regenerate capture"
                    )
            elif schema == LEGACY_SCHEMA:
                original = legacy_source(source, metadata.get("source_sha256"))
                if source_fingerprint(original) != canonical:
                    raise ValueError(
                        "code, prose or script dependencies changed; regenerate capture"
                    )
            else:
                raise ValueError("capture schema is incompatible")
            metadata.update(
                schema=SCHEMA, source_fingerprint=FINGERPRINT, source_fingerprint_sha256=canonical
            )
            stage = page.with_suffix(".ipynb.tmp")
            nbformat.write(notebook, stage)
            os.replace(stage, page)
            print(f"Migrated capture fingerprint: {source.stem}")
        except (ValueError, subprocess.CalledProcessError) as error:
            rejected.append(source.stem)
            print(f"Cannot migrate {source.stem}: {error}", file=sys.stderr)
    return not rejected


def project_version():
    return tomllib.loads((DOCS.parent / "pyproject.toml").read_text())["project"]["version"]


def validate_source(path):
    """Reject app/private imports and imports outside the governed public surface."""
    source = path.read_text()
    inventory = tomllib.loads((DOCS.parent / "src/api-surface.toml").read_text())
    exports = {module: dict(names) for module, names in inventory["package_exports"].items()}
    exports["pyrite"] = inventory["root_exports"]
    for name, entry in inventory["root_exports"].items():
        domain = entry.get("domain")
        if domain in inventory["canonical_facades"]:
            exports.setdefault(f"pyrite.{domain}", {})[name] = entry
    for node in ast.walk(ast.parse(source)):
        imports = []
        if isinstance(node, ast.Import):
            imports = [(alias.name, None) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise ValueError(f"{path.name}: relative imports are not standalone")
            imports = [(node.module or "", alias.name) for alias in node.names]
        for module, name in imports:
            if module == "pyrite" or module.startswith("pyrite."):
                if module not in exports or (name is not None and name not in exports[module]):
                    raise ValueError(f"{path.name}: unsupported public API import {module}:{name}")
    if "molab-shield.svg" in source:
        raise ValueError(f"{path.name}: Molab badge belongs on the RTD page only")


def capture_backend(source):
    """The backend a tutorial is captured on: ``[tool.pyrite] backend``, else CPU."""
    backend = "cpu"
    for block in script_metadata(source.read_text()):
        backend = block.get("tool", {}).get("pyrite", {}).get("backend", backend)
    if backend not in CAPTURE_BACKENDS:
        raise ValueError(f"{source.name}: capture backend must be one of {CAPTURE_BACKENDS}")
    return backend


def checks_freshness(source):
    """False when script metadata sets ``[tool.pyrite] freshness = false``."""
    fresh = True
    for block in script_metadata(source.read_text()):
        fresh = block.get("tool", {}).get("pyrite", {}).get("freshness", fresh)
    if not isinstance(fresh, bool):
        raise ValueError(f"{source.name}: [tool.pyrite] freshness must be true or false")
    return fresh


def has_cuda(env):
    """True when a CUDA device is visible to cupy."""
    probe = "import cupy; assert cupy.cuda.runtime.getDeviceCount() > 0"
    return not subprocess.run(
        [sys.executable, "-c", probe], env=env, capture_output=True
    ).returncode


def require_cuda(env):
    """Fail before any export when a CUDA tutorial has no device to run on."""
    if not has_cuda(env):
        raise RuntimeError(
            "CUDA tutorial capture needs a CUDA device and the nvidia extra; run it on the "
            "lab GPU with checks/tutorial_capture_cuda.sbatch"
        )


def regenerate_command(sources):
    """The full regeneration command, including extras the tutorials declare."""
    extras = sorted(
        {
            extra.strip()
            for source in sources
            for block in script_metadata(source.read_text())
            for dep in block.get("dependencies", [])
            if (match := PYRITE_PIN.match(dep)) and match.group(2)
            for extra in match.group(2).split(",")
        }
    )
    if any(capture_backend(source) == "cuda" for source in sources):
        extras = sorted({*extras, "nvidia"})
    # The default pixi environment carries the docs group and every non-GPU
    # extra; a GPU extra selects that vendor's environment instead.
    environments = sorted({checkout_environment(extra) for extra in extras} - {"default"})
    flags = "".join(f" -e {name}" for name in environments)
    target = f"--regenerate {sources[0].stem}" if len(sources) == 1 else "--regenerate-all"
    return f"pixi run{flags} python docs/_notebooks.py {target}"


def page_location(source):
    """Find a native descriptor or legacy page, preserving its existing docname."""
    candidates = [
        *NOTEBOOKS.glob(f"*/{source.stem}.md"),
        *NOTEBOOKS.glob(f"*/{source.stem}.ipynb"),
        *NOTEBOOKS.glob(f"*/{source.stem}.marimo"),
    ]
    number = re.match(r"(\d+[a-z]?)-", source.stem)
    if not candidates and number:
        candidates = [
            *NOTEBOOKS.glob(f"*/{number.group(1)}-*.ipynb"),
            *NOTEBOOKS.glob(f"*/{number.group(1)}-*.marimo"),
        ]
    if len(candidates) != 1:
        raise ValueError(f"{source.name}: expected exactly one tutorial page, got {candidates}")
    return candidates[0]


def page_footer(page):
    """Preserve authored cross-links during publication-format migration."""
    if page.suffix == ".marimo":
        return json.loads(page.read_text())["footer"]
    if page.suffix == ".ipynb":
        return json.loads(page.read_text())["metadata"]["pyrite_docs"]["footer"]
    content = page.read_text()
    if "## Continue learning" not in content or "## Canonical source" not in content:
        raise ValueError(f"{page}: expected Continue learning and Canonical source sections")
    footer = content.split("## Continue learning", 1)[1].split("## Canonical source", 1)[0].strip()
    # Only notebook-to-notebook URLs change suffix; links to guides and references stay .md.
    footer = re.sub(r"(\d\d-[a-z0-9-]+)\.md(?=[)#])", r"\1.ipynb", footer)
    return footer


def output_contains_figure(notebook):
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "image/png" in data or "image/svg+xml" in data:
                return True
            if "<img" in str(data.get("text/html", "")) or "<svg" in str(data.get("text/html", "")):
                return True
    return False


# Marimo can capture an empty anywidget even in import-only setup cells.
# MyST-NB has no widget runtime; neither wrapper has static content.
_SPINNER_HTML = re.compile(
    r"\s*<div\b[^<>]*>\s*<marimo-ui-element\b[^<>]*>\s*"
    r"<marimo-anywidget\b[^<>]*>\s*</marimo-anywidget>\s*"
    r"</marimo-ui-element>\s*</div>\s*"
)
_LEGACY_SPINNER_HTML = re.compile(
    r"\s*<div\b[^<>]*>\s*<marimo-mime-renderer\b[^<>]*"
    r"data-data='(?P<payload>[^']*)'[^<>]*>\s*"
    r"</marimo-mime-renderer>\s*</div>\s*"
)
_BARE_ANYWIDGET = re.compile(r"\s*<marimo-anywidget\b[^<>]*>\s*</marimo-anywidget>\s*")
_GRID_NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_GRID_CEILING_WARNING = re.compile(
    r"^[^\n]*:\d+: CxrGridTruncationWarning: (?P<case>[^\n]+?): "
    r"grid-ceiling tail bound: the line axis reaches the line-axis ceiling "
    rf"(?P<ceiling>{_GRID_NUMBER}) eV; line tails above it hold at most "
    rf"(?P<bound>{_GRID_NUMBER}) of the line yield "
    r"\(an upper bound, not a measured loss\), above the "
    rf"(?P<budget>{_GRID_NUMBER}) budget\. "
    r"The automatic ceiling loses the same tails; this is a grid diagnostic, "
    r"not a sampling failure\.[ \t]*(?:\n[ \t]+[^\n]*check_cxr_truncation\([^\n]*\))?\n?",
    re.MULTILINE,
)


def _spinner_only_output(cell, output):
    """Discard inert setup widgets, not figures or other rich outputs."""
    from html import unescape

    source = "".join(cell.get("source", ""))
    if "mo.status.spinner(" not in source and "import marimo as mo" not in source:
        return False
    if output.get("output_type") not in {"display_data", "execute_result"}:
        return False
    data = output.get("data", {})
    if set(data) != {"text/html"}:
        return False
    markup = "".join(data["text/html"])
    if _SPINNER_HTML.fullmatch(markup):
        return True
    # Older ipynb captures encode an escaped widget inside a MIME renderer.
    # Decode only this exact wrapper, then require an empty anywidget payload.
    match = _LEGACY_SPINNER_HTML.fullmatch(markup)
    if match is None:
        return False
    try:
        payload = json.loads(unescape(match["payload"]))
    except (ValueError, TypeError):
        return False
    return isinstance(payload, str) and bool(_BARE_ANYWIDGET.fullmatch(unescape(payload)))


def _grid_warning_summary(matches):
    largest = max(matches, key=lambda match: float(match["bound"]))
    ratios = [
        float(match["bound"]) / float(match["budget"])
        for match in matches
        if float(match["budget"]) > 0
    ]
    ratio = f" Largest bound/budget ratio: {max(ratios):.3g}×." if ratios else ""
    return (
        f"CxrGridTruncationWarning: {len(matches)} grid-ceiling diagnostic(s). "
        f"Largest reported tail upper bound: {largest['bound']} of line yield "
        f"(budget {largest['budget']}, ceiling {largest['ceiling']} eV; "
        f"{largest['case']}).{ratio}\n"
        "These are upper bounds, not measured losses or sampling failures. "
        "The automatic ceiling omits the same tails. "
        "Run the notebook for full case diagnostics.\n"
    )


def suppress_model_warnings(notebook):
    """Clean the static presentation; retain scientific diagnostics in summary form.

    Existing model/font filtering is unchanged. Only the recognized grid-ceiling
    warning variant is compacted. Native session snapshots and live warnings
    are never modified, and unrelated stderr and rich outputs are preserved.
    """
    pattern = re.compile(
        r"^[^\n]*:\d+: (?:LineOpticalDataWarning|CoherentSamplingWarning):"
        r"[^\n]*(?:\n[ \t]+[^\n]*)?\n?"
        r"|^findfont: [^\n]*\n?",
        re.MULTILINE,
    )
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        outputs = []
        grid_warnings = []
        summary_index = -1
        for output in cell.get("outputs", []):
            if _spinner_only_output(cell, output):
                continue
            if output.get("output_type") == "stream" and output.get("name") == "stderr":
                text = pattern.sub("", "".join(output["text"]))
                matches = list(_GRID_CEILING_WARNING.finditer(text))
                if matches:
                    if summary_index < 0:
                        summary_index = len(outputs)
                    grid_warnings.extend(matches)
                    text = _GRID_CEILING_WARNING.sub("", text)
                output["text"] = text
                if not text.strip():
                    continue
            outputs.append(output)
        if grid_warnings:
            import nbformat

            outputs.insert(
                summary_index,
                nbformat.v4.new_output(
                    "stream", name="stderr", text=_grid_warning_summary(grid_warnings)
                ),
            )
        cell["outputs"] = outputs


def captured_notebook(source, notebook, footer, *, capture=None):
    """Add site-only material without changing the editable marimo source.

    The page title always follows the marimo source heading.
    """
    import nbformat

    if not output_contains_figure(notebook):
        raise ValueError(f"{source.stem}: Jupyter export lost the tutorial figures")
    if any(
        output.get("output_type") == "error"
        for cell in notebook["cells"]
        for output in cell.get("outputs", [])
    ):
        raise ValueError(f"{source.stem}: exported notebook contains an execution error")

    badge = f"[![Open in Molab](https://marimo.io/molab-shield.svg)]({MOLAB}{source.name})"
    download = f"{{download}}`Download Marimo .py <../{source.name}>`"
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "markdown":
            continue
        markdown = str(cell["source"])
        match = re.search(r"^# (.+)$", markdown, re.MULTILINE)
        if not match:
            continue
        title = match.group(1).strip()
        heading = f"# {title}\n\n{badge} · {download}"
        if capture is not None:
            heading += (
                f"\n\n*Saved output from PyRITE {capture['pyrite_version']} "
                f"on {capture['backend'].upper()}.*"
            )
        # Index the public filename as a topic, e.g. 01-first-spectrum.py.
        topic = re.sub(r"^\d+[a-z]?-", "", source.stem).replace("-", " ")
        heading += f"\n\n```{{index}} ! {topic}\n```"
        cell["source"] = markdown[: match.start()] + heading + markdown[match.end() :]
        # Marimo's first cell prepares the environment. Introduce the tutorial
        # before showing that code, without reordering any executable cells.
        notebook["cells"].insert(0, notebook["cells"].pop(index))
        break
    else:
        raise ValueError(f"{source.stem}: missing Markdown title cell")

    suppress_model_warnings(notebook)
    notebook["cells"].append(nbformat.v4.new_markdown_cell("## Continue learning\n\n" + footer))
    notebook["metadata"]["pyrite_docs"] = {
        "schema": SCHEMA,
        "title": title,
        "footer": footer,
        "source_sha256": digest(source),
        "source_fingerprint": FINGERPRINT,
        "source_fingerprint_sha256": fingerprint(source),
        "pyrite_version": project_version(),
        "backend": capture_backend(source),
    }
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return notebook


def format_capture(path):
    """Ruff-format exported code cells as published; fingerprints ignore formatting."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "format",
            "--quiet",
            "--config",
            str(DOCS.parent / "pyproject.toml"),
            str(path),
        ],
        check=True,
    )


def check_notebooks(app=None):
    """Validate captures during every Sphinx build; do not execute anything."""
    sources = sorted(NOTEBOOKS.glob("*.py"))
    if not sources:
        raise ValueError("No tutorial sources found")
    for source in sources:
        validate_source(source)
        page = page_location(source)
        if page.suffix == ".marimo":
            text = page.read_text()
            if session_source(json.loads(text)) != source:
                raise ValueError(f"{page}: descriptor points to the wrong tutorial")
            read_session_page(text)
            continue
        if page.suffix != ".ipynb":
            raise ValueError(
                f"{source.stem}: old iframe page has not been migrated; run "
                + regenerate_command(sources)
            )
        notebook = json.loads(page.read_text())
        metadata = notebook.get("metadata", {}).get("pyrite_docs", {})
        if (
            metadata.get("schema") == LEGACY_SCHEMA
            or metadata.get("source_fingerprint") == LEGACY_FINGERPRINT
        ):
            raise ValueError(
                f"{source.stem}: legacy capture fingerprint; run "
                "pixi run python docs/_notebooks.py --migrate-hashes"
            )
        # `pyrite_version` is provenance only: releases do not re-execute tutorials.
        if checks_freshness(source) and (
            metadata.get("schema") != SCHEMA
            or metadata.get("source_fingerprint") != FINGERPRINT
            or metadata.get("source_fingerprint_sha256") != fingerprint(source)
        ):
            message = f"stale tutorial capture: {source.stem}; run " + regenerate_command([source])
            if capture_backend(source) != "cuda":
                raise ValueError(message)
            # Not a Sphinx warning: -W builds must still pass without a GPU.
            print(f"warning: {message} on a CUDA host; publishing the old capture", file=sys.stderr)
        if not output_contains_figure(notebook):
            raise ValueError(f"{source.stem}: missing captured notebook figure")
        if any(
            output.get("output_type") == "error"
            for cell in notebook["cells"]
            for output in cell.get("outputs", [])
        ):
            raise ValueError(f"{source.stem}: captured execution error")
        badge = f"{MOLAB}{source.name}"
        markdown = [
            str(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "markdown"
        ]
        if not markdown or badge not in markdown[0]:
            raise ValueError(f"{source.stem}: missing Molab badge beneath tutorial title")


def uses_optuna(source):
    """Whether a tutorial imports the optional optimization backend."""
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == "optuna" for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "optuna":
            return True
    return False


def regenerate(names, *, native=False):
    """Capture selected tutorials; promote explicitly or refresh an existing session."""
    import nbformat

    sources = []
    for name in names:
        source = NOTEBOOKS / f"{name}.py"
        if not source.is_file():
            raise ValueError(f"unknown tutorial: {source.stem}")
        validate_source(source)
        if uses_optuna(source) and importlib.util.find_spec("optuna") is None:
            print(
                f"Skipping tutorial: {source.stem} (optuna is not installed; "
                "install the optimization extra to regenerate)",
                flush=True,
            )
            continue
        sources.append(source)
    if not sources:
        return
    base = dict(os.environ, MPLBACKEND="Agg")
    base.setdefault("PYRITE_MC_TRANSPORT_INITIAL_MAX_STEPS", "128")
    base.setdefault("MPLCONFIGDIR", "/tmp/pyrite-mpl-cache")
    base.setdefault("NUMBA_CACHE_DIR", "/tmp/pyrite-notebook-numba")
    envs = {source: dict(base, PYRITE_MC_BACKEND=capture_backend(source)) for source in sources}
    if any(env["PYRITE_MC_BACKEND"] == "cuda" for env in envs.values()):
        require_cuda(dict(base, PYRITE_MC_BACKEND="cuda"))
    subprocess.run(
        [sys.executable, "-m", "marimo", "check", *map(str, sources)],
        check=True,
        env=dict(base, PYRITE_MC_BACKEND="cpu"),
    )
    # Validate and format each export before replacing its published page.
    with tempfile.TemporaryDirectory(prefix="pyrite-notebooks-") as temporary:
        directory = Path(temporary)
        for source in sources:
            page = page_location(source)
            staged_source = directory / source.name
            shutil.copyfile(source, staged_source)
            if native or page.suffix == ".marimo":
                print(f"Capturing native session: {source.stem}", flush=True)
                capture_session(source, page, staged_source, envs[source])
                continue
            footer = page_footer(page)
            exported = directory / f"{source.stem}.ipynb"
            print(f"Capturing tutorial: {source.stem}", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "marimo",
                    "export",
                    "ipynb",
                    str(staged_source),
                    "--include-outputs",
                    "--sort=top-down",
                    "--no-sandbox",
                    "-o",
                    str(exported),
                ],
                check=True,
                env=envs[source],
                cwd=DOCS.parent,
            )
            notebook = captured_notebook(source, nbformat.read(exported, as_version=4), footer)
            nbformat.validate(notebook)
            nbformat.write(notebook, exported)
            format_capture(exported)
            destination = page.with_suffix(".ipynb")
            # The exported document is the canonical Sphinx page, with the same docname.
            local_stage = destination.with_suffix(".ipynb.tmp")
            shutil.copyfile(exported, local_stage)
            os.replace(local_stage, destination)
            if page != destination:
                page.unlink()
            print(destination, flush=True)


def runtime_structure(content):
    """Retain runtime/module/cell options while excluding literal Markdown prose."""
    tree = ast.parse(content)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(
            (
                isinstance(decorator, ast.Attribute)
                and isinstance(decorator.value, ast.Name)
                and decorator.value.id == "app"
                and decorator.attr == "cell"
            )
            or (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and isinstance(decorator.func.value, ast.Name)
                and decorator.func.value.id == "app"
                and decorator.func.attr == "cell"
            )
            for decorator in node.decorator_list
        ):
            # Marimo injects these dependency parameters by name, not position.
            if (
                not node.args.defaults
                and not node.args.posonlyargs
                and not node.args.kwonlyargs
                and node.args.vararg is None
                and node.args.kwarg is None
            ):
                node.args.args.sort(key=lambda argument: argument.arg)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "mo"
            and node.func.attr == "md"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            node.args[0] = ast.Constant(value="<literal Markdown>")
    return ast.dump(tree, include_attributes=False)


def refreshed_notebook(source, exported, captured):
    """Reuse outputs only when every executable cell and dependency is unchanged."""
    metadata = captured.metadata["pyrite_docs"]
    if metadata.get("schema") not in {SCHEMA, LEGACY_SCHEMA}:
        raise ValueError("capture schema is incompatible")
    original = legacy_source(source, metadata.get("source_sha256"))
    if unpinned_metadata(original) != unpinned_metadata(source.read_text()):
        raise ValueError("script dependencies changed; regenerate capture")
    if runtime_structure(original) != runtime_structure(source.read_text()):
        raise ValueError("runtime or cell configuration changed; regenerate capture")
    old_cells = [cell for cell in captured.cells if cell.cell_type == "code"]
    new_cells = [cell for cell in exported.cells if cell.cell_type == "code"]
    old_code = [ast.dump(ast.parse(cell.source), include_attributes=False) for cell in old_cells]
    new_code = [ast.dump(ast.parse(cell.source), include_attributes=False) for cell in new_cells]
    if old_code != new_code:
        raise ValueError("executable cells changed; regenerate capture")
    for old, new in zip(old_cells, new_cells, strict=True):
        new.outputs = old.outputs
        new.execution_count = old.execution_count
    return captured_notebook(source, exported, metadata["footer"])


def refresh_page(name):
    """Refresh legacy prose; native pages already render the current source."""
    import nbformat

    source = NOTEBOOKS / f"{name}.py"
    validate_source(source)
    page = page_location(source)
    if page.suffix == ".marimo":
        read_session_page(page.read_text())
        print(f"{source.stem}: native presentation is already refreshed at build time")
        return
    captured = nbformat.read(page, as_version=4)
    with tempfile.TemporaryDirectory(prefix="pyrite-notebook-page-") as temporary:
        exported = Path(temporary) / page.name
        subprocess.run(
            [
                sys.executable,
                "-m",
                "marimo",
                "export",
                "ipynb",
                str(source),
                "--sort=top-down",
                "--no-sandbox",
                "-o",
                str(exported),
            ],
            cwd=DOCS.parent,
            check=True,
        )
        notebook = refreshed_notebook(source, nbformat.read(exported, as_version=4), captured)
        nbformat.validate(notebook)
        nbformat.write(notebook, exported)
        format_capture(exported)
        stage = page.with_suffix(".ipynb.tmp")
        shutil.copyfile(exported, stage)
        os.replace(stage, page)


SESSION_SCHEMA = "pyrite.marimo-tutorial.v1"
SESSION_FINGERPRINT = "python-ast-static-prose-v1"


def session_path(source):
    """The upstream marimo/Molab session cache location, not a PyRITE format."""
    return source.parent / "__marimo__" / "session" / f"{source.name}.json"


def session_computation_fingerprint(content):
    """Ignore formatting and *standalone literal* Markdown, not dynamic output.

    Do not mask mo.md() calls nested inside computations or assignments. Cell
    order, dependencies, execution config and all executable code remain bound
    to the capture. A release-pin-only change follows the existing RTD policy.
    """
    tree = ast.parse(content)
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        decorators = [d.func if isinstance(d, ast.Call) else d for d in node.decorator_list]
        if not any(
            isinstance(d, ast.Attribute)
            and isinstance(d.value, ast.Name)
            and d.value.id == "app"
            and d.attr == "cell"
            for d in decorators
        ):
            continue
        for index, (decorator, target) in enumerate(
            zip(node.decorator_list, decorators, strict=True)
        ):
            if (
                isinstance(decorator, ast.Call)
                and isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "app"
                and target.attr == "cell"
            ):
                decorator.keywords = [kw for kw in decorator.keywords if kw.arg != "hide_code"]
                if not decorator.args and not decorator.keywords:
                    node.decorator_list[index] = target
        # Canonical marimo cells end with a generated return statement.
        statements = node.body
        if statements and isinstance(statements[-1], ast.Return) and statements[-1].value is None:
            statements = statements[:-1]
        if len(statements) != 1 or not isinstance(statements[0], ast.Expr):
            continue
        call = statements[0].value
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "mo"
            and call.func.attr == "md"
            and len(call.args) == 1
            and not call.keywords
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)
        ):
            call.args[0] = ast.Constant(value="<static Markdown>")
    payload = json.dumps(
        [ast.dump(tree, include_attributes=False), unpinned_metadata(content)],
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def session_source(descriptor):
    name = descriptor.get("source")
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".py"):
        raise ValueError("invalid tutorial descriptor source")
    source = NOTEBOOKS / name
    if not source.is_file():
        raise ValueError(f"missing tutorial source: {name}")
    return source


def restore_session_notebook(source, descriptor, snapshot, *, exact=False):
    """Bridge marimo's upstream session schema to an *in-memory* MyST-NB node.

    The only dependency on private marimo APIs is confined here. Static loading
    parses source, never imports or executes the tutorial module. Keep this
    adapter covered by an actual export/replay test when upgrading marimo.
    """
    import nbformat
    from marimo._convert.ipynb.from_ir import convert_from_ir_to_ipynb
    from marimo._session.notebook import load_notebook
    from marimo._session.state.serialize import deserialize_session
    from marimo._utils.code import hash_code

    if snapshot.get("version") != "1":
        raise ValueError(f"{source.name}: unsupported marimo session schema")
    if snapshot.get("metadata", {}).get("marimo_version") != descriptor["marimo_version"]:
        raise ValueError(f"{source.name}: session marimo version mismatch")
    app = load_notebook(str(source)).app
    current = list(app.cell_manager.cell_data())
    saved = snapshot["cells"]
    if len(current) != len(saved) or len({cell["id"] for cell in saved}) != len(saved):
        raise ValueError(f"{source.name}: session cell count or identity mismatch")
    # deserialize_session matches by hash rather than ID. Rebind only a proven
    # equivalent source (descriptor fingerprint + raw session digest checked by
    # caller). Never alter the upstream on-disk snapshot, including its hashes.
    mapping = {}
    rebound = []
    for cell, cached in zip(current, saved, strict=True):
        code_hash = hash_code(cell.code) if cell.code else None
        old_hash = cached["code_hash"]
        outputs = cached["outputs"]
        console = cached["console"]
        if any(output.get("type") == "error" for output in outputs):
            raise ValueError(f"{source.name}: captured execution error in {cached['id']}")
        if len(outputs) > 1 or any(output.get("type") != "data" for output in outputs):
            raise ValueError(f"{source.name}: unsupported session output in {cached['id']}")
        if (exact and code_hash != old_hash) or bool(code_hash) != bool(old_hash):
            raise ValueError(f"{source.name}: session code hash mismatch in {cached['id']}")
        if code_hash is None:
            if outputs or console:
                raise ValueError(f"{source.name}: output without an executed cell hash")
            continue
        if code_hash in mapping:
            raise ValueError(f"{source.name}: ambiguous duplicate cell code hash")
        mapping[code_hash] = cell.cell_id
        rebound.append(dict(cached, code_hash=code_hash))
    session_view = deserialize_session(dict(snapshot, cells=rebound), mapping)
    notebook = nbformat.reads(
        convert_from_ir_to_ipynb(app, sort_mode="top-down", session_view=session_view),
        as_version=4,
    )
    # Standalone mo.ui.matplotlib embeds its rendered PNG inside the selection
    # overlay. MyST-NB cannot hydrate that widget. Keep the native session intact.
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            markup = data.get("text/html", "")
            if not markup.startswith("<marimo-ui-element") or "<marimo-matplotlib " not in markup:
                continue
            chart = re.fullmatch(
                r"<marimo-ui-element[^>]*><marimo-matplotlib [^>]*"
                r"data-chart-base64='&quot;data:image/png;base64,([A-Za-z0-9+/=]+)&quot;'"
                r"[^>]*></marimo-matplotlib></marimo-ui-element>",
                markup,
            )
            if not chart or len(data) != 1:
                raise ValueError(f"{source.name}: unsupported Matplotlib selection output")
            output.data = nbformat.from_dict({"image/png": chart[1]})
    notebook = captured_notebook(source, notebook, descriptor["footer"], capture=descriptor)
    # captured_notebook adds presentation metadata; don't claim that rendering
    # a prose edit or a new release actually executed that source/version.
    notebook.metadata["pyrite_docs"] = descriptor
    # The normal badge points to main locally; immutable RTD builds can launch
    # the exact corresponding checkout, not main's potentially newer source.
    revision = os.environ.get("READTHEDOCS_GIT_COMMIT_HASH", "")
    if re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        for cell in notebook.cells:
            if cell.cell_type == "markdown":
                cell.source = cell.source.replace(MOLAB, MOLAB.replace("/main/", f"/{revision}/"))
    nbformat.validate(notebook)
    return notebook


def read_session_page(text):
    """MyST-NB custom reader: parse current source + native snapshot, offline."""
    descriptor = json.loads(text)
    if (
        descriptor.get("schema") != SESSION_SCHEMA
        or descriptor.get("fingerprint") != SESSION_FINGERPRINT
    ):
        raise ValueError("unsupported PyRITE tutorial descriptor schema")
    source = session_source(descriptor)
    if descriptor["backend"] != capture_backend(source) or descriptor[
        "computation_sha256"
    ] != session_computation_fingerprint(source.read_text()):
        raise ValueError(
            f"stale native tutorial capture: {source.stem}; run " + regenerate_command([source])
        )
    raw = session_path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != descriptor["session_sha256"]:
        raise ValueError(f"{source.name}: native session digest mismatch; recapture explicitly")
    notebook = restore_session_notebook(
        source, descriptor, json.loads(raw), exact=descriptor["source_sha256"] == digest(source)
    )
    page = page_location(source)
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            cell.source = rewrite_tutorial_links(cell.source, page)
    return notebook


def resolve_tutorial_page(path):
    """During migration, a legacy source link may target a native descriptor."""
    if path.suffix == ".ipynb" and not path.is_file():
        native = path.with_suffix(".marimo")
        if native.is_file() and native.resolve().is_relative_to(NOTEBOOKS.resolve()):
            return native
    return path


def read_published_page(path):
    """Read either publication format for scientific and navigation checks."""
    import nbformat

    path = resolve_tutorial_page(path)
    if path.suffix == ".marimo":
        return read_session_page(path.read_text())
    return nbformat.read(path, as_version=4)


def rewrite_tutorial_links(text, page):
    """Resolve tutorial links against the current documentation version.

    Standalone notebooks use absolute URLs so their links work outside Sphinx.
    On RTD, prefer a local document when one exists, including on release tags.
    """

    def local_doc(match):
        stem, anchor = match.groups()
        for suffix in (".md", ".marimo", ".ipynb"):
            path = DOCS / (stem + suffix)
            if path.is_file():
                relative = path.relative_to(page.parent, walk_up=True)
                return f"]({relative.as_posix()}{anchor or ''})"
        return match[0]

    if page.suffix in {".marimo", ".ipynb"}:
        text = re.sub(
            r"\]\(https://pyrite\.readthedocs\.io/en/latest/([\w/-]+)\.html(#[^\s)]+)?\)",
            local_doc,
            text,
        )

    def replace(match):
        target = match.group(1)
        if ":" in target or target.startswith("/"):
            return match.group(0)
        path = page.parent / target
        if resolve_tutorial_page(path) != path:
            return f"]({target.removesuffix('.ipynb')}.marimo{match.group(2) or ''})"
        return match.group(0)

    return re.sub(r"\]\(([^\s)#]+\.ipynb)(#[^\s)]+)?\)", replace, text)


def session_source_read(app, docname, text):
    page = Path(app.env.doc2path(docname))
    if page.suffix == ".marimo":
        source = session_source(json.loads(text[0]))
        app.env.note_dependency(str(source))
        app.env.note_dependency(str(session_path(source)))
        # The custom reader handles links in the canonical source and footer.
    elif page.suffix == ".md":
        text[0] = rewrite_tutorial_links(text[0], page)
    elif page.suffix == ".ipynb":
        # Clean old tutorial captures in memory, just like native session replay.
        notebook = json.loads(text[0])
        changed = False
        if page.resolve().is_relative_to(NOTEBOOKS.resolve()) and "pyrite_docs" in notebook.get(
            "metadata", {}
        ):
            suppress_model_warnings(notebook)
            changed = True
        for cell in notebook["cells"]:
            if cell["cell_type"] != "markdown":
                continue
            original = "".join(cell["source"])
            rewritten = rewrite_tutorial_links(original, page)
            if rewritten != original:
                cell["source"] = rewritten
                changed = True
        if changed:
            text[0] = json.dumps(notebook)


def session_outdated(app, env, added, changed, removed):
    """Reparse incoming links after a page is promoted or rolled back."""
    promoted = tuple(sorted(str(p.relative_to(DOCS)) for p in NOTEBOOKS.glob("*/*.marimo")))
    previous = getattr(env, "pyrite_session_pages", ())
    env.pyrite_session_pages = promoted
    return sorted(env.found_docs - removed) if previous != promoted else []


def figure_output_count(notebook):
    return sum(
        output_contains_figure({"cells": [{"outputs": [output]}]})
        for cell in notebook["cells"]
        for output in cell.get("outputs", [])
    )


def atomic_write_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as file:
        temporary = Path(file.name)
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def publish_session_files(page, source, descriptor, raw):
    """Promote only validated captures; roll back a failed multi-file update."""
    destination = page.with_suffix(".marimo")
    session = session_path(source)
    paths = (session, destination, page)
    previous = {path: path.read_bytes() if path.exists() else None for path in paths}
    try:
        atomic_write_bytes(session, raw)
        atomic_write_bytes(destination, (json.dumps(descriptor, indent=2) + "\n").encode())
        if page != destination:
            page.unlink()
    except BaseException:
        for path, content in previous.items():
            if content is None:
                path.unlink(missing_ok=True)
            else:
                atomic_write_bytes(path, content)
        raise
    return destination


def capture_is_current(source):
    """Whether a bulk recapture would only re-execute an unchanged computation.

    True when the promoted descriptor still matches the source's computation,
    backend, marimo and PyRITE versions and its session bytes. Prose-only
    edits replay from current source, so they need no recapture.
    """
    page = page_location(source)
    if page.suffix != ".marimo":
        return False
    descriptor = json.loads(page.read_text())
    session = session_path(source)
    return (
        descriptor.get("computation_sha256") == session_computation_fingerprint(source.read_text())
        and descriptor.get("backend") == capture_backend(source)
        and descriptor.get("marimo_version") == importlib.metadata.version("marimo")
        and descriptor.get("pyrite_version") == project_version()
        and session.is_file()
        and hashlib.sha256(session.read_bytes()).hexdigest() == descriptor.get("session_sha256")
    )


def capture_session(source, page, staged_source, env):
    """Execute once with upstream marimo; validate before touching tracked files."""
    footer = page_footer(page)
    source_sha = digest(source)
    if digest(staged_source) != source_sha:
        raise ValueError(f"{source.name}: staged source changed during capture setup")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "marimo",
            "export",
            "session",
            str(staged_source),
            "--no-sandbox",
            "--force-overwrite",
        ],
        check=True,
        env=env,
        cwd=DOCS.parent,
    )
    if digest(source) != source_sha or digest(staged_source) != source_sha:
        raise ValueError(f"{source.name}: source changed during execution; retry")
    raw = normalize_session(session_path(staged_source).read_bytes())
    snapshot = json.loads(raw)
    descriptor = {
        "schema": SESSION_SCHEMA,
        "source": source.name,
        "footer": footer,
        "fingerprint": SESSION_FINGERPRINT,
        "source_sha256": source_sha,
        "computation_sha256": session_computation_fingerprint(source.read_text()),
        "session_sha256": hashlib.sha256(raw).hexdigest(),
        "pyrite_version": project_version(),
        "backend": capture_backend(source),
        "marimo_version": snapshot["metadata"]["marimo_version"],
    }
    notebook = restore_session_notebook(source, descriptor, snapshot, exact=True)
    if page.suffix == ".ipynb":
        old_count = figure_output_count(json.loads(page.read_text()))
        if figure_output_count(notebook) < old_count:
            raise ValueError(
                f"{source.name}: session replay lost captured figure outputs; "
                "retain the legacy page and investigate"
            )
    destination = publish_session_files(page, source, descriptor, raw)
    print(destination, flush=True)
    return destination


def setup(app):
    app.connect("builder-inited", check_notebooks)
    app.connect("source-read", session_source_read)
    app.connect("env-get-outdated", session_outdated)
    return {"version": "2", "parallel_read_safe": True, "parallel_write_safe": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--regenerate", metavar="NAME")
    group.add_argument("--regenerate-all", action="store_true")
    group.add_argument("--capture-session", metavar="NAME", help="Promote one tutorial to marimo")
    group.add_argument(
        "--capture-sessions", action="store_true", help="Promote all available tutorials"
    )
    group.add_argument("--check", action="store_true")
    group.add_argument("--migrate-hashes", action="store_true")
    group.add_argument("--refresh-page", metavar="NAME")
    parser.add_argument(
        "--force",
        action="store_true",
        help="With --regenerate-all/--capture-sessions, also recapture unchanged tutorials",
    )
    args = parser.parse_args()
    if args.refresh_page:
        refresh_page(args.refresh_page)
    elif args.migrate_hashes:
        sys.exit(0 if migrate_hashes() else 1)
    elif args.check:
        check_notebooks()
    elif args.regenerate_all or args.capture_sessions:
        names = [source.stem for source in sorted(NOTEBOOKS.glob("*.py"))]
        cuda_names = [name for name in names if capture_backend(NOTEBOOKS / f"{name}.py") == "cuda"]
        if cuda_names and not has_cuda(dict(os.environ, PYRITE_MC_BACKEND="cuda")):
            print(
                "warning: no CUDA device; skipping CUDA tutorial(s) "
                + ", ".join(cuda_names)
                + " (keeping their existing captures)",
                file=sys.stderr,
            )
            names = [name for name in names if name not in cuda_names]
        if not args.force:
            current = [name for name in names if capture_is_current(NOTEBOOKS / f"{name}.py")]
            if current:
                print(
                    "skipping unchanged capture(s) " + ", ".join(current) + " (use --force)",
                    file=sys.stderr,
                )
            names = [name for name in names if name not in current]
        regenerate(names, native=args.capture_sessions)
    else:
        regenerate([args.capture_session or args.regenerate], native=bool(args.capture_session))
