"""Getting Started and How-to navigation contracts for issue #759."""

import re
import tomllib
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs"


def _toctree_targets(page: Path) -> set[Path]:
    """Resolve explicit MyST toctree entries (including titled entries)."""
    targets = set()
    for block in re.findall(r"```\{toctree\}\n(.*?)```", page.read_text(), re.DOTALL):
        for entry in block.splitlines():
            entry = entry.strip()
            if not entry or entry.startswith(":"):
                continue
            match = re.fullmatch(r"[^<>]+<([^<>]+)>", entry)
            target = match.group(1) if match else entry
            targets.add((page.parent / f"{target}.md").resolve())
    return targets


def test_homepage_offers_distinct_first_tasks_before_loading_the_demo() -> None:
    home = (DOCS / "index.md").read_text()
    before_demo, marker, demo = home.partition("{button-link} demo/index.html")
    assert marker and "<iframe" not in home.lower()
    assert ":target: demo/index.html" in demo
    assert ":alt:" in demo
    targets = set()
    card = r"\{grid-item-card\} ([^\n]+)\n(.*?)\n:::"
    for title, body in re.findall(card, before_demo, re.DOTALL):
        options = dict(re.findall(r"^:([\w-]+): (.+)$", body, re.MULTILINE))
        assert options["link-alt"] == title
        if options["link-type"] == "doc":
            targets.add(options["link"])
    assert targets >= {
        "guides/getting-started",
        "notebooks/fundamentals/01-first-spectrum",
        "reference/python-scene-recipes",
        "guides/working-with-results",
    }


def test_getting_started_is_a_single_top_level_page() -> None:
    homepage = DOCS / "index.md"
    started = DOCS / "guides/getting-started.md"
    howtos = DOCS / "guides/index.md"
    example = DOCS / "guides/python-api-workflow.md"

    assert started.resolve() in _toctree_targets(homepage)
    assert not _toctree_targets(started)
    assert example.resolve() not in _toctree_targets(howtos)
    assert "../reference/python-scene-recipes.md#run-one-scene-in-memory" in started.read_text()
    assert "orphan: true" in example.read_text()
    assert "[Interactive Tutorials](../notebooks/index.md)" in howtos.read_text()
    assert (DOCS / "notebooks/index.md").is_file()  # #758 owns the notebooks.


def test_cpu_example_reaches_saved_results_before_optional_acceleration() -> None:
    guide = (DOCS / "guides/getting-started.md").read_text()
    commands = re.findall(r"```bash\n(.*?)```", guide, re.DOTALL)
    steps = "\n".join(commands)
    first_run = [
        "pyrite tables fetch",
        "pyrite tables verify",
        "pyrite run quickstart",
        "pyrite checkpoint list",
        "pyrite app analysis launch hopg",
    ]
    positions = [steps.index(command) for command in first_run]
    assert positions == sorted(positions)
    for extra in ("[ferrite]", "[nvidia,apps]"):
        assert positions[-1] < steps.index(extra)
    assert "working-with-results.md#plot-one-saved-case" in guide
    assert "troubleshooting.md#missing-reference-tables" in guide
    saved = (DOCS / "guides/working-with-results.md").read_text()
    assert "pyrite checkpoint list -o json" in saved
    assert not re.search(r"hopg@quickstart-[a-f0-9]{12}", saved)


def test_installation_guide_lists_extras_that_add_dependencies() -> None:
    manifest = tomllib.loads((DOCS.parent / "pyproject.toml").read_text(encoding="utf-8"))
    extras = manifest["project"]["optional-dependencies"]
    guide = (DOCS / "guides/getting-started.md").read_text(encoding="utf-8")
    table = guide.partition("| Extra | Adds |")[2].partition("\n\n")[0]
    listed = set(re.findall(r"^\| `([\w-]+)` \|", table, re.MULTILINE))
    assert listed == {name for name, requirements in extras.items() if requirements}


def test_learning_path_targets_exist_and_reference_is_canonical() -> None:
    for name in ("index.md", "guides/index.md", "guides/getting-started.md"):
        page = DOCS / name
        for target in _toctree_targets(page):
            assert target.is_file(), f"{name} links to missing document {target}"

    example = (DOCS / "guides/python-api-workflow.md").read_text()
    assert "[Python API reference](../reference/python-api/index.md)" in example
    assert "[supported API](../api.md) owns signatures" not in example


def test_python_recipe_retains_reproduction_downloads_and_links_to_tutorial() -> None:
    page = DOCS / "guides/python-api-workflow.md"
    guide = page.read_text()
    downloads = re.findall(r"\{download\}`[^`]*<([^>]+)>`", guide)
    assert "../examples/python_api_workflow.py" in downloads
    assert "../examples/data/python_api_workflow.json" in downloads
    for target in downloads:
        assert (page.parent / target).is_file(), target
    tutorial = "../notebooks/fundamentals/01-first-spectrum.ipynb"
    assert f"]({tutorial})" in guide
    path = page.parent / tutorial
    assert path.is_file() or path.with_suffix(".marimo").is_file()
