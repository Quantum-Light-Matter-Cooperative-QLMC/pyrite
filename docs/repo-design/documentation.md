# Documentation authoring and maintenance

This page defines the conventions for maintained project documentation.

Project documentation is written in MyST Markdown and built with Sphinx. Plain Markdown is preferred for headings, paragraphs, lists, simple unnumbered tables, links, and inline mathematics.

Use MyST roles and directives when an object needs a stable label, caption, number, cross-reference, or accessibility metadata. Use raw HTML or embedded reStructuredText only when MyST cannot express the required result; add a short comment explaining the escape hatch and verify both HTML and future LaTeX-neutral semantics.

Agent-operational plans and handoffs do not belong under `docs/`; they belong under `.agents/records/` and are not published as project documentation.

Published documentation and attached evidence use generic usernames, hostnames,
home paths and example network addresses. Redact operator-identifying metadata
before adding logs or reports. Preserve numerical measurements, scientific
configuration, source revisions and content digests; indicate when published
metadata contains placeholders rather than original operator paths.

## Choose the reader's documentation need

PyRITE uses [Diátaxis](https://diataxis.fr/) as an editorial guide, not a rule
that the sidebar must have exactly four sections. Choose one primary mode
before adding a page, and link to other modes rather than repeating their content.

| Reader's question | Mode and primary location | Example |
| --- | --- | --- |
| Teach me to do this | **Tutorial**, `docs/notebooks/` | Simulate and plot a first PXR spectrum |
| How do I accomplish this task? | **How-to**, `docs/guides/` | Configure a detector acquisition |
| What does this interface accept? | **Reference**, `docs/reference/` and public docstrings | `Observation` parameters |
| Why does this work? | **Explanation**, `docs/physics/` | Detector acceptance and broadening |

The existing `docs/api.md` preserves compatibility links to the canonical
namespace reference under `docs/reference/python-api/`. CLI help and settings
remain generated from their canonical owners. Do not manually synchronize API
signatures or introduce unsupported/private objects to make a reference complete.

**Tutorials** guide a novice through one scientific objective, with minimal
setup, visible results, short interpretation, and suggested variations. The
Marimo/MoLab notebook source and static export workflow are owned by #758;
use the `tutorial-authoring` skill, not the application `notebook-workflow`.
**How-tos** assume relevant background and give a concise, tested recipe for a
specific outcome, with required alternatives or cautions but no introductory
lesson. A short API example need not become a separate guide. **Reference**
describes complete and authoritative contracts without a long narrative;
**explanation** develops physical or numerical reasoning without duplicating
signature tables.

Additional sections serve distinct audiences or evidence needs:

- `docs/validation/` owns applicability, independent evidence and sign-off
  status; verification is not automatically experimental validation.
- `docs/development/`, `docs/repo-design/` and `docs/adr/` own contributor
  procedures, current internals, and durable architectural decisions.
- `docs/research/` marks proposals and unsupported explorations explicitly.
- `README.md` and Getting Started provide brief entry points, not fifth modes.

Find the canonical existing owner before creating a page. Choose task-based
titles, short sections, and one primary toctree parent; group long inventories
behind section index pages. Preserve published URLs and stable scientific
anchors when relocating content; add a redirect/compatibility page if necessary.
Review inbound links and move the explanation rather than copying it. Every
scientific claim still needs applicable units, assumptions, provenance,
limitations, and links to its validation evidence. Agent plans stay outside
published documentation.

### Existing page ownership

Use the following map when maintaining an existing page. Filesystem location
alone does not determine its audience or navigation parent: several published
URLs predate the current organization. Section indexes are discovery pages for
their audience, rather than additional tutorials or interface specifications.

| Pages | Primary mode and audience | Canonical owner |
| --- | --- | --- |
| `notebooks/fundamentals/`, `notebooks/designing/`, `notebooks/specialized/`, `notebooks/quantum/` | Tutorial for learners | [Interactive Tutorials](../notebooks/index.md). The Marimo source owns the tutorial. Commit its [native session and descriptor](#native-marimo-sessions) together. HTML is disposable build output. |
| `guides/getting-started.md` | Entry point; new users | [Getting Started](../guides/getting-started.md) is a single top-level page without child pages; link to the first notebook for guided Python learning. |
| `guides/configuration-cookbook.md`, `guides/configuration-notebook.md` | How-to; campaign authors | [Campaign guides](../guides/campaigns.md). Fields and editor behavior belong in [configuration reference](../reference/configuration/index.md). |
| `guides/directional-source-heatmap.md`, `guides/detector-observations.md`, `guides/working-with-results.md`, `guides/saved-trajectories.md` | How-to; simulation and analysis users | [Results and detectors](../guides/results-and-detectors.md). Link to notebooks for learning and reference for complete contracts. |
| `reference/python-scene-recipes.md` | How-to; Python API users composing scenes, observations and sweeps | [How-to Guides](../guides/index.md) owns its navigation; keep the published URL and recipe anchors. Signatures stay in the namespace reference. |
| `guides/adding-materials.md`, `guides/gpt-gdf-beams.md`, `guides/optimization-studies.md` | How-to; users with specialized inputs or studies | [Inputs](../guides/inputs.md) and [campaigns](../guides/campaigns.md). Schemas and restrictions remain in reference. |
| `guides/running-on-a-cluster.md`, `guides/performance-profile-analysis.md`, `guides/batch-chunk-tuning.md` | How-to; cluster users and performance investigators | [Execution guides](../guides/execution.md). Runtime contracts and developer benchmarks have separate owners. |
| `guides/experimental-planar-channeling.md`, `guides/experimental-axial-channeling.md`, `guides/transition-radiation-demo.md`, `guides/radiation-diagnostics.md`, `guides/flat-field-spectrometer.md` | How-to; specialist users | [Specialist recipes](../guides/specialist-workflows.md). Retain experimental boundaries and evidence links. These app recipes do not own the progressive notebook curriculum. |
| `guides/troubleshooting.md` | How-to; users diagnosing failures | [How-to Guides](../guides/index.md). |
| Other `reference/` pages, `api.md`, `references.md` | Reference; API, CLI and citation users | [Reference](../reference/index.md); generated signatures and the governed API inventory own interface details. |
| `repo-design/result-storage-contracts.md`, `physics/beam-transport/transport-outputs.md` | Reference; result, persistence and trajectory API users | [Results and storage](../reference/results/index.md); retain the existing URLs, units, schema anchors and evidence links. Developer storage pages link here for shared contracts. |
| Remaining `physics/` pages, `computation/statistical-methods.md` | Explanation; researchers assessing models and estimators | [Physics](../physics/index.md), including [numerical methods](../physics/numerical-methods/index.md). |
| `computation/execution-and-acceleration.md`, `memory-and-scheduling.md`, `precision-and-tolerances.md`, `random-streams.md` (all under `computation/`) | Reference; users configuring execution | [Configuration and execution](../reference/configuration/index.md); preserve these published paths. |
| `validation/` | Evidence/reference; researchers and validators | [Validation](../validation/index.md); domain indexes own detailed records, and the ledger owns claim status. |
| `development/`, `repo-design/` | Contributor how-to, implementation reference or architecture explanation, according to the page's stated purpose | [Development](../development/index.md); [repository design](index.md) groups current internals. Public field contracts linked from Reference remain authoritative at their existing URLs. |
| `index.md`, section `index.md` pages, `project-readme.md` | Discovery; all readers | The homepage and section indexes route readers to their mode and own only navigation. `project-readme.md` renders `README.md`, which owns its content. |
| `repo_map.md`, `repo-map/` | Contributor reference; agents and maintainers | Repository navigation aid: `repo_map.md` is the short front page (package index, task pointers, generated DAG) and owns the `repo-map/` detail pages through its toctree; `pyrite-dev repo-map` checks the front page's generated region. |
| `adr/`, `research/` | Decision rationale and proposals; contributors | [ADRs](../adr/index.md) and [Research](../research/index.md); label proposed behavior explicitly. |

Every page except the homepage has exactly one toctree parent or is an explicit
orphan compatibility/artifact page; `tests/dev/test_docs_computation_navigation.py`
enforces this. Use a titled toctree entry (`Title <../reference/page>`) to place a
page under its mode's section without moving its published URL.

### Published URLs are frozen

The toctree parent, not the directory, states a page's mode. Several pages
predate this organization and live outside their mode's directory:
`reference/python-scene-recipes.md` (how-to), `computation/` runtime contracts
(reference), and `repo-design/profile-settings.md`,
`repo-design/configuration-resolution.md`, `repo-design/result-storage-contracts.md`
and `repo-design/cli/` (user reference). Keep these URLs: external citations,
issue links, CLI help and generated pages reference them, and a move adds a
redirect page without helping readers, who navigate by sidebar.

Do not move a page only to match its directory to its mode. When a page mixes
modes, split it: write the extracted content as a new page in its mode's
directory, leave the remaining content at the original URL, and keep inbound
anchors working. Saved-trajectory recipes, for example, moved to
`guides/saved-trajectories.md`, while their contracts stayed at
`reference/trajectory-workflows.md`. New pages always go in their mode's
directory.

Compatibility pages preserve URLs and anchors and direct readers to their
canonical owner. Do not expand them into competing guides. This applies to
`guides/python-api-workflow.md`, `analysis-tutorial.md`, `external-catalog.md`, `sweep-profiles.md`,
`quantum-api.md`, `experimental-api.md` and `how-pyrite-works.md` (all under
`guides/`), plus `computation/index.md` and the former computation workflow
pages. Set `no-search: true` in the MyST front matter of these compatibility
pages and `api.md` so full-text search returns the current instructions.
Keep research records and data artifacts searchable even when marked
`orphan`. Keep destination links current and link new pages directly to
the canonical page. Retained fixed scripts and their output records
are reproduction artifacts, not a second learning sequence.

## Structure, labels, and references

Use one `#` document title, then descend through headings without skipping a level.

Heading anchors are conveniences, not stable scientific references. Label meaningful objects with lowercase, hyphenated, globally unique names:

* `fig-<topic>-<object>` for figures,
* `tbl-<topic>-<object>` for tables,
* `eq-<topic>-<quantity>` for equations.

Do not encode an object's rendered number in its label.

Refer to numbered objects semantically:

* use `{numref}` for figures and tables,
* use `{eq}` for equations,
* use `{ref}` for labeled sections and other targets.

Do not manually write references such as “Table 3” or “the equation above” when a semantic cross-reference can be used instead.

Link published pages with relative Markdown links, for example
`[Atomic data sources](../physics/atomic-physics/atomic-data-sources.md)`.
These follow the documentation version in tags and PR previews. Use `{doc}`
for a document reference and `{ref}` for a stable explicit claim label, such
as `validation-atomic-form-factor`.

For documented Python objects, use the matching Python-domain role with its
fully qualified name: `{py:func}`, `{py:class}`, `{py:meth}` or `{py:mod}`.
For example:

```markdown
{py:func}`pyrite.materials.atomic.atomic_form_factor`
{ref}`validation-atomic-form-factor`
```

API pages also provide Sphinx's `[source]` links. For functions that preserve
a historical `__module__` after relocation, the documentation extension resolves
the implementation from the function's code filename through Sphinx's
`viewcode-follow-imported` hook. For the return link from highlighted source,
the extension uses the public name on the generated page to look up the exact
Python-domain target. Test both directions when a file defines objects in
several public namespaces. Runtime import and pickle identities stay intact.
Alias pages link to their documented class. Data exports use `autodata` without
expanded values. Do not add private helpers to the public API inventory solely
to obtain links.

Generated object pages use concise titles in navigation and display the full
canonical import in their content. Qualify repeated names with readable context
(for example, `get_response (Timepix)` and `tools.atomic_form_factor`).
Use the default autosummary template for a function even when the same
callable has two imports. The `public-alias` template uses `autoclass`.
Keep the fully qualified
generated filenames, former heading anchors, and Python-domain targets stable;
the domain landing pages remain the primary API reference navigation.

### Current and historical source references

Use the checked `source` role for repository files and private Python owners:

```markdown
{source}`src/pyrite/materials/atomic.py`
{source}`src/pyrite/montecarlo/spectrum/cxr/_formation.py::formation_factor`
{source}`tests/montecarlo/coherent/test_coherent_emission.py`
```

Paths start at the repository root. An optional `::` suffix names a definition
or dotted class member. The build checks that the file and definition exist,
using the ledger's AST symbol resolver without importing the owner. It emits
a GitHub link with the familiar path label and the revision in its tooltip.
Definition links include a line anchor pinned to that revision.

`docs/conf.py` owns the repository URL and revision. Hosted builds use
`READTHEDOCS_GIT_COMMIT_HASH`; local checkouts use `git rev-parse HEAD`.
Source archives without Git fall back to the release tag. Commit local changes
before publishing so the linked commit contains the reviewed source.

Keep canonical ledger `Code` values as literal `file::symbol` anchors: the
ledger parser and marker checks consume that format. Add checked source links
in the detailed write-up alongside those anchors. Generated status/domain
views contain no implementation fields and need no source-link rewrite.

Label historical excerpts, paths and line numbers as historical. Link them
with ordinary Markdown URLs pinned to their recorded commit; the current-source
role deliberately checks today's checkout and cannot validate a historical tree.
Do not replace a historical reference with an assertion about current ownership.

The warning-as-error build rejects missing explicit document, claim and
Python-role targets in maintained Markdown, and missing files/definitions in
`source` roles. It does not enable global nitpicky checking of inferred API
types. Literal code spans, code excerpts, unlinked identifiers and historical
external URLs are outside this check; retain them when quoting source or when
no resolvable target exists. These checks establish navigation and current
ownership, not physical validity or external GitHub availability.

Cite external scientific sources with a descriptive author/year/title/DOI link in prose or with a MyST footnote. Add a shared BibTeX dependency only when sources are reused often enough to justify repository-wide bibliography ownership.

### Labeled equations

A labeled equation and semantic reference should use the MyST math directive:

````markdown
```{math}
:label: eq-example-doppler-factor

D = 1 - \boldsymbol{\beta}\cdot\hat{\mathbf n}
```

The spectrum scales with the Doppler factor in
{eq}`eq-example-doppler-factor`.
````

## Tables

Use semantic tables for tabular data.

Tables intended only for layout are not semantic tables; use prose, lists, grids, or another appropriate structure instead.

Data tables should have header cells, and quantities should include units in their headings when applicable.

A numbered table can be written as:

````markdown
```{list-table} Limiting behavior of the example model.
:name: tbl-example-limits
:header-rows: 1

* - Limit
  - Result
* - $\beta \to 0$
  - $D \to 1$
```

The limits are summarized in {numref}`tbl-example-limits`.
````

## Figures

Every numbered figure needs a concise caption stating what is shown.

Figures should also have useful alt text. Describe the information conveyed by the figure rather than its colors, filename, or purely visual appearance.

Record the source or provenance in the caption or adjacent prose, including whether the asset is measured, simulated, or adapted.

A standard figure looks like:

````markdown
```{figure} figures/example-spectrum.svg
:name: fig-example-spectrum
:alt: Simulated intensity peaks at 1.4 keV and falls toward both grid edges.

Simulated spectrum for the stated beam and crystal configuration; generated by
`checks/example.py` from catalog revision `<commit>`.
```
````

## Equations and physical claims

In MyST pages, use `$...$` for inline math. Sphinx reads Python docstrings
as reStructuredText. Use a raw docstring with `` :math:`...` `` inline and
`.. math::` for display equations. Check the rendered page for literal
delimiters, which can survive a strict build.

Prefer display-math directives for equations that are referenced elsewhere or that carry a substantive scientific claim.

Define every symbol near first use.

State assumptions and limiting cases when they affect the interpretation or domain of validity of an expression.

Physics functions and claims subject to the project's formal verification process should also follow the conventions defined in the [physics validation methodology](../validation/methodology.md).

## Citations

External sources are cited through a single BibTeX bibliography, `docs/references.bib`, rendered at [References](../references.md). Do **not** write a full reference inline or as a Markdown footnote: the same source is cited from several pages, and duplicated reference text drifts.

Add the entry to `docs/references.bib` with a `firstauthor+year` key, then cite it with the MyST roles:

````markdown
The stopping power is the Joy--Luo modification of the Bethe expression{cite:p}`joyluo1989`.

{cite:t}`feranchuk2000` derive the PXR and CBS amplitudes together.
````

`{cite:p}` is parenthetical (a bare numeric mark, for a claim already stated in the prose) and `{cite:t}` is textual (renders the author names, for when the source is the grammatical subject). Every entry carries a DOI or a stable URL — a reference that cannot be resolved is not a citation.

Cite the source for any equation reproduced from the literature, any tabulated dataset, and any number a model is compared against. When a page states a source's *equation number*, that number must be traceable to something the repository actually holds; if it comes from a ledger `Source` field rather than from the paper itself, say so rather than implying the transcription was checked.

Per-material provenance is not literature: individual catalog crystals record their refinements in the [crystal structure provenance ledger](../validation/ledger-crystal-structure-provenance.md).

## Units

Use unambiguous unit spellings and place a space between the value and unit:

* `30 keV`
* `2.5 µm`
* `0.4 rad`

Keep mathematical symbols italic and unit text upright where ambiguity matters.

Preserve the repository's stated natural-unit convention rather than silently mixing SI and $\hbar=c=1$ expressions.

## Architecture and design records

Long-lived descriptions of how the current system works belong in the appropriate reference or repository-design documentation.

Durable records of **why** an architectural choice was made belong in the [architecture decision records](../adr/index.md).

Long-form RFC/design documents may contain detailed rationale and alternatives while a design is active. Once accepted, the ADR records the durable result; obsolete planning detail may be retired and remains available through Git history.

Agent task plans and handoffs belong under `.agents/records/`, not under `docs/`.

## Building the documentation

Before review, run:

```bash
pyrite-dev docs
```

This removes generated doctrees and autosummary stubs and performs the canonical
warnings-as-errors documentation build. It validates and renders committed
tutorial captures without executing notebooks or fetching reference tables.
Changed tutorials require the separate explicit regeneration workflow in
[Interactive notebook builds](#interactive-notebook-builds). The browser results
demo is exported to WASM during the build; it runs only when opened in a browser.

To additionally check external links, run:

```bash
pyrite-dev docs --linkcheck
```

External link checking requires network access and is therefore not part of the offline gate.

(static-executable-tutorials)=
## Existing static examples

New guided learning content belongs in the Marimo/MoLab curriculum under
`docs/notebooks/`, following `tutorial-authoring` and #758. Do not extend the
legacy static example system into a parallel tutorial curriculum. Retain its
checked outputs while examples still support published pages; when a notebook
supersedes a walkthrough, link to that notebook and preserve useful task recipes
and reference material at their canonical owners.

Existing static examples use maintained Python sources plus Matplotlib's
[`plot` directive](https://matplotlib.org/stable/api/sphinxext_plot_directive_api.html)
inside MyST pages. A `literalinclude` displays the executable source and the
directive places its generated figure directly below it in the PyData theme.
Wrap `.. plot::` in an `eval-rst` fence: the directive inserts generated
reStructuredText, which MyST's direct directive adapter cannot handle.
Give each inline plot on a page a distinct `:filename-prefix:`. Separate
`eval-rst` blocks can reset the automatic plot counter and otherwise reuse the
first image even when their code differs.
Matplotlib is declared in the docs dependency group. Interactive workflows keep
the marimo export below.

The infrastructure prototype compared these approaches:

| Approach | Strength | Cost for the current static guides |
| --- | --- | --- |
| [MyST-NB](https://myst-nb.readthedocs.io/en/latest/computation/execute.html) | Native notebook cells/outputs and `jupyter-cache` execution | Adds a notebook parser/kernel/cache stack alongside current MyST pages; cache keys still need care for external data and package changes. |
| [Sphinx-Gallery](https://sphinx-gallery.github.io/stable/configuration.html) | Executable scripts, captured outputs, figures and generated galleries | Adds gallery generation and script narrative conventions for a workflow that needs one figure in an existing page. |
| [marimo export](https://docs.marimo.io/guides/exporting/) | Maintained reactive sources export to HTML or notebook formats | Best for interactive analysis; native notebook rendering adds an export and parser stage. Static HTML is a separate embedded page. |
| Matplotlib `plot` directive (selected) | Existing MyST, copyable Python source, native figures, no new rendering package | Explicitly manage small precomputed outputs and their provenance. |

Maintenance conventions for existing examples:

- `docs/examples/NAME.py` owns an executable example. `compute()` returns a
  JSON-serializable mapping (including resolved seed and result provenance);
  `plot(data)` returns its Matplotlib figure. A main guard runs the workflow and
  `plt.show()`. Analysis examples may accept a saved input path in `compute`;
  pass it through the regeneration command's `--input PATH` option. Use
  canonical public imports. Use supported PyRITE plotting
  functions when they accept the result; direct Matplotlib is appropriate for
  native-grid component comparisons, including loaded checkpoint records,
  without manufacturing campaign or `Result` adapters.
- `docs/examples/data/NAME.json` is a small, committed output record. Scientific
  tutorials store **simulation output**, never invented or experimental data;
  configuration and material-authoring examples store actual inspection output.
  The wrapper records source SHA-256,
  package/Python versions and generating checkout revision. Preserve result
  provenance, table/model identity, units and actual resolved seeds. A dirty
  generating checkout is recorded by result provenance; the source hash pins
  the tutorial itself. Do not claim cross-version/backend bitwise identity.
- `docs/_tutorials.py` registers examples in `NAMES`, regenerates their outputs
  only on explicit request, and supplies a named rendering entry point for each
  `plot` directive. It rejects missing outputs or changed source hashes at
  Sphinx builder initialization. Rendering uses the same `plot(data)` function
  as the runnable simulation. No Monte Carlo or table downloads run in Sphinx.
- CLI tutorials may return `display_text` instead of a figure. Regeneration
  writes that captured output to `docs/examples/data/NAME.txt` for
  `literalinclude`; freshness checks verify it matches the JSON record.
  Keep machine-readable completion metadata alongside the transcript. A CLI
  exercise may own a downloadable `docs/examples/NAME.sh`, invoked by its
  Python capture helper. Store its SHA-256 as `script_sha256`; freshness checks
  then reject edits to either source. Isolate user configuration, writable
  catalog and workspace before any example writes.
- Figures live only in `docs/_build/` (PNG at 150 dpi plus SVG). Do not commit
  hand-edited screenshots. Plot native component grids separately; label units,
  normalization and sample/convergence limitations in the tutorial.
- Inputs requiring external fixtures belong in `docs/examples/data/` with
  source/license/provenance metadata. Record their filenames and SHA-256 hashes
  in the output's `input_sha256` mapping; freshness checks reject changed inputs.
  Existing small repository evidence can instead be pinned by repository-relative
  path in `repository_input_sha256`. Analysis-only examples preserve the original
  simulation revision/version separately from their rendering-wrapper metadata;
  reducing historical evidence does not constitute a fresh simulation.
  Do not silently fetch them. Large or
  GPU-dependent runs require explicit regeneration outside the normal build;
  publish only bounded reduced outputs. Optional interactive entry points use
  maintained marimo sources and lightweight/precomputed inputs.

For the first example, explicitly regenerate with installed reference tables:

```bash
MPLCONFIGDIR=/tmp/pyrite-matplotlib PYRITE_MC_BACKEND=cpu \
  pixi run python docs/_tutorials.py --regenerate python_api_workflow
```

The results tutorial loads an existing single-case quickstart checkpoint.
Use `pyrite checkpoint list -o json` in the quickstart workspace. Replace
`CHECKPOINT_PATH` below with the full `path` from the matching entry in
`payload.checkpoints`.

```bash
pixi run --locked python docs/_tutorials.py --regenerate working_with_results \
  --input "CHECKPOINT_PATH"
```

This reads stored components and preserves their hashes and dataset identity
without rerunning transport. Check the capture size before committing. Keep
the displayed version and sampling notes in
[Working with results](../guides/working-with-results.md#read-the-plot) aligned
with the figure's own data, even when the CLI transcript is newer.

Review source and JSON changes together. For a deterministic check in the same
environment, regenerate twice and compare spectral arrays and resolved identity;
the metadata can change independently. Source-hash checking detects tutorial
edits, not scientific drift in the library: rerun affected examples explicitly
after relevant model/API/data changes. Expensive examples belong in scheduled or
explicit checks, never normal RTD execution.

`pyrite-dev docs` checks output freshness and renders every registered tutorial
under warnings-as-errors, with no table dependency. It clears `_build`, so plot
directive caches cannot hide changed output data. Incremental Sphinx builds can
reuse figure caches; use the canonical clean command for verification. Focused
freshness/rendering checks live in `tests/dev/test_docs_tutorials.py`.

## Browser results demo

The overview shows a static preview and links to the standalone demo
at `demo/index.html`. Keep the runtime opt-in. The README and the demo's
Transport tab link to `demo/preview.png`. This static view shows the
1 mm bulk case even when the reader selects the film. It keeps the tracks
visible to readers without WebGL. Both previews come from the same source.

The demo source is `docs/demo/results_app.py`, a Marimo notebook that
imports only `marimo`, `numpy`, and `plotly` so it runs under Pyodide. The
`_marimo_demo` Sphinx extension exports it with `marimo export html-wasm` into
`demo/` of every HTML build (about 27 MB of marimo frontend assets) and copies
`docs/demo/public/` beside it; Pyodide and packages load from a CDN at view
time. Keep the directory export. A `--single-file` page runs Pyodide from a
`blob:` worker, so `mo.notebook_location()` cannot find the bundled data. The
page needs HTTP. Preview the local build with
`pixi run --locked python -m http.server --bind 127.0.0.1 -d docs/_build/html`.
The notebook reads only the committed
`docs/demo/public/results_demo.json`, which carries its own provenance
(version, commit, model markers, ledger statuses read at export time).

To refresh the demo, populate the Zhai cache and regenerate the data
and preview image. Update the displayed capture version on the homepage.

```bash
pyrite app validation reproduce          # or --remote, then pull the cache back
pixi run --locked python scripts/export_docs_demo.py
```

The export refuses a missing or stale cache and never reruns the reproduction.
Commit the JSON and `docs/_static/demo/results-demo-preview.png` together.

## Warning policy

The checked autodoc warning baseline is intentionally empty: source docstrings must render without parser warnings. The fingerprint mechanism remains so any new source-docstring warning fails the build for review.

Warnings produced by maintained prose under `docs/` are never baselined. Any change to the zero-warning source-docstring fingerprint fails the build.

To inspect a source-docstring warning that changed the fingerprint, run the same build with:

```bash
PYRITE_DOCS_SHOW_AUTODOC_WARNINGS=1
```

The build intentionally fails while printing every baseline record.

## Navigation and discovery checks

Set the Read the Docs project's **Build configuration file** to
`docs/.readthedocs.yaml` under **Admin → Settings**. The path applies to every
version. Older tags that predate the move can keep their existing builds, but
rebuilding them requires the config at the new path.

Keep the homepage concise and route users to installation, physics, and API
workflows. Global navigation shows major sections and the active branch;
validation evidence, API objects, and ADR inventories remain reachable from
their section pages. Preserve existing page URLs when reorganizing toctrees.

After navigation changes, inspect the rendered homepage, Getting started,
physics, validation, and API at desktop and narrow widths. Check sidebar
scrolling, focus/tab order, mobile opening and closing, and deep links. Generated
references must be regenerated at their source, including family CLI pages and
validation status/domain summaries.

On the hosted PR preview, keep the Read the Docs **Show diff** bar visible.
Click the center of the menu and search buttons. Follow an **On this page**
link and check that its heading clears both the comparison bar and the site
header. On `latest` and `stable`, check that no space is reserved for the bar.

Check the rendered links, including source-to-API returns and fragments
inside notebook outputs. A strict build cannot resolve every link in
generated HTML. Open the homepage without activating the demo, confirm
the runtime stays unloaded, then try its spectrum and transport views.
Check that the 3D tracks are visible in a WebGL browser. Without WebGL,
check that Spectrum still works and Transport links to the static preview.

Use Sphinx main index entries for canonical topics. The CLI generator
indexes visible command paths. Tutorial pages index their descriptive
filename without the lesson number. Try the site search for a command,
a lesson, an API object and a claim. Keep the underlying evidence searchable.

The homepage metadata is maintained in `index.md`; Sphinx's `html_baseurl` uses
`READTHEDOCS_CANONICAL_URL` with a local-build fallback to `en/latest/`. Read the
Docs supplies the preferred domain/version as described in its
[canonical URL documentation](https://docs.readthedocs.com/platform/stable/canonical-urls.html).
Inspect the built homepage and an API page for distinct per-page canonical
links. Repeat on the deployed site: local output cannot prove the hosting
version policy or a search engine's selected canonical.

Public checks on December 30, 2026 found both `en/latest/` and `en/stable/`
in the [sitemap](https://pyrite.readthedocs.io/sitemap.xml).
[robots.txt](https://pyrite.readthedocs.io/robots.txt) allowed crawling and
linked the sitemap. The sampled home and API pages had distinct canonical
URLs on both [latest](https://app.readthedocs.org/projects/pyrite/builds/37056756/)
and [stable](https://app.readthedocs.org/projects/pyrite/builds/37019411/).
A site owner can check actual indexing, crawl dates, selected canonicals
and sitemap submission in Google Search Console.


## Interactive notebook builds

(preferred-native-marimo-sessions-incremental-migration)=
### Native Marimo sessions

The canonical `.py` remains the only authored scientific notebook. New captures
use `marimo export session` and the upstream Molab-compatible
`docs/notebooks/__marimo__/session/<name>.py.json`. A small `.marimo` descriptor
in the existing curriculum directory replaces the generated `.ipynb` page and
contains its source name, authored navigation footer and capture provenance.
MyST-NB reads the source and session into a temporary in-memory notebook; the
Sphinx build does not execute cells, download physics tables, write a Jupyter
file or start a server. The same `.html` document name is preserved.

Read the saved figures without a runtime, or use **Open in Molab** or
the source download to run the notebook. Sphinx places these controls,
the captured PyRITE version and the backend under the title, before setup
code. Keep absolute links to the public documentation in the standalone
source. For matching pages on Read the Docs, `_notebooks` converts
`en/latest/` links to the version being built.

To refresh a single tutorial, replace the example name with its source stem.

```bash
pixi run --locked python docs/_notebooks.py --regenerate 03-pxr-line-energies
pixi run --locked python docs/_notebooks.py --check
pixi run --locked -e docs docs
```

Review the plots, prose, launch link, download and Git diff. Commit the
source, descriptor and session together for a changed calculation.
Never publish editor-written session caches without validation.
Use `--capture-session NAME` when promoting a legacy snapshot and remove
its old `.ipynb` in the same change. `--regenerate` and `--regenerate-all`
preserve the published format. For CUDA examples use the remote capture
workflow in `checks/tutorial_capture_cuda.sbatch` and review both the
session and descriptor. A host without CUDA retains existing GPU captures.
Missing optional optimization dependencies also leave existing captures in place.

The bulk forms (`--regenerate-all`, `--capture-sessions`) skip a promoted
tutorial whose descriptor still matches its computation fingerprint, backend,
marimo and PyRITE versions and session digest; pass `--force` to re-execute it
anyway (e.g. after a physics change that leaves tutorial source untouched).
`--regenerate NAME` always re-executes. Before hashing, captures replace
marimo's per-run cell paths (`<tmp>/marimo_<pid>/`), UI `random-id` values and
the checkout root in warning locations with stable values, so an unchanged
tutorial recaptures byte-identically. Known exceptions print their own
volatile output: wall-clock timings (07, 18, 19), a temporary checkpoint path
(18), and warnings from parallel sweep cases in completion order (08).

Tutorials cache expensive calls with `mo.persistent_cache(pin_modules=True)`
for interactive and Molab sessions. Captures execute a staged copy in a fresh
directory, so they never read that cache. Cached functions and blocks must not
read pint quantities or the unit registry (the cache strips units from its key
or cannot hash them) and must return picklable values; build unit-bearing
objects inside the cached function, or leave the call uncached.

For live plot selections, display a standalone `mo.ui.matplotlib(ax, debounce=True)`
and read its selection in a separate downstream cell. Use the same coordinates
and units as the plotted samples. Keep simulation inputs independent of the
selection. The static reader extracts the widget's embedded PNG for MyST-NB.
Check both the live readout and the saved figure when changing a plot.

Keep the native tutorial pages as the default. A Marimo island can let readers
explore a small set of precomputed curves without installing PyRITE, but its
browser Python runtime takes time to start even with cached data. The
[results demo](#browser-results-demo) already offers a separate browser view.
For an island, make loading opt-in, retain a readable static result and use
compact data with units and provenance. Generate it during explicit capture,
outside Sphinx. A session image alone cannot supply numerical samples for a
new selection. Keep transport, GPU runs and changes to simulation inputs in
the canonical notebook.

For migrated tutorials, a standalone literal `mo.md` prose edit, formatting, or
an existing `hide_code` option change can render without a recapture. Changes to
executable cells, cell order, dynamic Markdown, or dependencies invalidate the
computational fingerprint. PyRITE-only release pins follow the existing RTD
policy; the actual captured version and source digest remain visible. Molab's
own session freshness rules can be stricter and may require a new native capture.
Never edit the upstream session hashes to make Molab accept stale results.

Native captures fail closed on changed computations (including CUDA tutorials
and old `freshness = false` exceptions); arrange a hardware run before merging
such changes. Captures are staged and checked before replacement, including a
figure-count regression guard against lost session outputs. Relative links to
old `.ipynb` tutorial paths are redirected to promoted `.marimo` pages at render
time, without rewriting legacy snapshots. Keep the published URL stable.

The adapter uses marimo 0.26's static notebook loader, session deserializer and
existing output converter. Run the real export/replay regression tests when
upgrading marimo. A native session is a display capture, not a simulation
checkpoint or dependency lock. Large scientific checkpoints remain outside Git.
If replay cannot preserve a tutorial's outputs, keep the legacy page and file an
adapter issue rather than producing a lossy capture. To roll back a promotion,
restore the old `.ipynb` and remove its new descriptor/session together in Git.

### Legacy Jupyter snapshots (unpromoted tutorials only)

The following migration instructions apply only to legacy `.ipynb` pages.
Use [native sessions](#native-marimo-sessions) for the current curriculum.
A legacy snapshot holds Markdown, code visibility and captured Matplotlib
outputs from the same authored `.py` used by local Marimo and Molab.

A regular Sphinx/RTD build **never executes any tutorial**. The `_notebooks`
extension verifies a format-insensitive Python AST/script-metadata fingerprint,
Molab badge, captured
figures and the absence of execution errors; `nb_execution_mode = "off"` tells
MyST-NB to use the committed outputs. Builds fail on missing or stale captures,
except for a tutorial whose script metadata declares `[tool.pyrite] backend =
"cuda"`: a stale CUDA capture prints a warning to stderr (not a Sphinx warning)
and publishes the old capture, since a GPU is not always available.
`[tool.pyrite] freshness = false` skips the freshness check entirely for a
legacy tutorial too slow or hardware-bound to regenerate routinely. Its
committed capture is published as is until someone regenerates it explicitly.
Expensive execution, reference-table fetching and required CPU memory belong to
an explicit regeneration step on a sufficiently provisioned machine. The
separate browser-only homepage results demo still uses its existing WASM export.

First-time migration from the old iframe wrappers, after syncing docs dependencies
and acquiring reference tables, is explicit:

```bash
pixi lock
pixi run python docs/_notebooks.py --regenerate-all
pixi run python docs/_notebooks.py --check
pixi run sphinx-build -j auto -b html -W --keep-going docs docs/_build/html
```

The `optimization` extra supplies Optuna for notebook 11. Regeneration uses the
project environment, so inline notebook dependencies must already be installed.
Tutorials importing Optuna are skipped with a message when it is missing;
their existing captures are retained.

Regeneration executes each notebook **once** using `marimo export ipynb
--include-outputs --sort=top-down --no-sandbox`, using disposable source copies
and CPU transport with a conservative initial allocation. Each generated `.ipynb`
page is validated, formatted and atomically published as soon as it finishes,
then its corresponding `.md` iframe wrapper is removed. If a later export fails,
earlier successful captures remain published. The migration carries over each page's title,
`Continue learning` links and canonical-source download. The author-controlled
Molab badge is inserted immediately after the native notebook title, never into
Marimo source. Repeated regeneration uses stored page metadata. Commit the
`.ipynb` captures, removed `.md` wrappers and updated `pixi.lock` together.

Regeneration Ruff-formats each capture's code cells before promotion, so
regenerated pages pass `ruff format --check` without a manual follow-up.

Formatting and ordinary Python comments do not invalidate capture fingerprints.
Executable statements, literal prose, cell decorators and inline script dependency
metadata remain part of the fingerprint. The original byte SHA-256 is retained
as capture provenance; freshness uses the explicitly versioned fingerprint.

A release alone never stales captures. `pyrite_version` records the PyRITE
version that executed a capture but is not checked, and the fingerprint ignores
the version of the tutorials' own `pyrite-mc[...]==X.Y.Z` pin, which
`pyrite-dev release` rewrites. Captures can therefore show older numerics after
a release. A PR that changes default numerical output regenerates the
tutorials it affects.

Upgrade existing byte-hash or v1-fingerprint captures without execution using:

```bash
pixi run python docs/_notebooks.py --migrate-hashes
```

Migration requires the exact captured source, recovered by its byte digest from
the current file or Git history, and accepts only an equal normalized fingerprint.
A v1 capture, whose fingerprint hashed the PyRITE pin, migrates only when its
v1 fingerprint equals that of the current source.
It reports changed tutorials without altering their captures. It does not make
changed code, prose or dependencies fresh.

For prose-only edits, explicitly refresh the generated page without rerunning
unchanged computation:

```bash
pixi run python docs/_notebooks.py --refresh-page 11-optimizing-xray-source
```

This exports without execution and preserves outputs only when all exported
executable cells, their order and script dependencies match the prior capture.
Changed computations or plots require normal regeneration. Review the refreshed
page and commit it with its source; Sphinx never performs either migration or
presentation refresh automatically.

Keep the original document names and published `.html` URLs when changing
capture format. Keep standalone dependencies in inline script metadata.
For live controls use Molab or local Marimo. A badge targeting `main`
becomes launchable after its source is merged.
