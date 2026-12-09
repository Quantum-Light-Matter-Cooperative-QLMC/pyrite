---
name: tutorial-authoring
description: Use when creating or maintaining public-facing Marimo/MoLab scientific tutorials in docs/notebooks, including static exports and reproducibility.
---

# Tutorial Authoring

Follow `docs/repo-design/documentation.md` and the curriculum in PyRITE issue
#758. Tutorials **teach by doing** and differ from task-oriented how-tos and
packaged marimo applications (which use `notebook-workflow`).

- Keep each notebook independently executable, with one clear objective,
  short setup, several public-API cells, one or two useful figures, a concise
  physical interpretation, and optional variations. Aim for 6–10 code cells.
- Use canonical PyRITE imports, explicit units, reproducible seeds, and honest
  performance limits. Never import from `pyrite.apps` or private modules.
- The canonical `docs/notebooks/*.py` Marimo source must drive both local/MoLab
  execution and the generated static Read the Docs output. Never maintain a
  second Markdown or application implementation of the same notebook.
- Add an Open in Molab badge immediately below the generated page title for
  that exact source; keep badges out of the Marimo source. State units, seeds,
  backend and scientific assumptions visibly; distinguish Monte Carlo sample counts
  from physical populations and flux from acquired detector counts. Do not add
  hidden provenance cells or extra manifests beyond the `.marimo` page descriptor.
- Mark quantum/channeling and other experimental science with API admission
  boundaries and physical validation limitations, without implying sign-off.
- Keep Marimo sources output-free. Promote an existing tutorial with
  `docs/_notebooks.py --capture-session <name>` and commit its canonical source,
  native `__marimo__/session/<name>.py.json`, and `.marimo` page descriptor;
  remove the superseded `.ipynb` in the same commit. Later `--regenerate <name>`
  refreshes the native capture. Sphinx never executes tutorials; static prose
  changes need no recapture. Unpromoted tutorials keep their old snapshots.
  Use a suitably provisioned worker; never lower scientific settings to fit
  a build host. Do not commit duplicate HTML or Jupyter exports.
- Cross-link related how-to, API, Physics and Validation pages instead of
  turning the notebook into a manual.

Validate with `pixi run marimo check <notebook.py>` and the focused source,
public-import and scientific checks; run
`pixi run pyrite-dev docs`. Use `pixi run pyrite-dev sync-skills` and
`pixi run pyrite-dev check-skills` if this canonical skill changes.
