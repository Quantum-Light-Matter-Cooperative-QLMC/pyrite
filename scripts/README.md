# Repository scripts

Thin standalone wrappers and maintenance utilities for a source checkout.
Reusable Python implementations invoked by `pyrite-dev` live in
`pyrite.devtools`; wrapper paths remain for documented direct invocations.

- `generate_cli_reference.py`, `generate_cli_deprecations.py`, `smoke.py`, and
  `package_smoke.py` delegate to importable `pyrite.devtools` owners.
- `freeze_cli_contract.py`, `refresh_external_cif.py`, and
  `export_docs_demo.py` (browser demo data and README preview) maintain
  checked-in repository artifacts. `release_bremslib_tables.py` builds the BremsLib-derived
  table release from a local BremsLib checkout and pins its index in the package.
- `docs_figures.py` regenerates the dependency-free documentation SVG
  schematics in `docs/_static/figures/`; `pyrite_logo.py` generates the
  physics-derived SVG/PNG wordmark.
- `release_elsepa_tables.py`, `release_sbethe_tables.py`,
  `release_bremslib_tables.py`, `release_epdl_table.py`,
  `release_brem_lattice_share_table.py` (the universal lattice-coherent
  bremsstrahlung share kernel, #1250) and `release_epdl_differential.sh` are
  maintainer-only hosted-table release builders (see `docs/repo-design/data-distribution-and-repository-size.md`).
- `release_table_bundles.py` stages the Zenodo table record (one zip and one
  `sha256sum` file per upstream code) and, after upload, pins the published
  record's URLs in `table-bundles.json` and the table indexes.
- `generate_compton_profiles.py` regenerates or checks the in-package
  per-EADL-subshell Compton-profile table
  (`src/pyrite/data/photon_cross_sections/compton_profile_j0.csv`) from
  xraylib's Biggs et al. profiles; needs the `oracle` dependency group.
- `pixi_lock_diff.py` wraps the maintained Pixi diff extensions and flags
  numerical, ABI and package-source changes for local and CI lock review.
- `__init__.py` makes the directory importable for wrapper tests.
- `hooks/sync-skills.sh` is the pre-commit hook that regenerates
  `.claude/skills` from `.agents/skills`.
- [`reliable_precision/`](reliable_precision/README.md) seals and runs paired
  reliable-precision confirmations, resumes interrupted campaigns, records
  per-unit memory, and replays archived decisions on CPU. Its
  [timing analysis](reliable_precision/timing.py) compares two interleaved
  arms through usable output, charging failed attempts the common cap.
- One-off benchmarks and evidence scripts belong in `checks/`, not here.

Prefer the canonical `pyrite-dev ...` commands listed in `AGENTS.md`.
In particular, use `pyrite-dev cli-reference --write|--check`,
`pyrite-dev cli-deprecations --write|--check`, and `pyrite-dev docs`; the
standalone generator files are compatibility wrappers, not documentation
workflow owners.
- `concurrent_case_probe.py` times independent transport or `run_case` jobs
  serially, on 1/2/4 threads or on a spawn process pool, with digest parity,
  PSS/USS, an optional stop/drain trial and HOPG, layered or channeling case
  families (#1423 audit, see `docs/repo-design/compute/concurrent-case-audit.md`);
  measurement only.
- `thread_fed_pipeline_probe.py` runs the unmodified `run_cases(engine="gpu")`
  pipeline with a fresh process pool, a warmed reused process pool or a
  disposable CPU-pinned thread pool feeding the one GPU scoring owner. It
  separates startup, CPU transport, handoff/IPC, driver wait, scoring and peak
  PSS, checks payload and spectrum digests by seed, and runs bounded-submission,
  cancellation and worker-failure trials (#1595, see
  `docs/repo-design/compute/concurrent-case-audit.md`); measurement only.
- `step_xde.cpp` is the optional STEP inspection converter. Build only on
  the conversion host with Open CASCADE 7.9 and nlohmann/json development
  headers. See [geometry inspection](../docs/reference/python-api/geometry.md).
