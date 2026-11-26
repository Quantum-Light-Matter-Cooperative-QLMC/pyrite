# 0025 — Project identity after the Rust port

- **Status:** Accepted — 2026-11-24; revised 2026-11-26 for ADR-0024's new end state
- **Date:** 2026-11-24
- **Context:** [ADR-0024](0024-rust-core-behind-python-api.md); amends [ADR-0007](0007-project-identity.md)

## Context

[ADR-0007](0007-project-identity.md) fixed the visible identity as **PyRITE**,
expanded as "a Python toolkit for Radiation from Interactions and Transport of
Electrons". It assigned `pyrite` to the repository, the command and the Python
namespace, `pyrite-dev` to contributor tooling and `pyrite-mc` to the Python
distribution. The README and `CITATION.cff` use a second expansion,
"Python-based Radiative Interaction and Transport Engine", and `PYPI.md` calls
PyRITE "a Python toolkit".

Under [ADR-0024](0024-rust-core-behind-python-api.md) the engine moves to Rust
while Python stays the interface. Both expansions then describe the project
wrongly, but the Python names stay true. The name itself carries the Zenodo
DOIs, citations and PyPI history, and existing datasets depend on the persisted
identifiers that ADR-0007 kept.

## Decision

1. **Name.** The project stays **PyRITE**, as a name rather than an acronym;
   both expansions are retired. ADR-0007's tagline stays: **Coherent X-ray
   radiation and electron transport in crystals.**
2. **Unchanged:** the repository name; the `pyrite` command; the `pyrite`
   Python namespace; the `pyrite-mc` distribution, now shipped as platform
   wheels that contain the compiled core; `pyrite-dev`; the `PYRITE_*`
   environment variables; the application-state locations; the Zenodo concept
   DOIs.
3. **Persisted identifiers unchanged.** The `cxr.*` and `pyrite.*` schema,
   manifest, lock-file and wire identifiers stay exactly as ADR-0007 left them,
   and so does the legacy reader; `cxr_mc` pickles still need an earlier release
   to migrate, as ADR-0007 states.
4. **New names.** The Rust crates are named `pyrite-*`. They are internal and
   unpublished; names are checked for availability if they are ever published.
   The compiled extension is the private module `pyrite._native`.
5. **Citations.** Every release keeps its own version DOI, and releases before
   and after the port share the software concept DOI.

## Consequences

- Users of the API, the command, environment variables, workspaces and
  persisted data rename nothing.
- On acceptance, the README, `PYPI.md` and `CITATION.cff` drop the expansions.
  The citation title changes only for new version records; earlier version DOIs
  keep their titles.
- On acceptance, ADR-0007's status in the index becomes "Accepted; name
  expansion superseded by ADR-0025".
