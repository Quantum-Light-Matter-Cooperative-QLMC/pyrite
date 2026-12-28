# Releasing and versioning

PyRITE versions are bumped only in a dedicated release PR, never per feature PR.
Per-PR bumps are rejected: they conflict across parallel worktrees. Between
releases, result provenance still identifies the exact code through `git_sha` /
`git_dirty` next to `versions.pyrite`.

## 0.x semantics

Before 1.0 the minor number carries the breaking-change signal.

- **Minor (`0.X.0`)**: a breaking API, CLI, schema, or checkpoint change; a
  deprecation removal; or any change to default-run numerical output.
- **Patch (`0.x.Y`)**: fixes, docs, performance, or internal work whose default
  output is unchanged.

The deprecation window is `SUPPORT_WINDOW_MINORS = 2` minor releases
(`pyrite.cli._deprecations`). It counts minors, so a release is what advances
scheduled removals.

## Physics identity

Physics identity is carried by the model markers, not by the release version.
A PR that changes default numerical output bumps the relevant `*_MODEL` marker
(for example `STOPPING_MODEL`, `CHARACTERISTIC_MODEL`, `BREMSSTRAHLUNG_MODEL`,
`CXR_ESCAPE_MODEL`, `COHERENT_POPULATION_MODEL`) or `tables-*-N` table tag
**in the same PR**. The release version only bundles markers; it never replaces
them.

## When to release

- Before kept campaign, paper, or collaborator-handoff runs.
- When deprecation removals are due.
- When a breaking change has landed and anything external installs the package
  (lab box, collaborators).
- Otherwise roughly every 2-4 weeks, if anything changed.

## The release PR

Title and commit: `chore(release): bump version to X.Y.Z`. Produce it with:

```bash
pyrite-dev release X.Y.Z --notes-file release-notes.md
```

The command:

1. Rejects a target that is not a strictly greater `X.Y.Z`.
2. Fails, before editing anything, while any scheduled deprecation removal
   (module shims, command/option spellings, implicit defaults, `Sweep.from_legacy`,
   the legacy xsgen table tier) targets a minor at or before `X.Y`. Do those
   removals first, with call sites, tests, and docs.
3. Bumps `pyproject.toml`, `src/pyrite/__init__.py` and the tutorial
   `pyrite-mc[...]==X.Y.Z` script pins in `docs/notebooks/*.py`, then refreshes
   `pixi.lock` (CI syncs with `--locked`).
4. Regenerates `docs/repo-design/cli/cli-reference.md` and
   `docs/repo-design/cli/cli-deprecations.md`.
5. Prints release notes from conventional commits since the last `v*` tag
   (without a tag, since the last `chore(release): bump version to` commit;
   override with `--base REV`). Breaking (`!` or `BREAKING CHANGE`) and
   physics-changing entries are listed in their own sections; physics-changing
   is detected from the physics scopes in `pyrite.devtools.release` or a
   `Physics-Changing` body line, so review that list by hand.

A release does not regenerate tutorial captures. Their recorded
`pyrite_version` is provenance only, and capture fingerprints ignore the
PyRITE pin version, so the bumped tree passes `verify` as is. Tutorials whose
numerics change are regenerated in the PR that changes them; see
[the documentation workflow](documentation.md).

`--check` validates and prints notes without editing files. Put the notes in
the PR description, then run `pyrite-dev verify`. After the PR merges,
tag `vX.Y.Z` on the merge commit and push the tag. Tagging and pushing need
explicit human authorization. Pushing the tag also authorizes the workflow's
automatic PyPI publication.

## Publishing

Pushing a `v*` tag runs `.github/workflows/release.yml`, which verifies the
built distributions before publishing the GitHub Release and then PyPI:

1. It refuses a tag that is not `v{__version__}` for the tagged commit, so a
   tag on an unbumped commit publishes nothing.
2. It builds the tagged commit's wheel and source distribution, checks them
   with Twine, audits the sdist, and installs each artifact in a separate
   clean virtual environment for a version/import/CLI smoke and `pip check`.
   It also checks that the pinned Linux and Windows Ferrite wheel set is available on PyPI before
   uploading the distributions as a workflow artifact.
3. It renders notes with `python -m pyrite.devtools.release vX.Y.Z` (also
   `pyrite-dev release-notes vX.Y.Z`): the same grouping as above, from the
   previous `v*` tag to the new one.
4. It creates the Release titled `PyRITE X.Y.Z` and marks it **Latest**.
5. Only after both build and release succeed, it downloads those distributions
   and publishes them to PyPI using Trusted Publishing in the `pypi` environment.

If PyPI publication fails after the GitHub Release exists, inspect the PyPI
project for files already published and fix the cause. Re-run the failed
publish job if no files were published, rather than creating another GitHub
Release or moving the tag. If publication was partial, coordinate recovery of
missing files with the maintainer; PyPI filenames cannot be reused.

Configure the `pyrite-mc` project's PyPI Trusted Publisher for this repository,
workflow filename `release.yml`, and environment `pypi`. When migrating from
the separate publish workflow, replace the `publish-pypi.yml` publisher with
`release.yml` before pushing the next release tag. Any required reviewers on
the GitHub `pypi` environment still gate publication; omit that requirement
if publication should proceed without manual approval.

### Ferrite wheel releases

`pyrite-mc[ferrite]` pins a separately versioned Ferrite release. The current
pin is `pyrite-ferrite==0.2.0`, with private module `_pyrite_ferrite` and native
ABI 1. A version pin controls installation. The runtime still checks the ABI
and the capabilities of each route so manually installed or packed wheels
receive the same compatibility checks.

1. In **Qualify and publish Ferrite wheels** (`ferrite-release.yml`), dispatch
   a dry run from the intended revision with `publish` cleared. The default
   `primary` channel builds `cp313-abi3` wheels for `manylinux_2_28_x86_64`
   and `win_amd64` and checks them with Twine. PRs exercise this channel. Linux builds check the manylinux
   shared-library policy in the tagged build environment. The wheels include
   the project license, notices for incorporated code, and the notices shipped
   by locked Cargo dependencies. For crates missing their workspace MIT text,
   verify the copies in `native/ferrite/notices/` against the root LICENSE at
   the revision in each crate's `.cargo_vcs_info.json`. Retain faer's separate
   algorithm notices. Check the dynamic imports in each build log for new
   runtime dependencies. Review the notices and the selected clean-install
   jobs before publication. Each job uses prebuilt dependencies, verifies the
   extra and isolated CLI, and checks Philox replay, the parallel CXR gather,
   and default parallel near/far CXR bin-mean dispatch and parity.
2. Confirm ownership of `pyrite-ferrite` and configure its PyPI Trusted Publisher
   for this repository, workflow `ferrite-release.yml`, and GitHub environment
   `pypi-ferrite`. For a first release, configure a
   [pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
3. Dispatch from `main` with `publish` selected. The publication job runs after
   all clean-install and selection checks for the channel succeed and uploads
   wheels only. Confirm both Linux and Windows files are active on PyPI
   before tagging PyRITE. The tagged workflow requires both, accepts the
   optional macOS wheel and rejects yanked or unexpected files.
4. When macOS runners are available, repeat the dry run and publication with
   channel `macos` for `macosx_11_0_arm64`. Verify that the Ferrite source,
   lockfile and build inputs match the primary release before adding to the
   same version. This channel tests both Python versions on Apple silicon
   and requires the primary files on PyPI before uploading only the Mac wheel.
   Each channel has its own queue.
5. If Ferrite publication is partial, compare the published filenames and SHA-256
   digests to the qualified artifacts. Correct the failure and rerun the failed
   publish job from the original workflow run. It checks the published digests
   against its staged wheels and uploads the missing files. Resume the PyRITE
   workflow once both primary files are visible. If a published wheel needs replacement,
   cut a new Ferrite version and update the extra pin in the next PyRITE release.

The first rollout keeps Ferrite opt-in. Platform dependency markers describe
OS, machine, and Python version. They cannot express the Linux libc or the
interpreter's wheel tags, so a marker-selected mandatory dependency could make
a plain install fail before PyRITE starts. A platform wheel with a mandatory Ferrite
dependency has a similar failure mode on a partial mirror.

The clean-install jobs also stage a candidate for automatic installation.
Each CPython 3.13 or 3.14 platform wheel contains Ferrite under
`pyrite._pyrite_ferrite`, with its notices and software bill of materials.
The exact interpreter and ABI tags limit selection to the tested builds.
The universal wheel remains available for other targets. The private copy takes
precedence over a separately installed extra and has distinct paths so removing
either distribution leaves the other intact. Check `pyrite doctor` for the
`(bundled)` version and replay results in each job. Download the
`ferrite-smoke-*` workflow artifacts to inspect the four primary candidates or two macOS
candidates alongside the universal wheel. **Check combined PyRITE wheel
selection** logs their SHA-256 digests and checks offline pip selection.
Targets outside the selected channel must resolve to the universal wheel. Confirm that free-threaded builds, musl, older glibc, Windows arm64
and Intel macOS select the universal wheel. These foreign-target checks
skip dependencies and do not execute the wheels. Review the matrix and
upgrade results before enabling platform uploads in the PyRITE release workflow.

### Test the conda-forge recipes locally

The {source}`packaging/conda-forge/recipes/pyrite-mc/recipe.yaml` and
{source}`packaging/conda-forge/recipes/pyrite-ferrite/recipe.yaml` recipes
are local candidates. Tagging a release does not publish them. Before
submission, confirm with UCLA that the software and bundled data can be
distributed publicly through conda-forge and its mirrors. Review the
[conda-forge license requirement](https://conda-forge.org/docs/maintainer/guidelines/#generalities)
and [Anaconda.org terms, sections 4–5](https://www.anaconda.com/legal/terms/anaconda-org).
The {source}`LICENSE.txt` grant limits free redistribution to other academic
or nonprofit researchers for educational or academic research.

For each release, compare the recipe with the published sdist's `PKG-INFO`,
`pyproject.toml` and license files. Update the source version and SHA-256 together.
The `pyrite-mc` package owns the Python files and both entry points. It
already depends on Pint, so the empty `units` extra needs no metapackage.
For 0.42.0, each `pyrite-mc-<extra>` metapackage pulls in the matching build
and the dependencies for `dask`, `optimization`, `external-db`, `plots`, `apps`,
`ferrite`, `intel` or `nvidia`. The `apps` output includes `plots`.

Check accelerator dependencies against the corresponding Pixi runtime.
The NVIDIA output uses a single CUDA 13 stack. Check the installed cuFINUFFT
version in both conda and Python. The [2.5.1 source tag](https://github.com/flatironinstitute/finufft/blob/v2.5.1/python/cufinufft/cufinufft/__init__.py)
reports 2.5.0 to Python. Ordinary `pip check` skips optional requirements.
AMD requires a HIP build of CuPy for the target GPU and has no output here.

Ferrite has its own version. Verify that the tag used by its recipe contains
the same `native/ferrite/` tree as the published wheels' source revision.
Keep the locked Cargo notices and ABI checks when updating it.

On Linux x86-64, build and test the candidates in a local channel from the
repository root. The variant arguments supply the compiler and minimum
Python settings normally provided by conda-forge. The prerequisite recipes
use Python 3.11 as their minimum. Both PyRITE recipes require 3.13 or newer.

```bash
pixi exec -c conda-forge rattler-build build --no-config -c conda-forge \
  --recipe-dir packaging/conda-forge --output-dir scratch/conda/channel \
  --variant c_compiler=gcc --variant c_compiler_version=15 \
  --variant c_stdlib=sysroot --variant c_stdlib_version=2.17 \
  --variant rust_compiler=rust --variant python_min=3.11
```

This includes three temporary recipes under `prerequisites/`. The local
`pyshortcuts` rebuild restores its Python version metadata for `xraydb`.
Send that fix to the [existing feedstock](https://github.com/conda-forge/pyshortcuts-feedstock).
For 0.42.0, the `apps` output targets Python 3.13 and 3.14. Its
`marimo[recommended]` bundle needs `marimo-lens`, which in turn needs
`agent-plugins`. Remove local prerequisites as channel packages become
available or the released requirements change.

Check an installed candidate outside the development environment. For
example, verify that the optional native extension loads with the base.

```bash
pixi exec -c "file://$PWD/scratch/conda/channel" -c conda-forge \
  --spec "python=3.13" --spec pyrite-mc-ferrite pyrite doctor
```

Submit missing dependencies first, including `pyrite-ferrite` before
`pyrite-mc-ferrite`. The temporary recipes need their own maintainers if
submitted as new feedstocks. Retest each candidate in a fresh output
directory with only conda-forge as the upstream channel.

For each [staged-recipes pull request](https://github.com/conda-forge/staged-recipes/blob/main/.github/pull_request_template.md),
include the redistribution permission and have each listed maintainer
comment to confirm their willingness to maintain that feedstock. Keep the
installation guide on published packages until channel installs pass.

### Zenodo authorship

The Zenodo GitHub integration archives repository releases under concept
DOI `10.5281/zenodo.23487182`. The history includes older table and mirror
releases. New tables have a [separate archive](#zenodo-archive-separation).
For publications, [cite the exact software version](../project-readme.md#citing-pyrite).

Future archive creators come from the committed `.zenodo.json`, never from
GitHub's contributor list: agent commits carry `Co-Authored-By: Claude …`
trailers, which GitHub counts as contributors, and Zenodo would otherwise
credit them as authors. Only humans are listed. Add a new human author to
`.zenodo.json` and `CITATION.cff` in a normal PR, preserving author order and
affiliations; never add an AI agent or `[bot]` account. `CITATION.cff` enables
GitHub's citation interface. When both files exist,
[Zenodo uses only `.zenodo.json`](https://help.zenodo.org/docs/github/describe-software/).
The licence is `other-nc`, Zenodo's nearest vocabulary entry for the UCLA
Academic Software License in `LICENSE.txt`, which the archived source carries.

The committed `description` supplies a general software abstract instead of
the GitHub release changelog. Maintain it alongside README capabilities;
release-specific changes stay in GitHub release notes. The title, English
language, keywords and related identifiers support discovery. Documentation is
linked with `isDocumentedBy`; the runtime tables concept DOI
`10.5281/zenodo.23220627` is linked with `requires` as a dataset. Keep these
links stable, and let ingestion derive each release's version, date and DOI
rather than freezing them in `.zenodo.json`.

For multiple affiliations, use `affiliations: [{"name": "…"}, …]` on a creator,
with one full institution/department/address per entry. Sergio has four entries,
matching the four semicolon-separated texts in `CITATION.cff`. Do not also set
the singular `affiliation`: current ingestion converts that value to one entry
and overwrites the plural list. A singular string remains valid for one
affiliation; an array under the singular key is invalid, and semicolons inside
a string do not create separate affiliations. This plural form is supported by
the current [GitHub metadata loader](https://github.com/zenodo/zenodo-rdm/blob/c0ad6c384218530072e39c0e0901c9fd37ce6659/site/zenodo_rdm/github/release.py#L22-L41)
and [creator deserializer](https://github.com/zenodo/zenodo-rdm/blob/c0ad6c384218530072e39c0e0901c9fd37ce6659/site/zenodo_rdm/legacy/deserializers/metadata.py#L80-L109),
although the older documented legacy schema shows only a singular string.
The upstream creator deserializer was checked locally against all five creators;
confirm the published result after ingestion as well.

After each software release:

1. Open the exact version's Zenodo record. Check the abstract, keywords,
   documentation link, runtime-tables **Requires** link, version and creator
   order/ORCIDs. Confirm Sergio occurs once with four separate affiliations.
2. If a correction is needed, choose **Edit**. Update the description from
   `.zenodo.json` and edit Sergio's creator entry. The
   [creator form](https://help.zenodo.org/docs/deposit/describe-records/creators/)
   accepts multiple affiliations: add each of the four full texts separately,
   using text entries where institution suggestions lose department/address
   details. Remove any combined affiliation, save the creator, then **Publish**.
   This [metadata correction preserves the DOI](https://help.zenodo.org/docs/deposit/manage-records/).
3. Check the record's citation/metadata exports and a fresh Zotero import for
   the general abstract. Inspect structured affiliations on the record even
   if the chosen citation format omits them.

Repository metadata changes affect future archives; they do not update already
published records. Apply the same correction procedure to affected versions,
including the reported v0.36.1 abstract. Existing Zotero items may retain the
old abstract: refresh their metadata or compare a fresh import before replacing
any locally edited fields.

(zenodo-archive-separation)=

#### Separating software and dataset archives

`--latest=false` does **not** exclude a release from Zenodo or change its
version family: the account's GitHub integration archives every GitHub
release of this repository into the software family. Software and tables are
therefore separated by where they are published, not by integration
settings:

- **Software** stays on automatic ingestion: each `vX.Y.Z` release becomes a
  version of the software family, with creators from `.zenodo.json`.
- **Tables** publish only as versions of the separate Zenodo dataset family,
  concept DOI `10.5281/zenodo.23220627`, deposited by a maintainer (see
  {ref}`the table record <zenodo-table-record>`). No new `tables-*` or
  `mirror-*` GitHub release is created, so no table can advance software
  latest. The dataset record credits upstream deposits as `isDerivedFrom`
  relations and keeps their licences and modification statements in the
  bundled notices.

Earlier `tables-*` and `mirror-*` releases (through `tables-bremslib-4`)
were ingested into the software family. Keep those records as published.
Do not delete them or relabel them as software. Preserve their download
URLs because older indexes pin them. Moving records to another family
requires Zenodo support.

Existing data and table releases (`tables-*`, `mirror-*`) share the
repository's Releases page and were created with `--latest=false`, so the
Latest badge points at the newest code release; if one shows Latest, mark the
newest `vX.Y.Z` release Latest (`gh release edit vX.Y.Z --latest`).

`git clone` checks out `main`, not the latest release. To use a released
version, check out its tag (`git checkout vX.Y.Z`) or pin it when installing
(`pip install "git+https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite@vX.Y.Z"`).

## Majors

There is no major policy at 0.x. 1.0 is ready when:

- there is a public API surface the project commits to;
- the deprecation process has been exercised across at least two removal cycles;
- result and checkpoint schemas are versioned, and results carry SHA provenance.

After 1.0, a major is any breaking change to the public API.
