# Development environment and focused verification

The repository has one pixi workspace and one publishable distribution. The root project owns the `pyrite-mc` distribution, `src/pyrite/`, packaged data, `pyrite`, `pyrite-dev`, and the test suite. Contributor tools are dependency groups in the root `pyproject.toml`; there is no workspace split or separate test-tools package. pixi manages development, CI and lab environments only (#1462). Users install the published package with pip or any other installer, and the package metadata is unchanged.

## Install from source

For installed-package use, follow [Getting started](../guides/getting-started.md).
Contributor setup requires Git and [pixi](https://pixi.sh):

```bash
git clone https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite.git
cd pyrite
pixi install --locked
pixi run pyrite-dev --help
```

`pixi run` uses the `default` environment: Python 3.13, every dependency group,
the `dask`, `optimization` and `openpmd` extras and the interactive apps. Run commands
through `pixi run`, or open an activated shell with `pixi shell`.

## Pixi tasks

The manifest owns the common workflow entry points and their dependencies.
`pyrite-dev` remains the implementation of repository-aware operations and
can still be invoked directly inside an activated environment. Discover
available tasks with `pixi task list -e default` or `pixi task list -e nvidia`.

```bash
pixi run --locked lint
pixi run --locked fmt
pixi run --locked verify-quick
pixi run --locked verify
pixi run --locked test tests/remote/test_environment_pack.py
pixi run --locked -e nvidia test-suite transport --slow
pixi run --locked -e docs docs
pixi run --locked -e runtime-cpu fetch-tables
pixi run --locked -e runtime-cpu quickstart
```

`verify` runs the same ordered, non-mutating gates as `pyrite-dev verify`;
`verify-quick` omits only the documentation build. Neither runs pytest.
The separate CI skill-mirror and repository-map checks are available as
`check-skills` and `repo-map-check`. Generation and formatting tasks are
explicit writes (`fmt`, `cli-reference-write`, `validation-ledger-write`,
`repo-map-write`, `sync-skills`); they are not verification dependencies.

### Lockfile review

Review the working `pixi.lock` against a Git revision without resolving or
installing a different project environment:

```bash
pixi run --locked lock-diff
pixi run --locked lock-diff --base HEAD~1
```

The default base is `origin/main`; fetch it first when needed. The wrapper
uses the maintained [pixi-diff](https://github.com/pavelzw/pixi-diff) and
[pixi-diff-to-markdown](https://github.com/pavelzw/pixi-diff-to-markdown)
extensions through isolated `pixi exec` environments. Their first invocation
may download the tools; they are not dependencies of the project environments.
Use `--locked` to prevent Pixi itself updating the project lock before the
report. When the manifest is intentionally out of sync with the lock, run
`python3 scripts/pixi_lock_diff.py --base <rev>` with Pixi on PATH instead.

The renderer distinguishes additions/removals, version and build changes and
conda/PyPI package type, with separate environment/platform sections. The
wrapper lists affected rows, flags numerical/ABI-sensitive packages and shows
source changes, including channel transitions and ownership switches when
reported by the upstream diff. It does not interpret lockfile YAML or infer a
PyPI index from a wheel download URL. The `Pixi lock review` workflow runs only
for PRs touching `pixi.lock`, compares the PR head with its merge base, and
publishes a read-only job summary and full Markdown artifact (including forks).
If upstream tooling cannot read a new lock schema, the report fails rather than
silently reporting an empty diff.

### Scheduled dependency refreshes

The `Pixi dependency updates` workflow runs monthly and can be dispatched for
one group or all six: developer tooling, docs/notebooks, pure-Python runtime,
scientific/numerical, GPU/accelerator, and Python interpreter. Each group has a
stable automation branch and at most one open PR, refreshed from `main` by
later dispatches; no automatic merge is configured. The group targets are
explicit review policy in the workflow, not an alternate lockfile. Revisit
those targets when adding new direct dependencies.

We use Pixi's [update workflow recipe](https://pixi.prefix.dev/latest/integration/ci/updates_github_actions/)
rather than Renovate for this first pass: `pixi update` keeps manifest bounds
and solves the actual workspace, including named CUDA platforms, the SVML
channel and shared solve groups. Renovate's Pixi and PEP 621 managers can also
maintain the lock and change manifest bounds, but self-hosted Renovate must
explicitly allow Pixi's unsafe execution path. Updating within bounds is a
smaller review surface. Constraint changes and new interpreter minor versions
are deliberate separate PRs. PEP 621 dependencies and dependency groups still
participate in the Pixi solve; no manifest is generated from the group lists.

Maintainers must configure the Actions secret `PYRITE_DEPENDENCY_TOKEN` with
repository-scoped Contents and Pull requests write access (a fine-grained PAT
from a dedicated automation account, or adapt the workflow to mint a GitHub
App installation token). Do not substitute the default `GITHUB_TOKEN`: the
external credential is needed for ordinary PR CI to run. The workflow checks
out `main`, uses read-only default permissions, and supplies the write token
only to the PR step and its presence check. Dispatch one group first, review
its lock report and confirm CI started; repeat to check the same PR updates.
Do not bypass branch protection or enable auto-merge.

All updates may induce transitive changes across review groups. Apply the
strictest applicable review, not merely the nominal group: inspect versions,
builds, channels and conda/PyPI ownership; run relevant CPU tests and compare
representative transport and radiation outputs and throughput before merging
scientific updates. Check identity pins, deterministic RNG and interpolation
results as appropriate. GPU/ABI updates require smoke and parity checks on
affected NVIDIA, AMD, Intel and SVML lab targets; CI is not a substitute for
those measurements. For interpreter changes also run the package smoke and
supported-version CI. If a dependency update changes default numerical output,
bump the relevant `*_MODEL` marker or `tables-*-N` tag as appropriate and
regenerate affected identity pins; a lock-only PR does not get an automatic
identity bump. If evidence is incomplete, hold the update or narrow the group.
The automated PR includes its required manual checks and the diff, with the
full report available as an artifact for oversized reports.

### Optional direnv setup

From the checkout root, copy the template with
`cp docs/development/examples/envrc .envrc`. Edit the local `.envrc` for your
workspace before allowing it with direnv.

### Optional editor setup

VS Code uses the Pixi `default` interpreter prefix. Its debug launch task
installs that environment with `pixi install --locked -e default`; select the
Pixi interpreter manually if VS Code cached an older interpreter selection.
Do not enable lint auto-fixes or import organization on save for Marimo
sources (see the Ruff workflow below). Vendored upstream agent examples that
use another environment manager are overridden by `AGENTS.md`.

### Ruff workflow

The repository's lint and formatting policy lives in `[tool.ruff]` in `pyproject.toml`, with an
explicit Python 3.13 target (see [Ruff policy](#ruff-policy)). Use the
Pixi-locked executable for custom commands or the convenience tasks:

```bash
pixi run --locked lint-diff src/pyrite/remote
pixi run --locked lint-fix src/pyrite/remote
pixi run --locked lint-stats
pixi run --locked lint-watch
pixi run --locked sort-imports src/pyrite/remote
pixi run --locked ruff format src/pyrite/remote
pixi run --locked fix
```

`fix` is intentionally repository-wide: apply safe fixes, format, then check
remaining violations. Use it only when a full-tree edit is wanted. The other
new lint tasks accept paths (no path means the workspace root). `lint-diff`
shows available fixes, not all diagnostics; `lint` still checks all enabled
rules. Verification is unchanged and non-mutating with respect to source.

Marimo sources in `src/pyrite/apps/`, `docs/notebooks/`, `docs/examples/`, and
`docs/demo/` inherit the root rules but disable every automatic lint fix.
Cell returns and final expressions encode the reactive dependency graph;
Ruff's safe-fix classification does not understand that contract. These
conservative directory-level protections also cover ordinary helper modules
and captures there. Diagnostics and whitespace formatting remain enabled.
Do not pass an overriding `--config`, `--fixable`, or `--unfixable` to force
fixes in these directories, and disable fix-on-save/import organization for
Marimo in editors that override project settings. Add new Marimo notebooks in
one of these directories and run `marimo check` after reviewing edits.

#### Ruff policy

Ruff is more aggressive as a diagnostic tool than as a code transformer
(#1517). Beyond `E`, `F`, `I`, `UP` and `B`, the policy enables `RUF`, `NPY`,
`SIM`, `PERF`, `FURB`, `C4`, `PLE`, `LOG`, `G`, `SLOT` and `PT`, plus the
single rules `RET501`–`RET503`, `TC004` and `TC005`. Every ignored rule has an
inline reason in `[tool.ruff]` in `pyproject.toml`. The ones that matter most:

- **Rewrites that change meaning.** `RUF005` turns `array + [x]` (NumPy
  broadcasting) into list concatenation. `SIM118` assumes `.keys()` belongs
  to a dict; it broke `pyrite.console.config.keys()`. `C416` turned a pandas
  `groupby` comprehension into `dict(groupby)`. `FURB136`, `SIM109` and
  `SIM102` reshape comparisons and branches inside Numba/CUDA kernels.
  `FURB110` rewrites `x if x else y` to `x or y`, which `cupyx.jit`
  translates to a boolean `logical_or`. The `C416` rule stays on: its one
  unsafe site carries a `noqa` with the reason.
- **Numerical boundaries and style.** `RUF046` (explicit `int()` at backend
  boundaries), `RUF007` (`pairwise` is unsupported in Numba), `SIM108`,
  `SIM114`, `SIM300` (misreads `lo <= E` on physics symbols), `C408`,
  `PERF401`/`PERF403` (performance claims need measurement) and the pytest
  style rules `PT006`, `PT007`, `PT018`, `PT019`.
- **Not enabled.** `TID` (relative imports are the convention), `ARG`
  (callback and kernel signatures are contracts), the rest of `TC` (moves
  runtime and annotation imports) and `RET` beyond the None-return rules.

`extend-unfixable` keeps `RUF009`, `RUF012`, `RUF033`, `RUF100`, `SIM105`,
`SIM401`, `PERF102` and `FURB192` diagnostic-only. In particular, the `RUF100`
fixer deletes the whole comment, including the `isort: skip` markers that hold
the runner's circular-import order. Remove stale codes by hand. `lint.external`
keeps reviewed `noqa` codes from families that are not enabled (`S1`–`S7`,
`BLE`, `PLC`, `SLF`, `PLR`, `C901`, `D1`–`D4`). Entries match by prefix, so a
bare `S` or `D` would also hide stale `SIM`, `SLOT` or `DTZ` codes.
`allowed-confusables` admits scientific notation and typography (`–`, `×`,
`−`, Greek letters, `ℓ`, primes, curly quotes). Every other confusable still
fails.

`E402` applies everywhere except the runner facade, whose interleaved
imports are read back by its submodules, and `.ipynb` captures. Ruff itself
allows an import that follows only direct `os.environ`, `sys.path`,
`matplotlib.use` or `pytest.importorskip` statements; these need no `noqa`.
Add one to a deliberate late import that follows anything else, such as an
assignment or a conditional `pytest.skip`; move accidental ones to the top.

Marimo sources and `.ipynb` captures skip `RUF100`. Their `noqa` comments
travel between source and capture, which are analysed with different cell
semantics. Marimo sources also skip `SIM117`, because editing them requires a
capture regeneration, and `RUF059`, because a leading underscore makes a
Marimo name cell-private. Tests keep nested `pytest.raises`/`warns` blocks
(`SIM117`). Inside a `raises` or `warns` block, keep exactly the statement
expected to raise: setup inside the block can satisfy the expectation by
accident (`PT012`). Give `pytest.warns` a `match` (`PT030`). Write `match=`
patterns as raw strings and escape literal dots and brackets (`RUF043`).
A broad `pytest.raises(ValueError)` needs a `match` naming the expected
refusal (`PT011`); parametrized cases carry their own message.

The CLI overrides configuration. `--select` re-enables ignored rules, and
`--fixable`/`--extend-fixable` bypass both `extend-unfixable` and the Marimo
directories' `unfixable = ["ALL"]`. `--unsafe-fixes` alone does not; it permits
unsafe fixes for rules that are already fixable. A one-off audit fix must name
exact codes, exclude Marimo paths, and be reviewed and tested before
committing. Audits of rule families outside the policy stay report-only, e.g.
`pixi run --locked ruff check --extend-select ARG --statistics src/pyrite`.

Task definitions are scoped to their dependency features. For example,
`test` and `test-suite` require the test feature, while `lint` and `verify`
require lint; lean runtimes expose simulation tasks but not developer gates.
The `test-cpu` task explicitly selects CPU; `test` and `test-suite` preserve
normal backend selection and forward arguments to `pyrite-dev`. The
experimental `py315` environment has no default feature; use the direct
`pyrite tables fetch` and `pyrite run quickstart` commands there. No task
caching is enabled: scientific execution, checks, and generation must not
silently skip work due to an incomplete input fingerprint.

For focused development, the following environments omit unrelated contributor
features while sharing the corresponding interpreter solve group:

| Environment | Scope | Example |
|---|---|---|
| `quality` | Python 3.14; lint, docs and runtime imports for type checking, including apps and oracles; no test, notebook-conversion or browser group | `pixi run --locked -e quality verify` |
| `test-physics` | Python 3.13; tests, oracles, Dask and optimization; no app, docs or lint tooling | `pixi run --locked -e test-physics test-cpu tests/montecarlo/transport/` |
| `packaging` | Python 3.13; test/build tooling, no optional app stack in the outer environment | `pixi run --locked -e packaging package-smoke` |

These are opt-in. The full contributor environments remain the reference
for CI and whole-suite coverage, since some tests require app/plot, notebook,
Sphinx or static-analysis dependencies. The package smoke installs the wheel
and editable project in fresh pip venvs, including app extras in those venvs.
Run `pixi lock` after dependency edits, check the lock, and commit it.

Test ownership now lives in `pyrite.devtools.test_suites`; worker sizing and
BLAS thread caps live in `pyrite.devtools.test_resources`. `dev_cli` retains
its command dispatch and compatibility imports. CI generates its matrices from
`src/pyrite/devtools/suite_inventory.py` before installing Pixi environments.
It runs primary domains in `default` (Python 3.13) on ordinary PRs and main
pushes, plus the existing conditional quantum job. The weekly schedule,
manual dispatches and dependency/build-input changes expand the primary matrix
to both supported CPU interpreters. An unavailable diff also expands it.
The JIT-disabled matrix groups small modules by suite to share setup and
separates long-running reference tests. New unassigned primary suites
join the data shard. The local composite actions under
`.github/actions/` own locked setup, compatibility probes and pinned-data
cache provisioning.

The separate Ferrite workflow builds the native wheel and runs parity checks
on Linux x86-64 for pull requests and pushes to `main`. To add macOS arm64,
select **macos** under **Run workflow** or run
`gh workflow run ferrite.yml --ref BRANCH -f macos=true`. Add
`-f qualify_cxr=true` to measure the full Cu case on each selected runner.
The [release workflow](releasing.md) selects wheel platforms separately.

### Interpreter compatibility

`python-compat` and `kernel-smoke` overlap the primary domains. Their exact
function selectors live in `COMPATIBILITY_ANCHORS` and `KERNEL_FAMILIES` in
`pyrite.devtools.test_suites`. Collection marks the existing test functions
(including all their parametrizations). No primary test is removed. Add a
bounded anchor whenever a new materially different numerical/runtime route
is introduced; do not copy implementations or loosen physics tolerances.
CI requires each selected anchor to collect and pass, including the opt-in
slow anchors; a skip or xfail is a failure in the required sample. Local
ordinary domain tests retain the normal skip policy. The supported 3.14
lane samples on normal changes, and runs installation smoke even when the
full matrix covers the domains. The 3.15 lane remains nonblocking and runs
on every PR; it retains the packaging and identity-pin probes. CPU passing
is not accelerator, free-threaded or independent-oracle qualification.

Evidence motivating the sample:

- #1421: Python 3.15 native dependency and optional-extra support varies;
  import the compiled stack, record the GIL state, and smoke the built package.
- #1547: global lazy imports broke Gemmi material listing; preserve actual
  CLI first-use and native lazy import tests. PEP 810 anchors are 3.15-only.
- #910 / #1459: Numba cache stamps differ across compiler releases; exercise
  real cross-process cache hits/invalidation, not merely imports.
- Python 3.14 changes the POSIX multiprocessing default to `forkserver` and
  replaces the Zstandard backport. Exercise actual process workers, pickle,
  HDF5, and compressed legacy checkpoints on each interpreter.
- The locked scientific dependency stacks may differ; run representative
  transport, radiation, channeling, RNG and prepared-cache numerical tests.

This is a source/issue-based compatibility audit, not a complete historical
CI failure census. Inspect new interpreter-only failures and add the smallest
reproducing regression to the inventory before narrowing any further. Compare
JUnit durations and total runner minutes before setting a runtime budget.

## Workspace diagnostics

Run `pixi run --locked doctor` for manifest policy checks. To diagnose a lock
that prevents activation, run the standalone stdlib tool using an available
system Python, without relying on an active Pixi environment:

```bash
python3 src/pyrite/devtools/workspace_doctor.py --lock
```

Python older than 3.11 has no TOML parser: the lock probe still runs, and the
manifest policy checks are reported as skipped.

The lock probe invokes Pixi with `--locked --no-install` and identifies
cross-platform Conda/PyPI ownership errors. Do not bypass them with `--frozen`.
Declare shared dependencies in the base feature only when all runtimes need
them (e.g. `packaging`); declare narrower dependencies in their owning feature
(e.g. `matplotlib-base` in `oracle`, `docs`, and `notebooks`). Keep solve groups
and compare their locked builds. The static doctor checks these known policy
rules; Pixi remains the authority for arbitrary transitive dependency conflicts.

## Pixi workspace

`[tool.pixi]` in `pyproject.toml` defines the environments; `pixi.lock`
pins every one of them, for every platform it supports. CI and lab jobs
install with `--locked`, so a manifest edit without `pixi lock` fails fast.

| Environment | Platforms | Contents |
|---|---|---|
| `default` | linux-64, linux-aarch64, osx-arm64, win-64 | Python 3.13 with groups `test`, `lint`, `docs`, `notebooks`, `oracle`, `browser` and extras `dask`, `optimization`, `openpmd` |
| `py314` | linux-64, linux-aarch64, osx-arm64, win-64 | `default` on Python 3.14 (CI's second interpreter) |
| `py314t` | linux-64 (CUDA 13 driver) | Experimental free-threaded CPython 3.14 with TBB and CuPy 14 for the scoring lane trial in `checks/free_threaded_lanes.py`. Uses the default spreader. The pinned cuFINUFFT build has no compatible ABI. |
| `py315` | linux-64 | Nonblocking Python 3.15 probe: every `default` group except `oracle` |
| `docs` | linux-64, linux-aarch64, osx-arm64, win-64 | Python 3.13 with the `docs` group only (documentation workflow, release notes) |
| `nvidia` | linux-64 (CUDA 13 driver) | conda-forge `cupy`, `cufinufft` and `cuda-version 13.*`; `test`, `docs`, `notebooks`, `dask`, `optimization` |
| `amd` | linux-64 | PyPI `amd` extra: CuPy sdist built on the node against the host's ROCm for its GPU (`CUPY_INSTALL_USE_HIP=1`, `HCC_AMDGPU_TARGET` from `rocminfo`); same groups as `nvidia` without `docs` |
| `intel` | linux-64 | PyPI `intel` extra (`dpnp`, `dpctl`); same groups as `amd` |
| `svml` | linux-64 | Intel SVML Numba from Anaconda `pkgs/main`; `test` only. Separate terms: [`LICENSE-SVML.md`](../development/licenses/LICENSE-SVML.md) |
| `viz` | linux-64 | One-off research viewers and digitizers (conda-forge `vtk-base`, `pyvista`, `pymupdf`, `scikit-image`) |
| `memray` | linux-64 | Python 3.13, CPU tests and native host allocation profiling |
| `scalene` | linux-64 | Python 3.13, CPU tests and [line-level CPU and copy profiling](../guides/performance-profile-analysis.md#locate-python-work-native-calls-and-copies) |
| `inference` | linux-64 | Python 3.13, CPU tests and the optional PyMC detector-count example |
| `runtime-cpu` | linux-64, linux-aarch64, osx-arm64, win-64 | Core, Dask, optimization; shares the `py313` solve |
| `runtime-nvidia` | linux-64 (CUDA 13 driver) | Core, Dask, optimization, conda-forge CUDA stack; shares the `nvidia` solve |
| `runtime-amd` | linux-64 | Core, Dask, optimization, ROCm CuPy source build; shares the `amd` solve |
| `runtime-amd-gfx1151` | linux-64 | Locked ROCm SDK and production dependencies for gfx1151, with CuPy-HIP injected when packed |
| `rocm-wheel-gfx1151` | linux-64 | ROCm 7.14.1 wheel SDK and CuPy-HIP wheel build tools for gfx1151 |
| `rocm-profiler` | linux-64 | ROCm Compute Profiler 3.7.0 from AMD's ROCm 7.14.1 wheel, with its own Python 3.12 and NumPy 1.26.4 solve |
| `runtime-intel` | linux-64 | Core, Dask, optimization, Intel SYCL; shares the `intel` solve |

The `test` group includes Hypothesis for generated numerical cases. The
`oracle` group includes QuTiP for finite quantum systems, SymPy for exact
derivations and Trimesh for mesh comparisons. Use `default`, `py314` or
`test-physics` to exercise all three references.

Production environments include the [terminal editor](../guides/configuration-terminal.md).
They omit test, lint, documentation, notebook, browser and
oracle groups and the `apps`, `plots` and `openpmd` extras. The optional
BeamPhysics reader pulls in Matplotlib, so only `default` and `py314`
include it for integration tests. A shared solve-group keeps common
packages pinned to the same builds as the corresponding developer environment.
For tests, plotting, tutorials, and validation, continue using the existing
developer environments. Select a runtime explicitly on named remote targets
(e.g. `--environment runtime-nvidia`); omitted fields still select the vendor's
original environment. Submit pack-mode jobs from the contributor environment,
not from the lean environment; only the destination needs the runtime.

Design decisions (#1462):

- **Channels.** conda-forge for every environment. Anaconda `pkgs/main` is
  used only by `svml`, at a higher priority, because only that channel ships
  the SVML-patched `llvmlite`. Its terms and Intel's EULA for
  `intel-cmplr-lib-rt` are stricter than the project licence, so the `svml`
  build carries its own notice. CI builds and tests it but publishes nothing
  built from it.
- **conda versus PyPI.** conda-forge supplies the interpreter and every
  compiled scientific package, so one environment shares one BLAS, HDF5 and
  LLVM: `numpy`, `scipy`, `numba`/`llvmlite`, `h5py`/`hdf5`, `pandas`,
  `polars`, `psutil` and `gemmi` everywhere; `matplotlib-base` with `docs`
  and `notebooks`; the `pandoc` binary nbconvert shells out to with
  `notebooks`; `geckodriver` with `browser`; VTK/PyVista with `viz`. It also
  supplies the native GPU stacks: the CUDA 13 CuPy and cuFINUFFT pair in
  `nvidia` (replacing the PyPI extra's CUDA 12 runtime wheels) and the SVML
  Numba in `svml`. The project and pure-Python dependencies install from
  PyPI. The move kept the versions `uv.lock` pinned (numpy 2.5.5, scipy
  1.18.1, numba 0.68.1); identity pins and physics baselines are unchanged.
  `xraylib` stays on PyPI: the conda-forge build carries no PyPI identity,
  so pixi would install it twice. `nvidia` never includes the PyPI `nvidia`
  extra, which would install CuPy twice.
- **ROCm.** ROCm itself is host-provided, like the GPU driver, and is not in
  `pixi.lock`. conda-forge ships HIP, comgr, device libraries and rocFFT but
  not rocBLAS, rocRAND, rocSPARSE, rocSOLVER, rocPRIM, hipCUB or rocThrust,
  which CuPy's HIP build needs; CuPy's prebuilt ROCm wheels do not target
  every GPU (on qlmc-ace's Radeon 8060S, gfx1151, the `cupy-rocm-7-0` wheel
  segfaulted). The `amd` feature's activation sets `CUPY_INSTALL_USE_HIP=1`
  and sources `rocm_build_env.sh`, which locates the ROCm root, picks the
  HIP compiler when the node has no host C++, and detects the GPU
  architecture. Pixi applies activation to PyPI source builds, so a plain
  `pixi install --locked -e amd` or `-e runtime-amd` builds CuPy for that
  GPU. On qlmc-ace (Ubuntu 26.04 ROCm 7.1 under `/usr`, gfx1151) the first
  build takes about 5 minutes; uv caches the built wheel for every later
  install.
- **ROCm provisioning.** uv keys a built wheel on its sdist, never on
  ROCm, GPU architecture or compiler, so a toolchain upgrade would reuse a
  stale CuPy. Remote AMD jobs and `checks/rocm/env.sh` therefore install
  through `pyrite_rocm_provision` (`src/pyrite/remote/rocm_provision.sh`):
  it fails before building when HIP headers, `hipcc`, a C++ compiler or
  the GPU architecture is missing; stamps a toolchain fingerprint beside
  pixi's uv cache and discards cached CuPy builds when it changes; runs
  `pixi install --locked` under a per-cache `flock`; and checks
  `cupy.cuda.runtime.is_hip` plus a small kernel smoke test once per
  environment and fingerprint. Run it by hand with
  `. src/pyrite/remote/rocm_provision.sh && pyrite_rocm_provision pixi runtime-amd`.
  Install time is dominated by where environments live, not by CuPy: an
  NFS checkout with node-local caches copies every file (about 90 s for
  `runtime-amd`, 200 s for `amd` on qlmc-ace), while the same install
  beside the cache hardlinks in seconds. Revision-pinned deployments
  therefore set pixi `detached-environments` in their own
  `.pixi/config.toml` when checkout and cache are on different
  filesystems, which places their environments in the node's pixi cache.
- **ROCm wheel runtime.** `runtime-amd-gfx1151` locks AMD ROCm 7.14.1
  for one GPU target. AMD returns HTTP 403 for unrelated packages at its wheel
  index, so the SDK uses direct AMD URLs and the rest of the solve uses the
  regular Pixi indexes. Each supported architecture needs its own SDK and
  runtime lock rows. The host provides the amdgpu driver and access to
  `/dev/kfd` and the render device. The initial qualification used gfx1151 on
  kernel 7.0.0-43-generic. For other hosts, see the
  [AMD ROCm 7.14.1 compatibility matrix](https://rocm.docs.amd.com/en/docs-7.14.1/compatibility/compatibility-matrix.html).

  On a Radeon 8060S, a 24-case streamed joint-history CXR replay at
  `fee458abee3c` measured 89.54 MiB of post-trim host RSS growth with the
  host HIP 7.1 runtime and flat RSS (−20 KiB) with the packed ROCm 7.14.1 SDK.
  Median warm case time over cases 6–24 was 1.161 s on the host runtime and
  1.015 s on the packed runtime. Both runs produced identical energy grids
  and stopping decisions. The maximum pointwise CXR difference was
  1.95 × 10⁻¹⁶ of peak, and characteristic and bremsstrahlung spectra
  matched exactly. The packed run emitted zero shutdown signal warnings.
  These timings exclude the 662 s first-use pack setup on shared storage.
  See [the replay results and runtime identities](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1550).

- **GPU checks on gfx1151.** For scripts that source `checks/rocm/env.sh`,
  `pyrite_gpu_sync` builds CuPy with the host toolchain and runs the
  checks with the locked ROCm 7.14.1 SDK. This avoids the
  `SharedSignalPool` shutdown warning observed with HIP 7.1. A job
  with `PYRITE_PACK_DEPENDENCY_PREFIX` uses its unpacked SDK. Otherwise,
  Pixi installs the locked `rocm-wheel-gfx1151` environment on first
  use. The developer dependencies stay in `amd`. The check verifies
  the allocated GPU and loaded HIP version before scoring, and uses
  a separate CuPy kernel cache. For a host comparison set
  `PYRITE_ROCM_USE_HOST=1` before sourcing the script. Other GPU
  architectures keep their usual environments.

  On the Radeon 8060S, [job 26053](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1534)
  at `e6b44ee089e8` ran CuPy 14.3.0 with each runtime. Host HIP 7.1
  emitted one shutdown warning each after a CuPy-only control, grid
  lookup, mass screening and scoring tests. The locked SDK emitted
  none. The two lookups returned identical grids. All five MoS₂
  screens matched exactly in grid coordinates, reflection selections,
  masses, row counts and roulette decisions. Both scoring tests
  passed on each runtime.

- **Developer tests on gfx1151.** In a pinned AMD allocation, use the
  unpacked `runtime-amd-gfx1151` dependency environment as the SDK prefix.
  This keeps the test dependencies in `amd`. After deployment preflight,
  run the following from the checkout in Bash.

  ```bash
  . src/pyrite/remote/rocm_provision.sh
  pyrite_rocm_provision pixi amd "$PWD" || exit 1
  pyrite_rocm_test pixi "${PYRITE_PACK_DEPENDENCY_PREFIX:?}/env" \
      tests/montecarlo/transport/test_region_intervals.py
  ```

  For a standalone allocation, pass the absolute path of the unpacked
  environment containing `bin/rocm-sdk` as the second argument. The test
  process selects ROCm 7.14.1, checks the loaded HIP runtime and GPU,
  and isolates the CuPy kernel cache. A mismatched runtime stops the test.
  On the Radeon 8060S the same 51 geometry and photon checks passed in
  both precisions on host HIP 7.1 and wheel HIP 7.14.1. Only the host
  runs reported four leaked signals per process at shutdown.

- **CuPy-HIP wheels.** On a Linux x86-64 build host with `readelf`, run
  `pixi run --locked -e rocm-wheel-gfx1151 rocm-build-wheel /path/to/wheel-cache`
  to build or find a relocatable CuPy 14.2.0 wheel. The command prints the
  verified wheel path. The cache key includes the source digest, ROCm version,
  GPU target, Python ABI and compiler identity. The remote pack builder also
  injects a wheel built from the digest-verified AMD SDK helper sdist.
  CuPy is added at pack time because committing a local wheel path would
  make the shared lock depend on that file. Use the
  [offline target workflow](../reference/cluster-execution.md#offline-environments-for-ssh-remote-targets)
  to run the complete wheel runtime.
- **ROCm profiling.** The SDK supplies ROCTx, `rocprofv3` and `amd-smi`.
  The AMD pack stages `rocm-profiler` as a separate prefix so
  `rocprof-compute` can run with its upstream Python 3.12 and NumPy 1.26.4
  requirements. GPU collection needs scheduler access to the GPU devices.
- **GPU versions.** Each GPU family has its own solve-group shared by its
  runtime and developer environments, separate from `default`. The
  `gpu-stack` feature pins numpy and numba to `default`'s minor releases.
  SciPy stays free: conda-forge CuPy 14.2 constrains `scipy<1.18`.
- **No double installs.** pixi skips a PyPI requirement only when its
  conda-to-PyPI map names the conda package. conda-forge ships that map;
  `pkgs/main` does not, so `[tool.pixi.workspace.conda-pypi-map]` maps every
  Python package `svml` takes from it (numpy, numba, llvmlite, scipy, h5py,
  pandas, polars, ...). `tests/dev/test_pixi_lock.py`
  fails if any locked environment installs one distribution from both
  sources.
- **Platforms.** Every environment on linux-64. The CPU-only `default`,
  `py314` and `docs` environments also lock linux-aarch64, osx-arm64 and win-64. `py315`, GPU,
  `svml` and `viz` are Linux-only.
- **Python.** The main CPU and GPU environments use 3.13 (`py313` feature).
  The `py314t` experiment is separate from CI and production. Ordinary CI runs
  primary domains in `default`, targeted compatibility in `py314`/`py315`,
  and the full supported CPU matrix on qualification runs.
- **Floors.** `numpy>=2.2` and `numba>=0.61` are the oldest releases the code
  supports, which lets `svml` keep its conda builds. The other environments
  still resolve the latest releases.
- **JIT caches.** Environments of one checkout carry different Numba builds
  (`svml` 0.61, the rest 0.68). Numba names cache files by function, line
  and Python tag only, so PyRITE's managed Numba cache is one directory per
  interpreter environment (`~/.cache/pyrite/numba/env-<hash of sys.prefix>`).
- **uv.** Pixi manages environments. The `docs` group requests
  `marimo[sandbox]` for the `uv` executable used by the browser demo's
  HTML-WASM export. The tool and cache directories stay under `.pixi/`.
  Older locks installed both Conda and PyPI copies of this executable. If
  an upgrade leaves it missing, run `pixi reinstall --locked -e default uv`,
  substituting the affected environment name. Read historical `uv run`
  commands as `pixi run`.

Select an environment with `-e`, for example `pixi run -e nvidia pyrite-dev
test tests/montecarlo/spectrum/test_sinc_bin_integration_cuda.py`. After
editing dependencies, run `pixi lock` and commit `pixi.lock` with the
manifest.

## Extras versus dependency groups

Core dependencies include Textual for `pyrite tui` and Pint for quantities.
The CLI loads Textual only when opening the editor. The empty `units` extra
keeps existing install commands working.

Wheel metadata publishes [optional features](../guides/getting-started.md#add-gpu-support-or-other-extras)
as extras. Contributor, CI and validation tools live in dependency groups.
Pixi turns each extra and group into a feature of the same name.

- `plots` supplies the runtime of `pyrite.plots` and the lazily imported
  Matplotlib figures in `perf/` and `validation/`.
- `apps` adds plain marimo and anywidget to `plots`. The apps use custom
  widgets for the theme and material pickers. Launching, editing and
  exporting HTML use the same runtime on every Python version.
- `notebooks` adds `nbconvert` (including `nbformat`) and the conda-forge
  `pandoc` binary for conversion. The `lint` group supplies Ruff. PyRITE's
  notebooks use Python cells and plot with Matplotlib and Plotly. SQL cells,
  built-in AI providers and Altair charts from `marimo[recommended]` are
  optional editor features outside these workflows.
- `oracle` supplies `mp-api` for the [Materials Project cross-check](../validation/materials/crystal-db-comparison.md).
  The test and refresh script run from a checkout.

Entry points check extras through `pyrite._util.extras.require_extra` or the
CLI wrapper `pyrite.cli._extras.require_cli_extra`. These name both the extra
and the checkout's Pixi environment without importing the dependency.
`pyrite-dev package-smoke` opens the editor headlessly in clean wheel and
editable installs. It checks missing-extra hints, exercises `plots` on its
own in the editable install and launches the apps with `[apps]` in both.

## Why source was not split across distributions

The import and data inventory has one natural wheel owner. Core material and Monte Carlo modules feed `sweep`, `results`, profiles, configuration, and run drivers; plotting consumes results and Monte Carlo APIs; the lazy CLI dispatches drivers, remote orchestration, plotting, and apps. All public imports live under `pyrite`, and `pyrite.DATA_DIR` owns the bundled catalogs, CIFs, detector data, and validation fixtures.

Splitting that namespace between wheels would make installation order decide which files and data survive. Renaming implementation namespaces would add a large compatibility layer without producing isolation in a shared workspace environment. Therefore source, apps, and both entry points remain in the root wheel. A third analysis/app member is deferred.

## Commands

Commands below assume `pyrite` and `pyrite-dev` are on your `PATH`: run them inside `pixi shell`, or prefix each with `pixi run`.

```bash
# Normal contributor setup: the default environment (every dependency group).
pixi install --locked

# A lab GPU development environment, or a lean production environment.
pixi install --locked -e nvidia
pixi install --locked -e runtime-nvidia

# Start with the changed behavior's test node or owning module.
pyrite-dev test path/to/test.py -k test_name

# Domain partitions for changes spanning a domain. Together these contain
# every tests/**/test_*.py once; core is shared/residual, not the full suite.
pyrite-dev test-suite transport
pyrite-dev test-suite transport-collisions
pyrite-dev test-suite transport-cascades
pyrite-dev test-suite transport-runner
pyrite-dev test-suite spectrum
pyrite-dev test-suite spectrum-coherent
pyrite-dev test-suite spectrum-brem
pyrite-dev test-suite quantum
pyrite-dev test-suite channeling
pyrite-dev test-suite energy-grid
pyrite-dev test-suite materials
pyrite-dev test-suite xsgen
pyrite-dev test-suite core
pyrite-dev test-suite cli
pyrite-dev test-suite apps
pyrite-dev test-suite packaging

# Include the opt-in slow tier (CI always does).
pyrite-dev test --slow path/to/test.py
pyrite-dev test-suite transport --slow

# Fresh-process CPU imports and README simulation; see the startup reference.
pyrite-dev startup --cache warm --repeats 3

# Static and formatting checks.
pyrite-dev lint
pyrite-dev format
pyrite-dev typecheck
pyrite-dev check-lines
pyrite-dev complexity          # report; --check is the high-CC ratchet
pyrite-dev precommit

# Cross-boundary sample only when those public boundaries are affected.
pyrite-dev test-suite integration

# Interpreter/compiled-route samples (same existing tests as primary suites).
PYRITE_REQUIRE_COMPAT=1 pyrite-dev test-suite python-compat --slow --strict-markers
pyrite-dev test-suite kernel-smoke --slow

# Identity pins only; after a *_MODEL / tables-*-N bump, re-mint them in one pass.
pyrite-dev test-suite identity-pins
pyrite-dev test-suite identity-pins --update-pins

# Validate and render committed tutorial captures alongside repository checks.
pyrite-dev verify

# Full slow-inclusive CPU suite: explicit audit/release operation.
pyrite-dev test --slow

# Clean wheel and editable-install compatibility check.
pyrite-dev package-smoke
```

Agent and git hooks:

- Run `pixi run --locked pre-commit install --config .github/pre-commit.yaml`
  from the checkout root to install both configured stages or update hooks
  installed with the former root config.
  The stages cover commit-time Pixi-managed Ruff (including native Jupyter linting) and
  skill-mirror sync, and pre-push import-linter, `check-skills` and
  `repo-map --check`. The separate nbQA hook environment is no longer needed;
  the explicit legacy `nbqa` task remains. `pyrite-dev verify` stays the full
  repository gate, including tutorial capture validation and rendering.
- `.agents/hooks/guard_bash.sh` (Claude Code and Codex `PreToolUse`) blocks
  pattern kills, bulk `git add`, non-lease force pushes, and pushes to `main`.
- `.agents/hooks/ruff_after_edit.sh` (Claude Code `PostToolUse`) checks each
  edited Python file, applies safe fixes only outside Marimo directories,
  and formats afterward. Unused-import/variable findings remain for the agent.
  It never installs or re-locks; when Ruff cannot format (stale lock, missing
  environment, syntax error) it reports the skip instead of staying silent.
- `.claude/settings.json` pins Claude Code's tool shell to bash
  (`CLAUDE_CODE_SHELL`); zsh does not word-split unquoted variables.

Use the project runner rather than bare `pytest` or an environment-specific Python path. If pixi's package cache is not writable, set `PIXI_CACHE_DIR=/tmp/pyrite-pixi-cache` instead of switching interpreters.

See [CPU startup latency](compute/startup-latency.md) for benchmark cache policies,
profiling, and the recorded baseline.

Suite ownership is structural (`pyrite.devtools.dev_cli`). Monte Carlo tests live in suite directories under `tests/montecarlo/` (`transport/`, `collisions/`, `cascades/`, `runner/`, `spectrum/`, `coherent/`, `brem/`, `channeling/`, `quantum/`), and `tests/energy-grid/`, `tests/materials/` and `tests/xsgen/` own their suites, so a new module joins its directory's suite with no routing edit. A short explicit list of cross-directory exceptions (the public-boundary `cli`, `apps` and `packaging` selections, plus channeling tests under `tests/materials/`) takes precedence; `core` owns the remainder. Only listed exceptions may sit directly in `tests/montecarlo/`. Regression tests require all primary suites to partition every test module exactly once and require CI's matrix to match that inventory. Empty selections fail rather than accidentally invoking the full suite. The `integration` suite intentionally overlaps primary suites; it samples public imports/data, exports, CLI contract, remote, sweep/run, and a headless app path. The `identity-pins` suite also overlaps: it runs only tests marked `identity_pin` (auto-applied to users of the `identity_pin` fixture, `tests/helpers/identity_pins.py`) in the modules listed in `IDENTITY_PIN_TESTS`. Pinned dataset/case digests and named stems live in `tests/data/identity-pins.json`; the physics-baseline identity fields stay in `tests/data/physics-baseline/resolved.json` and `channeling.json`. `--update-pins` rewrites every moved pin in one run instead of failing (case payloads are still asserted), so a deliberate identity generation change is re-minted by one command and reviewed as a JSON diff. A regression test requires every module that requests the fixture to be listed.

| Suite | Ownership |
|---|---|
| `transport` | Flight integration, beam/RNG entry, geometry, grooves, event/segment contracts and transport-core diagnostics. |
| `transport-collisions` | Atomic/shell/elastic scattering, stopping, energy-loss straggling and their configuration/table contracts. |
| `transport-cascades` | Coupled hard-radiative flights, secondary transport, pair conversion, positrons and annihilation, including process-specific runner tests. |
| `transport-runner` | Shared case/adaptive/block scheduling, backend/resource policy, trajectory artifacts, telemetry and cross-stage baseline helpers. |
| `spectrum` | Shared/incoherent CXR, absorption/escape, bin integration, mosaicity, characteristic and transition radiation, spectrum staging and mixed emission tests. |
| `spectrum-coherent` | Coherent CXR fields, physical-population/transverse factors, formation absorption, omission and temporal intensity. |
| `spectrum-brem` | Analytic/EEDL/BremsLib bremsstrahlung scoring, hard-photon event scoring, source/angular comparisons and positron scaling. |
| `quantum` | Channeling bound states, density-matrix and MCWF solvers, scattering operators and dipole-emission physics. |
| `channeling` | Channeling selection/configuration, source production, native-transport handoff, replay and physical observations. |
| `energy-grid` | Grid policy, derivation, artifacts and convergence; CLI module stays in `cli`. |
| `materials` | Material/catalog/crystal/attenuation tests, after packaging, apps, CLI and channeling exceptions. |
| `xsgen` | Cross-section generation, table stores, fetch/release tooling and external-code adapters. |
| `core` | Shared/residual tests: API/campaign, checkpoints/results/observations, detector/instrument, plotting, remaining remote and developer tooling. |
| `cli`, `apps`, `packaging` | Existing public-boundary selections take precedence over domain rules. |

Transport and spectrum family selectors are disjoint leaves: `transport` and
`spectrum` do not rerun their sibling suites. `quantum` covers channeling solver
physics; classical coherent CXR remains in `spectrum-coherent`. Mixed cascade
runner tests stay with their physical process, while shared scheduling and
trajectory artifacts live in `transport-runner`. Grid-specific coherent tests
remain in `energy-grid`.

For ordinary edits, select the changed behavior's node/module and trace its affected callers and consumers. Widen to a domain only for changes spanning that domain or its fixtures; do not run all of `core` as a generic safety check. See `AGENTS.md` "Choose tests by impact" for examples. Documentation/guidance-only work needs relevant static checks, not simulation tests. Repeat checks only after new edits, failures or unresolved concerns.

`verify` never invokes pytest. It checks types, Ruff lint and formatting
(without formatting files), the 1,250-line Python source-module budget, the
high-CC ratchet ([source complexity baseline](complexity.md)), the API inventory,
a clean warnings-as-errors Sphinx build, and import-linter.

The HTML documentation build validates committed tutorial captures and renders
their stored outputs into untracked HTML under `docs/_build/`, without executing
notebooks or fetching reference tables. Missing or stale captures fail the build.
`verify` calls that same build; it does not update notebook sources, release pins
or committed captures. Regenerate affected captures explicitly on a suitably
provisioned worker with the required dependencies and reference tables, then
commit them with their sources. See
[tutorial authoring](documentation.md#interactive-notebook-builds). The separate
browser results demo is exported to WASM during the build and executes only
when opened in a browser.

`--skip-tests` remains an undocumented compatibility no-op; pytest arguments
and `--slow` are rejected. Run tests explicitly. CI runs primary domains with
the `slow` tier in the reference environment; the weekly, dependency-change
and manual qualification matrix repeats them on both supported versions.
The secondary interpreter samples use adaptive workers and duration reporting;
skills and generated repository-map checks remain separate CI steps.

The suites read hash-pinned fetched data rather than packaged data (ADR-0014): the EPICS2025 EEDL and EADL files, the derived EPDL photon table, SBETHE's `sdbase/` and catalogue stopping tables, and the ELSEPA and BremsLib tables, with the positron SBETHE and ELSEPA pins alongside the electron ones. Install all of it once per machine with `pyrite tables fetch` (about 140 MB; one code with `pyrite tables fetch CODE`, a positron pin with `pyrite tables fetch {sbethe-tables,elsepa} --projectile positron`, or `--archive PATH` from a local copy); a test that needs one fails naming the command. Positron tests check every table their pinned release lists (`tests/helpers/positron_tables.py`): none installed skips, naming the fetch command (fails instead when `CI` is set, so CI never skips a positron anchor silently); some installed fails, naming the command. Tests never see a developer's `PYRITE_HOME` or config store, so they read the default user-data location, `~/.local/share/pyrite/datasets/` on Linux; fetch without `PYRITE_HOME` set. PyRITE's own archives (EPDL, SBETHE tables, ELSEPA, BremsLib, and the EEDL/EADL mirrors) are public GitHub Release assets, so fetching them needs no GitHub token. CI caches the datasets, `xsgen/tables` and `xsgen/reference-data` directories under a key derived from `src/pyrite/datasets.py`, `src/pyrite/xsgen/fetch.py` (the `sdbase/` pin) and `src/pyrite/data/xsgen/*-tables.json`, and runs `pyrite tables fetch`; they verify a cached copy and need no network on a hit. The `elastic_model="mott"` tests read the synthetic SRD 64-format tables in `tests/data/mott_srd64_synthetic/` (regenerate with `pixi run python -m tests.helpers.mott_synthetic`).

`pyrite-dev test` and `test-suite` use `pytest-xdist` workers by default: `min(CPUs, available memory / 2 GiB, 6)`. This is a sizing heuristic, not a hard memory bound; individual heavy tests can exceed it. Set `PYRITE_TEST_WORKERS=N` to choose the count (`1` runs serially). `test` runs that name test paths remain serial by default; both commands honor explicit `-n`/`--numprocesses` or `-p no:xdist`. Whenever a run uses two or more xdist workers (default or explicit `-n`), the pytest processes default to `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` of `1`; numpy and scipy each load their own OpenBLAS, and default pools per worker oversubscribe the cores and slow small dense linear algebra by more than an order of magnitude (#1021). Values already set in the environment win; serial and targeted runs are not capped. Pytest keeps `tmp_path` directories only for failed tests. Run full slow audits remotely, starting with `OPENBLAS_NUM_THREADS=1` for parallel CPU work; see the [measured memory and axial-tail audit](compute/slow-test-audit.md) before choosing more threads or running a high-memory node locally.

Tests marked `slow` are skipped by default. The marker covers tests that take more than 5 s wall time or have a large peak RSS, plus rarely-needed exhaustive cases. The skip reason and a closing summary line say how to enable them. Pass `--slow` to `test` or `test-suite` (before forwarded pytest arguments), or set `PYRITE_SLOW_TESTS=1`. A slow test named by node id (`path::test_name`), or selected by any `-m` expression that names `slow`, runs without the flag. CI sets `PYRITE_SLOW_TESTS=1` on every PR, so physics anchors may carry the marker. Tag a whole heavy module with `pytestmark = pytest.mark.slow`.

The `python-next` CI job is a nonblocking Python 3.15 probe, not a support
claim. It runs on main pushes, the weekly schedule, dispatches, and PRs that
touch `pyproject.toml`, `pixi.lock`, the CI workflow, the build constraints or
the package smoke. It uses the `py315` environment, which stands apart from the
default feature: conda-forge supplies the compiled stack and pixi builds `gemmi`
from source with `nanobind<3`. The job runs the packaging and identity-pin
suites, focused RNG, baseline, checkpoint and bounded transport/radiation
modules, and `pyrite-dev package-smoke`, whose plain pip venvs build `h5py`,
`gemmi` and `endf-parserpy` from source because none publishes cp315 wheels.
Those builds inherit the environment's compilers, `HDF5_DIR` and `nanobind<3`
build constraint, so a passing smoke does not show that an unconfigured
`pip install` works on 3.15. The probe uses the same marimo dependencies as
the supported versions. The `oracle` group is skipped (no cp315 pyFFTW),
and the NVIDIA and Intel extras have no cp315 builds. Classifiers and install
docs change only with an explicit support decision (#1421).

## Coverage

```bash
pyrite-dev test --cov
pyrite-dev test --numba --cov
pyrite-dev test --slow --numba --cov
```

`--cov` is forwarded straight to `pytest-cov`, which reads `[tool.coverage.*]` in `pyproject.toml` for source/branch/report settings; any other coverage flag (`--cov-report=html`, `-k`, ...) composes the same way. `--numba` must precede forwarded arguments; it sets `NUMBA_DISABLE_JIT=1` so CPU `@njit` bodies run under the Python tracer. These audit timings are not comparable to compiled CI runs. Include `--slow` for a complete CPU audit; default coverage omits those tests.

Read totals against the compiled-code caveats beside `[tool.coverage.report]` in `pyproject.toml`. For a CPU-only assessment, separately report exclusions for the CUDA device helpers/kernels (`transport/_jit_*device.py`, `_jit_*kernel.py`, `_jit_annihilation.py`, and `spectrum/*_jit_kernel.py`); retain host dispatch/fallback and error paths. In particular, `transport/_jit_radiative.py` is **CPU Numba**, despite its name: do not exclude it with a blanket `_jit_*` glob. Hardware, online, external-Fortran and optional-oracle skips still limit what a CPU run establishes; report them alongside line and branch coverage.

## Measurements (2026-08-01)

Measured before the pixi migration, on this WSL worktree with uv 0.11.28, Python 3.14, warm cache, CPU backend, and the repository `.venv`:

| Workload | Baseline pytest / wall | Final pytest / wall | Final peak RSS | Result |
|---|---:|---:|---:|---|
| collect full suite | 9.25 / 11.49 s | 2.61 / 3.83 s | 343 MB | 2,276 tests after 3 new tests |
| representative core | 1.20 / 2.00 s | 1.13 / 1.85 s | 236 MB | 11 passed |
| representative CLI/remote | 1.71 / 2.60 s | 1.25 / 2.04 s | 239 MB | 178 passed |
| representative apps | 0.21 / 0.91 s | 0.11 / 0.50 s | 88 MB | 27 passed |
| full suite | 97.57 / 100.22 s | 85.10 / 87.50 s | 1.34 GB | final: 2,237 passed, 39 skipped, 1 sandbox-only deselection |

Final domain partitions measured 945 passed + 39 skipped + one sandbox-only deselection for core (52.27 / 53.97 s), 839 passed for CLI (27.11 / 28.05 s), 279 passed for apps (19.42 / 21.10 s), and 173 passed for packaging (4.66 / 5.54 s). The additive integration sample ran 634 tests in 30.80 / 31.71 s.

The baseline full-suite failure was the known restricted-sandbox forkserver bind error: `PermissionError: [Errno 1] Operation not permitted` in `test_run_cases_engine_cpu_end_to_end_returns_finite_spectrum`. Collection and focused final runs benefited from a hotter filesystem/import cache than the baseline, so the observed deltas are not attributed to workspace metadata. No speed or isolation claim follows from this report.

Outside the restricted sandbox, `marimo check` passed for all four apps and `pyrite app analysis launch --smoke` completed successfully during the recorded measurement run.
