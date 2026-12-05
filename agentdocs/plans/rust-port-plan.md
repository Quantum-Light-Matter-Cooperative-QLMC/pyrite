# Plan: move PyRITE's engine to a Rust core behind the Python API

- **Status:** Active — tracks
  [ADR-0024](../../docs/adr/0024-rust-core-behind-python-api.md) and
  [ADR-0025](../../docs/adr/0025-project-identity-after-rust-port.md), accepted
  2026-11-24 and revised 2026-11-26 before landing. End state chosen on
  2026-11-26: **a Rust core behind the Python API**, replacing the pure-Rust end
  state chosen on 2026-11-22. Decided: D1 (goal 4 restated and confirmed
  2026-11-26), D2, D4 (spike scope) and D10; D6 and D11–D16 follow from the
  end state. Still open: D3, D5, D7–D9 ([§2](#2-decisions)). P0 spikes 1–2
  and the maturin build ran locally on 2026-11-26
  ([P0 progress](#p0-progress-2026-11-26)).
- **Created:** 2026-11-22 (revised for pure Rust; decisions recorded
  2026-11-24; revised 2026-11-26 for a Rust core behind the Python API).
- **Scope:** the computational code in `src/pyrite/` — about 105k of its ≈186k
  code lines — with the kernel-level tests that exercise it, plus build,
  release, CI and agent tooling. The API, CLI, configuration, persistence,
  apps, plots, remote execution, docs, interface tests and validation checks
  stay Python.
- **"Rust core" means (decided 2026-11-26):** every simulation step and
  numerical calculation that PyRITE ships runs in Rust — sampling, transport,
  physics models, scoring and reductions, quadrature, interpolation, special
  functions, solvers, statistics, table post-processing and the run loop.
  Python resolves *what* to run; Rust computes everything from that
  ([§4.2](#42-the-boundary-between-python-and-rust)). Third-party C/C++
  libraries linked through crates are allowed; the vendored ELSEPA/SBETHE
  Fortran stays a third-party table generator run offline; GPU kernels are Rust
  too, so CUDA C++ sources maintained here would not qualify (D4).
- **Supersedes or revisits:** the README section "From Python to Rust"
  (corrected 2026-11-26);
  [ADR-0004](../../docs/adr/0004-package-and-repository-structure.md) (adds
  `crates/` and the maturin build; `src/pyrite/` stays);
  [ADR-0007](../../docs/adr/0007-project-identity.md) (name expansion; the name
  stays, D10);
  [ADR-0017](../../docs/adr/0017-in-tree-physics-extension-contract.md) (its
  physics contracts become Rust traits as families move).
  [ADR-0009](../../docs/adr/0009-result-persistence-format.md),
  [ADR-0014](../../docs/adr/0014-packaged-data-layout.md) and
  [ADR-0015](../../docs/adr/0015-xraydb-atomic-scattering-data.md) stand:
  persistence and data sources stay in Python.

This plan is the *order*: phases, gates and acceptance. Once accepted, each phase
becomes a GitHub issue (an epic plus slices) through `triage` → `dispatch-task`;
issues stay authoritative for status. Retire this file when the last phase lands
or the effort is abandoned.

## 1. Approach

1. **End state.** A Cargo workspace (`crates/`) holds the engine. maturin
   builds it into the private extension module `pyrite._native`, shipped inside
   the `pyrite-mc` platform wheels. The Python package keeps the public API,
   the CLI, configuration, persistence, remote execution, plotting, the marimo
   apps and the docs; the Python tests and validation checks stay Python and
   reach the engine through it.
2. **Path: inside-out, behind today's API.** Kernel families move one at a time
   behind the existing Python facades, then the run loop. The Python tests are
   the oracle throughout, and most of them never need porting: they test the
   interface, which stays. A big-bang rewrite would throw away that oracle.
3. **Record before delete.** Before Numba code that produces reference outputs
   is deleted, the outputs its Rust unit tests need are frozen into committed
   fixtures.
4. **Payoff.** A cold first simulation spends 28.3 s of 32.3 s compiling Numba
   kernels on a laptop CPU and 14.8 s of 16.6 s on the lab's RTX 5080 node; a
   cold CUDA run adds 14.6 s of NVRTC for 158 CuPy kernels
   ([startup-latency.md](../../docs/repo-design/compute/startup-latency.md),
   cache-mode table). Precompiled Rust removes that, along with the Numba cache
   keying that overrides a private Numba API (`_jit_cache.py:386-420`); what
   remains is the Python import (`import pyrite; pyrite.Beam` takes 0.72–0.86 s
   today). Remote nodes install a wheel instead of building caches. Throughput
   should improve where Python still runs the loops (channeling and quantum
   solvers; the CPU-only planar MCWF) and where pool workers copy tables per
   process. Numba transport kernels already compile through LLVM, so gains there
   must be measured, not assumed.
5. **Differential parity is the backbone.** Most transport randomness is
   counter-based and lineage-addressed, the rest comes from NumPy bit generators
   with specified algorithms, and none of the 130 Numba functions uses
   `fastmath`. Many CPU kernels — including the default `lockstep` core that the
   physics-baseline goldens pin — can be ported **bit-exactly** and compared per
   history. Every default flip is gated on parity plus performance.
6. **Identity and files stay unchanged by construction.** Python keeps
   computing identity digests and writing every persisted format, so checkpoint
   stems, CAS addresses, the identity pins and the remote preflight
   (`remote/physics_identity.py`) see no change from the port itself — only from
   a deliberate marker bump.
7. **The GPU kernels become Rust.** Today's 96 `cupyx.jit` and 29 CUDA C kernels
   end up as Rust. P0 compares CubeCL and NVIDIA's cuda-oxide, with today's CuPy
   kernels and a CUDA C++ version only as baselines (D4).
8. **Remove duplication while moving.** CPU and CUDA electron transport "address
   the same arithmetic only by transcription, not by sharing code"
   (`montecarlo/transport/_jit_device.py:80-86`). The port should end with one
   physics source per family where the GPU route allows it, and otherwise a
   differential test per device function.
9. **Critical paths:** transport (≈25k code lines) and the Rust GPU route; the
   run loop (≈11.6k); moving about 7,000 kernel-level test functions; and the
   platform wheel build.

## 2. Decisions

| # | Decision | Status | Decision or recommendation |
|---|---|---|---|
| D1 | Goals and success metrics | **decided 2026-11-24; goal 4 restated and confirmed 2026-11-26** | Cold start (no JIT or NVRTC, one precompiled wheel per platform); throughput; maintainability and safety; cluster runs from one installed wheel. The 2026-11-24 goal "Python-free cluster runs" cannot hold with Python as the outer layer; the restatement keeps its point (no compiler, CUDA toolkit, CuPy or JIT cache on the node). A separate Rust worker binary that runs resolved cases without Python was declined on 2026-11-26: it would also need result writing in Rust. [§5.5](#55-gates-for-the-d1-goals) turns each goal into a gate. |
| D2 | End state | **decided 2026-11-26** | A Rust core behind the Python API, as defined in the header; replaces the pure-Rust end state of 2026-11-22. |
| D3 | Numerical continuity | open | Bit-exact for RNG streams (SplitMix64 counter streams with every salt; NumPy `SeedSequence`, PCG64, Philox4x64 and the `Generator` methods used), integer bookkeeping and scalar Numba kernels; bounded for vectorized NumPy and SciPy/LAPACK/FFT replacements; statistical for GPU and anything whose operation order must change. A default flip that is not bit-exact bumps the owning `*_MODEL` marker (AGENTS.md rule). |
| D4 | GPU route | **spike scope decided 2026-11-24** | P0 compares G3 (CubeCL) and G4 (cuda-oxide), with today's CuPy kernels and a G2 CUDA C++ version as baselines only ([§4.5](#45-gpu)). CuPy keeps running until P7; the spike is repeated at the start of P7 and the route chosen then. ROCm survives only with G3. Still open: retiring the `intel` extra (recommended; it is a dpnp array namespace with no custom kernels). |
| D5 | Distribution | open | `pyrite-mc` as platform wheels built by maturin (manylinux x86_64 and aarch64, macOS arm64, Windows x86_64), abi3 for CPython ≥ 3.13 unless free-threaded builds need per-version wheels; an sdist that builds with a Rust toolchain; Zenodo records as today. GPU code loaded at run time so one wheel serves CPU and GPU users; whether the `nvidia` extra still carries runtime libraries depends on D4. The crates stay unpublished. |
| D6 | Persisted data and identity | **follows from D2** | Digests, writers and readers stay in Python, so files and digests are unchanged by the port. A digest that a slice must compute inside the core gets a byte-exact encoder ([§4.7](#47-persistence-and-identity)). |
| D7 | Transition policy | open | During a family's port window new physics lands in Rust first (or in both, with the differential test enforcing equality). Keep both backends selectable for one minor release after each default flip, then delete the old one. No Python API deprecation. |
| D8 | Staffing and review | open | At least one maintainer fluent in Rust and numerical code owns the workspace; Python maintainers keep owning the interface. Agent-assisted translation suits kernels; physics-validation review (#277) is the bottleneck, so budget for it. |
| D9 | CPU electron cores | open | Decide after P3b benchmarks. Lockstep is today's CPU default (Ne ≤ 1000, no GPU, every pool worker) and the core the goldens pin; it gives a different realization from per-electron and CUDA. Dropping it halves the core work and aligns CPU with CUDA streams, but changes default output (marker bump, pin re-mint). |
| D10 | Name and identity (ADR-0007) | **decided 2026-11-24** | PyRITE stays, as a name rather than an acronym; both "Python-…" expansions are retired. `import pyrite`, `pyrite-mc`, `pyrite-dev`, the persisted `cxr.*`/`pyrite.*` IDs and the `PYRITE_*` variables stay (ADR-0025, revised 2026-11-26). |
| D11 | Legacy pickles (ADR-0009) | **follows from D2** | The Python reader stays as it is; no Rust pickle reader. |
| D12 | Interactive apps and the browser demo | **follows from D2** (the egui choice of 2026-11-24 is withdrawn) | The marimo apps stay Python and reach the engine through the API. The browser demo never imports `pyrite` (`docs/demo/results_app.py:14`), so it needs no WebAssembly build of the core. |
| D13 | Docs toolchain | **follows from D2** (the mdBook choice of 2026-11-24 is withdrawn) | Sphinx and MyST-NB stay; rustdoc documents the crates for contributors. |
| D14 | External validation oracles | **follows from D2** | abTEM, Dans_Diffraction, xraylib, the Materials Project client and the Geant4 comparisons stay Python checks in this repository. |
| D15 | Optimization studies and the Dask executor | **follows from D2** | Both stay Python around the engine; each Dask or SLURM worker passes the core a thread budget. |
| D16 | Units | **follows from D2** | Pint stays at the Python layer; the core takes the documented storage units. |

## 3. Inventory — what moves to Rust

Code lines exclude blanks, comments and docstrings (an `ast`/`tokenize` count).
"Numba" counts `@njit`/`@numba.jit` functions; "cupyx.jit" counts
`@jit.rawkernel` functions (device and global); "CUDA C" counts `__global__`
kernels in RawKernel/RawModule source strings. Spectrum and channeling also use
10 Elementwise/Reduction kernels and several `xp.fuse` expressions.

| Area | Today | Code lines | Numba / cupyx.jit / CUDA C | After the port | Phase |
|---|---|---:|---|---|---|
| Root numerics and contracts | `_numerics*`, `_continuum_grid`, `_cxr_grid_policy`, `_physics_contract`, `_units`, `api.py`, … | 10.2k | — | numerics and grid policies → `pyrite-core`, `pyrite-rng`, `pyrite-special`; `api.py`, configuration and contracts stay | P1 |
| Materials and tables | `materials`, `xsgen` | 11.5k | — | calculations → `pyrite-materials`, `pyrite-xsgen`; catalog, CIF parsing, xraydb/ENDF lookups and the xsgen driver stay | P2 |
| Transport | `montecarlo/transport`, `montecarlo/*.py` | 24.8k | 117 / 58 / 11 | `pyrite-transport` | P3, P7 |
| Spectrum | `montecarlo/spectrum` incl. `cxr/` | 25.3k | 13 / 38 / 14 | `pyrite-spectrum` | P4, P7 |
| Channeling, quantum | `montecarlo/channeling`, `quantum` | 18.4k | 0 / 0 / 4 | `pyrite-channeling`; `quantum/` configuration stays | P5, P7 |
| Detectors, instrument, energy grid | `detectors`, `instrument`, `energy_grid` | 11.2k | — | calculations → `pyrite-detectors`, `pyrite-energy-grid`; descriptions and artifact identity stay | P6 |
| Simulation runner | `montecarlo/runner` | 11.6k | — | `pyrite-runner` | P8 |
| Orchestration and persistence | `campaign`, `execution`, `runs`, `checkpoints`, `results`, `observations`, `storage` | 21.0k | — | stays | — |
| CLI, console, remote | `cli` (Click), `console`, `remote` (SSH/SLURM) | 23.3k | — | stays | — |
| Apps and plots | 11 marimo apps; matplotlib, plotly, datashader | 16.5k | — | stay; numerical helpers move behind the API | P9 |
| Validation, perf, optimization | figure builders, profilers, optuna studies | 7.1k | — | stay | — |
| Developer tooling | `devtools` (`pyrite-dev`), `scripts/` | 6.0k | — | stays; gains the cargo checks | P0 |
| Docs and tutorials | 630 Markdown files (≈137k lines), 21 marimo tutorials | 8.1k code | — | stay; rustdoc added for the crates | — |
| Tests | 875 test modules, ≈9,260 test functions (static count) | 163.9k | — | interface tests stay; kernel-level tests move to Rust or call `pyrite._native` | with each family |
| Checks | 146 check scripts (`CHECK_LEDGER_IDS`) | 49.0k | — | stay; imports of kernel internals switch to `pyrite._native` or the API | with each family |
| Packaging and agent tooling | `pyproject.toml`, `pixi.lock`, CI, AGENTS.md, 29 skills | — | — | maturin build, wheel matrix, Rust gates and skills | P0, P9 |
| **Total** | | **≈409k** | **130 / 96 / 29** | **≈105k move; ≈80k source lines stay** | |

- The split inside the root, materials, xsgen, detectors and energy-grid
  modules is estimated; P0 measures it module by module.
- **Transport by raw lines** (docstrings included): CPU cores and drivers 6.8k,
  photon transport 5.4k (plain NumPy on CPU, CUDA C on GPU), GPU electron
  kernels and launch 3.6k, secondaries/positrons/cascades 3.1k, radiative 2.7k,
  shells/hard inelastic 2.7k, stopping/straggling 1.7k, elastic 1.4k.
- **Interface that must not change:** 409 governed exports in
  `api-surface.toml` (12 stable, 247 advanced-stable, 150 experimental); 146 CLI
  command paths under 12 top-level commands, frozen in
  `tests/data/cli_contract.json`; 21 tutorials written against the governed
  Python surface; 11 marimo apps, some of which import internals that move.
- **Kernel internals in use:** 608 test modules (≈6,960 test functions) and 177
  of the 257 files under `checks/` import them.
- **Validation:** 366 ledger claims (142 anchored, 134 rederived, 73
  unverified, 4 discrepancy, 0 signed off); ≈1,800 `Validation:` markers naming
  ≈280 IDs across 360 source files.
- **Not ported:** `vendor/xsgen/` (≈17.7k lines of third-party Fortran, built
  with gfortran and run offline to make tables).

## 4. Target architecture

### 4.1 Layout

```text
Cargo.toml                workspace; edition 2024; pinned MSRV; Cargo.lock committed
rust-toolchain.toml
pyproject.toml            maturin build backend (replaces hatchling), mixed layout
crates/
  pyrite-core             constants, grids, energy bins, continuum grid, interpolation
  pyrite-reference        calibrated per-site rounding of compiled references
                          (BLAS, SciPy, NumPy loops; decision 8)
  pyrite-parallel         the one process-wide rayon pool cache and the
                          fixed-chunk parallel helpers every crate uses
  pyrite-rng              SplitMix64 lineage streams; NumPy-compatible
                          SeedSequence/PCG64/Philox4x64; known-answer tests
  pyrite-special          special functions, root finding, quadrature, splines,
                          interval certificates
  pyrite-materials        crystal geometry, structure and form factors,
                          Debye-Waller, table readers and interpolation
  pyrite-xsgen            post-processing of generated tables
  pyrite-transport
  pyrite-spectrum
  pyrite-channeling       channeling and quantum solvers
  pyrite-detectors        detector response and instrument geometry
  pyrite-energy-grid      grid ladders and acceptance
  pyrite-gpu              device kernels and launch per D4 (feature-gated)
  pyrite-runner           the run loop: case preparation, scheduling, blocks,
                          convergence, threads and devices
  pyrite-py               PyO3 bindings: the private module pyrite._native
src/pyrite/               the Python package: API, configuration, CLI,
                          persistence, remote, plots, apps, devtools
tests/, checks/           Python; Rust unit tests live inside the crates
```

The crate graph mirrors the import-linter contracts in `pyproject.toml`
(`physics-core-stays-below-drivers`, `xsgen-imports-no-montecarlo`,
`montecarlo-imports-no-detectors`, `materials-imports-no-peer-domain`, …), so
the layering of the moved code becomes a compile-time guarantee; the contracts
stay for the Python that remains. The static package graph has no cycles
([import-architecture.md](../../docs/repo-design/import-architecture.md)); lazy
`__getattr__`/`import_module` edges are outside that scan and must be checked
when the crates are cut.

### 4.2 The boundary between Python and Rust

- **One extension module.** `crates/pyrite-py` builds the private module
  `pyrite._native` with maturin (`python-source = "src"`); `pixi install`
  builds it with the conda-forge Rust in every environment, and the next
  `pixi run` after a `.rs` edit rebuilds it (`tool.uv.cache-keys`, which
  pixi's installer reads).
- **Resolve, then compute.** Python validates configuration, applies presets
  and defaults, assigns seeds and computes identity, then lowers each case to a
  resolved case specification: plain, versioned data (numbers, enums, table
  paths) that the core deserializes with `serde` through `pythonize`. The core
  computes everything from it — table preparation, transport, scoring,
  reductions, convergence — and returns NumPy arrays plus run metadata. The
  specification doubles as a replay artifact for bug reports and Rust tests.
- **Coarse calls.** One call runs a batch of cases or a generation, never a
  particle or a step. The call releases the GIL throughout; arrays cross through
  `rust-numpy` without copies; tables load once per process and are shared by
  threads.
- **Streaming and control.** The runner hands finished cases back as they
  complete (an iterator or a callback), so Python keeps checkpointing and
  progress reporting as today. Ctrl-C sets a cancel flag that the core checks
  between blocks.
- **Errors.** Rust errors map onto the existing Python exception types; a panic
  becomes a dedicated internal-error exception, never a crash.
- **Bindings for validation.** Physics functions that tests and checks call
  directly (stopping powers, structure factors, cross sections and the like)
  get fine-grained private bindings in `pyrite._native` submodules, so
  validation keeps exercising the shipping code. They are not public API.
- **Types.** A stub file (`_native.pyi`) types the module and is checked by
  `ty`.
- **The rule.** Python may index, reshape, sum and scale arrays, convert units
  and format output; it implements no physics model or numerical algorithm
  (sampling, quadrature, interpolation, solvers, special functions, fitting).
  P9 enforces it: `src/pyrite/` may not import `numba`, `cupy`, `scipy`,
  `mpmath`, `finufft` or `numpy.random` (an import-linter `forbidden` contract
  plus ruff `banned-api`). Tests and checks keep NumPy, SciPy and mpmath as
  independent oracles.
- **During a family's window,** its Python module paths stay as thin shims over
  `_native`, so the Python tests exercise both backends through the selector
  ([§5.2](#52-harness-oracles-and-record-before-delete)). The shims go when the
  window closes.

### 4.3 Public API

- The public surface stays Python. `api-surface.toml`, its three tiers and
  `pyrite-dev api check` are unchanged; a ported function keeps its Python
  signature, units, defaults and docstring.
- The crates are internal: unpublished and without a semver promise, so they
  need no public-API snapshot.
- Units: Pint at the Python layer as today; the core takes the documented
  storage units.
- ADR-0017's preparation and batch-scoring contracts become Rust traits as their
  families move.

### 4.4 Library choices

Pure Rust where it is mature, linked C libraries where it is not. The full table
is [Appendix A](#appendix-a--dependency-mapping).

- Arrays and numerics: `ndarray`, `faer` (dense eigen and linear solves; the
  matrices are small, 33×33 planar and 289×289 axial), `rustfft`/`realfft`, the
  in-house NUFFT spreader ported as is.
- Special functions: the `xsf` crate (Rust implementations of `scipy.special`,
  plus bindings to SciPy's own C++ kernels; confirm coverage of every function
  used); Si(t) from PyRITE's own CUDA C implementation.
- Interval certificates: `astro-float` with directed rounding (50 digits, as
  mpmath uses today); parity means identical accept/reject decisions.
- Data: the core reads the fetched SHA-pinned `.npz` tables and the packaged
  bundles itself (`ndarray-npy`), so they load once per process. The catalog
  TOML, CIF parsing (gemmi), xraydb and ENDF lookups and GDF beam files stay at
  the Python edge and hand numbers to the core. HDF5 stays with h5py.
- Bindings: `pyo3`, `rust-numpy`, `pythonize`, maturin.
- Tests: `cargo-nextest`, `insta`, `proptest`, `statrs`, `criterion`,
  `cargo-llvm-cov`.

### 4.5 GPU

Today:

- CUDA electron transport is the `cupyx.jit` transcription of the CPU
  per-electron core (58 kernels). One template yields the runtime-switched
  kernel, per-configuration variants and FP32 twins by rebinding module globals
  (`_jit_kernel_variants.py`, `_jit_precision.py`); the exact core defaults to
  mixed precision (FP32 table lookups and bounded transcendentals, FP64 state,
  accumulators and RNG).
- Photon, spectrum and channeling GPU paths add 29 CUDA C kernels (some with
  warp shuffles), 38 spectrum `cupyx.jit` kernels (shared memory, `syncthreads`,
  atomics), Elementwise/Reduction kernels and `xp.fuse` expressions.
- ROCm runs the same sources through HIP CuPy (`-ffp-contract=off` instead of
  `--fmad=false`). The Intel extra has no kernels.
- Contract ([gpu-transport-rawkernel.md](../../docs/repo-design/compute/gpu-transport-rawkernel.md),
  "What is and is not bit-for-bit"): RNG bit-for-bit between host and device;
  CUDA deterministic and invariant to batching; CPU against CUDA only to rtol
  1e-12 on the first step and 4σ in aggregate. Some spectrum paths use fp64
  `atomicAdd`, so their summation order can vary between runs.

| Route | Kernel source | Kernels in Rust | One physics source for CPU and GPU | ROCm | Maturity |
|---|---|---|---|---|---|
| G1 keep CuPy | Python (`cupyx.jit`), CUDA C | no — until P7 only | no | yes | current |
| G2 `cudarc` + CUDA C++ | CUDA C++; NVRTC or cubins built into the wheel | no — baseline only (D4) | no | needs a HIP layer | mature |
| G3 CubeCL | Rust `#[cube]` functions | yes | only if its CPU runtime also carries the CPU path (unproven) | HIP backend exists | young; CUDA f64 support was restored only recently |
| G4 cuda-oxide or Rust-CUDA | plain Rust compiled to PTX | yes | yes, through shared `no_std` crates | no | experimental (cuda-oxide 0.3, October 2026) |

Plan (D4): CuPy keeps every GPU path working until P7, so GPU users never lose
acceleration mid-port. P0 spikes G3 and G4, with today's CuPy kernels and a G2
version as baselines, on the stopping/straggling device functions plus one
spectrum reduction with shared memory and atomics. Criteria: statistical parity
with today's CUDA, throughput at least CuPy's on the RTX 5080 node,
mixed-precision variants, ahead-of-time binaries, HIP viability, and whether CPU
and GPU can share one physics source. Re-run the spike at the start of P7, when
the tooling will be one to two years older, and choose the route then. If
neither Rust route passes, the choice is between keeping CuPy for the affected
families until one matures, or a new decision to allow CUDA C++ kernels; this
plan does not pre-decide it.

### 4.6 Parallelism and determinism

- Today `run_cases` (`montecarlo/runner/scheduling.py:256`) has three modes: all
  CUDA, serial in one process; CPU transport in a `ProcessPoolExecutor`
  pipelined behind GPU spectrum work; or a full-case CPU process pool capped by
  RAM. Workers start by forkserver or spawn and run the lockstep core with one
  Numba thread.
- In Rust: one process; `rayon` over fixed history blocks for the per-electron
  core (lineage-addressed RNG makes per-history results independent of thread
  count) and across cases for lockstep (its draws are step-major from one PCG64
  stream). Tables are shared read-only between threads instead of copied per
  worker, which lifts today's RAM cap on parallel width.
- Python stops using process pools for CPU work. The Dask and SLURM executors
  stay; each worker process gives the core a thread budget, so Rust threads
  never oversubscribe the node.
- The seven Numba `parallel=True` kernels (`transport/_continuation_join.py`,
  `spectrum/cxr/_node_window.py`, `_bin_mean_jit.py`, `_cpu_reduce.py`) become
  fixed-chunk, ordered reductions; the existing ordered bincount and int64
  fixed-point atomics are kept as designed.

### 4.7 Persistence and identity

- **Unchanged by construction.** Python keeps computing every digest from Python
  configuration and keeps writing and reading result, checkpoint, observation
  and trajectory files with today's code, including ADR-0009's legacy reader.
  The core returns arrays and never writes result files, so a bit-exact flip
  leaves every file and digest unchanged.
- **Digest families**, for reference: dataset identity (`_identity_v1`) and the
  case content key are SHA-256 over
  `json.dumps(…, sort_keys=True, separators=(",", ":"))`
  (`campaign/profiles.py:663`, `:825`); the trajectory `case_digest` uses default
  separators and `default=repr` (`montecarlo/trajectories.py:198-204`);
  observation identity, the directional key, the segment fingerprint
  (`campaign/trajectory_*.py`, `energy_grid/convergence*.py`) and the xsgen
  table digests are further families. About 45 `*_MODEL` markers exist, about 20
  of which enter identity; table tags are `tables-epdl-1`,
  `tables-epdl-differential-1`, `tables-brem-lattice-share-1` and
  `tables-bremslib-4`.
- **If a digest must move.** Should a slice need a digest inside the core (for
  example a cache key computed mid-run), that family gets one encoder that
  reproduces Python's `json.dumps` and `repr` byte for byte
  ([§7](#7-porting-rules), rules 10 and 12), golden-tested against the 22 pins
  in `tests/data/identity-pins.json` and a fuzz corpus generated from Python.
  Otherwise no encoder is ported.
- **Formats** stay as documented
  ([result-schema.md](../../docs/repo-design/storage/result-schema.md)):
  `pyrite.result` v2 HDF5, checkpoints, observations, trajectories (HDF5 schema
  3), `.npz` tables and artifacts, about 60 versioned JSON schema IDs, the TOML
  catalog and user configuration.

### 4.8 User-facing surfaces

- **Unchanged:** `import pyrite` and the governed API; the `pyrite` CLI (Click;
  `tests/data/cli_contract.json` stays the oracle); the marimo apps;
  `pyrite.plots`; the docs and tutorials (Sphinx, committed MyST-NB snapshots);
  Pint unit inputs; the optuna and Dask integrations; result files.
- **Changed:** installs fetch platform wheels (same command); the first run
  compiles nothing; the `nvidia` extra stops installing CuPy (what it still
  carries depends on D4); contributors building from source need a Rust
  toolchain.
- **Browser demo:** reads bundled data and never imports `pyrite`, so it needs no
  WebAssembly build of the core.
- **Docs build:** Read the Docs compiles the extension (a Rust toolchain in
  `.readthedocs.yaml`) or mocks `pyrite._native` for autodoc; tutorials render
  from committed snapshots, so docs builds run no simulations.

## 5. Verification strategy

### 5.1 Parity classes

| Class | Applies to | Check |
|---|---|---|
| Bit-exact | RNG streams, integer and index logic, scalar sequential Numba kernels on the same machine, any digest moved into the core | raw-byte equality per history or artifact |
| Bounded | vectorized NumPy host code (including CPU photon transport), SciPy/LAPACK/FFT replacements, `expm`, eigensolvers | per-quantity max ULP or rtol, documented beside the test |
| Decision-identical | interval certificates, convergence and acceptance rules | the same accept/reject outcome on the corpus |
| Statistical | GPU against CPU, anything whose operation order must change | two-sample tests on tallies (χ² on histograms, Welch on means, KS on distributions) with fixed seeds, α ≤ 1e-6 per test and Holm across a suite, so CI stays deterministic |

Why bit-exact is realistic on CPU: no Numba function sets `fastmath`, so LLVM
neither reassociates nor contracts into FMAs, and Numba and Rust both lower
`math.exp`, `log` and friends to the platform libm. That makes bit-exactness a
same-machine property — libm differs between machines, which is why identity
math already avoids it (`_continuum_grid._exp_series`). Parity also requires
mirroring Numba's lowering and Python semantics ([§7](#7-porting-rules)).

NaN bits are the exception. When two NaNs meet in one addition or
multiplication the result carries one operand's NaN, and LLVM (Rust or
Numba, scalar or vector, each inlined copy) and NumPy's ufunc loops may
order such commutative operands differently; Rust leaves NaN sign and
payload unspecified. Bit-exact therefore means every non-NaN bit and every
NaN position; where NaNs of both signs meet, a NaN's sign and payload are
unspecified. With one NaN source, every path carries it unchanged. Round
seven found this in the fused amplitude twin; those values fail the
finite-weight guard before they reach a tally.

### 5.2 Harness, oracles and record-before-delete

- A private backend selector (`numba` | `rust`, later `cupy` | `rust-gpu`) at
  the existing dispatch points. Backend choice stays outside physical identity,
  as ADR-0017 and the transport-core contract already treat it.
- **Parity corpus:** inputs and reference outputs recorded from the current
  implementation for the identity-pinned cases, the quickstart, the bundled
  profiles and the `checks/` anchors. Each family adds differential tests that
  run both backends over it. Before a family's Numba code is deleted, the
  outputs its Rust unit tests need are committed as versioned fixtures (or a
  pinned fixture bundle if they are too large for the repository-size policy).
- **End-to-end oracles that stay Python tests for good**, running through the
  API against whichever backend is the default:
  - `tests/data/physics-baseline/outputs.json`: seeded CPU fp64 end-to-end
    outputs, integers exact, floats rtol 1e-12 (1e-10 for coherent spectra),
    atol 0 — passes only with identical random streams.
  - The identity pins and baseline digests ([§4.7](#47-persistence-and-identity)).
  - `material_catalog_golden.json` (rel 2e-15 for lattices, 2e-12 for |g| and
    structure factors).
  - `tests/data/cli_contract.json` and the docs example captures.
  - MCWF against the density solver (3 SEM); the CPU/GPU tolerance rule in
    `tests/helpers/backend.py`.
- Rust-side unit tests per kernel, plus `proptest` for invariants (non-negative
  weights, energy bookkeeping, disjoint RNG streams).

### 5.3 Tests

- **Interface tests stay.** Tests of the API, CLI, orchestration and
  persistence stay Python and run against the Rust core, so they now also cover
  the binding. Of today's tests, ≈1,860 test functions touch only orchestration
  internals (some of them runner internals that move in P8) and ≈200 use only
  the public surface.
- **Kernel-level tests move with their family** (608 modules, ≈6,960 test
  functions import kernel internals): (1) during the window, parametrize them
  over both backends; (2) when the Numba code goes, port each one to a Rust unit
  test beside the kernel if it checks kernel arithmetic, or re-point it at
  `pyrite._native` if it relies on a Python oracle such as SciPy or mpmath;
  (3) never delete a Python test before its replacement is green in CI.
- **Monkeypatching tests** (425 modules) of internals that move become
  black-box tests or Rust tests with injected traits; tests of Numba plumbing
  (JIT cache keys, warmers, `NUMBA_DISABLE_JIT` shards) are deleted, not ported.
- **Suites:** Rust tests run in nextest profiles named after today's suites
  (`transport`, `transport-collisions`, …); `pyrite-dev test-suite <name>` runs
  the Python and Rust halves together; the slow tier becomes `#[ignore]` tests
  in a `slow` profile, which CI runs as today.
- **Checks** stay Python. The 177 files under `checks/` that import kernel
  internals switch to `pyrite._native` or the API with their family.

### 5.4 Physics ledger

- `Validation: <id>` markers move into Rust doc comments. The coverage check
  (`devtools/validation_ledger.py:332-355` reads Python syntax trees only) and
  the ledger auditor learn to scan `.rs` doc comments; anchors point at Rust
  sources.
- A port changes the implementation of every ledgered claim it touches, so
  source-to-code agreement is re-anchored per the
  [methodology](../../docs/validation/methodology.md), with the parity evidence
  attached. Whether bit-exact evidence preserves an existing status is a human
  decision recorded in #277; agents never mark `signed-off`.
- Checks keep validating the shipping code through the bindings
  ([§4.2](#42-the-boundary-between-python-and-rust)); external-oracle
  comparisons stay in-repo (D14).

### 5.5 Gates for the D1 goals

Baselines come first: `pyrite-dev startup` (cold, warm and warmed; CPU and CUDA)
and per-family benchmarks on the laptop and the lab node; `criterion` benches
later keep the same workloads. GPU benchmarks run only on the remote box. P0
turns each goal into a number from those baselines:

| Goal | Gate |
|---|---|
| Cold start | Cold first simulation at least 5× faster than today, with no JIT or NVRTC at run time; one precompiled wheel per platform; `import pyrite` no slower than today's 0.72–0.86 s. |
| Throughput | Warm throughput within 5% of today or better for every family; measurably faster for channeling/quantum and for multi-case CPU campaigns (targets set in P0); peak RSS no worse. |
| Maintainability and safety | Physics crates `#![forbid(unsafe_code)]` (unsafe only in the GPU and binding crates); clippy clean at `-D warnings`; every CPU/GPU pair shares one source or has a differential test per device function; the P9 import bans pass. |
| Cluster runs from one wheel | A full campaign on the lab node from an installed wheel and the fetched tables, with no compiler, CUDA toolkit, CuPy or JIT cache on the node: CPU campaigns at the P8 exit, GPU campaigns once P7 is done. |

A family's default flips only when its gates pass.

### 5.6 Default flips

A family's default flips to Rust only when its parity and performance gates
pass. If outputs are not bit-identical: bump the owning `*_MODEL` marker, run
`pyrite-dev test-suite identity-pins --update-pins`, review the pin and baseline
diff, and note it in the release notes. Keep the old backend selectable for one
minor release, then delete it.

## 6. Phases

Sizes are Python code lines being replaced.

### P0 — Decide, measure, spike (gates everything)

- ADRs: [ADR-0024](../../docs/adr/0024-rust-core-behind-python-api.md) (end
  state, boundary, interface, goals, invariants, layout — so ADR-0004 needs no
  separate record yet) and
  [ADR-0025](../../docs/adr/0025-project-identity-after-rust-port.md)
  (identity), accepted 2026-11-24 and revised 2026-11-26. Applied on
  acceptance: the README's "Why Python?" became "From Python to Rust" (corrected
  for this end state on 2026-11-26), the name expansions left the README,
  `PYPI.md` and `CITATION.cff`, and ADR-0007's status was updated.
- Baselines ([§5.5](#55-gates-for-the-d1-goals)) committed under
  `docs/repo-design/compute/`, plus a module-by-module measurement of what
  moves ([§3](#3-inventory--what-moves-to-rust)).
- Root Cargo workspace; maturin replaces hatchling; `pixi run` rebuilds on `.rs`
  edits; `cargo fmt --check`, `clippy -D warnings`, `cargo nextest` and
  `cargo deny` in `pyrite-dev verify` and CI.
- The harness ([§5.2](#52-harness-oracles-and-record-before-delete)).
- Spikes, each with a written verdict:
  - `pyrite-rng` with known-answer tests against NumPy and the existing
    pure-Python RNG reference; stopping/straggling bit-exact against Numba,
    called through `pyrite._native`.
  - The boundary: per-call overhead of a coarse batched call (GIL released,
    zero-copy arrays) on the smallest realistic batch.
  - GPU: CubeCL and cuda-oxide, with CuPy and CUDA C++ as baselines
    ([§4.5](#45-gpu)).
  - Wheels: the D5 matrix built in CI (abi3 against per-version and
    free-threaded builds), installed on the lab node, and a Read the Docs build
    with the extension.
- **Exit:** ADRs accepted by maintainers; every D1 goal has its numeric gate;
  spikes pass or are explained; translation velocity measured and
  [§9](#9-effort) re-estimated. **No-go is a valid outcome.**

#### P0 progress (2026-11-26)

Built in a downloaded copy of `453dd745`, then committed on branch
`rust-core-p0` and rebased onto `main` at `a8687cd8` the same day; this record
moves to the P0 issue when the plan is triaged. Machine: Apple M3 Pro (macOS
arm64). First run: Python 3.14.5, Numba 0.68.1, NumPy 2.5.4 and Rust 1.94.0.
After the rebase: the pixi `default` environment, which conda-forge locks on
osx-arm64 at Python 3.13, Numba 0.62.1 and NumPy 2.3.5, with conda-forge Rust
1.100.0. Both: PyO3 0.30.1, rust-numpy 0.30.0, maturin 1.16.0.

- **Spike 1, RNG and stopping/straggling through `pyrite._native`: passes on
  this machine.** `crates/pyrite-rng` (SplitMix64 counter streams, lineage
  keys and NumPy's `SeedSequence`; `no_std`, no `unsafe`) and
  `crates/pyrite-transport` (Joy–Luo, Berger–Seltzer, spliced and SBETHE
  stopping; the Urban sampler and its key domain) port the Numba kernels line
  for line; `crates/pyrite-py` binds them. 162 differential tests
  (`tests/montecarlo/transport/test_native_rng_parity.py`,
  `tests/montecarlo/collisions/test_native_stopping_straggling_parity.py`)
  agree bit for bit with both Numba versions, over all 42 transport elements,
  six compounds, both sides of every crossover, the inadmissible-channel
  fallbacks, chunked Poisson means and counters near 2^64; 18 Rust unit tests
  hold known answers. A one-ulp change to the Joy–Luo constant together with a
  one-bit change to the Urban salt fails 61 of the 162 tests. Two deliberate
  differences, unreachable from the cores: a NaN Poisson mean (Numba raises
  `ZeroDivisionError`; Rust draws nothing) and a NaN SBETHE energy (Numba
  reads past the table; Rust returns NaN). Not yet covered: `counter_normals`
  (needs a bit-exact `ndtri`, P1), PCG64 and Philox (P1), and x86-64 Linux,
  where Numba routes vectorized loops through Intel SVML if it finds it —
  check `numba -s` on the lab node first.
- **Spike 2, the boundary: passes** (first run).
  `checks/rust_core_boundary_spike.py` (exits 1 if the backends differ in any
  bit): an empty call costs 27 ns; a one-flight straggling batch with nine
  array arguments costs 0.86 µs against 1.05 µs through the Numba dispatcher;
  147 against 170 ns per flight, Rust 1.07–1.22× faster at every batch size
  with the same libm calls; 100,000 spliced stopping powers take 0.79 against
  0.81 ms. The fixed cost of a call (≈0.7 µs) is 2% of the work at 256 flights
  and under 0.5% at 1,024. From a fresh process the first Rust call compiles
  nothing (import 0.17 s); Numba compiles this family in 0.48 s with an empty
  cache and 3 ms with a warm one, after a 2.4–2.6 s import of the transport
  package.
- **Build: maturin replaces hatchling; pixi supplies Rust.** `pyproject.toml`
  uses the mixed layout (`python-source = "src"`, `module-name =
  "pyrite._native"`, release profile for editable installs).
  `[tool.pixi.dependencies]` adds conda-forge `rust` with the MSRV (1.94) as
  its floor, locked at 1.100.0 for every environment and platform and pinned
  to conda-forge so that `svml`'s `pkgs/main` cannot supply it. With
  `~/.cargo/bin` removed from `PATH`, `pixi install` compiled the extension
  with that toolchain. `[tool.uv] cache-keys` stay: pixi installs the editable
  project through uv's installer, which reads them, so the next `pixi run`
  rebuilds after a `.rs` edit (tested on pixi 0.85.0; without them it never
  rebuilds). The first run's wheel (`cp313-abi3-macosx_11_0_arm64`) held the
  same 1,158 package files as hatchling's, byte for byte, plus
  `_native.abi3.so` (639 kB), its stub and a CycloneDX SBOM; its metadata keeps
  `pyrite-mc[plots]` as a self-reference inside `apps`, drops the `License:`
  text field (both `License-File` entries stay) and keeps the keyword order.
  The sdist carries the workspace and `Cargo.lock` and builds a wheel.
  `devtools/package_smoke.py` parses entry points instead of matching text
  (maturin writes `pyrite=pyrite.cli:main`) and loads `pyrite._native` from the
  installed wheel; `main` already derives the expected extras from
  `pyproject.toml`, which superseded this branch's fix of the stale set.
- **Gates.** First run (uv, on `453dd745`): `cargo fmt`, `clippy -D
  warnings`, `cargo test`, ruff, `ty` (one macOS-only error), `check-lines`,
  `complexity --check`, `api check` and `--imports`, import-linter,
  `test_validation_check_records.py`, the existing collision tests (15 need
  the fetched ELSEPA tables; 207 pass), `package-smoke`, the docs tests
  including the slow source-reference ones, and the Sphinx build. After the
  rebase (pixi `default`): `cargo fmt`; clippy with Rust 1.100, which added
  one lint (`seed_sequence.rs` now uses `as_chunks`); `cargo test`; the 162
  parity tests; `test_pixi_lock.py`, `test_dev_cli.py`,
  `test_validation_check_records.py` and the docs tests; ruff lint and format
  check; `check-lines`; `complexity --check`; `api check`; import-linter (17
  contracts kept); the Sphinx build. `ty` reports 24 diagnostics there, all in
  files this branch does not touch (`gemmi` typing, Numba 0.62's `prange`,
  macOS `sched_getaffinity`). `package-smoke` built the wheel with pixi's Rust,
  then ran out of disk on this machine while pip installed it. Not run: the
  domain suites.
- **Velocity:** ≈350 Python lines became 478 lines of Rust kernels, 458 of
  bindings, 313 of Rust tests and 339 of Python parity tests. The
  fine-grained bindings that differential tests need cost as much as the
  kernels; [§9](#9-effort) should budget for them.
- **Still open in P0:**
  - The release job builds one wheel with `python -m build` on Ubuntu, which
    cannot give PyPI-ready manylinux wheels for every platform: move to the D5
    matrix with maturin-action before the next release.
  - CI and Read the Docs now get Rust from their pixi environments, but
    neither has run this branch yet.
  - The Rust gates are listed in AGENTS.md but are not in `pyrite-dev verify`
    or CI yet; `nextest` and `deny` are not set up.
  - No `rust-toolchain.toml`: `pixi.lock` pins Rust for every environment, and
    rustup users get only the MSRV check from `Cargo.toml`.
  - Windows environments need MSVC's linker (Visual Studio Build Tools);
    conda-forge `rust` brings its own linker only on Linux.
  - Upstream's opt-in `svml` environment (Intel SVML Numba, #1459) changes
    Numba's vectorized math, so bit-exact parity is expected against the
    other environments only.
  - The baselines, the GPU spike, the wheel matrix and lab-node parity.

#### Port progress after P0 (2026-11-27, uncommitted)

Built on `rust-core-p0` at `62c7adc3` as uncommitted work, to be split into
reviewable commits once the port is further along. Same machine and pixi
`default` environment as above. Each family below has differential tests
against its Numba, NumPy or SciPy twin that compare bit patterns; all pass on
this machine only.

- **`pyrite-rng`:** PCG64, Philox and NumPy's `Generator` (`random`,
  `standard_normal`, `integers`, `choice` including weighted draws without
  replacement), with post-call state checks.
- **`pyrite-special`:** Cephes `ndtr`, `ndtri`, `erf` and `erfc`, SciPy's
  `brentq`, and `special_counter_normals`.
- **`pyrite-transport` kernels:** kinematics; core geometry (prism exit, the
  groove facet search and re-entry); LUT lookups; cutoff bounds; screened
  Rutherford, Mott and ELSEPA scattering; packed stopping; straggling; the
  radiative family (dielectric scale, photon nodes, hard-photon sampling,
  moments and moment lookup); cone splitting; hard inelastic; mixed elastic;
  `geometry._first_prism_exit_numba` and the continuation byte copies.
- **`transport_core`: the whole CPU core.** Every one of the 22 axis
  combinations `validate_core_axes` accepts (grooved, LUT, shell soft/hard,
  coupled radiative, cone splitting, mixed elastic; per-electron and lockstep;
  lazy and eager cutoff) is ported. The lockstep PCG64 state round-trips
  through `rng.bit_generator.state`. 130 differential cases driven through
  `host_pass` give bit-identical histories. They cover screened Rutherford,
  Mott and ELSEPA; frozen and midpoint propagation; SBETHE; straggling and the
  energy cap; footprints; several layers; every exit code; and capacity
  replay. They also cover cascades with transported secondaries, moment-table
  and exact radiative quadrature, groove re-entry and vacuum overflow, cone
  copies and overflow, and mixed hinges with `C1 = 0` and positive. Shell and
  BremsLib tables are synthetic where the pinned catalog is not fetched.
- **Kernel-backend selector:** `PYRITE_KERNEL_BACKEND=numba|rust`
  (`montecarlo/transport/_kernel_backend.py`, private, CPU-only, read at call
  time) routes all 22 CPU core specializations in `core_specializations` and
  `host_pass` to `pyrite._native`; only CUDA paths ignore it. Per-electron LUT
  passes now always pack the element tables, which the Rust binding validates
  even when straggling is off. Suite results on both backends are under
  "Suites with every pinned table" below. The switch itself now lives in the
  leaf `pyrite._util.kernel_backend`, which every package may import; the
  transport selector re-exports it.
- **Transport-core speed:** the first lockstep binding spent about 2 s per
  call copying the NumPy segment buffers reserved for 40 million rows. The
  bindings now fill zeroed scratch and copy back only the rows the core wrote.
  Per-electron cores run fixed 16-history blocks on rayon when
  `PYRITE_NATIVE_THREADS` is above 1 (default 1, so process pools do not
  oversubscribe). Output bits do not depend on the thread count, and an error
  in a parallel call replays serially so partial writes match Numba. Core time
  for 2,000 electrons at 20 keV in 20 µm of Si with ELSEPA (median of three):

  | Core | Numba | Rust before | Rust after |
  |---|---:|---:|---:|
  | Lockstep | 0.206 s | 2.411 s | 0.181 s |
  | Per-electron, 1 thread | 0.296 s | 0.329 s | 0.259 s |
  | Per-electron, 4 threads | | | 0.090 s |
  | Per-electron, 8 threads | | | 0.070 s |
- **Wired into production (P1/P2 start):** under `rust`, these call their
  twins:
  - the continuum grid (`_continuum_grid`; the floor and the edge marks stay
    Python);
  - `counter_uniforms` and `counter_normals`;
  - the CPU prism exit;
  - the continuation copies, now parallel on rayon at Numba's thread count
    (1.13× and 1.06× Numba on 512 MiB);
  - the crystal routines (lattices, reciprocal vectors, Debye-Waller,
    structure factor, `chi_g`, bonding corrections).

  Each routes inside its function and keeps the reference for inputs the
  twin does not take: other dtypes, batches, aliased or strided buffers,
  NumPy error states set to `raise`. Twins that emulate a fused reference
  build route only where `_util.kernel_backend.native_rounding_verified()`
  holds (macOS arm64). The owning modules and the `materials` suite give
  identical results on both backends: 1,162 passed, with the same 4 failures.
- **Wired into production (P6):** the 32 energy-grid functions (bounds,
  floor, derive, ladders and Richardson acceptance, spectrum observables,
  bandwidth and float32 precision checks), `_grid_semantics`, and the detector
  response (`convolve_detector`, outside mass, window efficiency, spectrum
  preparation, Poisson expectation, `TabulatedEfficiency`).
  - Gated on `native_rounding_verified()`: the twins that emulate `np.interp`,
    SciPy `NI_Correlate1D`, OpenBLAS `dgemv`/`dgemm` or Cephes (`ndtr` in the
    outside mass, `ndtri` in `counter_normals`).
  - Derived energy-grid artifacts are byte-identical across backends.
  - The `energy-grid` suite gives the same 1,073 passes and the same 35
    failures on both backends (34 need the `hopg` table, one is an RLIMIT
    test).
  - In the main checkout, `materials` gives 1,155 passes and the same 11
    failures on both. 7 of them come from macOS's `/var` temp-directory
    symlink, which the catalog's symlink check rejects. Another is a `mos2`
    golden that is one ulp off through the same gemmi cell volume as #1502.
- **Spectrum threads:** the 11 `prange` loops of the spectrum twins run on
  rayon over disjoint outputs. They use a pool cached per size, and
  `threads=1` runs on the calling thread, never on rayon's global pool. The
  routed call sites pass `numba.get_num_threads()`, so a process-pool worker
  pinned to one Numba thread stays at one. Output bits do not depend on the
  thread count (checked at 1, 2 and 7). With 11 threads, the parallel twins
  match or beat Numba on every kernel (1.0–2.4×, best of three):

  | Kernel | Numba | Rust, 1 thread | Rust, 11 threads |
  |---|---:|---:|---:|
  | `near_far_bins` (30k lines × 2k bins) | 0.402 s | 2.576 s | 0.356 s |
  | `sincsq_reduce` (30k × 4k) | 0.065 s | 0.382 s | 0.059 s |
  | `grouped_formation_reduce` (20k × 1k) | 0.078 s | 0.516 s | 0.077 s |
  | `sincsq_window_reduce` (30k, 4k grid) | 0.104 s | 0.615 s | 0.100 s |
  | `sincsq_window_reduce_fast` | 0.046 s | 0.245 s | 0.042 s |
  | `grouped_window_reduce` (10k flights) | 0.150 s | 1.029 s | 0.149 s |
  | `es_interp` (500k points) | 0.007 s | 0.032 s | 0.006 s |
  | `direct_rectangles` (30k lines) | 0.006 s | 0.015 s | 0.002 s |
  | `node_sum_blocks` (131k × 512 nodes) | 0.272 s | 0.480 s | 0.245 s |
  | brem `spectrum_tile` (200k rows × 96) | 0.080 s | 0.452 s | 0.079 s |
  | brem `band_rows` (200k rows × 96) | 0.068 s | 0.456 s | 0.071 s |
- **`pyrite-materials` (P2):** EPDL lin-lin interpolation and channel totals
  (`photon_cross_sections`); composition attenuation, layer paths and
  stack optical depth (`attenuation`); the Debye integral (NumPy's
  Gauss-Legendre nodes passed in, NumPy's pairwise sum), B factors and the
  Brent fit (`channeling/thermal`). All are routed under `rust`.
  - 13.3 million EPDL comparisons over Z=1..100 are bit-identical, as are the
    layered cases (every `n_z` sign and signed-zero faces), 4,129 Debye
    integrals, 37,017 B factors and 756 fits with equal Brent iteration
    counts.
  - NumPy's `minimum`/`maximum` on this build order opposite-signed zeros,
    and the port follows it (a platform-dependent site, like decision 5).
  - `_mu_total_inv_ang` for 5 elements on 100,000 energies takes 8.25 ms
    against NumPy's 32.46 ms with a cold memo, and is equal with a warm one.
- **A complete case, end to end:** the `photon-case` of
  `checks/native_cpu_audit.py` (10 µm Cu, 30 keV, BremsLib soft/hard, brem
  photon aperture, 16 histories, per-electron core). Each backend ran in a
  fresh process with an empty Numba cache, on this machine at the default
  thread counts. All six output arrays are bit-identical across backends.

  | | `numba` | `rust` |
  |---|---:|---:|
  | First call (cold) | 18.76 s | 6.58 s |
  | of which Numba compilation | 9.25 s, 72 kernels | none |
  | Warm call (median of three) | 8.77 s | 6.10 s |

  Final numbers, measured with nothing else running, after the spectrum host
  slices below.

  - Under `rust` no Numba kernel compiles on this case. The last 19 (the
    radiative-moment family that `radiative_moments._exact_layer`,
    `PreparedRadiativeMoments.evaluate` and the `hard_radiative` dielectric
    helpers reached from host code) now route to their twins.
  - The warm call is all spectrum work. Before the host slices, about 2.9 s
    of it was NumPy host code in the batched CXR line bracket and table
    gathers (`np.searchsorted` alone 2.1 s).
  - The `rust` warm profile now leads with the parallel window reducer
    (1.77 s), then the unrouted 2-D `_quantum_line_factors` (0.52 s),
    `spectrum_interp_index` (0.31 s), the BremsLib tiles (0.27 s) and
    `laue_mode_intensities` (0.21 s, NumPy by design).
- **Spectrum host code (P4 start):**
  - **Batched CXR line bracket and table gathers** (`line_interp.rs`). Two
    fused, parallel kernels replace the NumPy chain on the CPU path:
    `searchsorted`, clip, blend, log-fraction, the four coupling gathers and
    the elemental µ sum, whose `sum(axis=0)` over elements NumPy computes
    sequentially, not pairwise. On the Cu case (72 calls each), the bracket
    went from 3.08 s to 0.67 s and the gather from 2.40 s to 0.85 s.
  - **Other host routines** (`recoil.rs`, `lattice_share.rs`, `escape.rs`,
    bindings in `spectrum_host.rs`): the quantum PXR/CBS line factors and
    recoil terms, the lattice-share kernel interpolation and share profiles,
    and the segment-mean transmission (gated on the signed-zero site).
    - `laue_mode_intensities` stays on NumPy: its complex `sqrt`, `exp` and
      `expm1` are libm's C99 routines, which safe Rust cannot call.
    - The first share-profile binding copied the whole 4-D kernel table on
      each of 846 calls (10 s against NumPy's 0.4 s). It now borrows the
      read-only table and holds the GIL for the call.
    - The `channeling` suite caught two shape bugs in the first, 1-D-only
      line-factor route: empty rows (a zone with no reflection) raised
      instead of returning empty arrays, and a length-1 row that NumPy
      broadcasts reached the twin. Both cases have tests.
    - **N-D broadcasting.** The line-factor and recoil twins now take
      scalars and float64 arrays of any shape and strides, and broadcast
      them with NumPy's rules in Rust, reading zero-stride views without
      materializing them (`recoil.rs`: `BcastGrid`, `BcastArg`). The 2-D
      production calls in `_batched.py`, `zone_pxr.py` and
      `brem_lattice_share.py` now route.
      - `_line_recoil_terms` returns `inv_E` on `gamma`'s own shape, as the
        reference does.
      - A new twin computes `_polarization_terms` (`polarization.rs`). It
        routes only when both of its results share one broadcast shape.
        The inline copy in `_batched_coherent_block` now calls it.
      - Benchmark at `nb = 64`, `N_g = 1024`: line factors 0.97 ms with
        NumPy against 0.35 ms in Rust; polarization terms 0.28 ms against
        0.31 ms. Both twins copy every input before releasing the GIL.
      - Bit-identical on every production shape pattern, on 0-d, empty,
        strided and zero-stride inputs, and on special values. The
        `spectrum`, `spectrum-coherent`, `spectrum-brem` and `channeling`
        suites give identical failure sets on both backends.
  - **Line-routing cleanup.** The CPU native dispatch now lives in
    `cxr/_native_line.py`, so `_batched.py` (1,242 lines) and `_kernels.py`
    (1,250) stay within their budgets with no `# fmt: skip`. The
    `_in_medium_kinematics` `delta_tab` bracket and gather route too, and
    `line_interp.rs` bounds through the calibrated signed-zero site.
  - All of it is bit-identical. The spectrum suites give the same results on
    both backends (`spectrum` 1,253 passed, `spectrum-brem` 233,
    `spectrum-coherent` 199), and the Cu case's output arrays match (see the
    complete-case table above).
- **Channeling (P5 start, bounded parity per decision 10):** a profile of
  the planar `channeling-demo` (17 MeV, 2 µm Si (1-10), 200 histories)
  showed that 14.4 s of its 26.4 s warm call was `DensityMatrixSolver._jump`.
  It is called once per line column by `emission_lines` to build the
  coherence-transfer generators, and each call reads back one entry per
  member block.
  - **Coherence transfer** (`crates/pyrite-quantum`, `coherence.rs`; routed
    through `channeling/_coherence.py` and `_native_emission.py`). With a
    single source block, the FFT round trip along the cells is a circular
    shift of `Kc = ifft(cell_kernel, axis=0)`. Each needed entry is
    therefore one `n_grid²` bilinear form instead of a full jump. The
    algebra checks against `solver.jump` to 1.3e-15, and the entries hold
    rtol 1e-12 against the reference (worst 5.2e-16). The demo's warm call
    under `rust` went from 25.8 s to 9.7 s.
  - **Faddeeva `w(z)`** (`pyrite-special/src/faddeeva.rs`): a port of S. G.
    Johnson's MIT Faddeeva package as SciPy vendors it. The Chebyshev
    tables were recovered from the installed SciPy binary. It is bit-exact
    to `scipy.special.wofz` on this build (0 ULP over 2.25 million
    arguments in every region) and gated on the `scipy` rounding site. It is
    as fast as SciPy per call (4–9% slower), so its value is the coming
    Rust spectrum assembly.
  - **Emission assembly** (`pyrite-quantum`, `emission.rs`). `rates`
    computes every line's yield in one call from a member CSR cached on the
    catalog. `kind_spectra` sums the line, capture and free-free spectra in
    one call: complex Voigt profiles through the bit-exact `wofz`, and
    Lorentzians through NumPy's scaled complex division, in parallel over
    energies and gated on the `scipy` site. Python keeps `LineGroup.modes`
    (small matrix products). Worst errors: rates 6.7e-18 (rtol 1e-13),
    spectra 7.2e-15 to 2.7e-14 (rtol 1e-12). The demo's warm call under
    `rust` went from 12.2 s to 3.6 s.
  - The `quantum` (958 passed) and `channeling` (272 passed) suites give
    identical pass/fail sets on both backends, with the same 2 and 1
    known failures.
  - Demo timing, measured with nothing else running:

    | | `numba` | `rust` |
    |---|---:|---:|
    | First call (cold) | 38.19 s | 8.15 s |
    | Warm call | 27.52 s | 3.50 s |

    The CXR, bremsstrahlung and characteristic arrays are bit-identical.
    The channeling spectrum (460 bins) differs within the bounded class:
    at most 3.2e-14 relative per bin, 1.3e-14 of the peak, and 7e-16 in
    its sum. Under `rust` only six scalar stream-key Numba helpers still
    compile (0.09 s).
  - **Density solver** (`pyrite-quantum`: `density.rs`, `bloch.rs`,
    `expm.rs`, `propagator.rs`; dispatch in `channeling/_native_density.py`).
    Uses `faer` 0.24.4 and `rustfft` 6.4.1.
    - A frozen `QuantumDensityStepper` owns the slot-restricted jump
      operators of one basis and is cached beside them. `propagate` calls
      it once per Strang step on the CPU. Each block's products run
      sequentially in `faer`, with parallelism over blocks, and the
      cell-axis FFTs are parallel over grid points.
    - With a jump-source observer, the stepper also returns the step's
      source. Runs with and without an observer stay bit-identical under
      `rust`, as the existing test requires. CUDA keeps the reference step.
    - `_basis` and `transverse_states` use `faer`'s Hermitian
      tridiagonal-QR eigensolver. Eigenvalues are re-evaluated as Rayleigh
      quotients against the Hamiltonian and re-sorted.
    - `_propagators` uses a port of SciPy 1.18.1's complex `expm`: the
      Padé order selection, the norm estimates (Reference LAPACK `ZLACN2`
      for large matrices) and the triangular squaring corrections.
    - Worst errors against the reference:
      - eigenvalues: 8 ULP of the spectral radius; 29 ULP for an individual
        level where LAPACK splits a doublet;
      - eigenvector projectors: 4.9e-12;
      - `expm`: 4.7e-14; half steps: 1.1e-15;
      - one depth step: 7.3e-14; a full `propagate`: 1.2e-14.
    - Output bits do not depend on the thread count.
    - Warm production size (H64, 32 cells, 200 steps of 15.625 Å, four
      threads):
      - `_basis`: 109.7 ms → 21.6 ms;
      - `_propagators`: 8.1 ms → 3.5 ms;
      - `propagate`: 70.1 ms → 39.1 ms per step.
      On the demo solver (H16, 16 cells), `propagate` takes 7.7 ms → 4.7 ms
      per step.
    - `quantum` (1,056 passed) and `channeling` (272 passed) keep
      identical failure sets on both backends.
  - Remaining warm profile under `rust` before the density solver and the
    line-factor slices (4.09 s profiled):
    - zone PXR, 1.70 s: `henke_dispersion` 1.28 s, almost all of it xraydb
      decompressing and JSON-decoding its Chantler rows on each of 1,212
      calls (0.68 s LZMA, 0.31 s JSON);
    - `channeling_spectrum`, 2.02 s:
      - density `propagate`, 0.67 s (`_jump` 0.35 s);
      - `_propagators`, 0.23 s (`expm` 0.17 s, 1,296 calls);
      - `_spectrum_modes` packing, 0.39 s;
      - `kind_spectra` twin, 0.08 s;
    - the photon cross-section host sum, 0.26 s.
  - **Line-group modes** (`emission.rs`, `quantum_emission_modes`). The
    static group data (members, kinds, amplitudes, eigenvalues, right and
    left eigenvectors, `hbar v` and the strength-weighted gamma exponents)
    is packed once per catalog. It sits in one cached pack, beside the
    rate members, behind the existing cache line of `emission.py`. Each
    `kind_spectra` call computes every group's modes in Rust and feeds
    them straight to the spectrum twin. `_spectrum_modes` stays as the
    reference. `quantum` (1,081 passed) and `channeling` keep identical
    failure sets on both backends.
- **Chantler f′/f″** (`pyrite-materials`, `chantler.rs`; routed in
  `materials/atomic.py`). This is xraydb 4.6.1's `_from_chantler` for both
  columns:
  - the window trim and the `1e-99` floor;
  - SciPy 1.18.1's FITPACK `curfit` (interpolating `s = 0` path), `fpbspl`,
    `fpgivs`, `fprota`, `fpback` and `splev` for f′;
  - NumPy's `arr_interp` in log-log for f″.

  The element's node arrays are read once through xraydb's own row cache,
  so the per-call LZMA and JSON decoding is gone. Three new calibrated
  sites (14 in all):
  - `scipy_fitpack`: FMA contraction in the FITPACK C translation;
  - `numpy_log` and `numpy_exp`: libm on this build. With the bit clear
    the Rust form is a NaN sentinel, so the site verifies only where libm
    reproduces NumPy's SIMD or libm loop.

  It routes only with all four sites verified (with `numpy_interp`) and a
  known xraydb version. It is bit-identical to xraydb on this build.
- **Axial production case** (`axial-prod`: 5 MeV, 32×32 grid, 1,000 Å,
  1,000 histories, two cached solvers), warm under `rust`:
  - 169 s before the fixes below:
    - the TDS dissipator build, 63 s (328,000 `np.interp` calls in
      `_potential`);
    - the OAM projection, 42 s (`_fourier_basis` 22 s);
    - `axial_profile`, 20 s;
    - the axial eigensolves, 14 s.
  - The `rust` route of `bonding_charge_correction` re-packed the whole
    bonding table into arrays on each of 360,000 calls. That took 19 s,
    against a dict lookup under `numba`. It now packs once per table
    object (`_structure_factors._packed_bonding_table`).
  - `_tds_transform` depends only on (element, `a2`, `k`) and the
    potential, but each of the 308 dissipator builds recomputed it. It is
    now memoized on the exact inputs and the current `_potential`, and
    returned read-only.
  - `CylindricalProjection` caches its polar nodes and Fourier bases per
    angular node count; they depend only on the disk and the grid.
  - These three bit-identical changes take the warm run from 169 s to
    48 s. What remains:
    - the OAM einsums, 17 s;
    - the axial eigensolves, 13 s (78 `eigh` calls);
    - the axial MCWF step loop, about 12 s beyond its observations;
    - the dissipator build, 4.5 s.
  - **OAM disk interpolation** (`pyrite-quantum`, `disk.rs`;
    `channeling/_native_vortex.py`). A frozen `QuantumDiskInterpolator`
    owns `ex` and `ey`. It is cached as a fifth entry of the projection's
    per-`n_theta` basis tuple and replaces the two einsums of `harmonics`
    with one `faer` product over fixed 16-row blocks, then row contractions.
    `fft2`, the tilt phase and the angular FFT stay in NumPy.
    - Worst norm-relative error of `harmonics`: 6.5e-16 (bound 1e-12).
    - Bits do not depend on the thread count.
    - At production size (32×32 grid, 48 radial and 128 angular nodes) a
      call takes 4.2–4.6 ms with NumPy and 0.66–0.70 ms in Rust.
  - **Axial MCWF stepper** (`pyrite-quantum`, `axial_step.rs`;
    `channeling/_native_axial.py`). A frozen `AxialStepper` owns the
    potential phase, the norm scale and cached `rustfft` plans. Its
    `advance` runs a batch's split steps until the record target or the
    first step at which a live electron reaches its jump threshold.
    - `_run_cpu` then handles the crossings exactly as before. Jumps,
      hooks, observations and the RNG draw order stay in Python.
    - Dead rows are returned untouched, which matches the reference
      because `_run_cpu` keeps them at zero.
    - Worst errors: the spectra 4.0e-15 at the production shape, a full
      `run` 1.4e-15. Event sequences, sink depths and jump histories are
      identical across backends.
    - Per history at production size: 2.7–3.9 ms → 1.4–2.3 ms without the
      OAM observable. With it, before the OAM twin landed, 19.8–22.0 ms →
      18.0–18.4 ms.
  - **Hermitian eigensolver** (`bloch::hermitian_eigh`,
    `quantum_hermitian_eigh`). The `faer` solve of `bloch.rs` is now a
    public function that the Bloch basis and `axial_states` share:
    - tridiagonal QR below size 192, divide and conquer above;
    - `Par::Seq`, because the workspace builds `faer` without `rayon`, so
      bits never depend on `threads`;
    - Rayleigh-quotient eigenvalues, re-sorted.

    The fibre case's matrices are 361×361 (`max_order = 9`). Worst errors:
    20 ULP of the spectral radius on eigenvalues, 1.3e-10 on degenerate
    projectors, 6.4e-10 rtol on `|psi|^2`. Per call at 361: 61 ms → 42 ms.
    The line catalog's matrices are 625×625 (`max_order = 12`), where the
    sequential solve only ties NumPy's multithreaded LAPACK.
  - With the OAM twin, the stepper and the eigensolver merged, `axial-prod`
    runs in 30.5 s warm (169 s at the start of the axial work, 48 s after
    the three caches). Measured with an agent building in parallel.
    - The 78 eigensolves (14 s) now lead. Two of the three catalog solves
      read only band-edge eigenvalues, so an eigenvalues-only native path
      is in flight.
    - Then: the stepper 4.0 s, the dissipator build 4.4 s, the OAM
      interpolator 2.2 s, and the bonding lookups 2.4 s (360,000 Python
      calls).
  - **Eigenvalues only** (`bloch::hermitian_eigvalsh`,
    `quantum_hermitian_eigvalsh`). The line catalog's two band-edge solves
    go through the private `_axial_energies`. It returns
    `np.linalg.eigh(H)[0]` under `numba`, so the reference bits are
    unchanged, and the values-only `faer` solve under `rust`.
    - Without eigenvectors there is no Rayleigh refinement: worst 650 ULP
      of the spectral radius (523 on axial matrices; bound 1,024). That is
      about n·ε at n = 625, or 1e-10 eV, far below the catalog's 1e-6 eV
      degeneracy tolerance.
    - At 625: 62 ms per solve (NumPy `eigvalsh` 85 ms, `eigh` 161 ms).
      `axial_line_catalog`: 501 ms → 334 ms.
  - **Planar MCWF** (`pyrite-quantum`, `mcwf.rs`;
    `channeling/_native_mcwf.py`). One call runs `MCWFSolver.run`.
    - Each electron owns a NumPy-compatible Philox stream keyed through
      `mcwf_stream_key`, with the reference's draw order. The draws are
      bit-identical to `_rng(seed, e)`.
    - Stopping recomputes the basis and half-step propagators natively at
      the deterministic reprojection steps.
    - Electrons run in parallel. Cross-electron reductions fold fixed
      chunks in index order.
    - Fates are identical to the reference (jump counts, entry flux,
      dechanneling electrons and depths), and statistics agree to about
      1e-15. MCWF matches the density solver within 3 SEM.
    - Per electron at Si (110), 17 MeV: 0.52 → 0.10 ms (8 cells, H16,
      80 steps) and 4.44 → 0.43 ms (16 cells, H24, 160 steps). Jump counts
      are the same on both backends.
  - **Reference workloads after this round**, measured with nothing else
    running:

    | Case | `numba` first / warm | `rust` first / warm |
    |---|---:|---:|
    | Cu 30 keV photon case | 18.74 s / 8.21–8.54 s | 5.97 s / 5.53–5.57 s |
    | Channeling demo | 33.88 s / 24.90–26.20 s | 5.08 s / 1.53 s |
    | Axial production | 45.08 s / 42.94 s | 24.81 s / 23.82 s |

    - The `numba` axial time includes today's backend-neutral caches.
      Before them, the same case ran 169 s under `rust`, mostly in the
      redundant work removed above.
    - Photon case: all six arrays are bit-identical across backends.
    - Channeling demo: the channeling spectrum differs by up to 2.1e-7
      per bin (2.4e-8 in its sum). With only the Bloch basis back on
      LAPACK this falls to 3.3e-14. The `faer` eigensolver picks a
      different basis inside near-degenerate subspaces, and the emission
      catalog sees that at 1e-7, far below the demo's statistical noise.
    - The bremsstrahlung, characteristic and incoherent CXR spectra
      differ at 1e-15. With the native density pieces disabled they are
      bit-identical again: the bounded channeling solve reaches them
      through the dechanneling handoff, while their own twins stay
      bit-exact.
    - Axial production: the physics arrays differ within the bounded
      class. Surviving fractions, bin counts and grids are identical.
  - **Bonding lookups in `axial_profile`.** The zone rows are integers,
    for which `bonding_charge_correction` is an exact table lookup.
    `axial_profile` now reads the table directly instead of making about
    13,000 calls per profile. It is bit-identical on both backends
    (31,250 rows checked).
  - **Axial round two (2026-11-28).** The `axial-prod` profile under
    `rust` (23.8 s) put the line catalog first (9.3 s, of which 7.8 s in
    the 78 eigensolves), then the dissipator build (4.4 s over 308 builds),
    the stepper (4.0 s, already native), the TDS jumps (1.35 s) and the
    repeated `axial_profile` (1.1 s).
    - **Dissipator build** (`axial_dissipator.rs`,
      `channeling/_native_axial_dissipator.py`; Codex). `axial_dissipator()`
      assembles both mechanisms natively: the electronic density placement,
      Gaussian transform, fold and damping table, and the TDS phase spectra,
      oversampled variances, base rates and spectra, full diagonal and
      clamped sink. The table lookups (`_potential`, the memoized
      `_tds_transform`, the electronic quadrature) stay in Python. Worst
      relative L2 error per field 2.9e-14 (the sink; bounds 2e-15 to
      5e-14); the damping table and phase spectra are bit-identical. One
      production build: 11.4 ms → 1.6 ms.
    - **Catalog solves and orbitals** (`axial_catalog.rs`; Mistral). The
      catalog's three 625×625 solves (`k = 0` with vectors, two band edges
      values-only) run concurrently in one call, each bit-identical to its
      single call. Level orbitals are synthesized natively from only the
      levels' eigenvector columns (summed level densities within 1.4e-14).
      Under `numba` the code path is unchanged. A catalog: 0.66–0.83 s
      (`numba`) → 0.22 s.
    - **TDS jump kernels** (Codex). `tds_weight_spectrum`, `tds_weight`,
      `tds_weight_envelope` and `tds_phase` route inside the
      `AxialDissipator` methods; the draws, their order and the rejection
      loop stay in `_tds_jump`. The envelope keeps its lattice, `reach`
      widening and Lipschitz slack, and stays an upper bound of the
      reference weight. Worst errors 2.7e-15 (spectrum), 3.6e-15
      (weights), 1.9e-15 (envelope). A seeded run reproduces every jump,
      source, accepted offset and sink depth.
    - **Shared axial profile.** `apps/axial_channeling._catalog` takes its
      profile from a private `lru_cache` keyed like `_catalog` itself, so
      the 26 catalogs of a run share one energy-independent profile
      instead of rebuilding it (bit-identical; nothing mutates a profile).
- **Coherent dispersion splines (P2, bit-exact; `pyrite-materials`,
  `spline.rs`; `montecarlo/spectrum/_native_dispersion.py`; Codex).**
  `CoherentDispersionLaw` builds each atom's cubic and its two derivatives
  from Rust coefficient arrays (`PPoly.construct_fast`, so the certificate
  code is unchanged) and evaluates f1 natively. The twins reproduce SciPy
  1.18.1: the not-a-knot knots, Dierckx collocation, LAPACK `dgbtf2`/`dgbtrs`
  with OpenBLAS's `dger`, upper `dtbsv` and short `daxpy` tails, FITPACK
  `splev`/`splder` for `PPoly.from_spline`, and `_ppoly.evaluate`.
  - Three new calibrated sites: `scipy_spline_collocation` and
    `blas_spline_band` calibrate to fused here, `scipy_ppoly` to plain;
    `scipy_fitpack` gained a `splder` probe. Each probe's two Rust forms
    differ, so a platform that matches neither falls back to SciPy.
  - Bit-identical on 788 spline cases (4 to 200 nodes). For HOPG and WSe₂
    the fingerprint, breaks, phase values, certificates, slope jumps and
    bands match across backends.
  - New notices: an OpenBLAS section (the project's BSD-3 license and the
    University of Texas BSD-2 headers of `ger.c` and `tbsv_U.c`, checked
    against v0.3.34) and the LAPACK band routines under Reference LAPACK.
- **BremsLib reduced-energy splines (P2, bit-exact; `spline/reduced_energy.rs`,
  `_native_bremslib.py`; Codex).** `refine_reduced_energy` computes every
  row's inserted sub-node SDCS in one native call, and `_repair_born` takes
  its not-a-knot `CubicSpline` values natively. Born-row selection, the
  `PhysicsFallbackWarning`, log/exp and the angular-shape mixing stay in
  Python. The twins cover `CubicSpline` for every `n >= 2` (LAPACK `dgtsv`,
  the dense and symmetric three-node solves through OpenBLAS's GETF2/GETRS
  and POTF2/POTRS paths), cubic `BSpline` evaluation, and the weighted QR
  `make_lsq_spline` (Dierckx `data_matrix`, `qr_reduce` with `dlartg`
  rotations, `fpback`).
  - Eight new calibrated sites. All calibrate to fused here except
    `blas_spline_cholesky` (plain). `numpy_scalar_square` reproduces NumPy's
    scalar `x ** 2` through libm `pow`, which differs from `x * x` by one ULP
    on some inputs.
  - All 42 released BremsLib elements stage byte-identical tables on both
    backends; 4,720 `CubicSpline` cases and 200 weighted QR fits match
    SciPy bit for bit. A boron fixture covers every `T1` regime, the
    repaired zero Born value and an unrepairable one with its warning.
  - Notices: SciPy's `_cubic.py`, `__fitpack.h` and solver dispatch, LAPACK
    `dgtsv`/`dlartg`/`dgesv`/`dpotrs`, NumPy's `scalarmath.c.src`, and seven
    more OpenBLAS drivers whose University of Texas headers were checked
    against v0.3.34 (the getrs driver is `getrs_single.c`, built as
    `getrs_N_single`).
- **Shared rayon pool cache and borrowed inputs (Mistral).** The new crate
  `pyrite-parallel` holds the one process-wide pool cache and the
  `for_each` helpers that `pyrite-quantum` and `pyrite-spectrum` duplicated;
  their `parallel` modules re-export it, and the per-electron transport core
  and the continuation copy take their pools from it instead of building one
  per call. The cheap elementwise spectrum bindings (`spectrum_host_*` line
  factors, recoil terms, polarization terms and mean transmission;
  `spectrum_line_bracket`, `interp_index`, `line_gather`, `interp_gather1d`)
  now borrow C-contiguous inputs and run with the GIL held, which is safe
  because their rayon workers never touch Python. Per call at production
  sizes: line gather 53 → 27 µs, interpolation index 43 → 23 µs, polarization
  terms 15 → 12 µs. Bit-identical: every parity test passes unchanged.
- **Crystal reflection setup (P2, bit-exact; `crystal.rs`,
  `materials/_native_reflections.py`; Codex, finished by Mistral after Codex
  ran out of usage).** `reflection_coupling_tables` (the per-reflection loop
  and the table assembly) and `_reflection_families` (enumeration, `g`,
  Debye–Waller, the structure-factor sum and `metric`) run natively; the
  xraydb form-factor lookups and the final grouping stay in Python.
  - Two new calibrated sites, both fused here: `numpy_complex_abs` (NumPy's
    contiguous complex `abs` takes a scaled square root with an FMA, not
    libm `hypot`) and `numpy_complex_rhs_elision`. From 256 KiB (16,384
    complex values) NumPy reuses the right-hand temporary of
    `stored * temporary` as the output and calls the loop with the operands
    reversed; complex multiply is not bit-commutative on this build, so the
    twin follows the reversed order above the threshold. The probe checks
    buffer reuse at 16,383 and 16,384 elements.
  - Bit-identical at every size: 672 tests per backend, including MoS₂ on
    both sides of the threshold and the full production enumeration
    (769,554 candidates). The coupling tables of 8,192 reflections × 8,090
    energies: 790 → 192 ms. `_reflection_families` is dominated by the
    Python grouping on both backends (1.02 → 0.94 s at full size).
  - All 27 sites calibrate on this machine; two are plain (`scipy_ppoly`,
    `blas_spline_cholesky`), and `test_legacy_mask` now names them.
- **Batched CXR block fusion (P4, bit-exact; `pyrite-spectrum/src/cxr_block.rs`;
  Mistral).** Two host NumPy chains of the batched line scorer each run as
  one native pass under `rust`: the in-medium resonance root
  (`_in_medium_kinematics`: three fixed-point passes, the bracket and gather
  twins, the settled test and NaN rejection; all three callers route through
  it) and the two-polarization amplitude (`_line_amplitudes`: polarization
  terms, quantum line factors and the `|A|^2` tail, with or without the
  PXR/CBS components). They reuse the existing per-element twins in the
  reference order, with no `mul_add`. The CuPy `_fused` branches stay first.
  - Bit-identical on random and edge inputs, on real `mos2_5mev` blocks and
    on the photon case's spectra (same digest with the fusion on or off).
  - `mos2_5mev` under `rust`: the root 20.7 → 8.6 s and the amplitudes
    17.8 → 6.1 s over 583 blocks; per block call 9× and 8× faster than the
    NumPy chain. The photon case warm: 4.94 → 4.39 s.
  - `test_delta_tab_route_routing` (a selector test of this port) now
    expects one fused call where it counted the per-pass twins.
- **Sine integral (P4, bit-exact; `pyrite-special/src/sici.rs`; Mistral).**
  A twin of SciPy 1.18.1's xsf `sici` (both outputs, every branch: the power
  series to 4, the rational fits split at 8, `±0`, infinities and NaN
  payloads), with its Horner steps on the existing `scipy` site, which
  discriminates here (813 of 21,000 `Si` values change with the bit
  cleared). `si_minus_half_pi` in the host bin-mean quadrature routes its
  `sici` call through it; the asymptotic branch stays NumPy. Bit-identical
  on about 97,000 points.
  - Pre-existing, not from the port: `cxr/_sine_integral.py` (the CUDA and
    Numba evaluator) pins `GD8[0] = 1.68548889811011640017` from an older
    xsf revision, while the installed SciPy's xsf compiles
    `1.6854889881101165`. They differ in the seventh significant digit, not
    by rounding. That evaluator is a within-tolerance path, not a SciPy
    twin, but the coefficient should be checked against upstream.
- **Detector SciPy calls (P6, bit-exact; `pyrite-special/src/spence.rs`,
  `minimize.rs`; `detectors/_scipy.py`; Codex).** Under `rust` the detector
  package no longer calls SciPy: `optical_phase_retrieval` takes a twin of
  xsf's Cephes `spence` (bit-identical on 110,021 inputs); both optical CTR
  fits take a port of SciPy's bounded Brent minimizer
  (`_minimize_scalar_bounded`), which calls the Python objective back with
  NumPy `float64` trial points and reproduces `x`, `fun`, `nit`, `nfev` and
  the whole evaluation sequence; the CTR confidence intervals use the
  existing `brentq` core through a callback binding; and `grating_image`,
  `timepix_response` and the grating blur take the existing `ndtr`, `erf`
  and Gaussian-filter twins. `tests/detectors/` has the same single
  failure on both backends (a pre-existing acceptance identity pin).
- **Channeling special functions (P5, bounded; `pyrite-special` modules
  `bessel.rs`, `airy.rs`, `polynomials.rs`, `voigt.rs`;
  `channeling/_native_special.py`; Mistral, merged and finished by hand).**
  Under `rust` the channeling code takes `j0`, integer-order `jv` and
  `ive`, `eval_hermite`, `eval_genlaguerre`, `Ai` and `voigt_profile` from
  Rust: the Lindblad kernels (`operators.py`), the entry-state constructors
  (`states.py`), the emission line shape and `quantum/_longitudinal.py`.
  The implementations are original (series, Chebyshev fits generated at
  high precision, recurrences and asymptotic expansions; `voigt_profile`
  builds on the existing `wofz`), each checked against SciPy over its
  callers' ranges with bounds in `tests/test_native_special_functions.py`.
  The merge fixed two defects: the dispatch now passes C-contiguous inputs
  while keeping scalars 0-d, and the binding reserves its output before
  releasing the GIL instead of panicking on allocation failure.
- **Peak finding for result metrics (bit-exact; `pyrite-core/src/peaks.rs`;
  Codex).** `results/metrics.py`'s `find_peaks`/`peak_widths` calls route
  to a twin of SciPy 1.18.1's Cython paths (plateau midpoints, the height,
  prominence and width filters, unrestricted prominence scans and the
  half-prominence interpolation), keeping property order, dtypes and
  `PeakPropertyWarning`. A new site, `scipy_peak_width`, covers the
  contracted half-height. Bit-identical on every property and the three
  metrics.
- **Window reducer A/B.** On 12 captured `mos2_5mev` calls (up to 329,000
  lines against 400 grid points, 11 threads, nothing else running) the
  reproducible reducers tie: Numba 1.11 s, Rust 1.07 s, bit-identical. The
  85.5 s against 60.8 s of the audit came from different load.
- **`pyrite-spectrum`:** the CPU kernels of `cxr/_vector_sin.py`,
  `_bin_mean_jit.py`, `_cpu_reduce.py`, `_node_window.py`, `_fourier_host.py`,
  `_population_tail.py` and `_brem_cpu_fused.py`. Every `prange` loop writes
  only its own outputs, so the sequential port is exact for any thread count.
  The fast-math window reducer matches its Numba twin bit for bit on this host:
  its `mul_add` sites follow the `contract` flags in Numba's LLVM IR. It is
  documented as bounded parity, because the contraction choice is
  host-dependent. Under `PYRITE_KERNEL_BACKEND=rust` the 12 production call
  sites of these kernels (in six modules) dispatch to the Rust twins.
- **Photon samplers and navigation:** `photon_sampling.py`; the Rayleigh and
  Compton samplers of `photon_scattering.py`; the first-interaction navigation
  of `photon_navigation.py` (layer and oriented-box intervals, collision
  distances, scene first interactions); the photoelectric sampler; and the
  atomic-relaxation cascade, including CPython `math.fsum` rounding. They
  consume explicit uniform sequences and report the draws they used. The EPDL
  and EADL tables stay Python-built.
- **Pair production and annihilation:** the Bethe-Heitler pair and Heitler
  annihilation samplers with their lineage keys and row optical depth. Samples
  and the post-call Philox state are bit-identical across 36 keys, including
  rejected draws and threshold fallbacks.
- **`pyrite-materials` (P2 start):** the crystal numerics of
  `materials/crystal.py` and `_structure_factors.py` from plain numbers:
  - direct lattices (all five branches), the reciprocal basis and vectors;
  - `beta_from_Ee`, `g_mag` and Debye-Waller;
  - structure-factor accumulation, scalar and array `chi_g`, and the bonding
    corrections.

  Form factors and decoded records stay Python-supplied. 13,618 comparisons
  over the packaged catalog are bit-identical. This build fuses NumPy's
  complex multiply and three-term `dot`, so the port uses unconditional
  `mul_add` there. That must get a cfg gate (decision 5) before Linux use.
- **`pyrite-core` (P1 start):** the continuum energy-grid node generation of
  `_continuum_grid.py` from plain mark data:
  - `_exp_series` and the constants built from it;
  - the deterministic geometric nodes and `geometric_continuum_grid`
    (NumPy's `geomspace`, `linspace` and `logspace` chain);
  - mark merging, splitting and refinement;
  - the refined and automatic grids.

  The material lookups stay Python. Nodes are bit-identical on this machine.
  The libm-free part is portable, but `np.geomspace` calls libm `log10` and
  `pow`, so the geometric baseline is libm-dependent on other platforms (Rust
  calls the same libm here).
- **Photon history queue:** the CPU path of
  `photon_histories.track_photon_histories` runs in Rust under
  `PYRITE_KERNEL_BACKEND=rust`. It covers the lineage-keyed queue, per-flight
  Philox generators, all five interaction channels, relaxation, pair
  conversion, the fsum ledgers and the aperture hits. Python validates the
  inputs, packs the scene's tables into one flat bundle
  (`_photon_history_tables.py`) and wraps the returned columns; CUDA stays
  Python. Eleven end-to-end cases are bit-identical in every column. The
  photon-history modules and their consumers give identical results on both
  backends (137 passed). On a warm synthetic scene of 1,960 photons the
  median of seven runs was 217.5 ms in Python and 4.5 ms in Rust.
- **Energy-grid numerics (P6 start, in `pyrite-core`):** 32 functions:
  - bounds and lattices (`coverage_energy`, `margined_stop`,
    `wide_brem_grid`, ...);
  - ladders and Richardson acceptance;
  - spectrum and bandwidth reductions, using NumPy's pairwise sum and
    `searchsorted` probe order;
  - float32 precision diagnostics.

  They are not wired into the package; artifacts and identity are unchanged.
  The log-log fit still calls NumPy's LAPACK solve from the binding.
  Simulation callbacks, catalog lookups, fingerprints and artifact encoding
  stay Python.
- **`pyrite-detectors` (P6):** the EDS response of `detectors/response.py`,
  covering window efficiency (with the Henke coefficients passed in) and
  `convolve_detector` on both paths, plus the numeric parts of `_si_sensor.py`
  and `_tabulated.py`.
  - `gaussian_filter1d(mode="constant")` follows SciPy's `NI_Correlate1D`
    symmetric-kernel order, read from the disassembled `_nd_image` binary
    (scalar pair loop FMA-contracted, vector loop not).
  - The non-uniform path follows OpenBLAS `dgemv`/`dgemm` FMA order up to
    512 nodes. Several spectra on a wider non-uniform grid raise rather than
    return unverified bits.
- **Suites with every pinned table:** after `pyrite tables fetch` (186/186
  verified, 264 MB), every suite gives identical pass/fail sets on the Numba
  and Rust backends:

  | Suite | Passed on each backend |
  |---|---:|
  | `transport` | 2,143 |
  | `transport-collisions` | 1,025 |
  | `transport-cascades` | 243 |
  | `transport-runner` | 603 |
  | `spectrum` | 1,227 |
  | `spectrum-coherent` | 199 |
  | `spectrum-brem` | 233 |

  The 162 tests that fail fail on both backends.
  - 153 need the `hopg` ELSEPA muffin-tin table, whose key is
    platform-dependent on `main` (#1502). The key hashes a density computed
    from gemmi's cell volume. This gemmi build fuses multiply-adds, which
    moves the volume and density by one ulp, so the code asks for
    `573dc5cd...` while the release (built without fusion) holds
    `44461d55...`.
  - 4 call the Linux-only `sched_getaffinity` or `/proc/self/fd`.
  - 4 expect a warning this machine never emits.
  - `test_vector_sin_bits_are_pinned` has an x86-pinned digest; out-of-range
    float-to-int conversion differs on arm64.
- **Totals:** 740 parity tests and 224 selector tests pass (2 parity tests are
  slow and pass). `cargo fmt`, `clippy -D warnings` and `cargo test` are clean.
  The repository gates pass: `check-lines`, `complexity --check`,
  import-linter, `api check` and the dev tests.
- **Agents:** the local model failed three bit-exact slices (stalls, then a
  64k-context overflow); Codex and Mistral did the rest.

Decisions taken on the way:

1. **Error model.** Numba's default `error_model='python'` raises
   `ZeroDivisionError` on a float division by zero; Rust yields IEEE values.
   The core reproduces the exception with checked divisions
   (`CoreError::ZeroDivision`). Standalone kernels return `Option` or `Result`
   where a core can reach the case and document the rest.
2. **FMA contraction.** Numba never contracts. Some C-compiled references
   do on this build (Clang's default `-ffp-contract=on`): NumPy's ziggurat
   wedge, and SciPy/xsf. Every such site now goes through the crate
   `pyrite-reference`; decision 8 says how a platform picks its rounding.
3. **Binding conventions** (from an independent review):
   - exports are lowercase snake_case with a family prefix;
   - multi-dimensional arrays must be C-contiguous, because rust-numpy's
     `as_slice` also accepts Fortran order;
   - inputs are copied before the GIL is released, and in-place outputs are
     written back while it is held.
4. **Notices.** `THIRD-PARTY-NOTICES.md` now covers the NumPy, SciPy,
   xsf/Cephes and PCG adaptations.
5. **NumPy's compiled internals are part of the reference.** Host code that
   calls BLAS or a contracted NumPy C loop is mirrored as this build computes
   it: `np.linalg.norm` of a 3-vector goes through `ddot` as nested FMAs, and
   `np.interp` fuses its interior step. Scalar `x ** 2` calls `pow`, while the
   array form multiplies. The same holds for `minimum`/`maximum` on
   opposite-signed zeros. These sites go through `pyrite-reference` as well
   (decision 8).
6. **Numba raises, Rust errors.** Where the Numba core would raise
   (`ZeroDivisionError`, an index error, a non-chunkable Poisson mean), the
   Rust core returns a `CoreError` and the binding raises; nothing panics.
7. **Tests that intercept Numba cores pin the Numba backend**, so the suites
   can run under `PYRITE_KERNEL_BACKEND=rust` unchanged.
8. **Reference rounding is calibrated, per site, per process.** The crate
   `pyrite-reference` holds one switch per build-dependent behaviour: NumPy's
   random wedge, complex multiply, `np.interp` and signed zeros; SciPy's
   Cephes, Brent and `NI_Correlate1D`; BLAS `ddot`, `dgemv` and `dgemm`; and
   Numba's fast-math contraction. The first `rust` dispatch in a process runs
   `pyrite._util.native_reference.calibrate()` (0.8 s, then cached). It
   compares a discriminating probe of the installed library against both
   Rust forms and installs the one that matches. A site that matches neither
   is unreproducible, and every routed call site whose twin reaches it falls
   back to the reference (`native_rounding_verified(*sites)`). On this
   machine all 11 sites calibrate to the earlier hard-coded choices
   (`0x7ff`). The parity tests calibrate once per session, so they check the
   calibrated configuration on any platform.
   Rust unit tests that depend on a site run inside
   `pyrite_reference::with_mask` (behind the `test-util` dev-dependency
   feature), which sets the mask under one process-wide lock and restores it
   even on panic. `RUSTFLAGS="--cfg pyrite_reference_plain_default"` builds
   the tests with the plain (Linux) default, and all 161 pass both ways.
9. **Threads.** Rust kernels whose Numba twins are `parallel=True` take a
   `threads` keyword. The routed call sites pass `numba.get_num_threads()`,
   and `threads=1` never touches a rayon pool. Per-electron transport cores
   take `PYRITE_NATIVE_THREADS` (default 1). Output bits never depend on the
   thread count.
10. **P5 is bounded parity (decided 2026-11-27).** The channeling and
    quantum twins replace LAPACK, SciPy's `expm` and NumPy's FFT with `faer`
    and `rustfft`, so they cannot reproduce the reference bit for bit. They
    are held to the bounded class of §5.1:
    - per-quantity rtol or ULP bounds, documented beside each test;
    - MCWF within 3 SEM of the density solver;
    - the literature checks unchanged;
    - the physics baseline (floats rtol 1e-12) still passing under `rust`.

    The backend stays outside physical identity, as the device choice does
    (ADR-0017). Eigenvectors are compared up to phase and degenerate
    subspaces by their projectors. Every other family stays bit-exact, and a
    bit-exact twin may not be loosened by appeal to this decision. In a
    channeling case, outputs computed from the channeling solution (through
    the dechanneling handoff) inherit its bounded class even though their
    own twins are bit-exact. The check is to disable the native channeling
    pieces and recover bit-identity, as was done for the demo's
    bremsstrahlung, characteristic and CXR spectra.

**Reference workloads after round two (2026-11-28),** cold Numba cache per
backend, nothing else running:

| Case | `numba` first / warm | `rust` first / warm |
|---|---:|---:|
| Cu 30 keV photon case | 17.34 s / 8.00–8.03 s | 4.79 s / 4.31–4.39 s |
| Channeling demo | 34.88 s / 25.97–27.15 s | 4.64 s / 1.45–1.46 s |
| Axial production | 44.75 s / 42.46 s | 15.18 s / 14.24 s |

- Photon case: all six arrays bit-identical across backends, with the CXR
  block fusion, the shared pools and the borrowed inputs in place
  (5.53 → 4.31 s warm since round one).
- Axial production: 23.82 → 14.24 s warm from the dissipator build, the
  TDS jump kernels, the concurrent catalog solves and orbitals, and the
  shared profile. The physics arrays differ within the bounded class;
  surviving fractions, bin counts and grids are identical.
- Channeling demo: unchanged from round one (1.53 → 1.45 s), with the same
  bounded differences.
- Gate after the round: `cargo fmt`, `clippy -D warnings` and `cargo test`
  clean (196 tests under both rounding masks); 1,799 parity tests and
  2,161/2,163 selector tests pass; `check-lines`, `complexity --check`,
  import-linter and ruff pass. Ten suites have identical failure sets on
  both backends: `quantum` 2, `channeling` 1, `spectrum` 53, `materials` 11,
  `energy-grid` 35, `transport` 53, `transport-runner` 56, and
  `spectrum-coherent`, `spectrum-brem` and `xsgen` none. Every failure is
  environmental: the `hopg` ELSEPA table (#1502), Linux-only `/proc` and
  affinity calls, an x86-pinned digest, macOS path handling, and the axial
  SVD non-convergence.
- After the later slices (`sici`, detectors, channeling special functions,
  peak finding): `cargo test` passes 217 tests under both rounding masks;
  2,225/2,228 selector tests and 36 special-function tests pass; `quantum`
  and `channeling` keep their identical failure sets; the results,
  reference and notice tests (373) pass on both backends; `check-lines`,
  `complexity --check`, import-linter and ruff pass. All 28 rounding sites
  calibrate on this machine (mask `0xff6ffff`; `scipy_ppoly` and
  `blas_spline_cholesky` plain).

**Case audit (2026-11-28).** Every remaining `native_cpu_audit` case ran once
under `rust` with a cold Numba cache. None compiles a Numba kernel beyond six
scalar RNG-key helpers that `channeling/__init__` imports eagerly through the
transport kinematics (explicit signatures compile at import; nothing calls
them under `rust`). Six cases (`thin30`, `thin100`, `crystal300` and its
coherent and bin-mean variants) cannot run here: they need the `hopg` ELSEPA
table (#1502). Warm times under `rust` and `numba`, with agents building in
parallel for both:

| Case | `numba` | `rust` |
|---|---:|---:|
| `mos2_5mev` | 294 s | 199 s |
| `layered` | 41.3 s | 22.3 s |
| `transport-si300` | — | 2.8 s |
| `axial`, `photon`, `pair`, `eedl`, `bh`, `char-*` | — | under 0.1 s |

In `mos2_5mev` the windowed `sinc²` reducer took 85.5 s under `rust` against
60.8 s under `numba` (both the reproducible kernel; the default math mode is
`reproducible`). An A/B on captured calls (above) shows they tie; the gap was
load.

**Round three (2026-11-28).**
- `brentq` with tolerances, `ndtr`/`ndtri` and Cephes `k0`/`k1` (Codex).
  `special_brentq` takes `xtol`, `rtol` and `maxiter` with SciPy's checks,
  messages and error attributes. The shared `pyrite._util.native_special`
  routes the six remaining `brentq` callers (shell oscillators, the GOS
  density effect, hard-loss sampling, the fibre and jump unravelings, the
  jump instrument), every `ndtr`/`ndtri` caller (axial energy MCWF, energy
  ensemble, temporal radiation, mosaic tilts) and the finite-screen
  `k0`/`k1` (`pyrite-special::modified_bessel`, ported from xsf `k0.h`,
  `k1.h`, `i0.h`, `i1.h` and `chbevl.h`). All are bit-exact on the `scipy`
  and `scipy_brent` sites: each Bessel function over more than 163,000
  inputs covering every branch; the Brent roots and full evaluation
  sequences of the six real objectives and 2,048 more solves; each routed
  caller identical across backends.
- Planar record path (Codex). A native `spatial_density`
  (`quantum_spatial_density`, bounded: worst error 3.8e-16 of the peak
  density against a bound of 1e-12; bits independent of the thread count).
  `DensityMatrixSolver.propagate` now runs one native call per record
  interval when there is no stopping power and no jump observer, bit-identical
  to the per-step Rust loop. Zone solve: 0.88 → 0.60 s with the static basis
  cached, 2.31 → 2.09 s cold; the basis build now dominates.
- Photon attenuation memo. `_stack_tau` evaluates `mu(E)` once per distinct
  energy: zero-stride axes of a broadcast energy grid are dropped when the
  depth operands span them. Bit-identical on both backends. In the
  channeling demo the memo hashing fell from 0.264 s to 0.003 s, and the
  cross-section arrays from a median 499,162 points to 6,015.
- `scipy.signal` is imported only by the Numba fallback of the peak finder,
  no longer whenever `pyrite.results` loads.
- **Numba call census.** A pytest plugin (kept outside the repository) logs
  every Python-level Numba dispatcher call, and every compile, made while
  `PYRITE_KERNEL_BACKEND=rust`. Jitted code calling jitted code never passes
  through `Dispatcher.__call__`, so each logged call is a Python entry point
  that still reaches Numba. Run over all 15 domain suites with an empty
  Numba cache, it found entry points the audit cases never reach:
  - the LUT node stopping (`lut._evaluate_transport_nodes`), routed in this
    round to the existing bit-exact `stopping_spliced_compound`;
  - shell secondary directions (`shell_collision_world_directions`);
  - the coherent transverse spot (`beta_from_keV_scalar`);
  - the flight diagnostics (`batching._flight_diagnostic_summary`);
  - the layer-table crossovers (`build_layer_tables`);
  - `urban_loss_moments_keV`, `cone_split.weight_ladder` and
    `groove.first_surface_event`.

  Everything else it logged is intended: the six scalar stream-key helpers
  that compile at import (P9); the float32 prism exit and unverified-site
  `counter_normals` fallbacks; calibration probes; test-only kernels; and
  datashader's own Numba kernels when trajectories are plotted (a
  third-party use that keeps Numba installed even after P9).
- Census entry points routed (Codex, finished by hand after its plan usage
  ran out). Each goes to an existing bit-exact binding, plus a new
  `geometry_first_surface_event_scalar` for the groove facet search. Inputs
  where Numba raises on a zero divisor, and those outside the groove
  binding's period range, keep the Numba reference. The Mott screening
  table routes in its owner, `scattering._mott_alpha_table`, so every caller
  (layer tables, `_sample_cos_theta`, the package export) takes the Rust
  Browning totals. A census re-run over the five owning suites and `core`
  leaves only the intended rows above.
- `expm` callers (Codex, finished by hand). `channeling/_native_expm.py`
  routes square float64 and complex128 matrices to `quantum_expm`; a real
  input returns the contiguous real part. Empty, non-finite and subclassed
  inputs keep SciPy. Bounded: scaled Frobenius error at most 1e-12, observed
  at most 6e-16; the four callers' outputs agree to 5.6e-16 (the jump
  unraveling's waiting depth within 1e-9 by its bracketed inversion). The
  Brent caller test of the jump instrument now holds `expm` at SciPy's, so
  it still isolates the bit-exact solver.
- Student-t quantile (Mistral, third attempt; the first two spent their time
  on an incomplete-beta CDF and a stalled prototype). `special_t_ppf`
  handles integer `df` from 1 to 1,000. It uses closed forms for 1 and 2, and
  otherwise the exact A&S 26.7.3–26.7.4 central sums with positive
  infinite tail sums where `1 - A` would cancel, solved by safeguarded
  Newton. Worst relative error against SciPy is 1.1e-14 (3.8e-13 at df = 4
  near the median), bound 1e-12. `axial_depth_calibration._t` routes it;
  other `df` keep SciPy.
- Gate after round three:
  - `cargo fmt`, `clippy -D warnings` and `cargo test` are clean, with 226
    tests under both rounding masks;
  - 1,972 parity tests pass; `check-lines`, `complexity --check`,
    import-linter (17 contracts) and ruff (178 changed files) pass;
  - all fifteen domain suites have identical failure sets on both backends.
    On the final tree: `quantum` 2, `channeling` 1, `transport` 53,
    `transport-runner` 56, `transport-collisions` 1. Earlier in the round:
    `transport-cascades` and `spectrum-coherent` 0 (after the census
    routes); `spectrum` 53, `spectrum-brem` 0, `energy-grid` 35,
    `materials` 11, `xsgen` 0, `core` 222, `cli` 64 and `apps` 21 (after
    the special-function, planar and attenuation changes);
  - every failure but two is environmental: the missing `hopg` ELSEPA table
    (#1502), Linux-only `/proc`, affinity and `io_counters` calls, GNU
    `stat`/`mv` and `rsync` options, an x86-pinned digest, and the axial SVD
    non-convergence. The two repository-map failures in `core`, counted here
    as environmental, were a port regression, fixed in round seven.
- Cold start (rust, channeling demo; profiled under load):
  - imports cost about 1.2 s: xraydb 0.71 s, with SQLAlchemy and
    `scipy.interpolate`; pandas 0.43 s through `results.scoring`; h5py
    0.19 s through `observations`; Numba 0.17 s through
    `montecarlo.geometry`;
  - this shell sets `PYTHONDONTWRITEBYTECODE=1`, so about 800 modules
    recompile on every run (1.1 s), which a normal environment does not pay;
  - `build_shell_inelastic_tables` takes 1.3 s, because the SBETHE table is
    loaded and verified once per energy node (273 full NPZ loads);
  - a zone solve that misses its cache takes 1.8 s; its record path is
    above.

  Axial production is already 90% native: the eigensolve batch takes 4.76 s,
  the stepper 3.97 s and the disk interpolator 2.05 s of 14.7 s.

**Round four (2026-11-28).**
- Cold start (me). In the planar channeling demo (rust, warm bytecode and
  Numba cache), median wall time fell from 3.99 to 3.08 s over three
  alternating runs, with every output array bit-identical:
  - the shell soft/hard table build loaded and verified the SBETHE table at
    each of its 273 energy nodes and rebuilt the shell oscillators 551
    times. `shell_rates.shared_catalog_inputs` now shares both for the
    length of one build. It is a context variable, so nothing outlives the
    build and a table fetched later is never stale. The cold build fell
    from 1.10 to 0.28 s;
  - `results.scoring`, `results.tables` and `observations.store` import
    pandas and h5py where they use them, so a simulation no longer loads
    either (0.26–0.28 s and 0.12 s). A subprocess test keeps it that way.
    xraydb stays: crystal targets call it at run time;
  - Numba stays. 24 of the 28 modules that import it at top level load
    during a rust-backend run, because each defines its kernels at module
    level. Deferring it means moving those kernels out of every module,
    which is P9's deletion work, for 0.10–0.16 s of import.
- Planar spectrum host code (Codex). The per-block transition selection and
  relative cut, the line clusters, the depth segments and the
  detector-direction sums run in Rust (`quantum_planar_transitions`,
  `quantum_planar_clusters`, `quantum_planar_segment`,
  `quantum_planar_spectrum`). `_depth_history` advances each segment in one
  call with a propagator built once per history; its outputs are
  bit-identical to the per-step recorder on both backends in 12 cases
  (stopping on and off, lattice entry, `entry_state`, `entry_initial`).
  Spectrum fields are within 2.4e-14 of their peak (bound 1e-12). Catalog
  eigenvectors are within 1.2e-11 (bound 1e-9): near-degenerate line-group
  modes amplify the 1e-16 differences of their inputs. `channeling_spectrum`
  fell from 1.04 to 0.35 s (median of three, profiled). `emission.py` went
  from 1,250 to 1,169 lines; the moved code is in `_planar_spectrum.py`.
  `entry_state` and `entry_from_plane` were not material.
- Escape attenuation (me). `ExactMuTable.__call__`, the layered and grooved
  CXR route's `mu(E)`, routes to `spectrum_host_exact_mu`: NumPy's
  right-side `searchsorted` (a NaN energy sorts last), the lin-lin step with
  its two roundings, and the two masks. It is bit-identical at every knot,
  its float neighbours, the EPDL edges and non-finite inputs, for any thread
  count. `_escape_weights` in the `layered` audit case fell from 2.75 to
  0.73 s.
- Reflection families (me). `group_reflections` converts the candidate
  arrays once instead of element by element: same keys, same order, 1.64 to
  1.02 s in `layered`.
- Lattice-share correction (Codex). `reflection_shell_weights` evaluates
  every reflection's `|g|` and `U_g` in one native call
  (`materials_reflection_potentials`), keeping the scalar operation order:
  NumPy's complex division by a reciprocal, CPython's for the bonding term,
  calibrated `blas_dot` and `numpy_exp`. Python keeps the 9-digit rounding,
  `abs(u)**2` and the shell order. The angle interpolation and solid-angle
  integrals of `_corrected_group` also run in Rust. In `layered`
  (median of three): `reflection_shell_weights` 1.17 to 0.04 s,
  `_corrected_tables` 2.88 to 1.41 s, the case 15.8 to 14.9 s, all six
  output hashes unchanged. Byte comparisons cover MoS2, silicon, HOPG and
  CdWO4, with and without bonding charge, at 1 and 4 threads.
- Stale profile corrected: the older case audit showed the batched CXR
  scorer's in-medium root falling back to its three-pass NumPy loop. On the
  current tree the fused native root runs (48 calls, 0.57 s in `layered`).
- Windowed sinc² reducer (Mistral, second attempt: the first stopped at its
  turn limit after its approval guard blocked every script it ran; the retry
  ran its capture and timing code as pytest tests). The Rust kernel was at
  parity. The binding copied all ten inputs and the `out` slab in and back
  on every call, about 16 ms per call at audit scale. Both window bindings
  now borrow their inputs and update `out` in place with the GIL held, as
  the Numba kernel does (it is not `nogil`). One scratch buffer per worker
  replaces a zeroed allocation per chunk; the window prefix is always
  written before it is read. On an audit-scale call (2,985,486 lines,
  best of five): Numba 0.936 s, Rust 1.057 → 0.935 s at 11 threads, and
  1.649 → 1.496 s at 4 (Numba 1.498 s). Every captured call is
  bit-identical, and a captured-shape test checks 1, 2, 7 and 11 threads.
  `spectrum_interp_index` was already about 7× faster than the NumPy path it
  replaces.
- Planar demo end to end (rust, warm, median of three): 3.99 s at the end of
  round three, 3.08 s with the cold-start changes, 2.59 s with everything
  above. The CXR, characteristic and bremsstrahlung arrays are
  bit-identical; the channeling spectrum moved by 1.7e-16 of its peak
  (bounded class, bound 1e-12).
- Gate after round four:
  - `cargo fmt`, `clippy -D warnings` and `cargo test` are clean, with 228
    tests under both rounding masks;
  - 2,027 parity tests pass; `check-lines`, `complexity --check`,
    import-linter (17 contracts) and ruff (191 changed files) pass. The
    import-linter exception for `shell_transport -> xsgen.sbethe.catalog`
    went with the import it allowed;
  - all fifteen domain suites have identical failure sets on both backends,
    and none gained a failure against round three on either backend:
    `quantum` 2, `channeling` 1, `transport` 53, `transport-runner` 56,
    `transport-collisions` 1, `transport-cascades` 0, `spectrum` 53,
    `spectrum-coherent` 0, `spectrum-brem` 0, `energy-grid` 35,
    `materials` 11, `xsgen` 0, `core` 221 (the Brent instrument test fixed
    at the end of round three left the list), `cli` 64 and `apps` 21;
  - the first `cli` run under rust also failed six `test_dev_short_help`
    cases for `profile numerics adaptive-sampling` ("No such option '-h'").
    They pass on their own and in two full reruns on that backend, so they
    depend on test order within an xdist worker.

**Round five (2026-11-28).** Codex ran out of ChatGPT plan usage at the
start of the round (it resets on 2026-12-01), so Mistral took both agent
slices and I took the rest.
- Profiles on the round-four tree (rust, warm, case audit): `mos2_5mev` 150–152 s,
  against 198–210 s in the earlier audit and 294–316 s under Numba;
  `axial-prod` 16.2–17.4 s, where the eigensolve batch (5.0 s), the stepper
  (4.2 s) and the disk interpolator (2.5 s) are already native.
- BremsLib tile binding (me). In `mos2_5mev` the fused BremsLib scoring took
  4.97 s under rust against 1.88 s under Numba. The tile loop hands every
  256-row tile the whole block's `rows` tuple, and the binding copied all of
  it, plus `weight`, the grids, the table and `out`, on every call: 23.9 MB
  per tile at 36,000 rows, more than the reduction itself. The five
  `spectrum_brem_*` bindings that take the `rows` tuple now borrow their
  inputs, and the two reducers update `out` in place, with the GIL held as the
  Numba kernels hold it (they are not `nogil`). On a 36,000-row, 141-tile case: Numba 0.090 s, Rust
  0.092 s, bit-identical.
- Grouped window reducer (me): the coherent path's binding borrows its real
  inputs and updates `out` in place like the sinc² reducers; only the
  complex `coefs` are converted. Bit-identical.
- Fused CXR block kinematics (me). The Snell-shifted `n.g` and
  `_cxr_kin_core` (`spectrum_host_block_kinematics`), and the slope and
  positive-mass-shell guard of `block_slope_keep`
  (`spectrum_host_slope_allowed`), are one native pass each over the
  broadcast grid, in the reference's operation order (plain arithmetic, no
  calibrated site). They route only when the velocity and `g` operands span
  the whole grid, so every output has the reference's shape. Bit-identical
  with NaN, infinite and zero denominators at 1, 2 and 7 threads; on a
  10⁶-pair block the two steps fall from 23.3 to 13.4 ms. Six fresh 8 MB
  outputs cost about 5.6 ms of first-touch page faults, which the NumPy chain
  pays too.
- Output assembly (me): the in-medium root, line amplitudes and the new
  kernels write each output in place in parallel instead of an interleaved
  buffer split on one thread afterwards.
- One-thread pools (me). `run_parallel(threads <= 1, f)` ran `f` inline, but
  the line-interpolation, CXR block, axial stepper and coherence kernels call
  rayon parallel iterators inside it, and outside an installed pool those run
  on rayon's global pool, which spans every core. A process-pool worker held
  to one Numba thread therefore fanned out to every core. `run_parallel` now
  installs a cached single-worker pool for `threads <= 1`. Bits never depend on
  the thread count; the in-medium root on 10⁶ pairs now takes 102 ms at 1
  thread, 28 ms at 4 and 15 ms at 11, where before every count took the
  global pool.
- Layered host costs (Mistral; it stopped at its turn limit just before its
  closing suite run, so I ran the checks). `cromer_mann_f0` evaluates the
  Waasmaier–Kirfel sum from coefficients unpacked once per element, with
  `xraydb.f0`'s NumPy operations in its order, guarded on xraydb 4.6.1 (any
  other version keeps `xraydb.f0`); `xraydb.f0` had decompressed the
  coefficients twice per call. `reciprocal_g_vectors` projects a batch of
  reflections in one native call (`materials_reflection_vectors`, rows
  bit-identical to the scalar `reciprocal_g_vector` under the calibrated
  `blas_dot`/`blas_gemv` sites), used by the batched and per-reflection CXR
  table builds and the reflection shells. `fill_tables_in_batches` returns
  a single batch's fresh C-contiguous tables without copying them (I added
  the contiguity condition). Every new test compares bits.
- Axial observation path (Mistral, same turn limit). A native
  `QuantumVortexProjector` fuses the per-state 2-D FFT, disk interpolation,
  tilt phase, azimuthal FFT and `|a|^2` contraction for the whole live batch
  (bounded: worst 4.1e-16 of the peak against 1e-12; bits independent of the
  thread count), routed from `CylindricalProjection` and
  `axial_mcwf._observe` under rust. The stepper now enters the pool once per
  advance and hands rustfft whole slabs, and the disk interpolator writes
  each row block in one pass. Both stay bit-identical to the previous Rust:
  the pre-change build reproduces the new test's pinned digests at 1, 4 and
  11 threads (the pins run on macOS arm64 only, since the FFT and matrix
  kernels round per platform).
- Timing on the final tree (rust, case audit, idle machine):
  - `mos2_5mev` 127.7–128.1 s, against 150–152 s at the start of the round
    and 294–316 s under Numba. The fused BremsLib scoring fell from 4.97 to
    1.54 s (Numba 1.88 s), the kinematics core and shifted `n.g` from 7.61 to
    4.32 s, the slope guard from 2.24 to 0.82 s, the in-medium root from 11.1
    to 7.3 s and the line amplitudes from 8.5 to 5.1 s. The starting profile
    ran while two agent environments were installing, so part of the window
    reducer's change (75 to 61 s), and of the wall time, is load;
  - `axial-prod` 12.7–13.5 s, against 16.2–17.4 s: `advance` 4.18 to 1.41 s,
    the observation path 3.31 to 2.87 s; the eigensolve stays at 5 s;
  - `layered` 17.1–17.3 s: `_corrected_tables` 4.33 to 1.71 s, `f0` and the
    reciprocal vectors off the profile's top rows; the window reducer
    (6.8 s) now dominates.
- Gate after round five:
  - `cargo fmt`, `clippy -D warnings` and `cargo test` are clean, with 233
    tests under both rounding masks;
  - 2,034 parity tests pass; `check-lines`, `complexity --check`,
    import-linter (17 contracts) and ruff (199 changed files) pass;
  - all fifteen domain suites have identical failure sets on both backends,
    unchanged from round four on either backend: `quantum` 2, `channeling` 1,
    `transport` 53, `transport-runner` 56, `transport-collisions` 1,
    `transport-cascades` 0, `spectrum` 53, `spectrum-coherent` 0,
    `spectrum-brem` 0, `energy-grid` 35, `materials` 11, `xsgen` 0, `core`
    221, `cli` 64 and `apps` 21.

**Round six (2026-11-28).** Codex stays out of ChatGPT plan usage until
2026-12-01, so Mistral took the reducer slice and I took the rest.
- Sinc² window reducer (Mistral). In Mistral's reading of the codegen, the
  pre-link release code of both hot loops is scalar: the workspace
  profile's `lto = "thin"` defers the vectorizers to the link-time
  pipeline, and inside the chunk closure the scratch buffer (from a `Mutex`)
  and the output chunk (from rayon) have opaque provenance. The linked dylib
  ran the sinc² loop two lanes wide. The loops now walk each window in
  four-point `[f64; 4]` chunks with a scalar remainder, and `vector_sin` and
  its cast are `#[inline(always)]`; every element keeps its operations and
  their order, and the linked loop runs four lanes per iteration with the
  zero guard and the quadrant selects vectorized. A Rust unit test compares
  every chunked loop with the plain scalar loop bit for bit (window lengths
  0 to 11, signed zeros, NaN, infinities, exact grid hits, the
  `VECTOR_SIN_LIMIT` boundary, both contraction masks). On a 500,000-line
  call with 400-point windows, one target and 32 chunks (Mistral's case),
  the reducer went from 0.963 to 0.772 s at 1 thread, 0.251 to 0.201 s at 4
  and 0.180 to 0.126 s at 11. Rerun in one process on the merged tree it
  takes 0.771, 0.201 and 0.128 s against Numba's 0.966, 0.250 and 0.160 s,
  bit-identical to Numba at each count.
- Coordinate accessor (me). `BcastGrid::split(i)` splits the flat index
  into its axis coordinates once per element (up to four axes), and
  `BcastArg::at_c` indexes each argument from them with multiplies only;
  `at` divided and took a modulo per argument per element. Every
  broadcasting host kernel uses it (the in-medium root, line amplitudes,
  quantum line factors, line recoil terms, polarization terms and the block
  kernels): block kinematics on 10⁶ pairs at 11 threads fell from 9.2 to
  6.5 ms.
- Line interpolation outputs (me): `line_bracket` (8 outputs),
  `interp_index` (4) and `line_gather` (5) write each output in place in
  parallel, like the block kernels in round five, instead of an interleaved
  buffer split on one thread.
- CXR block tails (me), the three host chains left in round five's list:
  - `_escape_weights` after `piece_mean_transmission` (absorbed thickness,
    prefactor, width, weight and the finite mask) is one native pass,
    `spectrum_host_escape_weights`, routed when `omega_res` and `t_raw` have
    one shape;
  - the recoil-pair tail of `block_recoil_pair` (`denom_vac`, `v_dot_g`) is
    `spectrum_host_recoil_pair_tail`, routed when the denominator pair spans
    the grid;
  - `row_window_plan` is `spectrum_host_window_plan`: each line's nearest
    node, window bounds, mode and tail moments, with NumPy's wrapping int64
    arithmetic, NaN-propagating `np.minimum` and NumPy's float-to-int64 cast
    on each platform (x86-64 gives `i64::MIN` for NaN and out-of-range
    values; aarch64 saturates and maps NaN to 0). It routes for 1-D float64
    lines of one shape outside a `raise` error state.

  All three are bit-identical with special values at one and several
  threads.
- Timing on the final tree (rust, case audit, idle machine):
  - `mos2_5mev` 88.5–90.5 s, against 127.7–128.1 s after round five and
    294–316 s under Numba. The window reducer fell from 61.2 to 47.0 s,
    `line_bracket` from 8.2 to 3.3 s, `line_gather` from 7.0 to 3.2 s,
    block kinematics from 4.3 to 3.0 s, `_escape_weights` from 5.2 to 3.9 s,
    `block_recoil_pair` from 3.4 to 2.7 s, and `row_window_plan` from 2.8 s
    to below the profile's 0.75 s cut-off;
  - `layered` 10.9–12.3 s, against 17.1–17.3 s; the reducer fell from 6.8
    to 4.5 s;
  - `axial-prod` 11.3–12.2 s, against 12.7–13.5 s, though nothing in its
    path changed this round. Other rows the round left alone moved too: the
    eigensolve went from 5.3 to 4.8 s and `_accumulate_batched`'s own time
    from 3.6 to 2.9 s. Run-to-run variation on this machine is therefore
    about 10%, and the per-kernel rows above, not the totals, measure the
    code;
  - every output digest the audit records (19 arrays in `axial-prod`, 6 in
    `layered`, 6 in `mos2_5mev`) matches round five's, so the round's
    changes are bit-identical end to end.
- Gate after round six:
  - `cargo fmt`, `clippy -D warnings` and `cargo test` are clean, with 238
    tests under both rounding masks;
  - 2,043 parity tests pass; `check-lines`, `complexity --check`,
    import-linter (17 contracts) and ruff (200 changed files) pass, once a
    trailing blank line was formatted out of `_native.pyi`;
  - all fifteen domain suites have identical failure sets on both backends,
    unchanged from round five on either backend.

**Round seven (2026-11-28).** Codex is still out of ChatGPT plan usage (the
router tried it first and it failed at once), so Mistral took the lane slice
and I took the rest.
- Table search (me). The in-medium root searches the line-table mesh
  (10,945 nodes on a 1–120 keV mesh with four edges) three times per pair,
  and the binary search was most of its cost: 121.9 ns per pair on one
  thread against 20.7 ns with a 2-node table. `table_search::TableSearch`
  buckets queries by the top bits of their IEEE-754 pattern (monotone in
  `x` for positive finite `x`, so the key needs no rounding); each bucket
  stores the lower bound of its smallest member, which brackets every query
  in it, and a query counts the few nodes inside its bracket. The answer is
  the lower bound itself, so it equals the binary search's for every query.
  Tables it cannot bracket (a non-positive first node, a non-finite node,
  nodes out of order) and small workloads keep the binary search. The
  in-medium root, `line_bracket` and `interp_index` use it; the in-medium
  root fell to 21.6 ns per pair. Tests compare it with the binary search
  over every node, its neighbours and midpoints, 200,000 random draws,
  duplicates, a 600-decade table, subnormal and `f64::MAX` nodes, and every
  table length up to 80; a parity test runs all three kernels on the
  production mesh against NumPy.
- `line_bracket` (me): the `log_frac` denominator `log1p((x1 - x0) / x0)`
  depends only on the bracket interval, so with more pairs than nodes it is
  tabulated once per interval: the same operations on the same nodes.
- Survivor compaction (me). On the production route (no audit, no PXR/CBS
  components, no device line batch) `_batched_incoherent_block` reads the
  escape weights back only at the surviving lines.
  `spectrum_host_escape_survivors` computes each kept pair's weight and
  width with the escape-weight expressions and writes only the survivors,
  in `flatnonzero` order (fixed blocks of flat indices, concatenated in
  order), so the full-size `T_abs`, `pref`, `a_width`, `weight` and mask,
  the `flatnonzero` pass and three gathers are gone. The reference route
  and the reduction dispatch moved to `_scored_lines` and
  `_line_reduce.reduce_lines`, which keeps `_batched.py` within its line
  budget and the block below the complexity limit.
- Layering fix (me). An earlier round routed `quantum._longitudinal`'s
  Bessel `J_v` through `montecarlo.channeling._native_special`, so the
  repository map's package graph showed a `montecarlo + quantum` import
  cycle; the static gate never ran `repo-map --check`. `jv` now lives in the
  shared leaf `_util.native_special` with the same dispatch, the channeling
  module re-exports it, the regenerated map matches the committed one, and
  the gate runs the check.
- Lane path (Mistral, which stopped at its 180-turn limit before its
  report; I reviewed, fixed and verified it). `line_amplitudes` and
  `block_kinematics` take a 2-D row path when every argument's column
  stride is 0 or 1, as every production layout's is: each row runs in
  `[f64; 4]` column lanes through lane copies of the per-element
  expressions, parallel over rows, and other layouts keep the per-element
  path. Its lane copy of `-n_f * ge_ke` computed `-(n_f * ge_ke)`; Rust,
  like the NumPy reference, groups it `(-n_f) * ge_ke`, which carries a
  different NaN when `ge_ke` is NaN, so I fixed the grouping. Same build,
  production shape (2,000 × 500), per-element against lane: line
  amplitudes 62.1 to 14.9 ms on one thread and 9.6 to 3.0 ms at 11; block
  kinematics 29.6 to 7.4 ms and 5.9 to 2.9 ms.
- NaN signs (me, from the lane review). When two NaNs meet in one addition
  or multiplication the result carries the first operand's NaN, and
  compiled code (scalar or vector, each inlined copy) may order such
  operands differently from NumPy's ufunc loops; Rust leaves NaN sign and
  payload unspecified. The per-element amplitude twin already returned a
  different NaN than NumPy in 10 of 78 elements of a test that mixes NaNs
  of both signs. Every non-NaN bit and every NaN position match, and those
  pairs fail the finite-weight guard, so spectra are unaffected. The fused
  twins' bit-identity is now stated that way, the lane tests compare NaNs
  canonically, and a parity test mixes NaNs of both signs.
- Tried and dropped (me):
  - finer reducer chunks: 3 % at 11 threads, since the efficiency cores add
    little to this loop;
  - walking `line_gather` row blocks column by column, so each column's
    gathers reuse one table row: slower (6.4 against 5.0 ms at 11 threads),
    the core already overlaps the random table loads;
  - recycling large outputs through the allocator: macOS returns freed
    8 MB blocks, so every fresh output pays first-touch zeroing (about
    0.75 ms per 8 MB with many live arrays) and a 0.19 ms unmap whether it
    came from `malloc`, `calloc` or NumPy.
- Timing on the final tree (rust, case audit, idle machine):
  - `mos2_5mev` 75.8–77.7 s, against 88.5–90.5 s after round six and
    294–316 s under Numba. The in-medium root fell from 6.8 to 2.7 s, line
    amplitudes from 5.2 to 1.7 s, `line_bracket` from 3.3 to 2.0 s and
    block kinematics from 3.0 to 1.6 s. The survivor pass (1.8 s) replaced
    the escape weights (1.9 s) and 1.4 s of the incoherent block's own NumPy
    time, and `_accumulate_batched`'s own time fell from 2.9 to 2.1 s. The
    window reducer is unchanged at 46.5 s;
  - `layered` 9.5–10.6 s, against 10.9–12.3 s;
  - `axial-prod` 11.0–12.2 s, unchanged, as nothing in its path changed;
  - every output digest (6, 6 and 19 arrays) matches round six's.
- Gate after round seven:
  - `cargo fmt`, `clippy -D warnings` and `cargo test` are clean, with 248
    tests under both rounding masks;
  - 2,074 parity tests pass; `check-lines`, `complexity --check`,
    import-linter (17 contracts), the repository-map check (new to the gate)
    and ruff (202 changed files) pass;
  - all fifteen domain suites have identical failure sets on both backends.
    Against round six nothing is new, and `core` lost two failures on both
    backends: `test_domain_package_graph_has_no_cycles` and
    `test_checked_in_dependency_region_is_current` in
    `tests/dev/test_repo_map.py`. Every saved failure list since round three
    carried them, and round three counted them as environmental; they were
    the package cycle above.

**Round eight (2026-11-29 to 2026-12-02).** The router sent the lane slice to
Codex on 2026-11-29, while its ChatGPT plan was still out, and it failed at
once; after the plan reset on 2026-12-01 Codex took the slice and finished
it in ten minutes. A reboot in between cleared the scratchpad, with the gate
scripts, round seven's failure lists and audit files, so this round compares
failure counts with round seven's and output digests between the backends.
- Lane path, second part (Codex). The lane helpers moved to `lanes.rs`, with
  the shared test fixtures, and the recoil-pair tail, slope guard, line
  recoil terms and survivor pass (blocks of whole rows, still in flat order)
  take the 2-D lane path. Same build, 2,000 × 500, per-element against lane:
  recoil-pair tail 16.3 to 2.4 ms on one thread and 2.9 to 0.9 ms at 11;
  slope guard 6.0 to 2.1 and 1.3 to 0.7 ms; line recoil terms 7.8 to 2.5 and
  2.1 to 1.2 ms; survivor pass with 90 % kept 22.1 to 10.4 and 4.9 to 3.5 ms.
  Its tests compare lane and per-element NaN-canonically over every layout
  mix, row lengths 1 to 11 and 997 (which crosses a compaction block), at 1,
  4 and 11 threads. I reviewed it and changed nothing.
- Six audit cases unblocked (me). thin30, thin100, crystal300 and its
  coherent, bin-mean and high-resolution variants need the `hopg`
  muffin-tin ELSEPA table, whose key changed with #1301 (#1502). For auditing
  only, a scratch copy of the user data directory (`PYRITE_DATA_DIR`) serves
  the installed old-key table under the new key; the user's tables are
  untouched. All six give identical output digests under Numba and Rust (38
  arrays), the first end-to-end evidence for the thin, bin-mean and
  coherent routes, and Rust is as fast or faster (bin-mean 0.21 against
  0.39 s warm). They are small: 0.04 to 0.47 s warm.
- Coherent formation factor (me). `_formation.formation_factor`, a third of
  the coherent high-resolution case, now computes its real and imaginary
  parts natively (`spectrum_host_formation_factor`) and keeps NumPy's
  complex assembly `re + 1j * im`, whose complex multiply turns the real
  part into NaN for an infinite `im`. Bit-identical to NumPy at 1 and 4
  threads on series-branch, huge, signed-zero, infinite and NaN arguments.
- Merged `sincos` (me, found by the formation twin). The first build
  differed from NumPy in 5 of 13,846 values by 1–2 ulp. LLVM's code
  generator merges a `sin` and a `cos` of one argument into one `sincos`
  call, and on Darwin `__sincos_stret` returns a sine that differs from
  libm's for about 1.4 % of arguments in `[0, 1)`, none at or above 1 and
  never the cosine (measured through ctypes). NumPy's float64 `sin`/`cos`
  and its complex `exp` call libm separately (600,006 and 50,000 values
  checked). `pyrite_reference::libm_sin`/`libm_cos` keep each call alone in
  a non-inlined frame; §7 rule 17 records the trap.
- The same merge in the crystal twins (me). The shipped library also merged
  the general lattice's `sin`/`cos(gamma)` and the structure factor's
  `phase()`; an earlier round had guarded only `reflection_phase`, with
  `black_box`. 379 of 20,000 random general cells with angles of 20°–57°
  differed from NumPy, and no catalog cell has such an angle, so no test saw
  it. All three now use the helpers. New parity tests, 300 valid
  small-angle cells and 3,000 one-atom amplitudes at phases in `[0, 1)`,
  fail with the merged form (checked by reverting the fix). The other merged
  sites in the library are twins of Numba kernels, whose LLVM merges the
  same pairs (their differential tests pass bit for bit), or bounded-parity
  families (quantum, SciPy special functions).
- Timing on the final tree (case audit, idle machine, warm), Rust against
  Numba:
  - `mos2_5mev` 74.7–74.8 s against 257–261 s (75.8–77.7 s after round
    seven): the recoil-pair tail fell from 1.5 to 0.6 s and the line recoil
    terms from 1.1 to 0.7 s; the window reducer is unchanged at 46.4 s;
  - `layered` 9.6–11.3 s against 31.6–35.2 s; `axial-prod` 10.8–11.7 s
    against 41.4–44.9 s;
  - `crystal300-coherent-hr` 0.29 s against 0.42 s, from 0.47 s before the
    formation twin (the formation step fell from 0.16 to 0.04 s).
- Output digests, Rust against Numba (69 arrays over nine cases): identical
  in `mos2_5mev`, `layered` and the six unblocked cases. `axial-prod`
  differs in 10 of 19 arrays, as the quantum channeling family's bounded
  parity allows; earlier rounds compared its Rust digests round to round,
  which the lost audit files ruled out this time.
- Gate after round eight:
  - `cargo fmt`, `clippy -D warnings` and `cargo test` are clean, with 254
    tests under both rounding masks;
  - 2,079 parity tests pass; `check-lines`, `complexity --check`,
    import-linter (17 contracts), the repository-map check and ruff (204
    changed files) pass;
  - all fifteen domain suites have identical failure sets on both backends,
    with every count equal to round seven's after one rerun: the first
    `cli` run under Numba also failed six parametrizations of
    `test_relocated_click_trees_accept_short_help` ("No such option '-h'"),
    which pass alone and in the rerun, an order-dependent flake like round
    four's.

**Round nine (2026-12-03).**
- Window reducer (me). The reducer's own inputs, captured from `mos2_5mev`
  and `layered` (583 and 48 calls), are one shape: a 400-point energy grid,
  one target, and nearly every line in direct mode with a full-grid window,
  so `mos2_5mev` evaluates 71.4 billion sinc^2 points. One thread on a
  captured call: the sine is 85 % of the time (with the sine replaced by a
  multiply the loop ran 7.4 times as fast), the two divisions are free, and
  the fused loop's long dependency chain kept the FP pipes about two-thirds
  busy. `vector_sin` now splits into its reduction and its kernel
  (`vector_sin_reduce`, `vector_sin_kernel`, the same operations), and the
  exact reducer's `vector_sin` fill runs three passes over each window: the
  argument, the reduction into per-worker scratch, then the kernel, the
  division and the square. Each pass is a short chain: 3.84 to 2.75 ns per
  point on one thread, and 0.65 to 0.48 ns at 11 threads. Identical to the
  Numba kernel bit for bit on eight captured calls, at 1 and 11 threads,
  including calls with convolution-mode lines. Inlined into the reducer's
  chunk closure, LLVM re-broadcast 17 of the polynomial constants in every
  iteration and kept only a third of the gain, hence `#[inline(never)]`.
  Tried and dropped: compacting points by quadrant parity, so each runs one
  polynomial (the quadrant changes on almost every grid step, 4 to 8 radians
  per step, and the compaction loops were slower than the polynomial they
  saved); finer chunks (3.5 % at 11 threads, so the 32 chunks are already
  balanced); dropping the sign flip, which a finite square ignores (4.5 %,
  and it needs every grid energy finite).
- Fused incoherent block (Codex; I reviewed and applied it). On the CPU
  production route (NumPy float64 under `rust`; incoherent scoring with no
  components, truncation audit or device batch), `_accumulate_batched` hands
  each segment block to `spectrum_host_incoherent_block` (`cxr_incoherent.rs`)
  before `_batched_block` would run. For each (row, reflection) pair it runs
  the chain's per-element twins in order: the recoil terms and pair tail, the
  in-medium root, the block kinematics, the line energy and keep window, the
  slope guard, the four coupling gathers and the attenuation (the elemental
  `log_mu` sum for a single slab, each layer's exact EPDL table for layered
  and grooved absorbers), the two-polarization amplitude, the piece mean
  transmission and the survivor weight. The intermediates stay in locals;
  survivors are compacted per fixed row range in parallel and concatenated in
  `flatnonzero` order, so the block's thirty-odd `(rows, N_g)` arrays are never
  built. A pair the chain's `keep` mask rejects stops at the failing guard,
  since it has no observable output. The broadcast kernels now call the same
  element helpers, their loop bodies moved out unchanged. The route stands
  down, and the chain runs, under Numba, CuPy, float32, NumPy's `raise` state,
  coherent scoring, components, audits, device batches and any input layout it
  does not take. Evidence: a Rust test against the step-by-step kernels on
  random and special pairs (signed zeros, NaN, infinities, energies off both
  table ends, rows without survivors, several compaction ranges) at 1, 4 and
  11 threads; Python tests against the real chain on slab, layered and grooved
  blocks at 1, 4 and 11 threads, spectra with the route on and off, and the
  stand-down cases; and the case digests below. Production blocks hold about
  a million pairs (`mos2_5mev` scores 583 blocks of up to 4,006 reflection
  columns). On five real `mos2_5mev` blocks, timed back to back, the chain
  took 34–42 ms at 11 threads and the fused pass 12–14 ms, 2.6–3.1 times as
  fast (1.5–1.8 times on one thread, 71–87 ms per block); on the case's one
  two-column block, 4.9 times. The chain gained little from 4 to 11 threads
  (about 48 to 38 ms); the fused pass kept scaling (21 to 13 ms). I added an
  explicit `kernel_backend() != "rust"` stand-down to the route; it had
  relied on `native_rounding_verified` returning false under Numba.
- Census (me). A static scan of `src/pyrite` finds 146 CPU Numba kernels (145
  `@njit`, one `mode_njit`); each one's name appears in the crates, or for
  three of them the twin's own name (`continuation_copy_runs`,
  `continuation_copy_bytes`, `counter_uniforms`). Under `rust` the audit cases
  load six Numba dispatchers and run none of them: scalar stream-key helpers
  declared with explicit signatures (`@njit(uint64(uint64), cache=True)`),
  which compile, or load from the cache, at import. They leave with the eager
  imports in P9. `scipy.fft` remains at more callers than the SciPy census
  below lists: the host NUFFT's transforms (`_fourier_host`: one `fft`, two
  `ifft`; its spreading, interpolation and node sums already route to Rust),
  `_bin_fourier` (`next_fast_len`, `ifft`), the node-window convolution
  (`rfft`, `irfft`), and two quantum-family host steps: the axial MCWF's batch
  entry, jumps and observations (`fft2`, `ifft2`) and the density solver's
  Python jump, which runs only where its native steps stand down (a
  jump-source observer) and in its rate diagnostics. The first three are
  exact-class; the quantum ones are bounded parity and could use the
  `rustfft` that `pyrite-quantum` already links.
- Timing. Other jobs on the machine held the load average at 8–20 for the
  whole measurement window (up to ten single-threaded Python workers), so
  these are not idle-machine numbers. Interleaved runs with the fused route on and
  off, best of two: `mos2_5mev` 64.0 s off, 53.8 s on (the fused pass takes
  6.6–7.5 s of it); `layered` 9.5 s off, 8.8 s on. The final profiled audit
  (`mos2_5mev` 51.5–61.4 s, `layered` 7.1–8.1 s) puts the window reducer at
  37.1 of 54.6 s and the fused pass at 6.9 s; `_accumulate_batched`'s own
  time fell from 2.6–3.4 s to 0.14 s, and peak RSS stayed near 2.9 GiB. The
  `axial-prod` audit ran 46.7–51.9 s against round eight's 10.8–11.7 s with
  Rust digests identical to round eight's: every function, pure Python
  included, ran about four times slower and the process got about one core
  (43–46 s of CPU over 47–52 s), so the machine, not the code; no code on
  its path changed this round.
- Output digests, Rust against Numba (Numba's from round eight, its code
  unchanged): identical in all 50 arrays of `mos2_5mev`, `layered` and the
  six `hopg` cases (through the scratch mirror); `axial-prod` differs in the
  same 10 of 19 arrays as before (bounded parity).
- Gate after round nine: `cargo fmt`, `clippy -D warnings` and `cargo test`
  are clean, with 255 tests under both rounding masks; 2,086 parity tests
  pass; `check-lines`, `complexity --check`, import-linter (17 contracts),
  the repository-map check and ruff (205 changed files) pass. The suites
  this round's code reaches, `spectrum`, `spectrum-coherent` and
  `transport-runner`, have identical failure sets on both backends, equal to
  round eight's (`spectrum` now 1,409 passed with the seven new tests; its 53
  failures are the missing `hopg` table and the pre-existing
  `test_vector_sin_bits_are_pinned` digest, which fails on both backends on
  this arm64 host).

**Round ten (2026-12-03).**
- Re-time (me). One `mos2_5mev` run caught the machine quiet (load 3.1):
  53.3 s with the fused route on, 6.5 s of it in the fused pass, which
  confirms round nine's 53.8 s best of two under load. The load rose to 9–16
  for the rest of the window (`mos2_5mev` 65.8 s on, 80.7–88.8 s off;
  `layered` 11.6 s on, 12.2–13.6 s off), so those runs only bound it, and
  `axial-prod` was not covered (the timing script's case table lacks it).
- Reducer tails (me). Round nine's captured call statistics settle what is
  left in the window reducer. In `mos2_5mev` its 583 calls score 178.6
  million lines: 179,904 (0.1 %) in convolution mode, none in far mode, and
  every direct line's window spans the whole 400-point grid, so the
  direct-row tails are empty and the `MODE_CONV` tail correction touches one
  line in a thousand (`layered`: 17.4 million lines, 2,528 in convolution
  mode). The 37.1 s is the 7.14 × 10¹⁰ per-point sinc² evaluations; the Next
  bullet that pointed at the tails is corrected below.
- Python-side census (me). After the reducer (37.1 s) and the fused block
  (6.9 s), round nine's `mos2_5mev` profile has `laue_mode_intensities` at
  2.45 s over 8 calls, the largest cost still in NumPy, then
  `spectrum_brem_spectrum_tile` (1.49 s), `spectrum_host_window_plan`
  (0.77 s), `reduce_lines` (0.62 s) and `accumulate_sincsq_windowed`
  (0.58 s).
- DUCC contraction (me). SciPy 1.18.1's FFT here is
  `scipy/fft/_duccfft/pyduccfft`, and its machine code contracts
  multiply-adds: 751 scalar `fmadd`, 45 `fnmadd`, 4 `fmsub` and 543 two-lane
  `fmla.2d`. A bit-exact twin of the exact-class `scipy.fft` callers would
  have to reproduce each contraction choice as well as DUCC's plans and
  twiddles, so they keep SciPy.
- Laue mode grid (me). Under `rust` the `(depth, energy)` grid of
  `laue_mode_intensities` (`diffracted_brem.py`), both polarizations, runs in
  `spectrum_host_laue_modes` (`laue_modes.rs`); the per-energy preparation
  stays in NumPy, since it takes a complex square root. Probed against NumPy
  2.5.5's complex128 loops on this build: `abs` is the SIMD formula already
  modeled (80,000 inputs); division is Smith's method with all six
  multiply-adds fused, on contiguous and broadcast operands (60,000); `exp`
  is libm's `cexp`, `exp(x)·(cos y, sin y)` with separate libm `sin` and
  `cos`, except where libm rescales (x ≥ 709); `expm1` has real part
  `fma(expm1(x), cos y, −2a²)` with `a = sin(y/2)` and imaginary part
  `exp(x)·sin y` (about 124,000 inputs each); `sqrt` is libm's `csqrt`,
  which no formula tried here reproduced (98.5 % of inputs). Three new
  rounding sites hold these, `numpy_complex_div`, `numpy_complex_exp` and
  `numpy_complex_expm1`, each with a calibration probe that flips with its
  bit. Apple's `cexp` returns +0.0 as the imaginary part whenever y is a zero
  of either sign; it does not keep y's sign. NumPy's temporary elision
  reverses two of the grid's complex products, `phase * (…)` once
  `n_depth·n_E` reaches 16,384 elements and `C[None, :] * conj(…)` only when
  `n_depth` is 1; the twin follows both through `numpy_complex_rhs_elision`,
  and its outputs are allocated by NumPy, so callers' own elision is
  unchanged. The route stands down, and NumPy runs, under Numba, NumPy's
  `raise` state, inputs that are not complex128 (a real `chi_0`), unverified
  sites, and whenever an `exp` argument leaves the modeled domain
  (non-finite, or x ≥ 709, which a gaining medium reaches). Evidence: Rust
  tests at 1–11 threads under two masks; 13 pytest tests (bits on four grid
  shapes either side of the elision threshold, with and without the cross
  term, at 1, 3 and 8 threads, the stand-downs and the binding's shape
  checks); and the 8 captured `mos2_5mev` calls (64 depths by 28,035–40,002
  energies), identical in bits. They took 291–350 ms each in NumPy and
  48–50 ms in Rust at 11 threads, 3.49 against 0.57 s in all, about 2.1 s
  of each `mos2_5mev` run.
- Lane-grouped fused block (Codex; I reviewed and applied it). The fused
  incoherent block now takes a row's reflection columns four at a time
  (`line_lanes`, `root_lanes`) through the broadcast kernels' lane paths
  (`amp_lanes`, `kin_lanes`, now `pub(crate)`), keeps each lane's
  interpolation bracket while it still holds the query, reads couplings and
  attenuation only for passing columns, and finishes each row with the
  scalar element twins (`line_tail`), compacting survivors in the same
  ordered ranges. A new Rust test covers partial groups (1, 2, 3, 5 and 7
  columns), mixed and fully rejected rows and both absorbers; the full-chain
  parity test is unchanged. On captured `mos2_5mev` blocks of 11,363 × 88
  pairs: 85.3 → 57.3 ms at one thread, 23.6 → 15.9 ms at 4 and 13.2 →
  10.1 ms at 11 (23–33 % less), bit-identical at each; a two-column block of
  36,142 rows, 6.1 → 5.8 ms.
- Quantum host FFTs (Codex, two passes; I reviewed and applied it and
  changed its routing). `pyrite-quantum/src/fft.rs` takes the axial MCWF's
  `fft2`/`ifft2` (`axial_mcwf._fft2`, `_ifft2`) and the density solver's
  host jump along the cell axis (`_native_fft.fft_axis0`) to `rustfft`, with
  SciPy's backward normalization: one process-wide plan cache, rows
  transformed in place, columns gathered in cache-sized blocks through
  `faer`'s strided views (no `unsafe`), and the inverse's 1/N applied in the
  scatter. Every line is one plan applied to the same samples, so the bits
  depend on neither the thread count nor the blocking. The axial dissipator
  now shares the planner and the transform; its outputs on five builds and
  the TDS-jump kernels (73 arrays) are byte-identical before and after.
  Bounded parity: L2 error against SciPy within 8 ε·log₂ n per transform
  (measured at most 0.42 of that). The first pass was slower than SciPy on
  the larger grids (256 × 256: 0.44/0.38 against 0.18/0.18 ms). The second,
  back to back with SciPy (`workers=-1`) at 11 threads, is faster on six of
  eight measured shapes, forward/inverse medians in ms: `fft2` (32, 32)
  0.003/0.003 against 0.008/0.008, (96, 128) 0.05/0.05 against 0.07/0.06,
  (256, 256) 0.18/0.15 against 0.18/0.18, (16, 64, 64) 0.13/0.13 against
  0.14/0.13; axis 0 (4, 26, 26) 0.004/0.003 against 0.008/0.009 and
  (32, 194, 194) 1.03/1.05 against 1.16/1.21. SciPy wins (128, 64, 64),
  0.67/0.69 against 0.61/0.62, and (16, 74, 74), 0.10/0.10 against
  0.07/0.07, and the route keeps SciPy for those classes: `fft2` arrays
  between 2,048 and 8,192 points or above 65,536, and axis-0 arrays of
  8,192 points or more, except 16- or 32-cell axes from 1 Mi or 1.125 Mi
  points. Codex's version also fell back to SciPy below 4 (`fft2`) or 8
  (axis 0) Numba threads; I removed that, since it made rust-backend bits
  depend on `NUMBA_NUM_THREADS`, and the route now reads only shape, dtype
  and layout. The crossovers are this machine's (performance only; the lab
  node may want others).
- Agents. Antigravity was out of plan usage for the week, so the FFT task,
  routed to it first, failed before starting and was restarted on Codex,
  which took both delegated pieces.
- Mask width. The three new sites take bits 28–30 of the `u32` rounding
  mask (31 sites, bits 0–30), so a 32nd site needs a wider mask, in the
  crate's `set_mask`/`mask` and in the Python calibration that writes it.
- Output digests, Rust against Numba (Numba's from round eight, its code
  unchanged): identical in all 50 arrays of `mos2_5mev`, `layered` and the
  six `hopg` cases (through the scratch mirror), and unchanged from round
  nine. `axial-prod` now takes the Rust FFT for every transform (7,086
  `quantum_fft2` calls on its 32 × 32 grids), so its 10 bounded arrays
  changed from round nine's. Run three ways, each array's relative L2
  deviation from Numba is at most 2.3 × 10⁻¹⁴ with the Rust FFT, as with
  SciPy's (round nine's route): the photon spectra largest, the densities
  and coherences near 3 × 10⁻¹⁵. The other 9 arrays, the survivor counts
  among them, stay identical, so no trajectory diverged.
- Timing (load 3–6, the audit's two runs per case): `mos2_5mev` 46.8–47.3 s,
  against the quiet 53.3 s before this round's changes; the Laue grid fell
  from 2.45 to 0.28 s and the fused block from 6.9 to 5.0 s, with the window
  reducer at 34.4 s. `layered` 7.0–8.0 s and `axial-prod` 10.7–11.6 s, as in
  round nine.
- Gate after round ten: `cargo fmt`, `clippy -D warnings` and `cargo test`
  are clean, with 259 tests under both rounding masks (the first run caught
  two `clippy` lints in `laue_modes.rs` and a race in its tests, which read
  the global mask outside `with_mask` while sibling tests set it); 2,102
  parity tests pass; `check-lines`, `complexity --check`, import-linter (17
  contracts), the repository-map check and ruff (208 changed files) pass.
  The suites this round's code reaches have identical failure sets on both
  backends, each the same entries as in round eight: `spectrum` (1,422
  passed, with the 13 Laue tests; 53 failures), `transport-runner` (602
  passed; 56), `quantum` (1,414 passed under Numba and 1,417 under Rust,
  with the 41 FFT tests; 2), `channeling` (272 passed; 1) and `energy-grid`
  (1,091 passed; 35).

**Round eleven (2026-12-05).**
- Throughput sweep (me; load about 3.7, each case under Numba then Rust,
  three warm runs each, medians in s, before this round's changes):

  | Case | Numba | Rust | Rust/Numba | Arrays identical |
  |---|---|---|---|---|
  | `photon-case` | 8.15 | 1.94 | 0.24 | 6 of 6 |
  | `transport-si300` | 2.86 | 2.83 | 0.99 | 34 of 34 |
  | `channeling-demo` | 24.41 | 0.72 | 0.03 | 0 of 4 (bounded; below) |
  | `axial-prod` (8 cached solvers) | 32.27 | 5.96 | 0.18 | 9 of 19 (bounded) |
  | `photon`, `pair` | 0.04 | < 0.01 | 0.02–0.03 | 38 of 39 each (39 after the fix below) |

  `axial` (bounded, 7 of 9), `eedl`, `bh`, `char-multi` and `char-layered`
  take at most 0.04 s on either backend, the four exact ones identical.
- Photon sine (me). `photon` and `pair` each differed from Numba in one
  element of `charged.direction`, a y component (1 and 6 ULP). Two Rust twins
  of NumPy code took `cos` and `sin` of one azimuth in one block: the queue's
  isotropic emission (`photon_histories.rs`, twin of `_isotropic`) and
  `scatter_direction` (`photon_sampling.rs`; Compton, Rayleigh and
  photoelectric). LLVM merged each pair into Darwin's `__sincos_stret`, whose
  sine differs from libm's `sin` for about 1.4 % of arguments in [0, 1)
  (§7 rule 17); NumPy calls libm's `sin` and `cos` apart. Both now call
  `libm_sin`/`libm_cos`. A new parity test sweeps 1,024 azimuths in [0, 1)
  through `scatter_direction`; before the fix it failed (1 ULP in the
  transverse vector). The `pair` row was a Compton recoil electron, the
  `photon` row an Auger electron. The other merged pairs in the crates twin
  `@njit` kernels (`core_geometry`, `cone_split`, the spectrum reducers),
  where Numba's LLVM merges too, or SciPy's C (`sici`, `airy`, the Bessel
  functions, Faddeeva).
- Channeling demo (me). `brem`, `characteristic` and `cxr_incoherent`
  differ from Numba by at most 1.1 × 10⁻¹⁴ relative (`characteristic` by a
  nearly common 4–5 ULP factor), `channeling` by 2.1 × 10⁻⁷. Run under
  `rust` with the selector of every `pyrite.montecarlo.channeling` module
  patched to `numba`, the three classical spectra are identical to Numba's;
  only `channeling` still differs (3.1 × 10⁻¹⁴, from `_native_emission` and
  `_native_special`, which import the selector inside their functions). The
  classical spectra therefore take their differences from the bounded quantum
  kernels (decision 10), not from a transport or spectrum twin.
- Kernel census (me; static, `src/pyrite` against `crates/`): 145 CPU Numba
  kernels, all but three named in the crates: `_continuation_join`'s two
  byte-copy helpers and `kinematics._counter_uniforms_kernel`.
- Lockstep profile (me). `transport-si300` tied Numba because both spend
  about 2.1 s in the serial lockstep core (`auto`'s CPU core: one PCG64 stream
  drawn in step-major order) and 0.6 s in the audit's own digests. Sampled
  (macOS `sample`), the Rust core's time split as: its inlined body 30 %,
  `Radiative::moments` (a full bisection of the moment table every step)
  13 %, the ELSEPA angle inversion 12.5 %, the hard transfer 10.5 %, the soft
  loss 9 %, libm `log` called from the body 7 %, `log_grid_frac` and the
  ELSEPA rate 5 % each, and the stopping 2.4 %; the segment buffers' copy back
  to NumPy took about 4 % more.
- Lockstep lookups (Codex; I reviewed and applied it). A new
  `energy_bracket.rs` gives both CPU cores (lockstep and per-electron) a
  per-electron bracket hint for each energy-keyed table search: the radiative
  moments (`MomentTable`, a checked view of one layer's packed table, built
  once per call), the inelastic log grid, the ELSEPA rate and angle rows and
  the mixed hard rate, the Mott α table and the SBETHE stopping. The hinted
  search probes the last index and one neighbour, then bisects the narrowed
  range with the original comparison (`<=`, or `<` for SBETHE's
  `searchsorted(side="left")`). On a non-decreasing grid the original
  bisection's predicate holds on a prefix of the interior nodes, so its
  answer is the last node where it holds (or the first sentinel) whatever the
  path. The hinted search therefore returns the same index for any hint,
  stale or out of range, and for NaN and out-of-coverage queries. Each
  table's order is checked once per call; an unordered table or a malformed
  moment buffer keeps the original search and its error sites. Lookups at
  one energy now share its logarithm, `(e·10³).ln()` for the ELSEPA and mixed
  rates and the moments and `e.ln()` for the inelastic grid and SBETHE, each
  the expression the separate calls computed (the one log left at 0.0 when
  the LUT axis is on reaches no lookup: element selection then takes the LUT
  CDF). New Rust tests compare the hinted search with the bisection on
  adversarial grids (flats, duplicates, ±0, ±∞, NaN queries, every hint) and
  on 19,800 random cases, and the prepared moment table with the packed
  lookup on duplicate nodes; 598 transport and collision parity tests and the
  slow SBETHE cutoff cases pass. Interleaved timing (load 2.2–3.4, digests
  off, 15 runs per build): Rust's `transport-si300` went from a median
  2.107 s (2.030–2.260) to 1.668 s (1.624–1.701, and one 2.77 s outlier),
  21 % less. Left as they were: the ELSEPA angle inversion (already
  guide-table assisted) and the hard transfer (a Newton solve on an analytic
  CDF), about 23 % of the core before this change; the copies of the segment
  buffers in and out of NumPy (about 4 %); and one elastic hint shared by a
  compound's elements, which moves between their tables.
- Mask width (local model, qwen4-35b; I reviewed and applied it). The
  rounding mask is now a `u64` (`Site::bit`, `mask`, `set_mask`, `with_mask`,
  the atomic, and the three `reference_*` bindings), with a compile-time check
  that the last site stays below bit 64; the Python calibration already
  treats masks as integers. A new test checks that bits without a site are
  dropped.
- Output digests, Rust against Numba (Numba's from round eight or this
  round, its code unchanged), on the final tree: identical in all 50 arrays
  of `mos2_5mev`, `layered` and the six `hopg` cases (through the scratch
  mirror), in `transport-si300` (34) and `photon-case` (6), and, after the
  photon fix, in `photon` and `pair` (39 each). `channeling-demo` and the
  axial cases are bounded (above).
- Timing after the round (load 7–13): `transport-si300` 2.89–2.95 s under
  Numba and 2.28–2.35 s under Rust (warm runs, digests included), 0.79 of
  Numba's; `mos2_5mev` 51.0 s and `layered` 8.9 s, one run each, against
  round ten's 46.8–47.3 s and 7.0–8.0 s at load 3–6.
- Gate after round eleven: `cargo fmt`, `clippy -D warnings` and
  `cargo test` are clean, with 263 tests under both rounding masks; 2,103
  parity tests pass; `check-lines`, `complexity --check`, import-linter (17
  contracts), the repository-map check and ruff (208 changed files) pass. The
  suites this round's code reaches have identical failure sets on both
  backends, each the same entries as in round eight: `transport` (2,183
  passed; 53 failures), `transport-collisions` (1,027; 1),
  `transport-cascades` (243; 0), `transport-runner` (602; 56) and `spectrum`
  (1,422; 53).

Next:
- the sinc² window reducer is still the largest single cost (37.1 of 54.6 s
  in `mos2_5mev`, 3.4 of 7.6 s in `layered`, under load), and all of it is
  per-point work: round ten found the tails negligible (0.1 % of lines in
  convolution mode, no direct-row tail points). Each point costs one
  `vector_sin`, which a bit-exact twin cannot avoid (no recurrence or
  asymptotic tail reproduces its bits), so the levers left are a faster
  bit-exact `vector_sin` kernel or a window policy with fewer points, which
  changes the output and would bump its model marker;
- the coherent block route (`_batched_coherent_block`) still builds its
  `(rows, N_g)` arrays; here only the `hopg` coherent cases reach it, in a
  fraction of a second;
- the lockstep core's remaining levers are small and bit-neutral: copy the
  segment buffers in and out of NumPy only over the rows a call wrote (about
  4 % of `transport-si300`), and keep one elastic hint per element rather
  than per electron in compounds. Its other large costs are inherent to the
  twin: the ELSEPA angle inversion, the hard transfer's Newton solve, the
  soft-loss sample and libm `log` of fresh draws;
- an idle-machine re-time of `layered` and `axial-prod`, and of rounds nine
  to eleven in full (round ten caught one quiet `mos2_5mev` run, 53.3 s,
  before its Laue and lane-grouping changes; round eleven's closing runs were
  at load 7–13);
- the axial catalog's parallel eigensolve (4.8 s of 11–12 s in `axial-prod`):
  `faer`'s `Par::rayon(n)` splits the tridiagonal update by the declared `n`,
  not by the pool, so a fixed `n` could keep bits independent of the thread
  count (needs the `rayon` feature and a determinism check);
- the SciPy long tail (census of `src/pyrite` imports, 2026-11-28; updated
  after round four). Now twinned and routed: the Bessel functions (`j0`,
  `jv`, `ive`, `k0`, `k1`), `spence`, `sici`, `airy`,
  `eval_hermite`/`eval_genlaguerre`, `voigt_profile`,
  `find_peaks`/`peak_widths`, `minimize_scalar`, `scipy.stats.t` (integer
  `df` up to 1,000), and `brentq`, `ndtr`/`ndtri` and `expm` at every
  caller; the two bounded-parity quantum host steps (round ten) run on
  `rustfft` where it is faster. Left: `scipy.fft` at the three exact-class
  host paths round nine's census lists, and the diagnostic-only
  `lobpcg`/`eigsh`. A bit-exact FFT twin would have to reproduce the
  installed SciPy's FFT (DUCC's `duccfft` in this environment, not
  pocketfft): its plan, twiddles and butterfly order, and the multiply-add
  contractions round ten found in its build. Two `hopg` audit cases reach
  the exact-class paths through the scratch mirror, cheaply:
  `crystal300-coherent-hr` (the node-window `rfft`, 5 ms) and
  `crystal300-binmean` (the host NUFFT, 69 ms in all), in runs of 0.2–0.3 s.
  `scipy.constants` is literal values, and `laue_mode_intensities` keeps
  only its per-energy preparation in NumPy (libm's `csqrt` is not
  reproduced);
- `pyrite-dev typecheck` (ty) reports 40 diagnostics, the same before and
  after the 2026-12-05 dead-code cleanup. 35 are in files the port changed:
  most are `invalid-argument-type` at `_native` calls (the grouped window
  and formation reducers, the `grids_energy_*` helpers), and three name
  `scipy.interpolate._dierckx` members. 5 are in files it did not change
  (`materials/_cif.py`, `montecarlo/runner/host_cpus.py`). `verify` needs
  them fixed;
- the eager Numba imports stay until P9 deletes the Numba kernels (round
  four above);
- the CUDA paths (P7);
- the calibration of `numpy_log` and `numpy_exp` on x86-64 Linux, where
  NumPy may use its own SIMD loops rather than libm; the same holds for
  `sin` and `cos`, which the formation and crystal twins assume are libm's,
  and glibc's `sincos` needs the check §7 rule 17 made on Darwin, and for
  the complex `abs`, division, `exp` and `expm1` sites, which model NumPy's
  arm64 loops and Apple's libm (where they fail to verify, the Laue grid
  keeps NumPy);
- lab-node (Linux x86-64) parity with fetched tables: commit, then
  `pyrite remote`, where the calibration will show which sites reproduce;
- P8, the run loop in Rust, which by the ordering above starts once P3 and
  P4 have flipped; the flips wait on the two Linux items before it.

### P1 — Foundations (≈8k)

RNG; constants pinned to the values in use; grids, energy bins and the continuum
grid (including its libm-free `_exp_series`); interpolation; special functions;
root finding; the resolved-case-spec types and the binding conventions of
[§4.2](#42-the-boundary-between-python-and-rust) (errors, cancellation,
streaming, stubs).
**Exit:** RNG known-answer tests pass; the Python facades call Rust behind the
selector for these modules; their tests pass on both backends; no digest
changes.

### P2 — Materials and tables (≈8k of 11.5k)

- Crystal geometry, structure and form factors, Debye–Waller (the Debye
  integral: 64-point Gauss–Legendre plus `brentq`).
- EPDL lin-lin interpolation with `searchsorted(side="right")` at edges.
- The Chantler f1 not-a-knot cubic spline over xraydb's native nodes, trimmed to
  the query span plus three (`coherent_dispersion.py:161-188`): values depend on
  the query span, so the spline must be reproduced exactly.
- Readers in Rust for the fetched SHA-pinned `.npz` sets and the
  ELSEPA/SBETHE/BremsLib bundles; the xsgen post-processing calculations.
- Stays Python: the catalog TOML, the 66 packaged CIFs parsed by gemmi, xraydb
  and endf-parserpy lookups (they hand numbers to the core), and the xsgen
  driver (gfortran build, runs, manifests).

**Exit:** the catalog golden within its tolerances (ideally bit-exact); table
digests unchanged; the `materials` and `xsgen` suites green on both backends.

### P3 — CPU transport (≈25k; critical path)

Port by closed kernel family — an entry kernel plus every device function it
calls, because Numba-to-Numba calls cannot cross into Rust cheaply. Within a
family, port bottom-up, checking each Rust device function against its Numba
twin on generated inputs (both are callable from Python), then assemble the
entry kernel.

| Slice | Content | Parity target |
|---|---|---|
| P3a | RNG plumbing, kinematics, stopping/straggling, elastic | bit-exact per call |
| P3b | per-electron core: `make_cpu_transport_core` and its 14 specializations (`core_specializations.py`) become generics or const generics; shells/hard inelastic; radiative | bit-exact per history |
| P3c | lockstep core, if D9 keeps it: NumPy PCG64 `Generator` draws in step-major order | bit-exact per case, so the physics-baseline goldens stay unchanged |
| P3d | secondaries, positrons, cascades and their host-side generation loops | bit-exact per lineage |
| P3e | photon transport (NumPy on CPU today) with Philox4x64 streams | bounded per event, statistical in aggregate |

**Exit per slice:** parity on the corpus; the `transport`,
`transport-collisions` and `transport-cascades` suites green on both backends;
kernel tests ported or re-pointed; performance gate; default flipped; Numba code
deleted one release later.

### P4 — Spectrum (≈25k)

- CXR, PXR, coherent bremsstrahlung, bremsstrahlung, characteristic and
  transition-radiation scoring; line grids and the automatic line-grid policy.
- The in-house NUFFT (`_fourier_spread.py`, `_fourier_host.py`). FINUFFT and
  cuFINUFFT back only the opt-in `line_quadrature="bin-mean"` path: drop it or
  bind the FINUFFT C API.
- Si(t) ported from the existing CUDA C series/Lentz/asymptotic code (against
  40-digit mpmath: ≤1e-15 absolute for t ≤ 4, ≤2.1e-15/t beyond).
- The 50-digit interval certificates for the coherent flat-term omission
  (`coherent_form_factor.py`, `coherent_transverse.py`), decision-identical.
- Cancellation guards ported literally: the formation-factor series switch, the
  escape series, the Doppler and recoil forms, arctan-difference line masses.

**Exit:** `spectrum`, `spectrum-coherent` and `spectrum-brem` green on both
backends; baseline spectra within their pinned tolerances or bit-exact.

### P5 — Channeling and quantum (≈18k)

- Planar Bloch states (dense Hermitian `eigh`, 33×33 at the default H = 16) and
  axial states (289×289).
- Lindblad kernels (composite Gauss–Legendre; `j0`/`jv`/`ive` series, `ive` at
  high integer orders).
- Density-matrix Strang splitting with `expm` of a non-Hermitian matrix per
  block (port SciPy's Padé scaling-and-squaring); jump steps by FFT.
- Planar MCWF, a CPU-only per-electron loop and a real throughput candidate.
- Axial split-step FFT2 and fibre unraveling (non-Hermitian `eig` with a
  conditioning guard, `brentq`).
- Emission (`eig` plus `inv`, `wofz`, `voigt_profile`).
- LOBPCG and ARPACK appear only in diagnostics: use dense solvers or port last.
  `quantum/` configuration stays Python; its one `jv` moves.

**Exit:** `quantum` and `channeling` green on both backends; MCWF matches the
density solver within 3 SEM; literature checks unchanged; bounded tolerances
documented per quantity.

### P6 — Detectors, instrument, energy grid (≈10k)

Detector response (Gaussian blur, relied on bit-for-bit against
`gaussian_filter1d` on uniform grids; erf pixel fractions; Poisson and normal
readout with coordinate-keyed Philox draws; Kramers–Kronig with `spence`;
`brentq`/`minimize_scalar` in CTR inference), instrument geometry, and the
energy-grid ladders and Richardson acceptance. Instrument descriptions and
energy-grid artifact identity stay Python.
**Exit:** owning suites green on both backends; energy-grid artifacts
byte-identical.

### P7 — GPU in Rust (every family)

Per D4: each family's GPU path ports after its CPU parity. Statistical parity
against the Rust CPU backend and against CuPy; throughput at least CuPy's on the
RTX 5080 node; mixed-precision variants preserved; ROCm kept if the route
supports it. CuPy, cuFINUFFT and the `amd`/`intel` extras go when the last
family flips; the `nvidia` extra keeps only the runtime libraries the chosen
route loads, if any.

### P8 — Simulation runner (≈11.6k)

The run loop moves, so a case runs entirely in Rust: case preparation and
per-case tables; the `run_cases` modes replaced by in-process threads and device
streams ([§4.6](#46-parallelism-and-determinism)); block transport, chunking and
step budgets; streamed scoring, selection and line grids; adaptive convergence;
OOM recovery and host admission; GPU stream overlap. Finished cases stream back
to Python ([§4.2](#42-the-boundary-between-python-and-rust)). Stays Python:
campaign and sweep orchestration, checkpoints, results, observations, CAS and
execution artifacts, the executors (local, SLURM array, Dask), remote and the
preflight. Apps that import runner internals switch to the API first.
**Exit:** `transport-runner` and the checkpoint/results/observation suites
green; identity pins unchanged without re-minting; existing workspaces and
checkpoints resume across the switch; a full CPU campaign on the lab node from
an installed wheel (D1 goal 4).

### P9 — Finish: no numerics left in Python

- Move the numerical helpers still in `apps`, `plots`, `validation`, `results`
  and `cli` behind the API; the import bans find them.
- Remove `numba`, `scipy`, `mpmath` and any other runtime dependency only the
  moved code used; keep SciPy and mpmath as test and check dependencies; turn
  on the bans ([§4.2](#42-the-boundary-between-python-and-rust)).
- Delete `_jit_cache.py`, `_jit_warm.py`, the Numba cache configuration and the
  `pyrite-dev startup` cache modes that no longer apply.
- Update the contributor guide, the startup-latency and precision docs,
  AGENTS.md, CLAUDE.md and the skills
  ([§8](#8-repository-and-process-changes)); publish the release and its Zenodo
  record.

**Exit:** the runtime dependencies hold no numerical library beyond NumPy; the
bans pass; every ledger claim keeps a resolving anchor; identity pins unchanged
except for recorded marker bumps.

**Ordering:** P0 → P1 → P2 → {P3 → P4} ∥ P5 ∥ P6; P7 trails each CPU family;
P8 starts once P3 and P4 have flipped and takes in channeling and detector cases
as P5 and P6 land; P9 is last.

## 7. Porting rules

Traps when translating Python/Numba to Rust; they belong in a `rust-port` skill.

1. `%` and `//` follow Python floor semantics; Rust `%` and `/` truncate. Use
   shared `py_mod`/`py_floordiv` helpers.
2. Numba integers wrap silently; Rust debug builds panic. Use `wrapping_*`
   where wrapping is intended (RNG, hashes) and keep overflow checks on in tests
   to surface latent bugs.
3. Numba does not bounds-check; Rust does. A new panic is a found bug: fix it in
   both backends.
4. Numba's default `error_model="python"` raises `ZeroDivisionError` on division
   by zero; Rust returns inf or NaN. Decide per call site.
5. Python `round()` is half-to-even: use `f64::round_ties_even`.
6. NaN-aware `min`/`max`: mirror the exact Python or NumPy expression, not
   `f64::min`.
7. Integer powers, `np.sum` and `np.dot`: mirror the evaluation order when
   bit-exact parity is required (NumPy sums pairwise; BLAS reorders).
8. Python dicts keep insertion order: use `IndexMap` or `BTreeMap`, never
   `HashMap`, for anything that reaches output or a digest.
9. NumPy's default `argsort` is not stable: check whether results depend on tie
   order.
10. Python `repr` writes `1e-05` and `1e+16`; Rust/ryu writes `1e-5` and `1e16`.
    Any text the core hashes or writes must reproduce Python's spelling.
11. Python integers are unbounded: check arithmetic on seeds and counters that
    could exceed `i64`.
12. `json.dumps` defaults to `ensure_ascii=True` and `allow_nan=True` (`NaN`,
    `Infinity` tokens) and keeps `1` and `1.0` distinct; separators differ by
    digest family. This matters only for a digest moved into the core
    ([§4.7](#47-persistence-and-identity)). The case seed
    `1000*i_c + 10*i_e + 1 + 100_000_000*i_n` (`campaign/sweep.py:1230`) stays
    computed in Python and crosses the boundary as an integer (rule 16).
13. Keep every RNG constant and the exact draw order per core: the SplitMix64
    increment, every stream and lineage salt, lockstep's step-major order.
    `_VACANCY_SALT` equals `_RADIATIVE_STREAM_SALT`
    ([Appendix C](#appendix-c--found-in-passing)); preserve it for parity and
    change it only with a marker bump.
14. Identity-relevant arithmetic already avoids libm
    (`_continuum_grid._exp_series`): port such code literally and never
    substitute `f64::exp`.
15. Some FP32 kernels copy CuPy's rounding exactly (`spectrum/cxr/_fused.py`);
    some constants are hard-coded (`materials/crystal.py:47-53`) where others
    come from `scipy.constants`. Pin both sources in `pyrite-core`; Python code
    that still needs a constant reads it from `pyrite._native`, so there is one
    source.
16. Values crossing the boundary keep their meaning: Python `int` seeds and
    counters become `u64`/`i64` with a range check, `bool` never becomes an
    integer, `None` maps to `Option`, and NumPy arrays must be C-contiguous with
    the expected dtype — the binding converts once or rejects, never copies
    inside a hot loop.
17. LLVM's code generator merges a `sin` and a `cos` of one argument in one
    block into one `sincos` call (`__sincos_stret` on Darwin), whose sine
    differs from libm's `sin` for about 1.4 % of arguments in `[0, 1)`.
    NumPy's float64 `sin`/`cos` ufuncs and its complex `exp` call libm
    separately, so twins of NumPy code call `pyrite_reference::libm_sin` and
    `libm_cos`, which keep each call alone in a non-inlined frame. In the
    ported Numba kernels Numba's LLVM merges the same pairs as Rust's (their
    differential tests pass bit for bit), so twins of Numba kernels keep the
    plain calls.

## 8. Repository and process changes

- **Build:** maturin replaces hatchling (mixed Rust/Python layout);
  a committed `Cargo.lock`; pixi installs conda-forge `rust` in every
  environment and builds the extension, so a checkout needs no rustup.
- **Gates:** `pyrite-dev verify` adds `cargo fmt --check`, clippy
  (`-D warnings`), `cargo deny` (licenses, advisories), rustdoc builds, `.rs`
  line budgets (1,250 per module, as for `.py`), a complexity ratchet for Rust
  like today's CC > 20 one (`rust-code-analysis` or clippy's cognitive
  complexity) and ledger coverage over `.rs`. `pyrite-dev test-suite` runs
  nextest profiles beside pytest. The 17 import-linter contracts stay for the
  Python that remains.
- **CI:** cached Rust builds (sccache) on Linux and macOS; each PR job builds the
  extension once; release jobs build the wheel matrix (maturin-action); still no
  GPU in CI.
- **Release:** platform wheels and an sdist to PyPI under `pyrite-mc`; GitHub
  releases feed Zenodo as today; the version-bump policy, `*_MODEL` markers and
  `tables-*-N` tags are unchanged.
- **Remote:** the lab node installs a manylinux wheel of the synced commit,
  built locally in a container or by CI, instead of compiling caches; GPU
  parity runs stay on the remote box (AGENTS.md rule).
- **Docs hosting:** Read the Docs gets a Rust toolchain for autodoc, or mocks
  `pyrite._native` ([§4.8](#48-user-facing-surfaces)).
- **Agent tooling:** AGENTS.md and CLAUDE.md gain the cargo commands and the
  Rust halves of the suites; Serena adds rust-analyzer; a new `rust-port` skill
  carries [§7](#7-porting-rules) and the harness recipe; `monte-carlo`,
  `performance`, `scientific-library`, `physics-review`, `regen-golden`,
  `release`, `run-pyrite` (rebuild after `.rs` edits) and `remote-gpu-jobs` are
  updated. `marimo-pair`, `notebook-workflow` and `tutorial-authoring` stay.
- **Licensing:** the UCLA Academic license covers the crates; `cargo-about`
  generates the third-party notices shipped in the wheels; `cargo deny`
  enforces the allowlist.

## 9. Effort

Rough, to be replaced by the velocity measured in P0 and P1. Assumptions: a
careful scientific port validates 20–40k Python code lines per FTE-year; tests
port about twice as fast; agent-assisted translation shortens typing, not
validation.

| Scope | Phases | What moves | FTE-years |
|---|---|---|---:|
| Foundations, tables, CPU kernels | P0–P6 | ≈95k code lines and ≈7k kernel-level test functions | 3–6 |
| GPU kernels in Rust | P7 | 96 `cupyx.jit`, 29 CUDA C and 10 Elementwise/Reduction kernels | 0.75–1.5 |
| Simulation runner | P8 | ≈11.6k code lines and the runner tests | 0.5–1 |
| Finish | P9 | numerical leftovers in the interface, dependencies, docs and agent tooling | 0.25–0.5 |
| **Total** | | **≈105k Python code lines** | **≈4.5–9** |

With three people working on it, that is roughly one and a half to three years.
The pure-Rust version of this plan estimated 8–16 FTE-years; keeping Python as
the interface removes the CLI, orchestration, persistence, apps, docs and checks
ports and most of the test port.

## 10. Risks

| Risk | Mitigation |
|---|---|
| Silent physics drift | Parity classes, the differential corpus, marker bumps on flips, ledger re-anchoring |
| Losing kernel oracles when Numba code goes | Record before delete; the end-to-end goldens stay Python tests for good; never delete a test before its replacement is green |
| Rust GPU tooling not ready (CubeCL f64 and atomics; cuda-oxide experimental) | CuPy keeps the GPU paths until P7; re-spike at P7; if neither route is ready, keep CuPy for those families or revisit the kernel rule ([§4.5](#45-gpu)) |
| A chatty or copying boundary eats the gains | Coarse batched calls with the GIL released and zero-copy arrays; the P0 overhead measurement; P8 removes per-block Python from the run loop |
| Build and distribution friction (wheel matrix, manylinux, macOS, Windows, free-threaded Python, sdists needing Rust, CUDA linking) | P0 wheel spike; maturin-action; abi3 where possible; runtime-loaded CUDA; HDF5 stays with h5py |
| Docs build needs the extension | A Rust toolchain on Read the Docs, or a mocked `pyrite._native`; tutorials render from snapshots |
| Two languages for contributors | Interface work (API, CLI, apps, docs, checks) needs only a build; contributor guide; equations and ledger anchors in doc comments |
| Thread oversubscription (Rust threads inside Dask or SLURM workers) | One thread budget set by the executor and passed to the core |
| Tests that monkeypatch Python internals stop testing shipping code | The [§5.3](#53-tests) audit per family |
| Lockstep bit-exactness (NumPy `Generator` semantics inside Numba) | Known-answer tests against NumPy; D9 allows retiring lockstep |
| Years of dual backends | Short family windows, D7 Rust-first rule, old backends deleted one release after their flip |
| No measurable payoff, or velocity overestimated | P0 no-go gate; flips only on measured gains; re-plan after P1 |
| Review bottleneck (#277) | Budget review per family; bit-exact evidence shrinks review load |

## 11. First steps (about four weeks)

1. Decisions: settled 2026-11-24; end state revised and goal 4 restated
   2026-11-26 (D1, D2). Still to settle: D8 (who staffs the spikes), which
   gates scheduling.
2. Run the baselines in [§5.5](#55-gates-for-the-d1-goals) on the laptop and
   the lab node, set the numeric gates, and commit them.
3. ~~Draft and accept the P0 ADRs~~ — ADR-0024 and ADR-0025 accepted
   2026-11-24, revised 2026-11-26 before landing.
4. P0 spikes ([P0](#p0--decide-measure-spike-gates-everything)). Done on
   macOS arm64, 2026-11-26, and committed on branch `rust-core-p0`: RNG and
   stopping/straggling bit-exact through `pyrite._native`, the boundary
   overhead, and the maturin build
   ([P0 progress](#p0-progress-2026-11-26)). Remaining: rebase that branch
   onto `main` (now pixi), then CubeCL against cuda-oxide, the wheel matrix
   with a Read the Docs build, and x86-64 parity on the lab node.
5. `triage` this plan into an epic issue plus P0 slices (outward-facing; needs a
   maintainer's go-ahead).

## Appendix A — dependency mapping

| Python dependency | Used for | After the port | Parity and risk |
|---|---|---|---|
| numba | CPU kernels | removed; plain Rust and `rayon` | bit-exact feasible |
| cupy, `cupyx.jit`, RawKernel | GPU kernels | removed; CubeCL or cuda-oxide, chosen at the P7 re-spike (D4) | statistical |
| cufinufft, finufft | opt-in NUFFT paths only | removed; drop the path, or bind the FINUFFT C API from Rust | bounded |
| dpnp, dpctl | Intel extra (array namespace, no kernels) | retired (D4) | — |
| numpy | arrays, ufuncs, `SeedSequence`/PCG64/Philox | stays for arrays at the interface; RNG and kernels move to `pyrite-rng` and the crates | bit-exact RNG; bounded where NumPy uses SIMD ufuncs |
| `scipy.special` (ndtr, ndtri, erf, jv, j0, ive, k0, k1, airy, spence, sici, wofz, voigt_profile, eval_genlaguerre, eval_hermite) | special functions | `xsf` crate; `errorfunctions` (a port of the Faddeeva package) as fallback; Si(t) from PyRITE's CUDA C; SciPy stays a test oracle | near bit-exact; check `ive` at high orders, `k0`/`k1` at large arguments, `ndtri` tails |
| `scipy.linalg` (expm, eigh, eig, inv) | quantum solvers, DTR | `faer`; port Al-Mohy–Higham `expm` | bounded; pin eigenvector phase conventions |
| `scipy.sparse.linalg` (eigsh, lobpcg) | axial diagnostics only | dense `faer` solvers, or `linfa-linalg` LOBPCG | bounded |
| `scipy.optimize` (brentq, minimize_scalar) | root finding, CTR inference | port SciPy's C `brentq` and Brent | bit-exact feasible |
| `scipy.fft` | spectra, optics, channeling | `rustfft`/`realfft` | bounded |
| `scipy.interpolate` (not-a-knot splines, `make_interp_spline`, `make_lsq_spline`, `PPoly`), `ndimage.gaussian_filter1d`, `integrate.simpson`, `stats.t`, `signal.find_peaks` | assorted | port the subset used; `statrs` for distributions | bounded; Chantler f1 and the Gaussian blur need exact algorithms |
| `scipy.constants` | CODATA values | literals pinned in `pyrite-core`, read by Python through `pyrite._native` | bit-exact |
| mpmath | 50-digit interval certificates; test oracles | `astro-float` in the core; stays a test oracle | decision-identical |
| threadpoolctl | BLAS thread limits for NumPy and SciPy | dropped if nothing in the interface still needs it | |
| h5py, zstd | HDF5 storage, transfer frame | stay | unchanged |
| pickle | permanent legacy reads (ADR-0009) | stays | unchanged |
| polars, pandas | in-memory tables | stay | |
| click, tabulate, tqdm, psutil, platformdirs, tomlkit | CLI, environment, configuration | stay | |
| xraydb | f0, Chantler f′/f″, edges, lines, widths | stays as the data source; interpolation moves to the core | the f1 spline must match exactly |
| gemmi | CIF parsing at catalog load | stays at the Python edge | unchanged |
| endf-parserpy | EEDL/EADL parsing | stays at the edge; the core receives the parsed sections | value-identical by construction |
| easygdf | GDF beam files | stays | |
| pint | unit inputs | stays (D16) | |
| mp-api, COD fetches | external structure databases | stay | |
| marimo, anywidget | apps, docs demo | stay | |
| matplotlib, plotly, datashader, imageio, kaleido | figures | stay | |
| optuna | optimization studies | stays (D15) | |
| dask, distributed, dask-jobqueue | cluster executor | stay; workers pass a thread budget to the core (D15) | |
| sphinx, myst-nb, pydata-sphinx-theme | docs | stay; rustdoc added for the crates (D13) | |
| pytest, xdist, ruff, ty, import-linter, radon | tests and gates | stay; nextest, clippy, rustfmt, `cargo deny` and `rust-code-analysis` added | |
| abtem, Dans-Diffraction, xraylib | independent oracles | stay in checks (D14) | |
| hatchling | build backend | replaced by maturin | |

## Appendix B — evidence

- Line, decorator and import counts: `ast`/`tokenize` scans of `src/`, `tests/`,
  `checks/`, `scripts/` and `docs/` on 2026-11-22; per-area counts for the
  runner, orchestration, CLI, apps and devtools on 2026-11-26. Test-module and
  test-function counts are static (before parametrization).
- Cold start and import time: [startup-latency.md](../../docs/repo-design/compute/startup-latency.md),
  cache-mode table (Python 3.14, Numba 0.68.0, CuPy 14.2.0).
- Bit-for-bit contract: [gpu-transport-rawkernel.md](../../docs/repo-design/compute/gpu-transport-rawkernel.md),
  "What is and is not bit-for-bit"; default `transport_core="lockstep"`.
- RNG: `montecarlo/transport/kinematics.py:172-311`, `lineage.py:51-86`,
  `straggling.py:33-54`, `host_pass.py:257`; channeling's CUDA Philox4x32-10 in
  `montecarlo/channeling/_axial_cuda_rng.py`; stream table in
  `docs/computation/random-streams.md`.
- Dispatch: `_backend.py:356-432`, `montecarlo/transport/batching.py:316-381`,
  `_jit_launch.py:375-392`, `montecarlo/runner/__init__.py:198-213, 312-352`.
- Identity: `campaign/profiles.py:546-851`, `campaign/sweep.py:1230`,
  `montecarlo/trajectories.py:198-204`, `remote/physics_identity.py`,
  `tests/data/identity-pins.json`.
- Goldens: `tests/helpers/physics_baseline.py:128-170`,
  `tests/materials/test_material_catalog.py:2262-2273`.
- Persistence: `checkpoints/_checkpoint_io.py`, `_result_v2.py`,
  `_checkpoint_store.py`, `observations/store.py`, ADR-0009.
- Browser demo: `docs/demo/results_app.py:14` (never imports `pyrite`).
- Docs: 630 Markdown files under `docs/`.

## Appendix C — found in passing

Not part of the port; worth separate issues.

- `_VACANCY_SALT` (`montecarlo/transport/photon_feedback.py:35`) has the same
  value as `_RADIATIVE_STREAM_SALT` (`_jit_radiative.py:17`). The key
  derivations differ, so no stream collision has been shown, but the two stream
  families share their domain-separation constant.
- `docs/computation/precision-and-tolerances.md` lists transport as float64,
  while `auto` precision selects mixed on the exact CUDA core
  (`montecarlo/transport/precision.py:23-24`).
- `docs/repo-design/storage/checkpoint-case-store.md:12-17` describes CAS blobs
  as `.pkl` ("a stable layout token"); ADR-0009 and the code use `.h5`.
- The name expansion ADR-0025 retired still appears in code: the eyebrow text in
  `src/pyrite/apps/compare_app.py:60` and `src/pyrite/apps/pixel_app.py:56`, and
  the table-record README written by `src/pyrite/xsgen/bundles.py:284`. The app
  edits need `pixi run marimo check`; the README text ships with the next table
  release.
- On osx-arm64 the `default` and `py314` pixi environments do not install
  without FFTW headers: the `oracle` group's `abtem==1.0.10` needs `pyfftw`,
  which PyPI ships for macOS arm64 only as an sdist. conda-forge builds
  `pyfftw` for osx-arm64, so taking it from there, as the workspace does for
  other compiled packages, would fix it. On osx-arm64 and win-64 the Python
  3.13 environments also lock Numba 0.62.1 and NumPy 2.3.5, where
  `docs/repo-design/development-workspace.md` states 0.68.1 and 2.5.5 (true
  on linux-64).
