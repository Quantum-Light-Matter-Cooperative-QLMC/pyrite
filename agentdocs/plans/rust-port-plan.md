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
