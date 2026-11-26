# 0024 — Rust core behind the Python API

- **Status:** Accepted — 2026-11-26 (revised before landing; the 2026-11-24 version chose pure Rust)
- **Date:** 2026-11-26
- **Context:** sequencing and evidence in `agentdocs/plans/rust-port-plan.md`; no tracking issue yet

## Context

PyRITE is Python around compiled kernels: 130 Numba functions on the CPU, and
96 `cupyx.jit` and 29 CUDA C kernels on the GPU. The rest is about 186k lines of
Python code, with 164k more in tests and 49k in physics checks (counts exclude
blanks, comments and docstrings). The design has three measured costs:

- **Cold start.** A cold first simulation spends 28.3 s of 32.3 s compiling
  Numba kernels on a laptop CPU and 14.8 s of 16.6 s on the RTX 5080 node; a cold
  CUDA run adds 14.6 s of NVRTC for 158 kernels
  ([CPU startup latency](../repo-design/compute/startup-latency.md)). The disk
  cache that hides this overrides a private Numba API
  (`src/pyrite/_jit_cache.py`).
- **Duplicated physics.** CPU and CUDA electron transport "address the same
  arithmetic only by transcription, not by sharing code"
  (`src/pyrite/montecarlo/transport/_jit_device.py`). A positional-signature
  test and numeric parity tests are the only guards against drift.
- **Deployment.** Remote runs sync the source tree and run it in a pixi
  environment on the node; CPU parallelism is a process pool whose width is
  capped by memory.

None of these costs comes from the Python interface: the API, the CLI,
configuration, persistence, the apps and the docs. Users, tutorials and the
validation checks depend on that interface.

## Decision

1. **End state.** Every simulation and numerical calculation runs in a Rust
   core; Python stays as the interface around it. `import pyrite`, the governed
   API, the `pyrite` CLI, configuration, persistence, the marimo apps, plotting,
   remote execution, the docs, the tests and the validation checks stay Python.
2. **Boundary.** Python resolves *what* to run: it validates configuration,
   applies presets and defaults, assigns seeds, computes identity and lowers
   each case to a resolved specification of plain data. The core computes
   everything from that specification — table preparation, transport, scoring,
   reductions and convergence, on CPU threads and GPUs — and returns arrays.
   Python may move and reshape arrays, convert units and format output, but
   implements no physics model or numerical algorithm. When the port ends,
   `src/pyrite/` imports neither Numba, CuPy, SciPy, mpmath nor `numpy.random`;
   tests and checks keep them as independent oracles.
3. **Interface.** One private extension module, `pyrite._native`, built with
   PyO3 and maturin and shipped in the `pyrite-mc` platform wheels. Calls are
   coarse-grained, release the GIL and pass NumPy arrays without copying;
   finished cases stream back, so Python keeps checkpointing as cases complete.
   Physics functions that tests and checks call directly get private bindings,
   so validation exercises the shipping code. The Rust crates are internal and
   carry no public API promise.
4. **Goals.** Each is turned into a measured gate from baselines before the
   first default flip:
   - cold start: no JIT or NVRTC compilation at run time, and one precompiled
     wheel per platform;
   - throughput: no kernel family slower, and channeling/quantum solvers and
     multi-case CPU campaigns faster;
   - maintainability and safety: no `unsafe` in physics crates, every CPU/GPU
     pair either sharing one source or having a differential test per device
     function, and no numerical code left in Python;
   - cluster runs from one installed wheel, with no compiler, CUDA toolkit, CuPy
     or JIT cache on the node. This replaces the 2026-11-24 goal of runs with no
     Python at all, which a Python interface rules out.
5. **Migration path.** Kernel families move one at a time behind the existing
   Python API, then the run loop. The Python test suite stays the oracle, and
   most of it stays permanently; kernel-level tests move to Rust or call the
   bindings. Reference outputs are committed as fixtures before the Numba code
   that produced them is deleted. There is no big-bang rewrite.
6. **Invariants.**
   - The public API, the CLI contract and every persisted format are unchanged;
     nothing is deprecated because of the port.
   - Identity digests and result files stay byte-identical, because Python keeps
     computing and writing them. The legacy reader of
     [ADR-0009](0009-result-persistence-format.md) stays as it is.
   - Backend choice stays outside physical identity. A default flip that changes
     numerical output bumps the owning `*_MODEL` marker and re-mints the
     identity pins.
7. **Repository layout.** A Cargo workspace at the repository root
   (`Cargo.toml`, `crates/`) sits beside `src/pyrite/`; maturin replaces
   hatchling as the build backend. Crate boundaries mirror the import-linter
   contracts. `pyrite-dev` stays the developer entry point and gains the cargo
   checks.
8. **GPU.** CuPy keeps every GPU path working until the GPU phase. A first spike
   compares CubeCL with NVIDIA's cuda-oxide, using today's CuPy kernels and a
   CUDA C++ version as baselines. It is repeated when the GPU phase starts, and
   the route is chosen then. ROCm continues only if the chosen route supports
   HIP.
9. **Physics validation.** `Validation:` markers move into Rust doc comments.
   Porting a ledgered claim re-anchors its source-to-code agreement, with the
   parity evidence attached; any further status change stays a human decision.

The plan tracks the decisions still open: parity classes, the wheel matrix and
distribution, transition policy, staffing and the lockstep core. Each gets its
own record where it needs one.

## Consequences

- No JIT or NVRTC compilation at run time. Remote nodes install a wheel instead
  of building caches, and CPU threads share tables instead of loading them per
  process.
- Users keep their code, commands, files and Pint unit inputs. The marimo apps,
  tutorials, Sphinx docs, optuna studies and Dask executor stay and reach the
  engine through the API.
- Wheels become platform-specific (Linux, macOS, Windows) and are built in CI.
  Building from source, including a development checkout, needs a Rust
  toolchain, and the docs build either compiles the extension or mocks it.
- About 105k lines of Python code move to Rust, together with the kernel-level
  tests (about 7,000 test functions import kernel internals). The API, CLI,
  orchestration and persistence tests, the end-to-end goldens and the
  validation checks stay Python and need at most import changes.
- Each kernel family runs both backends until its Rust default has shipped for
  one minor release.
- If neither Rust GPU route meets its gates when the GPU phase starts, CuPy stays
  for the affected families until one does, or a new record relaxes the kernel
  rule.
- [ADR-0025](0025-project-identity-after-rust-port.md) records the identity
  decisions. [ADR-0004](0004-package-and-repository-structure.md) gains the
  `crates/` tree beside `src/pyrite/`.
  [ADR-0009](0009-result-persistence-format.md),
  [ADR-0014](0014-packaged-data-layout.md) and
  [ADR-0015](0015-xraydb-atomic-scattering-data.md) stand, because persistence
  and data sources stay in Python. The physics contracts of
  [ADR-0017](0017-in-tree-physics-extension-contract.md) become Rust traits as
  their families move. [ADR-0003](0003-content-addressed-artifact-model.md) and
  [ADR-0019](0019-cli-configuration-ownership.md) carry over unchanged.
- The README's "From Python to Rust" section describes this end state.
