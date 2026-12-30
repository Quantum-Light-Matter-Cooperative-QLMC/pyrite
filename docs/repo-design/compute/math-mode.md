# Floating-point math mode

The `math` setting selects floating-point arithmetic and the numerical methods
used for eligible final spectra. The default is `reproducible`. To opt in, set
`KernelTuning(math="fast")` or use one of the settings below.

## Values

| value | guarantee |
|---|---|
| `reproducible` | Today's guarantees, unchanged: no Numba `fastmath`, device kernels compiled with `_backend.exact_rawkernel_options` (`--fmad=false` / `-ffp-contract=off`, #888), host-independent IEEE sines (`vector_sin`, #1459; strict `sinc2_fast` in the CPU node-window reducer, #1446), and bitwise parity wherever it is pinned now. Identity pins, physics baselines and validation evidence use it. |
| `fast` | Adopted kernels may use approximate transcendentals, fast-math flags and FMA contraction. [Final CPU spectra](cpu-fast-math.md#final-cpu-spectra) may use interpolation and cycle-averaged wings. [CuPy scoring](gpu-algorithms.md#fast-line-scoring) may interpolate smooth line or continuum sums or use a reduced sine. See [the `fast` guarantee](#the-fast-guarantee). |

Use `reproducible` for reference spectra, weak-feature comparisons and narrow
bands sensitive to the sampled phase. The relative change in a weak bin can
exceed 1% even when the integrated yield changes by only a few parts per million.
The fast scoring shortcuts preserve the requested grid and run after adaptive
stopping and reflection selection. See [Default flip](#default-flip).

## Where it lives and precedence

The mode resolves once per run, at one point: case lowering
(`campaign.lowering._with_run_options`) for the Python API, and
`dataset_identity` plus the legacy-sweep adapter for configured campaigns. Both
call `pyrite._math_mode.resolve_math_mode`:

1. an explicit value: `KernelTuning(math=...)` (`Numerics.execution.math`) in
   Python, or a `math` key in a catalog profile or `[numerics.NAME]` preset
   (`pyrite profile numerics set PROFILE --math fast`,
   `pyrite numerics create|set NAME --math fast`);
2. the `PYRITE_MATH` environment variable;
3. the `numerics.math` key of the user config store (`pyrite config set numerics.math fast`);
4. the built-in default.

`pyrite cache status` prints the mode a run that sets none would use and its
source (JSON: `payload.math`). Remote job scripts forward `PYRITE_MATH`; a
remote box resolves its own config store, so pin `math` in the profile or the
environment when a locally predicted checkpoint stem must match the remote run.

## The `fast` guarantee

- **Determinism:** run-to-run identical on one host, build and thread count
  where that is cheap (no adopted kernel may reassociate a reduction whose order
  depends on scheduling).
- **No parity across** instruction sets, devices, GPU models, Numba/LLVM,
  SVML or driver versions.
- **Accuracy.** Each kernel documents and tests its error criterion. A function
  approximation can have an absolute or ulp bound. Spectrum approximations
  have qualification margins on named fixtures. These do not bound every
  bin near a zero, sharp edge or undersampled line.
- **Statistics:** Monte Carlo outputs are statistically equivalent to
  `reproducible` within their Monte Carlo error. Branchy transport kernels whose
  accept/reject decisions consume RNG may adopt only with validation evidence;
  reassociation that changes RNG consumption order is out of scope unless
  validated.
- `nnan`/`ninf` flags only where a kernel's inputs are finite by construction.

## Identity and provenance

`math` **enters case identity** (owner decision 2026-11-25, option a), unlike
the `KernelTuning` rounding knobs:

- `Case.math` is `"fast"` or absent. Absent is `reproducible`, so every
  existing case key, `case_content_key` and dataset `parameter_sha256` is
  unchanged.
- `dataset_identity` adds `resolved_parameters.math = "fast"` only for a fast
  run (divergence-only). A fast run therefore has its own checkpoint stem and
  content-store keys: resume never mixes modes, and switching modes recomputes.
  Scoring saved trajectories under a different mode is refused like any other
  case-field mismatch.
- A fast run's dataset identity and `case_content_key` also carry
  `math_fast_model` (`_math_mode.MATH_FAST_MODEL`, #1469), the generation of the
  kernels `fast` swaps in. Bump it whenever a `fast` variant's output changes;
  `reproducible` digests never see it.
- Run provenance (`provenance["math"]`) records the mode, Numba version, SVML
  state (`numba.config.USING_SVML`), host CPU name and vector features, and the
  GPU model (`None` on the CPU).

Revisit option (b), provenance only, once validation shows statistical
equivalence.

## Kernel adoption

The runner enters `math_mode_scope(case_mode)` for every case
(`with_case_math_mode` on `run_case`, the reline mirrors and the emission
driver). The scope is process-wide, so runner worker threads see it; two
different modes cannot run at once in one process.

**Numba.** Decorate with `pyrite._math_mode.mode_njit(fast=FLAGS, **njit_options)`
instead of `njit`. `FLAGS` is `True` (all LLVM fast-math flags, which SVML's
low-accuracy transcendentals need) or the validated subset of `nnan`, `ninf`,
`nsz`, `arcp`, `contract`, `afn`, `reassoc`. The `reproducible` dispatcher is
exactly `njit(**options)`; the `fast` one compiles a renamed copy
(`<qualname>__math_fast`). The copy matters: Numba's on-disk cache index keys
on qualname, line and signature, not on `fastmath`, so two `cache=True`
dispatchers of one function would load each other's machine code. Calling the
kernel dispatches on `active_math_mode()`; an `njit` caller picks a dispatcher
with `kernel.for_mode(mode)` before it compiles.

**GPU.** Compile with `_backend.rawkernel_options(cp, mode, fast=FLAGS)`.
`reproducible` returns exactly `exact_rawkernel_options`; `fast` permits FMA
contraction (`--fmad=true` / `-ffp-contract=fast`) and appends the kernel's
validated flags. CuPy's cache separates option sets, but a builder that caches
its module (`lru_cache`) must key that cache on the mode.

Each adoption adds a test that `reproducible` is bitwise unchanged and that
`fast` stays within the stated bound.

**Adopted kernels.**

| Kernel | `fast` variant | Bound | Issue |
|---|---|---|---|
| CPU node-window reducer (`cxr/_node_window.py`) | Original support and fused `sinc2_fast` with `fastmath={"contract"}` | Within 5e-13 of peak on the reducer test | #1469, [CPU fast math](cpu-fast-math.md) |
| Final CPU line sums (`cxr/_fast_lines.py`, `cxr/_fast_dense.py`) | Guarded 100-radian wings on coarse grids, 12-point interpolation on dense grids | Reduced sinc² absolute error <2e-6. Dense mixture within 1e-5 of peak. Positive mixtures within 1e-3 in yield and 1e-2 relative L1 | [Final CPU spectra](cpu-fast-math.md#final-cpu-spectra) |
| Final covered CPU continuum (`_brem_cpu_fast.py`) | Sample smooth intervals, preserve opacity edges, repair electron cutoffs and refine broad peaks | Layered fixture within 1e-3 in yield and 1e-2 relative L1 | [Final CPU spectra](cpu-fast-math.md#final-cpu-spectra) |
| Final CuPy lines (`cxr/_fast_device.py`) | Interpolate positive sums over short phase spans. Fuse FP64 row sums and fold moderate phases before FP32 sine evaluation. | Direct mixture tests within 2e-6 of peak and 2e-6 relative L1 | [GPU audit](gpu-algorithms.md) |
| Final covered CuPy continuum (`_brem_fast_grid.py`) | Interpolate energy times the density between cutoffs, then rescore curved regions. | Audit targets of 1e-6 of peak and 1e-6 relative L1 | [GPU continuum](gpu-algorithms.md#fast-continuum-scoring) |

A `fast` variant whose body differs from the reproducible kernel is its own
function, decorated with `mode_njit` and called through `for_mode("fast")`
only; the reproducible kernel stays the untouched `njit` original.

## Tests and CI

`tests/conftest.py` sets `PYRITE_MATH=reproducible` for the whole suite, so
identity pins and physics baselines stay bitwise; `PYRITE_TEST_MATH=fast`
overrides it on purpose. `tests/test_math_mode.py` covers resolution,
dispatch, cache separation, compile options, identity and provenance.
`tests/montecarlo/runner/test_math_mode_equivalence.py` compares a representative
CXR + bremsstrahlung case and its transport tallies under both modes with
explicit Monte Carlo tolerances; the `math-fast` CI job runs it with
`PYRITE_TEST_MATH=fast` in the default and SVML environments.

## Default flip

Deferred (owner decision, 2026-11-26). #1469 adopted the CPU node-window
reducer and passed the validation below, but the whole-case gain over the
#1459 kernel was 1.07-1.09x
at 4 threads and 1.23-1.30x at 1 thread: too small to give up bit-for-bit
results by default. The later CPU and CuPy scoring changes retain this
default. The flip as prepared then is commit `13ae802e5`.

Flip to `fast` when the gain justifies it and the #1468 validation (photon-case, layered, channeling and one GPU case on
qlmc, within Monte Carlo error; evidence in `~/dev/pyrite-benches/`) passes.
The flip changes `DEFAULT_MATH_MODE` and the `numerics.math` built-in together,
bumps the affected `*_MODEL` markers, re-mints pins with
`pyrite-dev test-suite identity-pins --update-pins`, and names
`math="reproducible"` in the release notes as the way to get bit-for-bit
results. Until then `fast` is opt-in; it differs from `reproducible` only in the
adopted kernels above.
