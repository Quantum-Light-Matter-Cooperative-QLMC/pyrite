# CPU startup latency

`pyrite-dev startup` measures the README scalar simulation in fresh CPU processes:
HOPG, 30 keV, a 10,000 Å slab tilted by 30°, the default scalar detector,
450 line electrons, 100 bremsstrahlung electrons, and the scalar API's seed 1.
It reports access to `pyrite.Beam`, scene setup, the first simulation, a second
simulation in the same process, and their combined first-use time. Timings exclude
interpreter launch and benchmark-harness imports.

## Reproduce

Install the [pinned physics tables](../development-workspace.md) first. Run from
the checkout being measured, with its locked dependencies and bundled catalog:

```bash
NUMBA_CACHE_DIR=/tmp/pyrite-startup-numba \
  pyrite-dev startup --cache warm --repeats 3 --json \
  --profile /tmp/pyrite-startup.prof > /tmp/pyrite-startup.json
pixi run python -m pstats /tmp/pyrite-startup.prof
```

Warm mode runs an unmeasured priming process before the samples. Cold mode
(`--cache cold`) gives each sample an empty temporary Numba cache and leaves the
user's cache intact. Neither mode clears fetched table files or the operating
system's filesystem cache. Other environment and configuration overrides are
inherited; keep them identical when comparing revisions. Run timing arms
sequentially with no concurrent test suite or simulation.

`--profile` records imports, setup, and the first simulation in a separate fresh
process after the timing samples. Profile times include instrumentation overhead
and must not be compared directly to the unprofiled samples.

JSON stdout contains one `pyrite.startup-benchmark.v1` report: workload, backend,
cache policy, Python/platform metadata, per-stage median/minimum/maximum seconds,
and each sample's timings, dependency versions, peak resident memory, identity
digest, and spectrum-array SHA-256 hashes. Each sample's `numba_jit` record
attributes compilation: wall time spent compiling during the first and the
repeated simulation, compilation counts, disk-cache hits and misses of every
PyRITE Numba kernel, and exclusive compile time per kernel (callee compilation
is not double counted). It comes from Numba's `numba:compile` event, which fires
only on a cache miss, and from each dispatcher's hit/miss counters
(`pyrite._jit_cache`). Peak memory covers both simulations
within the child process. Diagnostics use stderr; runtime failures exit 1,
invalid arguments exit 2, and interruptions exit 130. Samples with inconsistent
identities or spectrum hashes fail the benchmark.

## CLI and worker-entry probes (#1547)

The scientific benchmark remains the default. For fresh-interpreter CLI and
worker entry points (wall time includes interpreter launch), use:

```bash
pyrite-dev startup --workload cli --repeats 30 --json \
  --trace-dir /tmp/pyrite-cli-traces > /tmp/pyrite-cli.json
pyrite-dev startup --workload worker-startup --repeats 10 --json \
  --trace-dir /tmp/pyrite-worker-traces > /tmp/pyrite-worker.json
```

The trace directories must not already exist. Each probe has an unmeasured
warm-up, independent subprocess samples, and an optional separate importtime
trace. Reports include sample timings and output hashes. Nonzero exits and
changing stdout/stderr fail the benchmark. CLI probes inherit configuration;
worker probes pin the CPU backend and single-thread BLAS. Neither clears caches.
The global `PYTHON_LAZY_IMPORTS` override is removed for these measurements.

Worker probes measure the runner import and its real `_worker_init` in a fresh
CPU process, plus the SLURM and optimization worker entry-module imports. They
do not measure pool startup, payload serialization, IPC, or first-case runtime.
Do not interpret their differences as end-to-end simulation speedups.

Keep CLI metadata imports light on all supported Python versions. Prefer
callback-local imports for costly implementations; use selective PEP 810 only
where resolution has no mandatory side effects or submodule-name collisions.
Preserve public re-export identity, pickled worker qualnames, catalog diagnostics,
scientific identity and numerical results. Never globally enable lazy imports in
production (Gemmi extension initialization was observed to fail in that mode).
Use fresh-process import boundaries rather than timing thresholds in CI.

## Implementation

Public scene construction defers execution imports. `campaign.model` loads
lowering only when constructing executable cases, and the cost proxy loads
transport when estimating stopping. `montecarlo` and `instrument` resolve their
existing exports on demand; detector response operators load when requested.
Exports retain their owning implementation objects and appear in `dir()` before
being loaded.

Shell-table construction repeatedly reads the same free-atom and conduction-band
inputs across its energy nodes. Their validated parsing results have bounded
process caches keyed by exact source bytes and source path. Each load still reads
the file, and the default atomic-shell load still verifies the pinned checksum.
Changed contents therefore invalidate the cache. Returned dictionaries and
conduction-band formula mappings remain owned by each caller.

These caches avoid repeated parsing without introducing persistent derived-table
artifacts or changing transport equations, RNG streams, or identity inputs.

## Recorded comparison (2026-10-06)

Baseline: `f3b44c1e`. Candidate: the lazy imports and content-keyed parsing on
`issue-346-startup-latency`. Both ran the same benchmark harness against their
own normally installed checkout. Hardware: AMD Ryzen 9 5900X, 24 logical CPUs,
WSL2 Linux 6.18.33.1, glibc 2.43; Python 3.14.6, NumPy 2.5.3, Numba 0.67.0.
Backend: CPU; no GPU. Fetched physics files and filesystem caches were retained.
Each warm-cache arm used its own Numba cache directory, one unmeasured priming
process, three measured fresh processes, and a separate profile process. The
arms ran sequentially after tests had stopped. Values below are median
(minimum–maximum), in seconds:

| Warm-cache stage | Baseline (s) | Candidate (s) | Median reduction |
|---|---:|---:|---:|
| `import pyrite; pyrite.Beam` | 1.323 (1.310–1.648) | 0.724 (0.722–0.729) | 45% |
| First `simulate` | 8.220 (7.659–8.452) | 4.403 (4.376–4.548) | 46% |
| Combined first use | 9.543 (9.307–9.762) | 5.127 (5.105–5.271) | 46% |
| Second `simulate` in the same process | 1.414 (1.378–1.620) | 0.952 (0.825–1.053) | 33% |

Peak resident memory remained about 1.49 GB in both warm-cache arms. These are
local measurements of this scalar workload, not a GPU or sweep throughput claim.

Three additional cold-cache processes per revision each received an empty
temporary Numba cache, without a priming process:

| Cold-cache stage | Baseline (s) | Candidate (s) | Median reduction |
|---|---:|---:|---:|
| `import pyrite; pyrite.Beam` | 1.441 (1.301–1.504) | 0.791 (0.724–0.820) | 45% |
| First `simulate` | 18.440 (17.872–19.607) | 16.337 (15.548–18.034) | 11% |
| Combined first use | 19.945 (19.174–21.048) | 17.157 (16.339–18.758) | 14% |

Cold-cache peak resident memory was about 1.63 GB in the baseline and 1.62 GB in
the candidate. First compilation remains a substantial cost in cold mode.

The separately instrumented warm-process profiles explain the table-building
cost. Cumulative times overlap and must not be summed:

| Profiled operation | Baseline (s) | Candidate (s) |
|---|---:|---:|
| Shell inelastic table construction | 6.424 | 0.734 |
| Atomic-shell loads (276 calls) | 5.140 | 0.097 |
| Conduction-band loads (186 calls) | 0.506 | 0.017 |
| Numba cache loading (9 calls) | 0.479 | 0.355 |
| Residual Numba compilation | 2.089 | 1.944 |
| Catalog construction | 0.558 | 0.461 |
| CIF loading (49 calls) | 0.494 | 0.411 |

The baseline also spent about 0.029 s resolving ELSEPA layer tables, 0.139 s
resolving SBETHE composition tables, 0.011 s loading the EPDL photon table, and
0.079 s loading/preparing BremsLib tables. Those operations were much smaller
than repeated shell parsing. A persistent derived-table cache was therefore
deferred in favor of bounded process caches for the measured hotspot. Warm mode
does not eliminate every Numba compilation; residual compilation remains visible
in both profiles.

All 12 warm and cold samples across both revisions have identity digest
`6c8b914b1af553fa7cb7bee1c642eeeee1500da2e380694e8da024edcfd9a94a`.
The SHA-256 hashes of `energy_eV`, `spectrum`, `background_energy_eV`, `background`,
and `characteristic_spectrum` also match exactly. `coherent_spectrum` is absent
for this incoherent workload.

## Compilation attribution and persistent kernels (2026-11-01, #910)

Harness: `pyrite-dev startup` with the `numba_jit` attribution above. Hardware:
Intel Core i7-13620H, 16 logical CPUs, Linux 7.0.0, glibc 2.43; Python 3.14.4,
NumPy 2.5.4, Numba 0.68.0. Backend: CPU. Base revision `abd601ae8`. Three
cold processes, then one priming and three warm processes sharing one
`NUMBA_CACHE_DIR`, plus a separate profile process. Values are median
(minimum–maximum) in seconds:

| Stage | Cold cache | Warm cache |
|---|---:|---:|
| `import pyrite; pyrite.Beam` | 0.861 (0.850–0.945) | 0.857 (0.820–0.879) |
| First `simulate` | 32.341 (32.217–32.931) | 3.892 (3.855–3.962) |
| of which Numba compilation | 28.279 (28.127–28.918) | 0 |
| Second `simulate` in the same process | 1.525 (1.510–1.561) | 1.504 (1.499–1.522) |
| Compilations / cache hits / misses (first call) | 117 / 0 / 62 | 0 / 11 / 0 |

A cold first call compiles 62 PyRITE kernel signatures (117 compilations
including Numba's own array helpers). Two specializations of the CPU transport
body dominate: `make_cpu_transport_core.<locals>.body` (10.6 s exclusive) and
`.core` (3.3 s), then `radiative_moments._exact_layer` (1.3 s). Every other
kernel compiles in under 0.8 s.

**Closure cache key fix.** Before this change a warm process still recompiled
`core` (one sample: 3.39 s of compilation, first `simulate` 7.60 s, 11 hits
and 1 miss). Numba keys a closure's disk cache on its pickled closure cells;
`core` captures the `body` dispatcher, which pickles by value with random
per-process UUIDs (its own and those of the ~30 dispatchers its globals reach).
`make_cpu_transport_core` now replaces that cell pickle in `core`'s index key
with the specialization flags plus SHA-256 digests of the sources of `body`'s
module and of every module defining a dispatcher `body` calls
(`pyrite._jit_cache.stabilize_closure_cache`). Bytecode, signature, target CPU
and Numba's own source stamp stay in the key. A warm first `simulate` now
compiles nothing. The digest also follows `module.attr` calls on PyRITE
modules (`_cutoff.lut_cutoff_bound`, `_moments.table_moments`) and
dispatchers captured in closure cells: Numba does not re-check a cached
callee when its caller loads, so each such module must invalidate the entry.

The separately profiled warm process (instrumented, overlapping cumulative
times) spends 0.45 s loading 11 cached overloads, 0.27 s importing Numba and
1.12 s building shell inelastic tables, the persistent-table cost deferred in
#346.

All cold and warm samples, before and after the fix, have identity digest
`04d1bb570fc917017a7d6a721cfffa9bd5e564ccb6b44a9665f78119364158a4` and
identical SHA-256 hashes of every returned spectrum array. The cache key change
alters no generated code; it only lets `core` be found on disk.

### Cache locations

`import pyrite` (and so the `pyrite` command and the remote
`python -m pyrite._entry.scan` shim) points unset or empty `NUMBA_CACHE_DIR` and
`CUPY_CACHE_DIR` at `<user cache>/pyrite/numba` and `<user cache>/pyrite/cupy`
before any kernel module is decorated; non-empty user values win. It imports
neither Numba nor CuPy; if Numba is already imported, `numba.config.CACHE_DIR`
is set as well, which is early enough because each dispatcher reads it when it
enables caching. CuPy reads the variable at each kernel compile. The in-tree
`__pycache__` location is a reported, clearable legacy location. `pyrite cache
status` reports each location, its size and, per Numba kernel family, how many
indexes are current (source digest and Numba version match) or stale; `pyrite
cache clear` deletes only PyRITE-owned entries. Numba 0.68 stamps sources by
content digest, so an mtime-only change such as a remote sync keeps hits;
`tests/test_jit_cache.py` pins hit, source-edit and directory-change behaviour.

### Warming and the benchmark matrix

`pyrite cache warm --profile minimal|standard` compiles kernels ahead of use by
simulating fixed one-electron cases and discarding the results; only the Numba
and CuPy caches change, and nothing runs on import or install. Compiled
specializations depend on argument types and compile-time flags, not on history
counts, so a one-electron case compiles what a full-size case with the same
physics flags needs.

| Profile | Cases | Covers |
|---|---|---|
| `minimal` (default) | `default` | README-case physics: shell soft/hard collisions with coupled radiative loss |
| `standard` | `default`, `continuous`, `uncoupled`, `continuous-uncoupled`, `secondaries` | Adds continuous stopping (materials without shell data), uncoupled continuum, and secondary transport above 1 keV |

A Cu target (no shell data) compiled nothing after `standard`. Detector,
numerics and beam settings that change only array sizes or values do not change
the compiled set. A first `simulate` after `minimal` can still compile a few
GPU kernels reached only by other options (below, 4 of 158 CuPy kernels).

Cache modes of `pyrite-dev startup --cache`: `cold` (empty per-process caches),
`warm` (one full priming run, then fresh processes), `warmed` (empty caches
filled with `pyrite cache warm --profile minimal` first; `cache_warm_s` is that
cost, paid once). "Compile" is Numba compilation attributed to the first
`simulate` (`numba_first_compile_s`); for CUDA, NVRTC time is separate and
listed as CuPy.

| Host, backend | Mode | `import pyrite; Beam` (s) | First `simulate` (s) | Numba compile (s) | CuPy NVRTC compiles / disk hits (s) | Second `simulate` (s) | One-time warm (s) |
|---|---|---:|---:|---:|---|---:|---:|
| i7-13620H, CPU | cold | 0.86 | 32.34 | 28.28 | | 1.52 | |
| i7-13620H, CPU | warm | 0.86 | 3.89 | 0 | | 1.50 | |
| i7-13620H, CPU | warmed | 0.53 | 2.35 | 0 | | 0.98 | 17.6 |
| RTX 5080 host, CPU | cold | 0.41 | 16.61 | 14.83 | | 0.59 | |
| RTX 5080 host, CPU | warm | 0.41 | 1.77 | 0 | | 0.59 | |
| RTX 5080 host, CPU | warmed | 0.40 | 1.76 | 0 | | 0.58 | 16.1 |
| RTX 5080, CUDA | cold | 0.40 | 30.86 | 14.30 | 158 / 0 (14.58) | 0.14 | |
| RTX 5080, CUDA | warm | 0.41 | 1.85 | 0 | 0 / 158 (0.11 lookup) | 0.13 | |
| RTX 5080, CUDA | warmed | 0.40 | 2.17 | 0 | 4 / 154 (0.29) | 0.13 | 30.6 |

Medians of three fresh processes; Python 3.14, Numba 0.68.0, CuPy 14.2.0. The
local rows come from the samples above (laptop, revisions through `bc4e97443`
for the warmed row; the `warm` and `cold` rows precede the closure-key fix's
final form but compile and hit the same kernels) and the RTX 5080 rows from SLURM job 3684 at
revision `2efcb9918` on the same node as job 3683 (same cold/warm values within
0.2 s). Every sample, in every mode and backend, has identity digest
`04d1bb570fc917017a7d6a721cfffa9bd5e564ccb6b44a9665f78119364158a4`: caching
changes where kernels come from, not the result. The benchmark's own
`numba_first_compile_s` excludes NVRTC, so a cold CUDA first call is roughly
the Numba compile plus the NVRTC time plus about 2 s of execution and table
construction; a warm one is execution plus loading (0.1 s of CuPy lookups, 158
cubins).

Job 3683 (revision `f77a1930b`) reported 0 NVRTC compiles on the cold CUDA run
even though all 158 lookups missed: CuPy 14 compiles through the private
`_compile_using_nvrtc_no_warning`, not the public `compile_using_nvrtc` the
recorder wrapped. The recorder now wraps whichever exists
(`tests/test_jit_cache.py` covers both with a fake module); job 3684 shows 158
compiles in 14.58 s.

### Shared caches on clusters

Numba entries are keyed on the target CPU name and feature set, CuPy entries on
the GPU architecture and toolkit version. A cache directory shared across nodes
therefore helps only nodes of the same CPU ISA and GPU architecture; a
heterogeneous pool keeps one entry per kind and grows. Warm on each node type
(a one-case job before submitting an array) and, for read-only shared caches,
warm once per node type from a writable copy.

### Specialization audit and remaining limits

The measurements above identify unstable closure keys as the avoidable CPU
recompilation, resolved by the closure cache key fix. They do not establish a
redundant dtype or layout specialization: the continuous/shell and
coupled/uncoupled transport cores encode different physics. Keep those cores
separate. No boundary conversion or inlining change is justified by these
measurements; either needs a measured candidate and steady-state comparison.
PCH defaults on for selected CUDA backends with NVRTC 12.8+; the comparison
below measures its cold-cache benefit. Explicit environment overrides win.
Native cache reuse already removes NVRTC compilation in the measured warm CUDA workload.

`cache status` reports source/version freshness, rather than observed runtime
hits. A current Numba index does not guarantee a hit for a new signature or CPU
architecture. CuPy's hash-named cache exposes aggregate sizes, not per-family
hit/miss counts; startup instrumentation reports observed aggregate CUDA hits.
Warming representative profiles is not a compile-free guarantee for arbitrary
configurations, and an unrepresented configuration may compile on first use.
Unsupported warm profile names fail before any case runs. The regression tests
separate FP32/FP64 Numba disk-cache entries across processes; CUDA variant tests
separate precision and switch keys, but require a CUDA-enabled test environment.

### NVRTC precompiled-header comparison

SLURM job 3690, revision `be5668d7a`, RTX 5080, driver 610.47, Python 3.14.6,
Numba 0.68.0, CuPy 14.2.0, NVRTC 13.4. Same README HOPG workload as above:
30 keV, 450 line / 100 continuum histories, seed 1; `OPENBLAS_NUM_THREADS=1`.
GPU allocation: one GPU, eight CPU cores, 32 GiB memory. Three fresh processes
per arm, interleaved PCH settings `0,1,1,0,0,1`, each with empty Numba/CuPy
caches and its own temporary directory. Header creation is included in the
PCH-on timing; no prebuilt header is supplied.

Run each cold sample with the chosen `CUPY_NVRTC_USE_PCH=0` or `1`:

```bash
CUPY_NVRTC_USE_PCH=1 pixi run pyrite-dev startup --backend cuda --cache cold --repeats 1 --json
```

For warm controls use separate empty Numba/CuPy cache directories per arm and
`--cache warm --repeats 3`; the command primes each arm before measurement.
Values below are medians (min–max), seconds unless stated otherwise.

| Metric | PCH off | PCH on |
|---|---:|---:|
| Cold first simulation | 30.900 (30.852–31.834) | 27.617 (27.574–27.634) |
| Cold NVRTC compilation | 14.635 (14.561–14.902) | 11.260 (11.248–11.309) |
| Cold Numba compilation | 14.302 (14.211–14.409) | 14.301 (14.269–14.328) |
| Second simulation, same cold-start process | 0.137 (0.136–0.140) | 0.138 (0.137–0.139) |
| Warm-cache first simulation | 1.898 (1.888–1.942) | 1.870 (1.867–1.888) |
| Cold peak process RSS (MiB) | 1644.2 (1640.3–1644.8) | 1653.9 (1652.7–1654.7) |

All twelve samples have identical identity digest
`04d1bb570fc917017a7d6a721cfffa9bd5e564ccb6b44a9665f78119364158a4`
and identical hashes for every returned spectrum array. The two CUDA switch
and precision cache regressions also passed on this allocation.

Both warm arms compile zero Numba/NVRTC kernels and report 158 CuPy disk hits;
the small wall-time difference does not demonstrate a compilation benefit.
Both cold arms compile 158 NVRTC kernels with zero disk hits. PCH reduces
NVRTC time by 23.1% and first-simulation time by 10.6% (3.28 s) in this workload.
The Numba compile time and steady-state execution show no material change.
PCH is useful for rebuilding an empty CUDA cache or exploring new kernel
specializations. PyRITE enables it when selecting a usable CUDA device with
NVRTC 12.8 or later, unless `CUPY_NVRTC_USE_PCH` is already set. Set it to `0`
to opt out. ROCm, older NVRTC, and unavailable NVRTC version probes retain
their existing policy. CPU-only imports neither load CUDA nor set this variable. This measurement does not establish
a benefit for other GPU architectures or workloads.

[CuPy's environment reference](https://docs.cupy.dev/en/stable/reference/environment.html)
documents `CUPY_NVRTC_USE_PCH=1` for CUDA 12.8 or later.
[NVRTC automatic PCH](https://docs.nvidia.com/cuda/nvrtc/index.html#automatic-pch)
uses process-specific temporary headers and removes them when the library
unloads. This accelerates compilation within a process; native CuPy disk
caching provides reuse across processes.

## Phase V: scientific worker import boundaries

The runner and its worker initializer retain the historical module names and
multiprocessing serialization contract. Do not globally enable lazy imports or
change process-pool start methods as a startup optimization. Atomic
database imports are scoped to the actual host-side calls, not to Numba kernels.
The crystal registry still validates the same catalog and retains its dictionary
identity across refreshes; only measured bonding-charge tables are computed on
first access. Canonical transport element symbols use the already adopted
integer atomic numbers; all other symbols retain XrayDB lookup. Each derived table is read-only and bound to its source spec, and
structure-factor identity markers still use the catalog record rather than
floating-point calculations.

Fixed-count transport, adaptive stopping and automatic spectral-grid resolution
share scientific data. In particular, adaptive stopping can score intermediate
histories and automatic grids can require dispersion or reflection tables. Avoid
claiming that transport never needs spectrum modules. Before extracting a
transport-only entry point, measure the actual first and repeated tasks, loaded
modules, per-worker proportional/private memory, compilation events and array
hashes. Do not lower admission budgets on the strength of a tiny-case startup
probe; validate peak process-tree memory at representative production loads.

### Scientific import boundaries (#1547)

The spectrum facade resolves historical exports lazily, retaining the original
function objects and historical pickle owners. Direct leaf imports must not
initialize the entire scorer. The crystal registry remains a real dictionary:
its first projection and catalog refresh share the catalog lock; refreshes
update existing registry references in place. Inline attenuation compositions
need no catalog lookup. BremsLib table extension and electron-electron
correction imports belong to the preparation branches, not runtime evaluation.

Keep the three explicit unsigned RNG signatures in `transport/kinematics.py`:
removing them can turn logical shifts into signed arithmetic shifts. Attribute
import-time compilation separately from first-task cache misses before proposing
any change. Do not infer production worker memory limits from small-case RSS or
PSS snapshots. Use warmed, repeated representative cases and concurrent
process-tree memory sampling before changing admission policy. Interpreter JIT
and Numba compilation are independent; benchmark the former only when the
interpreter reports JIT availability and verify the state inside each worker.

## Precompiled ROCm BremsLib pilot (#1724)

The pilot covers the reciprocal FP64 fused BremsLib scorer on Linux
`gfx1151`, with the ROCm 7.14.1 and CuPy 14.2.0 stack from
`runtime-amd-gfx1151`. From that activated environment and a checkout
matching the installed PyRITE source, build an artifact in a new directory.

```bash
python -I checks/brem_rocm_aot_1724.py build scratch/bremslib-gfx1151
export PYRITE_BREM_ROCM_AOT="$PWD/scratch/bremslib-gfx1151"
```

The build works with GPU access disabled. It compiles the production source
with the reciprocal define, C++17, and CuPy's ROCm flush-to-zero flag. The
artifact root contains the general escape code object. The `single/`
subdirectory contains the single-layer variant (#1892). Each manifest
records the compiler and runtime versions, target, source and binary
digests, flags, and exports.

On a compatible device, the scorer loads reciprocal FP64 spectrum and band
entry points from the artifact for the selected escape geometry. The root
artifact also covers the share-pair entry point. Helper kernels and other
variants use the managed JIT cache. An absent, incompatible, or unloadable
artifact also uses JIT. Start a new process to use a rebuilt artifact.

The original general-only pilot produced byte-identical independent builds.
Its installed ELF and manifest totaled 34,423 bytes, or 12,390 bytes when
each file was compressed using gzip at level 9.

SLURM job 17871 at `3803cac66f65` ran three fresh processes per arm on
a Radeon 8060S. Each process transported the same 64 primaries through
1 mm of tungsten at 1 MeV (seed 11, 1,066,291 segment rows), then evaluated
the production band scorer. The harness primed Numba before timing and used
a separate empty CuPy cache for each cold and precompiled sample. Each warm
process reused its paired cold JIT cache. Warm throughput comes from seven
additional band evaluations per process.

| Arm | Covered HIPRTC calls per case | Covered HIPRTC median (s) | First band median (s) | Whole-case median and range (s) | Warm primaries/s, median |
|---|---:|---:|---:|---:|---:|
| Empty-cache JIT | 1 | 0.289 | 3.365 | 44.79 (44.48–46.13) | 45.62 |
| Precompiled, empty cache | 0 | 0 | 3.378 | 43.41 (42.95–46.56) | 45.63 |
| Warm-cache JIT | 0 | 0 | 1.440 | 6.16 (6.12–6.16) | 45.65 |

All three precompiled samples took the binary path from an empty cache and
made zero covered HIPRTC calls. A manifest naming an incompatible target
exercised the existing JIT path and recorded one covered call (0.303 s).
All output arrays matched their cold JIT peers bit-for-bit, including
fallback, and passed the existing FP64 pointwise tolerance
(`rtol=2e-12`, `atol=0`).

Keep the qualified variant opt-in and stop at `gfx1151`. It saves about
0.29 s of covered compilation in this case. Other kernels still account
for about 37 s of HIPRTC time in a cold precompiled process. The cold
whole-case timings overlap and warmed scoring throughput is comparable.
A populated JIT cache gave the shortest whole-case times. Generic-target
support needs qualification on a second GPU.

### Bundle the variants a workload uses

The broader gfx1151 workflow collects the native HIPRTC code objects that
production workloads generate, including transport, scoring, and CuPy helper
variants. Use a private `CUPY_CACHE_DIR` during capture. Run the profile cases,
precisions, and math modes you want the bundle to cover with CuPy's disk cache
enabled. In the same activated ROCm environment, export that cache as a bundle.

```bash
python -I checks/brem_rocm_aot_1724.py build-bundle \
  "$CUPY_CACHE_DIR" scratch/rocm-kernel-bundle
export PYRITE_GPU_KERNEL_BUNDLE="$PWD/scratch/rocm-kernel-bundle"
```

Use an absolute bundle path when workers may change directories. Each process
checks the bundle identity and file digests, then lets CuPy look up its
compiled variants by native cache key. The bundle is read-only. Native local
cache hits take priority and misses compile into the configured local cache.

The ROCm qualification uses Linux gfx1151 with ROCm 7.14.1 and CuPy 14.2.0. Native
cache keys include the compiler options, which can contain absolute include
paths. Reuse the same installed toolchain prefix for the captured keys to
match. A changed source, specialization, or compiler option can produce a
new key. Run the capture workloads again to include those variants.

SLURM job 17878 captured 164 objects on gfx1151, including CuPy transport
and scoring helpers. The bundle occupied 1,031,305 bytes with its manifest
and 375,719 bytes with each file compressed using gzip at level 9. Each
comparison used the 64-primary tungsten case with the indicated scoring
mode and a fresh process. Warm throughput stayed within 0.13% between
arms of each mode.

| Scoring mode | Cold JIT (s) | Bundle, empty local cache (s) | Warm JIT (s) | Cold kernel cache writes |
|---|---:|---:|---:|---:|
| FP64 band | 41.66 | 6.22 | 6.14 | 138 |
| Automatic spectrum | 47.56 | 6.01 | 6.12 | 142 |
| Automatic band | 45.08 | 6.15 | 6.03 | 149 |

The bundle avoided every observed cacheable kernel compile on those
paths. CuPy still spent 0.18–0.22 s compiling its cache-key probes.
The incompatible bundle took the native JIT path and wrote 138 entries.
All scored arrays were bitwise equal to the paired cold JIT results.

CUDA uses the same bundle export and opt-in setting with CuPy 14.2.0 on
Linux. Build the bundle on the intended CUDA stack. Its manifest includes
the compute capability and the versions reported by the driver, runtime,
and NVRTC. CuPy reads its cached CUBIN, PTX and LTO payloads through the
native loader. The qualification job stores NVIDIA's driver cache under its
node-local output directory and gives each cold or bundled sample a separate
empty CuPy cache.

SLURM job 17892 at `2b4eedca7a55` qualified the CUDA bundle on a 2 GiB
NVIDIA T400 (`sm_75`), with CuPy 14.2.0 and NVRTC 13.5. The fixture
used the existing continuum-only tungsten case with 16 primaries at 1 MeV
through 1 mm (seed 11) and PyRITE's balanced device policy. The workload
uses production transport and BremsLib scoring. It omits the CXR reflection
tables that exceed this device's memory. Each mode used the same case across
its three fresh-process arms. The driver and Numba caches were primed before
timing. Warm scoring uses seven further evaluations per process.

The bundle contains 90 code objects and occupies 2,599,477 bytes with
its manifest, or 493,911 bytes with each file compressed at gzip level 9.

| Scoring mode | Cold JIT (s) | Bundle, empty local cache (s) | Warm JIT (s) | Cold kernel cache writes |
|---|---:|---:|---:|---:|
| FP64 band | 15.32 | 6.38 | 6.38 | 78 |
| Automatic spectrum | 15.87 | 5.80 | 5.80 | 79 |
| Automatic band | 17.60 | 5.70 | 5.66 | 89 |

The bundle wrote no local kernel cache entries in any mode. NVRTC time
fell from 8.83–11.87 s to 0.02–0.03 s, which covers CuPy's cache-key
probes. The observed whole-case speedup was 2.4–3.1× over empty-cache JIT,
with comparable warm scoring throughput.

The incompatible-architecture control rebuilt all 78 FP64 band entries
through native JIT. All seven bundled, warm-cache, and fallback output
comparisons matched the paired cold JIT arrays bit-for-bit.

### Default in managed GPU packs

Managed jobs using `env_transfer=pack` discover a provisioned bundle
automatically. The bundle lives under the installed project's
`gpu-kernel-bundles/` directory. Its directory key includes the exact GPU
stack and the resolved dependency prefix, where CuPy and its compiler headers
are installed. Moving the installed dependencies selects a new key.

Provision once per installed project and GPU stack. On an allocated device,
activate the final pack through the normal queue bootstrap and use its project
interpreter. Run the representative workloads with
`PYRITE_GPU_KERNEL_BUNDLE=off` and a fresh, private `CUPY_CACHE_DIR`.
Then publish from that cache with the output directory omitted.

```bash
python -I checks/brem_rocm_aot_1724.py build-bundle "$CUPY_CACHE_DIR"
```

The builder publishes the bundle and manifest together. Start a fresh process
with an empty writable CuPy cache to verify the automatic path.
The job log records the first GPU worker's bundle selection or skip reason.
The normal lookup order is writable CuPy cache, read-only bundle, then JIT.
`PYRITE_GPU_KERNEL_BUNDLE=off` disables the bundle and is forwarded from the
submitter to managed jobs. An explicit directory in the job environment
overrides automatic discovery. General-purpose wheels continue to use the
ordinary JIT cache by default.

Jobs 17897 and 17898 qualified the default at `17373d06015d`. Both jobs
used the normal pack bootstrap to unpack dependencies and install the
PyRITE wheel. At the final prefix, each captured FP64 band, automatic
spectrum, and automatic band variants. The numbers below are one FP64
band comparison per stack. They exclude the one-time unpack and capture.

| Installed pack | Bundle objects | Cold JIT (s) | Automatic bundle (s) | Warm JIT (s) |
|---|---:|---:|---:|---:|
| ROCm gfx1151 | 164 | 45.13 | 6.49 | 6.22 |
| CUDA T400 sm_75 | 90 | 15.61 | 6.45 | 6.40 |

Both default arms started with an empty writable CuPy cache and wrote zero
kernel entries. The incompatible controls rebuilt 138 ROCm and 78 CUDA
entries through JIT. All six paired outputs across the bundled, warm, and
fallback arms were bitwise equal to their cold JIT controls.
