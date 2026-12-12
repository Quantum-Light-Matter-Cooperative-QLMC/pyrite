# Configuration and profile resolution

PyRITE separates machine context, catalog campaigns and resolved calculation
controls. All inputs resolve before dataset identity is computed.

1. **CLI context** selects the current campaign profile, remote target, and workspace root.
2. **Catalog profiles** select campaign grids, membership, beam, detector, and emission policy from the material catalog (`data/catalog/profiles/`).
3. **Calculation controls** select physics, numerics and sampling from explicit
   profile fields, named presets and built-in defaults. Use profile ranges and
   trial counts to bound a campaign.

## CLI context precedence

Each context value resolves independently in this order:

1. an option supplied for this command;
2. a `PYRITE_*` environment variable;
3. the persistent user config store;
4. the built-in default.

| key | environment | built-in |
|---|---|---|
| `backend.default` | `PYRITE_MC_BACKEND` | `auto` |
| `profile.current` | `PYRITE_PROFILE` | `standard` |
| `remote.target` | `PYRITE_REMOTE_HOST` | unset; configure an SSH host alias to use remote commands |
| `remote.gpu_vendor` | `PYRITE_REMOTE_GPU_VENDOR` | `nvidia` |
| `remote.partition` | `PYRITE_REMOTE_PARTITION` | `gpu` |
| `remote.nodelist` | `PYRITE_REMOTE_NODELIST` | `any` (no `--nodelist`) |
| `remote.gres` | `PYRITE_REMOTE_GRES` | `gpu:1` |
| `remote.account` | `PYRITE_REMOTE_ACCOUNT` | unset (no `--account`; site default) |
| `remote.constraint` | `PYRITE_REMOTE_CONSTRAINT` | unset (no `--constraint`) |
| `remote.max_time` | `PYRITE_REMOTE_MAX_TIME` | unset (no wall-time cap) |
| `remote.qos` | `PYRITE_REMOTE_QOS` | unset (no `--qos`; site default) |
| `remote.sbatch_extra` | `PYRITE_REMOTE_SBATCH_EXTRA` | unset (no extra directives) |
| `remote.mail_type` | `PYRITE_REMOTE_MAIL_TYPE` | unset (no `--mail-type`; no email) |
| `remote.mail_user` | `PYRITE_REMOTE_MAIL_USER` | unset (no `--mail-user`; submitting user) |
| `remote.host_exec` | `PYRITE_REMOTE_HOST_EXEC` | unset (host-side PyRITE runs on the login node) |
| `remote.nice` | `PYRITE_REMOTE_NICE` | `10000` |
| `workspace.root` | `PYRITE_HOME` | current directory |
| `numerics.math` | `PYRITE_MATH` | `reproducible` (a run's explicit `KernelTuning.math` or profile/preset `math` wins; see [math mode](compute/math-mode.md)) |

`pyrite config keys [PREFIX]` lists supported persistent keys without resolving live values;
`pyrite config list [PREFIX]` shows effective values and their sources.
`pyrite config explain KEY` shows its input domain, environment mapping, default
and winning precedence source. Help does not dump the inventory.

The persistent inventory also includes `backend.default`, `catalog.path`, `catalog.user`,
`xsgen.bremslib_source`, `xsgen.elsepa_source`, `xsgen.sbethe_source`, and
`mott.tables_dir`. Paths are expanded and normalized on setting; `catalog.user`
can select a new user layer that does not yet exist.
Backend selection is managed by `config setup` in `config.toml`, not `.env`.
The `PYRITE_MC_BACKEND` environment variable overrides the saved default.
`PYRITE_FP64`,
transport/resource tuning, automatic grid tolerances, and remote executable/path
settings remain process-scoped environment controls. The inventory below is
their maintained owner.

`config set` writes atomically to platformdirs' native user configuration directory
(`PYRITE_CONFIG_DIR` overrides it). A former Click/Windows roaming config is
read when the native location is empty and migrated on the next `config set`.

The workspace resolver uses an explicit command path first, then the effective `workspace.root`. Generated output paths use `<workspace>/pyrite-output/<kind>/`. With no explicit workspace, output resolution searches upward from cwd for an existing `pyrite-output/` tree, excluding HOME and other mounts, before falling back to cwd. Generated tables and fetched datasets instead use the user data root regardless of `PYRITE_HOME`. See the [output-home rules](../reference/catalogs-and-workspaces.md#output-home) and [files PyRITE writes](../reference/catalogs-and-workspaces.md#files-pyrite-writes) for migration and cache lifecycle. Packaged catalog and CIF data remain package-relative and are never redirected into the workspace.

## Environment-variable reference

This is the maintained inventory of environment variables that PyRITE reads or
writes. A variable supplied through a command option takes precedence where the
option documents it. Variables marked **numerics** change the resolved
calculation or its floating-point representation; those marked **resources**
change scheduling, memory, or profiling only.

### Stable runtime controls

| variable | purpose, values, and default | precedence / owner | effect |
|---|---|---|---|
| `PYRITE_PROFILE` | Campaign-profile name; unset resolves to `standard`. Empty is invalid. | Command option > environment > config store > default; `console.config`. | selects configuration |
| `PYRITE_REMOTE_HOST` | SSH-config host alias; unset means remote commands require configuration. | Command option > environment > config store; `console.config`, `remote.config`. | remote destination |
| `PYRITE_HOME` | Output-workspace path; without an explicit or stored value, search for a nearby output tree (excluding HOME), then cwd. Never relocates fetched tables or datasets. | Explicit workspace > environment > config store > discovery > cwd; `console.outputs`. | checkpoint/artifact location |
| `PYRITE_MC_BACKEND` | `auto`, `cpu`, `cuda`, `rocm`, or `sycl`; unset reads `backend.default` from the config store (built-in `auto`). | Explicit > environment > config store > built-in; `_backend`. | **numerics**, resources |
| `PYRITE_CONFIG_DIR` | Config store root; unset uses platformdirs. | Environment > platform default; `paths`. | configuration location |
| `PYRITE_CACHE_DIR` | JIT, xsgen and application cache root; unset uses platformdirs. | Environment > platform default; `paths`. | cache storage |
| `PYRITE_PREPARED_SHELL_CACHE` | Prepared shell transport tables on POSIX. Unset or `managed` uses `prepared-tables/shell` under the cache root. Set a trusted node-local path to override it, or set an empty value to disable disk caching. | Environment > managed default; `montecarlo.transport`. | cache storage |
| `PYRITE_PREPARED_BREMSLIB_CACHE` | Prepared BremsLib tables on POSIX. Unset or `managed` uses `prepared-tables/bremslib` under the cache root. Set a trusted node-local path to override it, or set an empty value to disable disk caching. | Environment > managed default; `xsgen.bremslib`. | cache storage |
| `PYRITE_DATA_DIR` | Shared tables, datasets, grid artifacts; unset uses platformdirs. Remote jobs export the box checkout root. | Environment > platform default; `paths`. | input storage |
| `PYRITE_STATE_DIR` | App state root; unset uses platformdirs. | Environment > platform default; `paths`. | app state |
| `PYRITE_MC_SYCL_DEVICE` | A dpctl SYCL device selector; unset chooses the first usable GPU. | Used only when the SYCL backend resolves; `_backend`. | hardware choice |
| `PYRITE_MATH` | `fast` or `reproducible`; unset reads `numerics.math` from the config store (built-in `reproducible`). `fast` enters case identity. | Explicit `KernelTuning.math` / profile or preset `math` > environment > config store > built-in; `_math_mode`. Forwarded to remote job scripts. | **numerics** |
| `PYRITE_FP64` | Set to `1` for float64 accelerator calculations; any other or unset value retains the normal CPU float64/GPU float32 behavior. | Process-wide; `_backend`. | **numerics**, resources |
| `PYRITE_MC_TRANSPORT_CORE` | `lockstep`, `per-electron`, `cuda`, or `auto`; unset leaves the requested/automatic core selection in force. | Process-wide transport pin; `montecarlo.transport.batching`. | **numerics**, resources |
| `PYRITE_MC_RESOURCE_POLICY` | `auto`, `conservative`, `balanced`, or `throughput`; unset is `auto` (`conservative` below 8 GiB, otherwise `balanced`). | Process-wide resource policy; `montecarlo._resources`. | **resources** |
| `PYRITE_KEEP_OOM_FRAMES` | Set to `1` to keep every frame of a terminal accelerator out-of-memory traceback for post-mortem debugging (`pdb.pm()`); unset or any other value clears the finished frames' locals so the device pool can be released while the traceback text stays intact. | Process-wide; `montecarlo.runner.oom`. | debugging, resources |
| `PYRITE_ANALYZE_INITIAL` | Initial material key for the analysis app; unset falls through to the persisted app default, then `hopg`. | CLI argument > environment > persisted default > `hopg`; `apps.analyze`. | app startup |
| `PYRITE_VIEWER_INITIAL` | Initial material key for the viewer app; same unset behavior as analysis. | CLI argument > environment > persisted default > `hopg`; `apps.viewer`. | app startup |

### Automatic line-grid policy

These controls apply only when PyRITE resolves an automatic line grid. The
presence of any one outranks a stored catalog grid policy. Invalid values fail
rather than silently coarsening a grid. They change case identity and numerical
output.

| variable | format and unset behavior | owner |
|---|---|---|
| `PYRITE_ENERGY_GRID_RTOL` | Positive relative tolerance fallback. Unset uses the per-observable defaults. | `_cxr_grid_policy` |
| `PYRITE_ENERGY_GRID_RTOL_<OBSERVABLE>` | Positive relative tolerance for `INTRINSIC_SOURCE` (default `1e-3`) or `DETECTED_COUNTS` (default `1e-2`). This dynamic name outranks the global fallback. | `_cxr_grid_policy` |
| `PYRITE_ENERGY_GRID_MAX_SPACING_EV` | Positive maximum spacing in eV; unset is `3.0`. | `_cxr_grid_policy` |
| `PYRITE_ENERGY_GRID_ULPS` | Positive backend-coordinate safety factor; unset is `8`. | `_cxr_grid_policy` |
| `PYRITE_ENERGY_GRID_MAX_POINTS` | Integer point budget greater than one; unset is `600000`. | `_cxr_grid_policy` |

### Remote and external-cross-section configuration

| variable | purpose, values, and default | owner | effect |
|---|---|---|---|
| `PYRITE_REMOTE_DIR` | Absolute POSIX path to the remote checkout, or `~/...` (expanded to the remote login home over one cached ssh call); unset is `~/pyrite`. | `remote.config` | remote destination |
| `PYRITE_REMOTE_PIXI` | Executable name, absolute POSIX path, or `~/...` path for `pixi` on the remote host; unset is `~/.pixi/bin/pixi`. | `remote.config` | remote execution |
| `PYRITE_SYNC_TRANSPORT` | `auto`, `rsync`, or `tar`; unset is `auto`. `auto` uses rsync when both ends have it and the tree is LF-clean, else tar+scp; `rsync` fails instead of falling back. | `remote.transport` | remote transfer |
| `PYRITE_REMOTE_GPU_VENDOR` | `nvidia`, `amd`, `intel`, or `none`; unset is `nvidia`. Selects the batch-script prelude and default pixi environment; `intel` fails before batch-script generation. `none` marks a CPU-only target: no `#SBATCH --gres` (a GPU `remote.gres` is refused; `gpu:0` is dropped), `PYRITE_MC_BACKEND=cpu`, default environment `runtime-cpu`, and GPU-only commands (`nsys`, `performance capture -R`) exit 2. | Environment > config store (`remote.gpu_vendor`); `console.config`, `remote.config`. | remote resources |
| `PYRITE_REMOTE_PARTITION` | SLURM partition name for new jobs; unset is `gpu`. Also overrides a selected named target's `partition`. | Environment > config store (`remote.partition`); `console.config`, `remote.config`. | remote resources |
| `PYRITE_REMOTE_NODELIST` | SLURM node list for `#SBATCH --nodelist`, or `any`; unset is `any`. Also overrides a selected named target's `nodelist` (`any` drops it). | Environment > config store (`remote.nodelist`); `console.config`, `remote.config`. | remote resources |
| `PYRITE_REMOTE_GRES` | SLURM gres string for `#SBATCH --gres`, such as `gpu:radeon8060s:1`; unset is `gpu:1`. | Environment > config store (`remote.gres`); `console.config`, `remote.config`. | remote resources |
| `PYRITE_REMOTE_ACCOUNT` | SLURM account for `#SBATCH --account`; unset omits the directive. | Environment > config store (`remote.account`); `console.config`, `remote.config`. | remote resources |
| `PYRITE_REMOTE_CONSTRAINT` | SLURM node-feature expression for `#SBATCH --constraint`, such as `A100\|H200`; unset omits the directive. | Environment > config store (`remote.constraint`); `console.config`, `remote.config`. | remote resources |
| `PYRITE_REMOTE_MAX_TIME` | Site wall-time cap in SLURM time syntax, such as `1-00:00:00`. Replaces an `UNLIMITED` request; a larger finite request (chunked: 3 × `--chunk-minutes`) fails before submission. Unset is no cap. | Environment > config store (`remote.max_time`); `console.config`, `remote.config`. | remote resources |
| `PYRITE_REMOTE_QOS` | SLURM quality of service for `#SBATCH --qos`; unset omits the directive. | Environment > config store (`remote.qos`); `console.config`, `remote.config`. | remote resources |
| `PYRITE_REMOTE_SBATCH_EXTRA` | Space-separated sbatch long options, each `--name` or `--name=value` without quotes or shell operators, such as `--reservation=lab --exclude=node3`; each becomes one `#SBATCH` line. Options PyRITE writes (`--time`, `--output`, `--error`, `--job-name`, `--signal`, task/CPU/memory counts) or that have their own setting (`--partition`, `--qos`, `--mail-type`, ...) are rejected. Unset adds nothing. | Environment > config store (`remote.sbatch_extra`); `console.config`, `remote.config`. | remote resources |
| `PYRITE_REMOTE_MAIL_TYPE` | Comma-separated SLURM email events for `#SBATCH --mail-type`, such as `END,FAIL` or `ALL` (case-insensitive; `NONE`, `BEGIN`, `END`, `FAIL`, `REQUEUE`, `ALL`, `INVALID_DEPEND`, `STAGE_OUT`, `TIME_LIMIT`, `TIME_LIMIT_90`/`_80`/`_50`). Each chunked slice is its own job and mails separately. Unset omits the directive and sends no email. | Environment > config store (`remote.mail_type`); `console.config`, `remote.config`. | remote resources |
| `PYRITE_REMOTE_MAIL_USER` | Email address or cluster username for `#SBATCH --mail-user`; emitted only with `remote.mail_type`. Unset lets SLURM mail the submitting user. | Environment > config store (`remote.mail_user`); `console.config`, `remote.config`. | remote resources |
| `PYRITE_REMOTE_HOST_EXEC` | Plain-word command prefix (no shell operators or quotes), such as `srun --time=00:30:00 --mem=8G`, for PyRITE Python the helper runs on the host outside batch jobs (`pull` slimming, `remote gc`, `remote trajectories`); runtime variables pass through `env`. Unset runs them on the login node. | Environment > config store (`remote.host_exec`); `console.config`, `remote.config`. | remote execution |
| `PYRITE_REMOTE_NICE` | Non-negative SLURM `--nice` for chunked submissions and their self-resubmitted slices (and energy-grid jobs); `0` omits it. Unset is `10000`, which lets a shared single-GPU box run other jobs between slices; on an age-priority queue it instead costs queue position. | Environment > config store (`remote.nice`); `console.config`, `remote.config`. | remote resources |
| `PYRITE_XSGEN_BREMSLIB_SOURCE` | Directory containing the BremsLib source tree; unset is `../BremsLib_v2.0.8`. | `console.config`, `xsgen.sources` | external data/tooling |
| `PYRITE_XSGEN_ELSEPA_SOURCE` | Directory containing the ELSEPA source tree; unset is `../elsepa-2020`. | `console.config`, `xsgen.sources` | external data/tooling |
| `PYRITE_XSGEN_SBETHE_SOURCE` | Directory containing the SBETHE source tree; unset is `../sbethe`. | `console.config`, `xsgen.sources` | external data/tooling |
| `PYRITE_XSGEN_FC` | Compiler executable name or path; unset tries `gfortran`, `ifx`, `flang-new`, then `flang`. | `xsgen.toolchain` | external compilation |

### Diagnostic and resource controls

These are operational overrides for profiling, capacity experiments, or job
scripts. They are read once when the runner imports unless noted otherwise.
Positive integer controls ignore blank, malformed, and non-positive values and
use their stated default. They do not change the physical model, but changing
chunking or a backend can alter floating-point reduction order.

| variable | format and unset behavior | owner |
|---|---|---|
| `PYRITE_MC_CXR_CHUNK`, `PYRITE_MC_BREM_CHUNK` | Positive segments-per-spectrum/brems chunk; unset `0` selects adaptive sizing. Explicit CLI chunk options win. | `runner.chunking` |
| `PYRITE_MC_CHARACTERISTIC_CHUNK` | Positive segments per characteristic-line reduction; unset `0` selects automatic sizing (device: from characteristic's own per-segment intermediates, independent of the line grid and of `PYRITE_MC_BREM_CHUNK`; CPU: the line-grid adaptive size). A per-case `KernelTuning.characteristic_chunk` wins. | `runner.chunking`, `runner.stage_chunks` |
| `PYRITE_MC_CHARACTERISTIC_KERNEL` | Route for characteristic line scoring on CuPy, float32 and float64 builds (#1455, #1620). Unset, empty or `auto`: one fused kernel per segment chunk when the chunk has at least 65,536 rows, the grouped GEMM chain below that. `fused` forces the kernel at any chunk; `grouped` (or any other value) forces the chain. Read per call; CPU runs always use the chain. For Au and W primary-band scoring (#1692), auto selects fused row totals plus an ordered primary reduction when both the chunk and the available rows reach 65,536. Unsupported inputs use the grouped route. The routes can differ at FP64 rounding scale. | `spectrum._characteristic_chunk_kernel` |
| `PYRITE_BREM_FP64_FUSED` | FP64 BremsLib continuum reducer on CuPy GPUs (#1573, #1574). Unset, empty or `auto` (case and surrounding whitespace ignored): covered FP64 spectrum and per-primary band calls above backend-specific workload thresholds use the fused reducer; uncovered, isotropic, grooved, FP32, CPU and small calls keep the portable scorer. On CUDA and ROCm, `auto` also evaluates the escape factor in FP32 at shallow photon nodes (admitted depth ≤ 32, capped by layer count so it stays within 1e-5 relative; `fp32-escape-depth-admission`, #1634). `fp64` is the fused reducer with an all-FP64 escape factor. `portable` forces the portable reference everywhere. Any other value raises at scoring. Read per call and forwarded to remote job scripts. FP64 fusion reorders sums only: `fp64` spectra and per-primary scores agree with `portable` to floating-point reduction order, not bitwise; the `auto` escape evaluation has a relative error budget of 1e-5. FP32 admission is decided per row tile, so a different split of the rows (streaming, chunking, OOM regrouping) can also move `auto` results within that bound. Shell-pair selection shares stay all-FP64, so they differ from singly scored `auto` shares by the same amount. Adaptive stopping and reflection selection were qualified equivalent for the all-FP64 fused route on CUDA and ROCm, not separately for the FP32 escape. Not case identity; run provenance records the requested value as `continuum_scoring.brem_fp64_fused` on every backend, even where fusion cannot apply. | `spectrum._brem_fp64_fused` |
| `PYRITE_BREM_ZERO_SHARE` | Exact-zero DDCS support shortcut for reflection-selection continuum shares on FP64 CuPy BremsLib (#1566, #1574). Unset, empty or `1` enables it; any other value disables it (remote forwarding accepts `0` or `1`). It returns the zeros the portable estimator would compute, only after coverage, geometry and attenuation validation, and never for ordinary continuum, monitors or nonzero shares, so selection records are unchanged. Not case identity; provenance records the requested switch as `continuum_scoring.brem_zero_share` on every backend. | `spectrum._selection_zero_share` |
| `PYRITE_MC_MIN_CHUNK` | Positive smallest segment chunk the device budget must admit before a case falls back to CPU; unset `1` (chunks follow the budget; only a single segment that cannot fit falls back). Malformed or non-positive values raise. Raise it to force CPU fallback for grids whose chunks would be too small to be efficient. | `montecarlo._resources` |
| `PYRITE_MC_CXR_BUDGET_MB` | Positive integer override for spectrum chunking, photon staging and the admission reserve. The chunking and staging estimates use decimal MB, and the admission reserve uses MiB. With no override, dense CPU EEDL, Bethe–Heitler and coherent CXR transients use 4 MB. The shared default for other routes and staging is `min(1920, resolved device budget in MiB)` on accelerators and `1920` on CPU. | `runner.chunking`, `runner.stage_chunks`, `runner.host_admission` |
| `PYRITE_MC_FREE_EVERY` | Positive case cadence for releasing GPU-pool blocks; unset comes from the resource policy. | `runner.chunking` |
| `PYRITE_MC_FREE_WATERMARK_MB` | Positive MiB free-memory watermark; unset `0` disables the watermark. | `runner.chunking` |
| `PYRITE_MC_GPU_POOL_FRAC` | Floating-point fraction cap for the CuPy pool; unset uses the resolved device-budget fraction, or `0` without a GPU. When neither this nor `PYRITE_MC_RESOURCE_POLICY` is set, CUDA transport caps at the card less memory outside the pool instead (#1315). | `runner.chunking` |
| `PYRITE_MC_GPU_SHARE` | Positive number of co-tenant processes sharing one GPU; unset `1`. Remote parallel-material scripts write it. | `runner.chunking`, `remote._queue_scripts` |
| `PYRITE_MC_SCORER_LANES` | Experimental concurrent GPU scoring lanes for blocked history scoring (#2013); integer 1–8, unset `1`. Values above 1 need a free-threaded interpreter and `PYRITE_EXPERIMENTAL_FREE_THREADING=1`, and refuse unblocked cases. Lanes deliver in readiness order and fold by history index, so spectra match one lane bitwise. | `runner._thread_runtime`, `runner._history_gpu` |
| `PYRITE_EXPERIMENTAL_FREE_THREADING` | `1` lets the history-GPU thread route run under a GIL-disabled interpreter (`py314t` environment, #2013). Any other value refuses it. Every other thread route still requires the GIL. | `runner._thread_runtime` |
| `PYRITE_MC_GPU_OOM_RETRIES` | Positive retry count after GPU allocation failure; unset comes from the resource policy. | `runner.chunking` |
| `PYRITE_MC_WORKER_MEM_MB` | Positive per-worker MiB budget for CPU full-case workers; unset `6144`. | `runner.chunking` |
| `PYRITE_MC_PIPELINE_WORKER_MEM_MB` | Positive per-worker MiB budget for CPU transport workers behind the GPU pipeline; unset `1536`. | `runner.chunking` |
| `PYRITE_LINE_DATA_COVERAGE` | Any nonempty value other than `0` runs the CXR line optical-data screen (`LineOpticalDataWarning`, `line_data_coverage` provenance); unset skips it. | `spectrum.cxr._coverage` | diagnostics |
| `PYRITE_MC_TIMING` | Any nonempty value other than `0` enables phase-timing reports; unset disables them. | `runner` | profiling |
| `PYRITE_MC_DEBUG` | Any nonempty value enables PyRITE debug logging; unset is silent. | package initialization | diagnostics |
| `PYRITE_GPU_PHASES` | Any nonempty value other than `0` emits the opt-in `brems.*` NVTX phase ranges on CUDA (#1623); unset emits none and every range is a shared no-op. Read once at import. Never changes computed values. | `_gpu_phases` | profiling |
| `PYRITE_MC_NSYS_PYSTACK` | Any nonempty value asks generated Nsight scripts for Python stacks/backtraces; unset omits them. Use only with a supported Python/Nsight pair. | `remote._queue_scripts` | profiling |

### Internal handoffs written by PyRITE

Do not set these as persistent user configuration. PyRITE sets or clears them
for a child process or one run; a pre-existing value may be honored where the
owner states it.

| variable | writer and scope | reader / unset behavior |
|---|---|---|
| `PYRITE_MC_NSYS` | `runs.scan` and remote queue scripts set `1` for an Nsight child. | `runner.chunking` enables NVTX ranges, and `_gpu_phases` the `brems.*` ranges; unset disables them. |
| `PYRITE_LOCAL_DASHBOARD` | `runs.scan` sets `1` while its local dashboard runs, then clears it. | `runner.scheduling` enables dashboard progress only for `1`. |
| `PYRITE_MC_CXR_CHUNK`, `PYRITE_MC_BREM_CHUNK`, `PYRITE_MC_GPU_SHARE` | CLI and remote scripts may write these runtime overrides. | See the diagnostic table above. |
| `PYRITE_MC_TRANSPORT_CORE`, `PYRITE_MC_RESOURCE_POLICY`, `PYRITE_MC_MIN_CHUNK`, `PYRITE_MC_CHARACTERISTIC_CHUNK`, `PYRITE_BREM_FP64_FUSED`, `PYRITE_BREM_ZERO_SHARE` | Remote queue scripts copy the submitter's values into the job, validated before submission. Dask and SLURM-array plans also record the submitter's `PYRITE_BREM_FP64_FUSED`/`PYRITE_BREM_ZERO_SHARE` request, and each worker task refuses to score under a different one (#1578). | See the tables above. |

### Validation, documentation, and test controls

These variables are for maintainers and validation runs, not normal user
configuration.

| variable | purpose and unset behavior | owner |
|---|---|---|
| `PYRITE_BOTE_SALVAT_TABLE` | Path to a local pinned Bote--Salvat validation table; unset uses the PyRITE user-data location. | `validation.shell_ionization` |
| `PYRITE_SELTZER_BERGER_TABLE` | Path to a local pinned Seltzer--Berger validation table; unset uses the PyRITE user-data location. | `validation.brem_sources` |
| `PYRITE_DOCS_SHOW_AUTODOC_WARNINGS` | Set exactly `1` to show otherwise baselined autodoc warnings during a docs build; unset suppresses them. | `docs._warning_baseline` |
| `PYRITE_ONLINE_TESTS` | Set exactly `1` to run tests that fetch external structure data; unset skips them. | pytest marker config |
| `PYRITE_EXTERN_CODES_TESTS` | Set exactly `1` to run ELSEPA, SBETHE, and BremsLib tests when a compiler and source trees exist; unset skips them. | pytest marker config |
| `PYRITE_SLOW_TESTS` | Set exactly `1` to run tests marked `slow` (`pyrite-dev test --slow`); unset skips them unless selected by node id or `-m`. | `tests.helpers.slow_marker` |
| `PYRITE_TEST_BACKEND` | Backend name for test collection/session; unset is `cpu`. | `tests.conftest` |
| `PYRITE_RUN_INTEL_SYCL_TESTS` | Set exactly `1` to enable Intel SYCL hardware tests; unset skips them. | integration tests |

### Exclusions

`_PYRITE_COMPLETE` is Click's completion protocol variable, not a PyRITE-defined
runtime setting. `PYRITE_PI` is a constant inside generated kernel source, not
an environment read. Standard/external variables such as `NO_COLOR`, `TERM`,
`SLURM_*`, `NUMBA_DISABLE_JIT`, `MPLBACKEND`, `MPLCONFIGDIR`, `PATH`,
`MP_API_KEY`, `PIXI_CACHE_DIR`, and the `PIXI_*` activation variables belong to their
owning tools or execution environment.

## Catalog-profile resolution

`pyrite run [PROFILE]` uses the positional profile when present; otherwise it uses `profile.current`. The selected `[profiles.NAME]` row supplies shared scan values. `[profiles.NAME.overrides.MATERIAL]` replaces values for one material. An explicit membership list limits the campaign; an absent list means every configured material. `-m/--material` narrows that resolved membership and does not create another profile.

Named beam references resolve to beam values before hashing. Each detector in the selected profile resolves independently. Runs require explicit scalar acceptance fields or pixel geometry, which determines its own scalar acceptance. A profile with no detector declaration must attach one before running. Referenced object names and labels are display metadata, while detector IDs identify separate output datasets. The built-in detector has no spectral response; scoring preserves the source spectrum apart from acceptance scaling. An explicit emission policy overrides the default incoherent emission. The photon dispersion model is not configurable: the in-medium relation always applies. Energy-grid references are verified and resolved for the selected profile before a material sweep is built.

## Run resolution order

For each material, the run path performs the following conceptual sequence:

```text
CLI context -> catalog profile -> material override -> named beam/detector
            -> resolved detector energy bins -> built-in defaults
            -> explicit run overrides -> cases and identity
```

All values are resolved before the dataset identity is computed. Changing a resolved physics or workload input therefore selects a different dataset; changing only a display label does not. See [Dataset identity and storage](storage/dataset-identity-and-storage.md).

## Inspect before compute

```bash
pyrite config list
pyrite profile show standard
pyrite beam show default
pyrite material show hopg --profile standard
```

Use [Configuration cookbook](../guides/configuration-cookbook.md) for common edits and the generated [CLI reference](cli/cli-reference.md) for exact option contracts.

## Physics, numerics, and kernel tuning (#702)

The canonical Python import home is `pyrite.config`. It is a lazy, identity-
preserving facade over the existing dataclasses and validators, not a second
configuration schema. `Physics`, `Numerics`, `CxrReflections`,
`TransportNumerics`, `RadiationNumerics`, `FixedSampling`,
`AdaptiveSampling` (which replaced the public `Precision`, #1007), and the experimental `PhotonTransport` retain their
original storage and validation. Preset names resolve to immutable typed values
via `load_physics` / `load_numerics`.

### Field ownership

Every `Physics`/`Numerics` field has exactly one owner in the import-light
`pyrite._config_policy` inventory, guarded against dataclass drift by tests.

| Owner | Fields |
| --- | --- |
| Physical model (`Physics`) | `emission`, `brem_source`, `cxr_source`, `straggling`, `inelastic_model`, `inelastic_cutoff_eV`, `secondary_threshold_eV`, `elastic_model`, `transport_mode`, `mixed_c1`, `mixed_c2`, `mixed_max_step_um`, `bremsstrahlung_model`, `radiative_model`, `radiative_cutoff_eV`, `pair_production_model`, `positron_transport`, `atomic_electron_deflection`, `transition_radiation`, `transition_lattice_origin_ang`, `shell_ionization_model`, `photon_transport` |
| Sampling and convergence (`Numerics`) | `sampling`, `seed`, `radiation.cxr_reflections`, `variance_reduction` (`line_roulette`, `cone_split`) |
| Numerical approximation (`Numerics`) | `transport` (`energy_model`, `max_dE_frac`), `radiation` (`energy_bins`, `line_resolution`, `temporal_profile`), `variance_reduction.absorption_pruning` |
| Kernel tuning (`Numerics`) | `execution` (`KernelTuning`: `transport_core`, `cxr_chunk`, `brem_chunk`, `characteristic_chunk`, ...) |
| Channeling (`pyrite.quantum.Channeling`) | No `Physics` or `Numerics` fields (#1017). `model`, `plane`, `axial`, `admission` and `ChannelingNumerics` (`basis_size`, `bloch_cells`, `step_ang`, `zone_max_ang`); profiles use a `[channeling]` table. |
| Scheduling and resources (`pyrite.execution`) | No `Physics` or `Numerics` fields. `ExecutionProfile`, `Executor`, `ResourceRequest`, Dask and SLURM backends. |

### Numerics is a composition of sections (#1947)

`Numerics` stores only `sampling`, `transport`, `radiation`, `execution`,
`variance_reduction` and `seed`; every other setting lives on exactly one
section. `KernelTuning` is the execution section's class; `ExecutionConfig` is
its deprecated alias. Change a section with `dataclasses.replace`:

```python
from dataclasses import replace

from pyrite.config import KernelTuning, Numerics

numerics = Numerics(execution=KernelTuning(cxr_chunk=256))
numerics = replace(numerics, execution=KernelTuning(transport_core="per-electron", cxr_chunk=512))
assert numerics.execution.cxr_chunk == 512
```

The similarly named `ExecutionProfile` under `pyrite.execution` controls
job scheduling and resources; it is **not** the local kernel selector.

### Single resolution and deprecated flat spellings

Sections validate their own fields; `Numerics.__post_init__` checks only
cross-section rules (adaptive sampling needs a per-electron or CUDA core).
`campaign/lowering.py` reads the sections and emits the same case fields as
before, so case identity is unchanged. During the deprecation window
(0.41.0 to 0.43.0) the flat spellings `Numerics(cxr_chunk=...)` and
`numerics.cxr_chunk`, the `resolved_*`/`kernel_tuning` views and the
`with_*` helpers warn through `pyrite._util.deprecations`; a flat argument
overrides that field of a section passed alongside it. Profile and TOML keys
stay flat: `numerics_from_flat` maps them onto sections without warning.

`FixedSampling` conflicts with a non-default flat electron budget; an
`AdaptiveSampling` policy rejects explicit non-default counts or differing
legacy `precision`. For the CLI, named presets are merged below explicit
profile keys before the existing profile and case validation. Any explicit
profile sampling value supersedes the entire preset sampling policy, rather
than mixing fixed counts with adaptive stopping. The profile-only
`line_grid_policy` is intentionally resolved at the catalog energy-grid
boundary and has no `Numerics` dataclass counterpart.

### Scientific identity is not bitwise reproducibility

The existing `case_content_key` denylist excludes `spec_chunk`,
`brem_chunk` and `characteristic_chunk`. That cache decision does **not** establish chunk-invariant
floating-point reductions or exact replay on different hardware. Chunking
may affect summation order; transport cores, backends and FP modes may
change numerical paths or RNG consumption. Preserve kernel choice, chunk
sizes, precision mode, seeds and backend in execution provenance when
comparing deterministic runs. Do not infer that a shared case hash
guarantees bitwise equality. Changing content-key semantics or schema
defaults requires a separate versioned identity decision and numerical
parity evidence.


## Named remote destinations

`pyrite remote target add|edit|remove|list|show|use` owns `[remote.targets.NAME]`
and `remote.default_target` in the user config store. Each entry has `host`,
`remote_dir`, `pixi`, `gpu_vendor`, `partition`, `nodelist`, `gres`, and optional
`description` and `environment` (a pixi environment; empty means the GPU
vendor's, or `runtime-cpu` when `gpu_vendor` is `none`; an unset `gres` is
`gpu:1`, or empty for `none`). Entries stored before #1462 with `uv` or `extras` still load; those
keys are dropped with a warning. Names follow execution-profile identifiers (letter first, at most
64 letters/digits/underscores/dots/hyphens). Values are validated before storage.

Selection: explicit `--target NAME` > `PYRITE_REMOTE_TARGET` >
`remote.default_target` > implicit unnamed target. Stored named fields outrank per-field
environment overrides, with one exception: a non-empty `PYRITE_REMOTE_PARTITION` or
`PYRITE_REMOTE_NODELIST` overrides the selected target's `partition`/`nodelist`
(`PYRITE_REMOTE_NODELIST=any` drops its node restriction). Omitted fields fall back
through environment > flat keys > defaults. `-R=NAME` where `NAME` is a stored target
selects that target, exactly like `--remote --target NAME` (same `remote_dir`,
partition and pixi environment); any other `-R=HOST` remains the legacy per-call
SSH host override. `--remote=HOST --target NAME` is a usage error. Paths with `~/` resolve against
the remote login home when used. Separate directories avoid cross-vendor job
bookkeeping collisions; configuring a shared directory emits a warning.

New named submissions also persist a resolved target under `[remote_jobs]` in
user config, and its name in remote metadata. Job commands use this record
without searching hosts; duplicate IDs across targets require explicit selection.
A recorded target survives default changes or removal of its named configuration.
Remote destination settings never enter scientific identities.
