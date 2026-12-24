# Equal-precision comparator adapter pilot (#510)

Opt-in bounded lab workload. `manifest.json` freezes six adapter-pilot scenes,
incident-primary normalization, independent pilot/measurement seeds, population
sizes and numerical controls. This is the first stage of #510, not its completed
18-scene core or an accuracy-qualified speed comparison.

No PXR/CBS scorer is called: the entry point is `simulate_trajectories`, with
coupled BremsLib soft/hard loss and creation-level hard-photon scoring. Shared
package imports still load CXR definitions. Smoke runs trace calls into CXR/line
modules during transport and fail on computation; module/class definition and
Python annotation scaffolding are excluded from that audit. Profiling is off
for measured pilot runs. Characteristic emission, secondary and photon
transport are absent. Both engines stop the primary at its first slab exit or
10 keV tracking threshold. Geant4 secondaries are killed at creation; photons
are scored from the primary step before stacking.

## Lab execution

Use a dedicated linked issue worktree. Stage with the maintained remote sync:

```bash
PYRITE_REMOTE_DIR='~/pyrite-510-benchmarks' pixi run pyrite remote sync
```

On the lab box, install the locked environment with
`pixi install --locked -e nvidia`.
Then, from the isolated checkout, submit `sbatch checks/equal_precision/run.sbatch
pilot`. This site-specific script uses the existing Geant4 11.4.2 installation
under `~/.local/opt/pyrite-issue-182/`, copied into an isolated build. To reproduce
elsewhere, follow `../full_track_bremslib/GEANT4_BUILD.md`, apply its emission
patch, then run `prepare_geant4.py` on an isolated TestEm5 source copy. The
preparation tool checks input scoring-file hashes, adjusts Si/W composition to
the manifest, kills secondaries and records exact primary terminal states.

Each allocation has a ten-minute time limit and 12 GB RAM. Pilot execution
stops after nine minutes, leaving a scheduler yield point. Re-submit the same
stage to resume; successful and failed records are retained, never overwritten.
Adapter snapshots get separate output directories. A failed scene remains an
explicit failure until investigated; changing code creates a new snapshot.
The initial measurement budget is three bounded pilot allocations; preliminary
adapter/build debugging is retained separately. The live GPU partition caps
CPU allocations at eight and rejects whole-node `--exclusive`; this pilot uses
one requested CPU and one generic GPU GRES. It does not establish exclusive
host ownership or enforced physical-core affinity.

## Warmup and timing

Every PyRITE process performs **one untimed, identical-workload transport
warmup**, with seed offset +1,000,000. It then discards those trajectories and
reruns the requested measurement seed. Scene, history count, tables, transport
core and numerical controls stay identical. CUDA synchronizes after warmup and
at both ends of the measured interval. This warms in-process JIT, table-packing
and allocator caches; no computed-result cache or checkpoint is read. CPU uses
the same warmup policy.

`transport_and_emission` measures the warmed transport/emission call only.
`warmup` and `imports_and_tables` are separate. `.wall.json` measures the entire
fresh adapter process, including setup, warmup, scoring and serialization;
those values are not warmed compute-only times. Geant4 currently reports a
fresh-process interval including its diagnostic logging. This pilot therefore
supports no equal-timing-boundary speed ratio. No controlled cold-cache claim
is made. Numerical refinement, logging-overhead calibration, exclusive-resource
measurement and matched Geant4 warmup remain gates for the comparison stage.

## Evidence and analysis

Every successful record has raw per-primary `.npz` scores and their SHA-256;
Geant4 additionally retains the macro and full log, executable hash and converted
production cuts. SBETHE/ELSEPA/BremsLib table identities and digests are recorded.
Each job saves hardware, allocation and remote code-sync evidence.

Use the project environment to summarize a single snapshot after pulling it:

```bash
pixi run python checks/equal_precision/analyze.py PATH/TO/evidence/pilot/SNAPSHOT \
  --output /tmp/equal-precision-summary
```

Raw scores include zero-score histories; photons from one primary are summed
before variance estimation. Replicas within a manifest/scene/arm/population group
must contain identical observable fields, including `photons_ge10kev`; incomplete
evidence is rejected before summaries are written. Text artifacts use UTF-8.
Integrated source-yield moments include the
within-primary covariance of energy bands. Independent replicas provide an
additional SE diagnostic. Zero observed variance never qualifies a target.
The same seeds at different history counts produce correlated curve points;
never pool those population sizes together. Seed integers across engines do
not pair histories. The output curve is diagnostic source-yield precision,
not qualified `T(ε)`. All numerical/equivalence gates remain unmeasured, and no
speed ratio is emitted. See the maintained [pilot report](../../docs/validation/beam-transport/equal-precision-pilot.md).

## Representative population extension

`scaling.json` freezes the additional user-directed 100000-history stage.
Use a separate isolated remote checkout and submit
`sbatch --mem=24G checks/equal_precision/run.sbatch scaling`.
Its budget is two ten-minute allocations. It uses CUDA/Geant4 on the two
300-keV anchors, a 5000-primary PyRITE block limit, 4096 MiB scratch and no
initial short probe. Global counter indices preserve independent primary
streams across blocks; scoring retains only per-primary values. Warmup runs
the complete request with identical batching. `request_with_reductions`
includes all block calls/reductions; `transport_and_emission` sums synchronized
transport intervals. Preserve both. Analyze `evidence/scaling/SNAPSHOT` just
as for the pilot. History counts remain equal-population diagnostics until
accuracy and precision gates establish the required count for each engine.
The event source tally does not stand in for the pending production weighted
per-segment estimator arm.

## Diagnostic profiling and deadline failures

`profile.sbatch` is a separate three-minute allocation for Nsight Systems and
cProfile on 1000 W histories; profiler timings never enter the comparisons.
Raw trace and host profile are retained, while the derived SQLite cache is
omitted from the evidence archive. Sample deadlines stop the launcher's
process group, including wrapper children. Failed-attempt markers override any
late result file; a retry gets a unique attempt filename. Budget deferrals
remain in job logs and incomplete replicate counts remain explicit.

## Geant4 single-scattering follow-up

`sbatch checks/equal_precision/single-scattering.sbatch` runs `emstandardSS`
with the same instrumented executable, scene manifest, scoring and cut settings.
The CPU-only allocation uses one worker and a ten-minute scheduler limit;
`run_single_scattering.py` enforces a nine-minute driver budget and process-tree
sample deadlines. It first retains two 1000-history preflights, then requests
three 100000-history replicas per anchor with the scaling seeds. Resume with
the same command; completed evidence is immutable. Preflight populations stay
separate from the large runs. Geant4 times include a fresh native process,
table setup and per-primary logging, as in the multiple-scattering baseline.
No new CUDA runs are required; retained CUDA comparisons have complete matching
warmups and synchronized transport intervals. The analyzer labels this physics
arm `geant4-emstandardSS` so it cannot pool with `empenelope` samples.

`sbatch checks/equal_precision/work-audit.sbatch` is a separate three-minute
GPU diagnostic on 1000 histories per anchor. Its wrapper preserves all adapter
physics and records the warmup/measured request segment counts, terminal counts,
path lengths, and returned-array byte sums. Counts exclude capacity replays;
array byte sums may include aliases and are not peak RSS/VRAM. These diagnostic
timings never enter the 100000-history benchmark table.

## Kernel-cost diagnostics (2026-10-15)

`kernel-diagnostic.sbatch` and `kernel-scaling-diagnostic.sbatch` each cap a
separate lab allocation at five minutes, one CPU, one GPU and 24 GB RAM.
`diagnose_kernel.py VARIANT AUDIT_JSON` accepts the remaining arguments of
`pyrite_adapter.py`. It changes only that diagnostic process: `nodes` replaces
successive-node scans with binary search; `both` additionally replaces the
SDCS row scan; `capacity` starts at 12500 segment slots; combined variants
apply both, optionally with 32 threads per CUDA block. This capacity is an
initial guess, never a hard bound. Capacity replay remains enabled.
`threads32` changes only CUDA launch geometry. `radiation-off` disables coupled
radiative transport, and explicitly changes the physical workload; its zero
photon columns are placeholders, not source-yield predictions.

Each process runs the same full-request warmup as the frozen adapter. Added
synchronized launch timers identify complete-history replays. All returned
trajectory arrays are hashed outside the transport timer. The analysis checks
every numerical/control variant's warmup and measured hashes against the same
scene/population/seed baseline; radiation-off is excluded from that equality
test. Instrumentation overhead is uncalibrated, so these records stay separate
from comparative benchmark summaries. The resource diagnostic retains generated
CUDA source, register/local-memory attributes and runtime device properties.

Job 1312 ran three seeds at 1000 histories per scene/variant; job 1313 ran two
seeds at 5000. Both finished all requested samples. The latter used the same
script staged as `diagnose_kernel_resources.py` to preserve job 1312's source.
Exact source snapshots, all 50 samples/logs/tallies, generated CUDA, and scheduler
records are retained in [the kernel diagnostic archive](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/releases/download/evidence-510-v1/kernel-diagnostic-evidence-2026-10-15.tar.gz).
To regenerate the summary after extracting the archive:

```bash
pixi run python checks/equal_precision/analyze_kernel_diagnostic.py \
  evidence/kernel-diagnostic/1312 evidence/kernel-diagnostic/1313 \
  --output /tmp/kernel-diagnostic-summary.json
```

See the pilot report's kernel-cost investigation for measured effects and limits.

## Exact radiative integration optimization

`radiative-optimization.sbatch` compares the production candidate with a
retained copy of the pre-change `_jit_radiative_device.py`, staged beside the
adapters as `radiative_baseline.py`. For the measured source pin, retrieve it
without changing the current checkout:

```bash
git show ba8bb3f2:src/pyrite/montecarlo/transport/_jit_radiative_device.py \
  > checks/equal_precision/radiative_baseline.py
```

Expected baseline SHA-256:
`5c1c6f0c45ad47a92d49c8f1d8d6bf933dfc06ffb09f6c004a4d505e3cdf69e1`.
This generated baseline is an execution input, not another maintained source
implementation. The immutable evidence includes both exact source versions.
`benchmark_radiative.py` loads the selected baseline before importing any CUDA
transport kernel; the candidate uses the installed production module. Each
fresh process runs the frozen adapter through the existing diagnostic wrapper,
retaining identical warmups, full trajectory-array hashes and synchronized
launch timers. Both use baseline launch/capacity settings: no block-size,
scratch, physics, numerical-step or initial-capacity changes enter this comparison.

The five-minute pilot allocation runs the GPU radiative regression module,
then three seed pairs (56001–56003) at 5000 primaries per Si/W anchor. The
separately frozen `radiative-scaling.json` bounds two ten-minute allocations
at 100000 primaries and seed 57001. Submit `radiative-scaling.sbatch baseline-w`,
then `radiative-scaling.sbatch remaining`, sequentially. Large populations have
one fresh-process pair per scene; precision of a speed ratio cannot be inferred
from that single pair. Warmup covers the complete requested population.
The scaling driver reuses the process-group deadline helper from `run_pilot.py`;
deadline failures and budget deferrals are retained explicitly. Never summarize
a late file with a matching failure marker. Regenerate summaries with
`analyze_kernel_diagnostic.py` on the selected evidence directories, keeping
5000 and 100000 populations separate.

## Retained evidence storage

Raw evidence archives are hosted as assets of the
[versioned evidence release](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/releases/tag/evidence-510-v1).
The [manifest](results/manifest.json) records each download URL, byte size, and
SHA-256; [SHA256SUMS](results/SHA256SUMS) verifies downloads from their containing
directory with `sha256sum --check SHA256SUMS`. Summaries and plots remain in Git.

Download and unpack archives outside this checkout, for example under
`~/pyrite-evidence/510/`. Remote code sync includes `checks/`, so keep working
evidence outside that tree as well. Never replace an existing release asset
with different bytes; publish a new evidence version and update the manifest.


## Radiative precision experiment

This opt-in diagnostic leaves production source/defaults unchanged. See the
[measured report](../../docs/repo-design/compute/transport-precision-experiment.md)
and frozen `precision-experiment.json` for precision boundaries and limitations.
`precision_source.py` generates isolated FP64, FP32/52, FP32/24, mixed-cell/24
and stable-cell FP32/24 helpers; no production precision switch is added.

Stage with maintained `pyrite remote sync`, then use bounded GPU allocations
from the staged lab checkout (never execute GPU pilots locally):

```bash
preflight=$(sbatch --parsable --time=00:05:00 checks/equal_precision/precision.sbatch preflight)
si=$(sbatch --parsable --dependency=afterok:$preflight checks/equal_precision/precision.sbatch si evidence/precision/$preflight)
sbatch --dependency=afterany:$si checks/equal_precision/precision.sbatch w evidence/precision/$preflight
```

Pilot stages require six-scene trajectory preflight plus finite/nonnegative/
support and actual 1 keV-cutoff component checks. Endpoint stress failures remain
explicit unqualified diagnostics. Each process has a deadline; failures and
budget deferrals remain in the evidence. Keep raw evidence outside the source
checkout when linting. After pulling completed job directories, CPU analysis is:

```bash
pixi run python checks/equal_precision/analyze_precision.py \
  /path/to/1343 /path/to/1344 /path/to/1345 \
  --output /tmp/precision-summary.json
```

Do not pool initial failed job 1339 with corrected job 1343. The analyzer rejects
source/control mismatches and duplicate replica seeds. These diagnostic samples
use `pyrite.equal-precision.precision-sample.v1`; the standard benchmark analyzer
does not treat them as production performance evidence. Ratios remain unqualified
until independent ensemble/endpoint accuracy gates pass.


### Endpoint coordinate follow-up

`precision-endpoint.json` freezes FP64, stable FP32 and `rad-boundary64-24`
comparisons. The new arm retains FP64 coordinate geometry while computing
radiative SDCS/cell work in FP32. Production precision stays unchanged.
`precision-endpoint.sbatch` uses the same allocation limits as the original
experiment, captures the submitted batch script and writes to
`scratch/endpoint/<job-id>`. Submit preflight with a five-minute limit; pass its
directory to Si/W jobs. Use `afterok` dependencies between all three stages.
Preflight fails unless all required variants pass; the boundary arm must also
pass the complete endpoint stress screen before timing. The stable FP32 arm is
an explicitly unqualified diagnostic control.

Analyze completed evidence separately from the earlier protocol:

```bash
pixi run python checks/equal_precision/analyze_precision.py \
  /path/to/preflight /path/to/si /path/to/w \
  --protocol /path/to/preflight/source/precision-endpoint.json \
  --output /tmp/endpoint-summary.json
```

The analyzer verifies the selected protocol hash before pooling. Use the captured
protocol file for historical results; its byte hash includes line endings. For CPU-only
arithmetic diagnosis using the retained job-1343 reference probes:

```bash
pixi run python checks/equal_precision/probe_precision_cpu.py rad-boundary64-24 \
  /path/to/1343 /tmp/endpoint-cpu.json
```

This NumPy execution removes device decorators/imports, verifies input table and
reference-source pins, and retains per-case arrays. It does not validate CUDA
compilation/math, full trajectories, ensemble equivalence or GPU performance.


### Selected quotients and paired equivalence

`precision-quotient.json` and `precision-quotient.sbatch` freeze the next study.
See the [method and reproduction](../../docs/validation/beam-transport/transport-precision-equivalence.md).
The same block/process-deadline runner supports `heldout-si` and `heldout-w`,
with explicit `--replica-start` / `--replica-stop` slices. Analyze fixed held-out
populations separately from pilot diagnostics. `analyze_equivalence.py`
requires all nine held-out directories, the captured protocol and preflight;
its paired-primary intervals preserve uncertainty even at zero differences.
Source/input/provenance mismatches raise errors; missing or failed fixed replicas
prevent qualification. No production precision option is introduced.

The completed interval family can also be audited against issue #510's stricter
one-third numerical budget without rerunning transport. `audit_precision_budget.py`
uses the independent frozen planning scales at 5%, 2% and 1% target RSE, keeps
observed RSE separate, and leaves zero planning means without absolute floors
unresolved. See the method page for the command, outcomes and planning limits.

### Small numerical/backend validation

`cheap-validation.json` freezes the small production-FP64 step/cutoff and CPU/GPU
pilot. `cheap-validation.sbatch` separates CPU/GPU allocations with explicit
5/10-minute submission limits. `benchmark_validation.py` wraps the unchanged
adapter with trajectory/domain/control audits; `analyze_cheap_validation.py`
requires the complete fixed grid before issuing paired intervals. A separate
`probe_step_activity.py` / `step-activity.sbatch` measures actual energy-limited
substeps with a two-minute CPU cap. See the
[method, results and commands](../../docs/validation/beam-transport/cheap-numerical-validation.md).
Small samples and inactive controls must not be reported as convergence.

`activity-ladder.json` freezes a separate 24-request CPU activity design:
all six scenes, fresh seed 69001, 64 primaries, and caps 0.05, 0.001,
0.00025 and 0.0000625. Submit `sbatch checks/equal_precision/activity-ladder.sbatch`
from an isolated staged checkout. It requests one CPU, 8 GiB RAM and five
minutes; the runner stops after 260 seconds and caps each process tree at
30 seconds. Every sample includes full-workload warmup, trajectory checks and
the PXR/CBS execution audit. Source snapshots, raw scores, failures/deferrals
and an explicit incomplete-grid outcome are retained. Existing output
directories are rejected. This planning population is separate from all
convergence/equivalence families; nonzero energy-limited counts show an active
control, not numerical convergence.
`activity-capacity.json` and `activity-midpoint.json` freeze separate six-scene
follow-ups with an explicit 80000-step limit; pass either path as the batch
script's first argument. Earlier step-limit failures remain in the original
grid. The adapter's default history limit stays 20000. See the
[active-control results](../../docs/validation/beam-transport/cheap-numerical-validation.md#active-refinement-levels-and-the-history-step-limit).

## Full matrix freeze and coverage audit

`matrix-spec.json` defines the 18-scene core, the six pilot anchors and the
sparse extensions; `build_matrix.py` expands it to the committed `matrix.json`
(stable case ids, observable applicability, coverage table). Range-scaled
thicknesses come from the committed ESTAR CSDA tables in
`checks/reference/estar/`, pinned in the spec; `--estar --range MATERIAL=PATH`
overrides them. No engine's own range is used.
`audit_coverage.py --output PATH` resolves the installed released tables for
every case without transport and keeps every gap explicit. It also lists, per
case, the PyRITE adapter arms that can run it and any feature the adapter
cannot express. The comparison schema for all adapters is
`pyrite.perf.comparison`. See the
[protocol page](../../docs/validation/beam-transport/equal-precision-protocol.md)
and the [comparator notes](../../docs/research/beam-transport/equal-precision-comparators.md).

## Transport-only and detector arms

`pyrite_adapter.py` accepts a matrix case id in place of a pilot scene id and an
`--arm`. The default `source` arm on a pilot id writes the unchanged pilot
record, so all wrappers and retained-evidence workflows keep working. Other
combinations write `pyrite.equal-precision.comparison.v1` records:

```bash
# Transport only: terminal fractions and transmitted energy, no radiation work.
pixi run python checks/equal_precision/pyrite_adapter.py silicon-800kev-tr0.03-0deg \
  --arm transport --histories 200 --seed 7 --core per-electron --audit-cxr \
  --output /tmp/ep/transport.json
# Uncollided cone detector with the production per-segment estimator.
pixi run python checks/equal_precision/pyrite_adapter.py tungsten-800kev-tr0.03-0deg-det0-15 \
  --arm detector --histories 10 --seed 7 --core per-electron --audit-cxr \
  --max-steps 200000 --output /tmp/ep/detector.json
```

`--radiative-loss bremslib-soft-hard` (default, the headline arm) keeps the
coupled radiative loss in transport but leaves photons unscored. The diagnostic
`none` runs the transport arm uncoupled: no bremsstrahlung loss and no BremsLib
tables. The record states which, for the
comparator to match. The detector arm scores source-at-creation and
uncollided-escape cone yields per primary, with joint energy/angle quadrature
convergence evidence (`--cone-rtol`, `--cone-max-order`). The
[protocol page](../../docs/validation/beam-transport/equal-precision-protocol.md#pyrite-transport-only-and-detector-arms)
has the definitions. Matrix cases with finite beams or explicit secondaries
get an explicit `unsupported-physics` record.

Those are local CPU plumbing smokes only. Detector scoring costs one estimator
call per direction, stage and band over every segment, so a 10-history W
800 keV case takes minutes on CPU. Run anything larger through
`pyrite remote`. Thick W cases need `--max-steps` above the 20000 default.

## PenRed arm

For numerical-cutoff studies, `penred_adapter.py --electron-cutoff-kev VALUE`
sets both electron and positron EABS for that invocation. Photon absorption,
scoring thresholds and WCC remain unchanged. A nonnominal cutoff, C1/C2,
DSMAX or WCR is marked accuracy-only; use `--accuracy-only` for nominal
convergence references too. Generated configuration/material hashes are
retained. PenRed native table-density refinement and effective-parameter
readback remain unresolved; configuration hashes alone do not pass those gates.


`penred_adapter.py` runs PenRed (label **PenRed (PENELOPE-2018 physics)**, never
standalone PENELOPE-2024) on a pilot scene or matrix case and writes a
`pyrite.equal-precision.comparison.v1` record (`--arm source|transport`). Build
the pinned source with the custom per-history tally first:

```bash
git clone https://github.com/PenRed/PenRed.git penred && cd penred
git checkout 145a8a357f08affa551f592300fa6dfcab98a762
pixi run python /path/to/pyrite/checks/equal_precision/prepare_penred.py .
cd src && mkdir build && cd build
cmake -DWITH_DICOM=OFF -DWITH_MPI=OFF -DWITH_LB=OFF -DBUILD_UTILITIES=OFF \
  -DCMAKE_BUILD_TYPE=Release ..
cmake --build . --target install -j8   # -> src/compiled/mains/penmain/pen_main
```

`prepare_penred.py` refuses any source whose two tally-registry files differ
from the pin, copies `penred/tallyPyritePrimary.{hh,cpp}` (AGPL-3.0-or-later,
like PenRed) next to the generic tallies and writes `benchmark-patch.json`. No
physics source changes. PenRed's default `WITH_NATIVE=ON` compiles for the
build host, so build on the host that times it.

```bash
pixi run python checks/equal_precision/penred_adapter.py silicon-300kev-100um-0deg-anchor \
  --histories 20000 --seed 11 --executable PATH/pen_main --output /tmp/ep/penred.json
```

The adapter writes a 10 × 10 mm slab in vacuum (first exit, no re-entry), a
pencil source just upstream of the entrance face, materials created from
catalog mass fractions and matrix density, `EABS(e⁻) = 10 keV`, `WCR = 1 keV`,
`WCC = E0` (no delta rays) and `C1 = C2 = 0.05`. `DSMAX` defaults to a tenth of
the slab thickness. These are the starting controls of the
[comparator notes](../../docs/research/beam-transport/equal-precision-comparators.md),
not converged settings. One thread; `--seed` selects one of PenRed's 1001 seed
pairs, and the initial seeds are recorded.

The tally streams one line per primary end (`T`, terminal code as in the
Geant4 arm) and per hard-bremsstrahlung photon of the primary (`G`). Photons
are exact at creation: the material photon `EABS` (5 keV) is below the score
threshold, so PENELOPE stacks every scored photon, and a body photon `EABS`
above E0 absorbs it before any transport. Reading the photon energy as the
electron's energy drop in the knock hook would fail whenever the electron falls
below `EABS` in that event, because PENELOPE then reports the residual energy
as well. PenRed 1.15.2 transports `nhist − 1` primaries for `nhist` requested
(its history counter reaches the limit before the last sampled particle), so
the adapter requests one extra and requires exactly the requested count of
terminal records. Finite beams and explicit-secondary cases get
`unsupported-physics` records; there is no PenRed cone-detector arm yet.

Timings are a fresh process: `fresh_process` is the full `pen_main` wall time,
and PenRed's own initialization (material creation) and simulation times have
one-second resolution apart from user CPU time. Local runs are plumbing
smokes; measurements go through `pyrite remote`.

On the lab box, `sbatch checks/equal_precision/penred-build.sbatch` clones,
prepares and builds the pin under `~/.local/opt/penred-510/<pin>` on the GPU
node and records compiler, flags, CPU and the `pen_main` hash. It refuses to
overwrite an existing build. `penred-straggling.sbatch penred|pyrite` runs the
four-scene straggling-on screen for one engine with per-run timeouts, and
`compare_penred.py PENRED_DIR PYRITE_DIR --output PATH` writes the paired
z-score summary. `pyrite_adapter.py --straggling on|off` overrides a scene's
straggling switch, keeps the scene value as `straggling_scene` in the record,
and never writes the legacy pilot record.

## Energy-lookup baseline (#803)

`baseline-803.json` freezes four scenes (Si and W at 300 keV, SiO2 at 800 keV,
and 2 µm W on 100 µm Si at 800 keV), three seeds and three arms:
screened-Rutherford exact versus the combined transport LUT (uncoupled), detailed
ELSEPA with coupled BremsLib under continuous or shell soft/hard loss with
radiative moments `table` or `exact`, and CUDA `continuation`/`auto` schedules,
which pair with the detailed arm's `full-history` samples for bitwise checks.

`baseline_803.py` runs one sample with every control explicit, including
`--schedule`. A separately constructed transport config otherwise means
full-history, while the process default is `auto`. Transport may bypass a
request: the combined LUT excludes ELSEPA and coupled radiation. The record
therefore stores what transport resolved: whether a LUT was built and its
achieved error, the resolved schedule, and the moment model and packed-table
hash. It also stores the wall time of LUT construction and radiative-moment
preparation in the cold request and every warm request. Warm repeats of one
seed must share a trajectory digest. A refused control combination is recorded
as `unsupported`, not dropped.

Sample schema v2 adds a request split. Every request records host time per
production NVTX range (`pyrite.transport.*`, inclusive and exclusive of nested
ranges) and, on CUDA, the CUDA-event time of each exact transport kernel launch.
One extra request then drains the device at every range boundary, so queued
device work is charged to the stage that issued it. It is not a timing sample,
and its trajectory digest must match the warm repeats. The record also keeps
the retained output bytes and the #827 kernel variants that were launched.

`run_baseline_803.py OUT --core per-electron|cuda` expands the protocol into
fresh processes and reverses arm order on even seeds. It skips samples whose
records exist and keeps failures as `*.failed.json`. Use `--dry-run` to list
the plan. On the lab box, submit `baseline-803-cpu.sbatch` (one thread, array
over scenes) and `baseline-803-gpu.sbatch` (scenes serialized on one GPU).
Re-submit with the same `LUT803_OUT` to resume. Local runs are plumbing smokes
only.

`analyze_baseline_803.py DIR... --output PATH` pairs records that differ in one
control at the same scene, core and seed. It reports per-seed warm speedups,
cold costs, the warm share of moment and LUT preparation, and memory. Schedule
pairs need equal trajectory digests. LUT and moment pairs get a paired
per-primary screen: the 95% interval of the difference is compared with
`--rel-tol` (default 1e-3) and classed as equivalent, different or unresolved.
The screen is not a qualification gate.

### Component attribution (#803)

`probe_components_803.py COMPONENT K AUDIT_DIR <baseline_803.py args>`
generalizes the #792 flight-rate probe. It rewrites an isolated copy of
`cores.py` (CPU) or `_jit_kernel.py` (CUDA) so that one component is evaluated
`K` extra times at its own site, with inputs perturbed downward by `(k + 1)·1e-13`
relative. The extra results feed only a comparison with an impossible value,
so trajectories must stay bitwise identical to `K = 0`. The components are:

- `rate`: the per-step ELSEPA rate sum;
- `moments`: the soft and hard radiative moments at step start;
- `stopping`: SBETHE stopping at step start;
- `cutoff`: stopping plus the soft moment at the midpoint cutoff energy;
- `midpoint`: the same at the RK2 midpoint;
- `clock`: `beta` for the transport clock;
- `select`: the element-selection rate recomputation;
- `angle`: ELSEPA polar inversion with its grid lookup.

The run is `baseline_803.py`, so records keep CUDA-event kernel time and the
NVTX stage split. `--precision mixed|mixed_math` (CUDA only) also applies the
#831 FP32 text rewrite. It is a timing proxy for #838, not validated physics.

`run_probe_803.py OUT --core per-electron|cuda` expands `probe-803.json`. For
each scene, configuration and seed it runs `K = 0` first, then rotates the
component order by seed. It resumes like the baseline driver. On the lab box,
submit `probe-803-cpu.sbatch` or `probe-803-gpu.sbatch`.

`analyze_probe_803.py DIR... --output PATH` checks every amplified digest
against its `K = 0` reference and reports the cost of one evaluation,
`(T_K − T_0)/K`. `T` is warm kernel time on CUDA and warm request wall on CPU.
The cost is given as a share of kernel and of request time. It is a ceiling
for a zero-cost replacement at that site, and the marginal costs are not
additive. The leftover `unattributed` share is therefore a rough remainder.

### Result and recommendation (#803)

Evidence: CPU baseline 2867 and probe 2880 (qlmc-queen, 9950X3D); CUDA
baseline 2868, probe 2875 and staging sweep 2885 (RTX 5080). Harness `a0a6cdcf`
on source `f9ccffb0`. Every probe and schedule arm kept the reference
trajectory digest: 344 CUDA probe records, none broken.

Kernel share of one evaluation at `K = 4`, exact precision, two seeds. CPU is
from #841's attribution; CUDA is from 2875:

| component | CPU continuous / shell | CUDA continuous | CUDA shell | CUDA share of request |
|---|---|---|---|---|
| midpoint cutoff loss | 15.4–17.9 / 11.6–14.5 | 7.0–11.1 | 2.2–2.8 | ≤ 2.8 |
| cutoff solve | 15.5–17.7 / 12–14.4 | 7.0–11.0 | 2.2–2.8 | ≤ 2.8 |
| radiative moments | 11.8–14.0 / 9.4–11.2 | 7.7–10.8 | 2.1–2.8 | ≤ 2.7 |
| ELSEPA angle | 6.6–7.7 / 3.9–5.7 | 7.1–9.2 | 2.0–2.4 | ≤ 2.3 |
| element select | 2.9–5.1 | ≈ 0, SiO2 6.0 | ≤ 1.3 | ≤ 0.8 |
| ELSEPA rate | 3.2–7.2 | 1.8–5.2 | 0.7–1.3 | ≤ 0.9 |
| stopping | 3.5–4.1 | 3.3–5.8 | 1.1–1.5 | ≤ 1.4 |
| clock (FP64 `pow`) | ≈ 0 | 4.0–5.9 | 1.3–1.5 | ≤ 1.5 |

The CUDA unattributed remainder is 42–62% of the continuous kernel and
85–88% of the shell kernel, which is the shell event code.

Remaining gaps:

- **Cold cost.** With the kernel cache warm, a first request costs at most
  3 s more than a warm one on either core. Table loading is 1.0–1.1 s on CUDA
  and 3.1–7.3 s on CPU.
- **Memory.** CUDA continuation scratch peaks at 0.5–0.9 GB of the device pool.
  Host RSS is set by retained output: up to 24.5 GB for SiO2 at 16384
  histories. That belongs to #807 and #611, not to a lookup.

Ranked recommendation:

1. **CPU exact lookups: go, done.** The lazy midpoint cutoff and inlined moment
   lookup landed in #841 (#843) at 1.40–1.67× with bitwise-equal output. A
   guide-table moment index was measured slower than inlined bisection and
   dropped.
2. **CUDA host staging: go, done.** The kernel is 12.5–20% of a continuous
   request and 33–53% of a shell request; row staging and assembly are
   39–74%. Device staging (sweep 2885: 1.22–1.66×) landed as the default in
   #842 (#844). Larger `rows_per_round` was slower: 0.21–0.50× at 4096.
3. **CUDA in-kernel energy LUT: no-go.** Each lookup is at most 2.8% of a
   request even as a zero-cost ceiling, and all lookups combined, clock included, are
   at most about 14%, on the multilayer. A LUT is not zero-cost and needs its own
   interpolation gates, so the break-even is not met. The kernel share roughly
   rises by the #842 factor; re-probe only if a later change makes the kernel
   dominate requests.
4. **Owned elsewhere.** The CUDA shell event code (the 85–88% remainder) and
   device photon completion go to #825; it needs GPU profiling counters.
   FP32 tables and transcendentals go to #838. #831's `mixed_math` rewrite
   moves the leading leftover to the FP64 clock `pow` (7.6–9.4%). A shared
   ELSEPA energy grid across a compound's elements (SiO2 select, 6%) is a small,
   compound-only candidate; it is not worth its own slice.

No lookup in this issue needs new interpolation or coverage gates, because no
new lookup is recommended. The CPU changes in #841 are exact.

## EGSnrc arm

The optional [EGSnrc](https://nrc-cnrc.github.io/EGSnrc/) adapter uses the
100 keV Si and W forward anchors at 0.1 CSDA range, normal incidence and
10 × 10 mm transverse size. Workload A scores each primary's first terminal
state and transmitted kinetic energy. Workload B scores bremsstrahlung at
creation over 4π, on the exact 256-bin request grid. Workloads C and D and
other scene configurations are outside this adapter's supported input set.
See [#1897](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1897)
for pilot admission and [#1666](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1666)
for the paired baseline.

Build the standalone AGPL-3.0-or-later scorer on Linux with the pinned v2026
source. From the PyRITE checkout, configure EGSnrc with the default compiler
settings and `linux.conf`. Decline per-user finalization to keep the build in
the specified directories.

```bash
egsnrc_root=/absolute/path/to/EGSnrc
git clone --branch v2026 https://github.com/nrc-cnrc/EGSnrc.git "$egsnrc_root"
git -C "$egsnrc_root" checkout bd49a47aae3938f49f4100b8e018091861408b19
(cd "$egsnrc_root" && HEN_HOUSE/scripts/configure)

export HEN_HOUSE="$egsnrc_root/HEN_HOUSE/"
export EGS_CONFIG="${HEN_HOUSE}specs/linux.conf"
export EGS_HOME=/absolute/path/to/egsnrc-build/
mkdir -p "${EGS_HOME}pyrite_slab" "${EGS_HOME}bin/linux"
cp checks/equal_precision/egsnrc/{Makefile,pyrite_slab.cpp} "${EGS_HOME}pyrite_slab/"
cp "${HEN_HOUSE}user_codes/egs_app/array_sizes.h" "${EGS_HOME}pyrite_slab/"
make -C "${EGS_HOME}pyrite_slab" > "${EGS_HOME}build.log" 2>&1
```

Reproduce the native scoring smokes with one 200-primary batch per setting.
Use a fresh output directory for each invocation. Reuse these namespaces only
to reproduce the same random streams.

```bash
for material in silicon tungsten; do
  for workload in A B; do
    pixi run --locked python checks/equal_precision/egsnrc_adapter.py \
      "$material" "$workload" --source "$egsnrc_root" --config "$EGS_CONFIG" \
      --binary "${EGS_HOME}bin/linux/pyrite_slab" --histories 200 --batches 1 \
      --namespace "1897/native-smoke/$material/$workload" \
      --output "scratch/issue-1897/native-smoke/$material-$workload" || exit
  done
done
```

The scorer uses a pencil electron beam, an elemental PEGSless medium with the
request density, and the EGSnrc atomic weights of 28.088 g/mol for Si and
183.85 g/mol for W. The request uses 28.085 and 183.84 g/mol, respectively.
EGSnrc uses its own ESTAR-based collisional stopping data and screened elastic
scattering with spin effects. A large exact-boundary skin selects single
scattering throughout these slabs. Readback requires zero condensed-history
steps. The two supported `--estepe` values set the maximum continuous energy
loss fraction to 0.05 and 0.025 for a later sensitivity check.

The electron cutoff is 10 keV kinetic. Both ECUT and AE are specified as
electron total energy in MeV using the effective EGSnrc rest energy.
Unrestricted collisional stopping with restricted radiative stopping
(`IUNRST=3`) suppresses Møller events while retaining discrete bremsstrahlung.
Electron impact ionization and atomic relaxation are off. Both EGSnrc cross-section
settings use Koch–Motz angular sampling and a 1 keV AP. The original BH pilot
uses Bethe–Heitler cross sections.
Use `--brems-cross-sections NIST` for the Perlmutter companion arm. The NIST
selection changes the runtime identity and is checked against the native
cross-section flag and logged model. The original smokes use the BH default.
A photon cutoff above the beam endpoint suppresses photon transport. A B
score reads the new photon from the stack after the bremsstrahlung event,
before the cutoff discards it. One terminal row per incident primary fixes
the denominator even when no photon is produced.

Each output contains the base comparison request, native inputs, runtime
hashes, RANMAR seeds, audits, raw logs, cold subprocess wall times, and
checksums. `evidence.json` uses the common spectral-primary schema and can be
read by `pyrite.perf._spectral_primary.population_statistics`. The population
identity binds the parent request and EGSnrc's runtime and ESTEPE settings.
The native timings include process initialization and raw output. Use the
cross-engine workload, numerical-convergence, precision and timing gates
before reporting a speed ratio.

### NIST workflow smoke

Use the pinned Linux build above, a fresh namespace and the staged
`runtime-cpu` interpreter. Keep the compiler versions, complete build
log and both configuration files with the runtime. From the clean pinned
deployment, run the following in Bash after the offline preflight. Add
`--reserve path/to/population.json` for each previous EGSnrc population,
including prior pilots and reserved streams. The audit covers the supplied
history and all 26 proposed RANMAR pairs.

```bash
set -euo pipefail
./preflight
runner=checks/equal_precision/egsnrc_campaign.py
root="${SCRATCH:?}/${site_run_id:?}"
build=(--source "$egsnrc_root" --config "$EGS_CONFIG"
       --binary "${EGS_HOME}bin/linux/pyrite_slab" --build-log "${EGS_HOME}build.log")
digest=$("$PYRITE_PILOT_PYTHON" "$runner" plan "$root" --namespace "1661/$site_run_id" \
    "${build[@]}")
printf '%s  plan.json\n' "$digest"
```

Review `plan.json` and save its printed file digest separately. The smoke
uses one worker, one W 100 keV A and one B batch with 200 primaries each,
NIST and ESTEPE 0.05. The 24 proposed Si/W comparison batches are listed
for sizing only. The launcher can execute only the smoke. Confirm site
account, limits and archive access before submission. Supply the site's
CPU account, partition and QOS in the Bash array `site_flags`.

```bash
sbatch "${site_flags[@]}" --output="$root/slurm-%j.log" \
    checks/equal_precision/egsnrc-smoke.sbatch "$root" --sha256 "$digest" "${build[@]}"
```

For a local rehearsal replace the submission with
`taskset -c "$cpu" "$PYRITE_PILOT_PYTHON" "$runner" smoke "$root" --sha256 "$digest" "${build[@]}"`
on one permitted logical CPU, using a separate namespace. On retry keep
the plan, digest and root. Each complete directory is verified before
skipping it. Hidden attempt directories remain available for diagnosis.
A damaged completed shard stops the retry. Recover it from a verified
copy before proceeding.

After completion, save the Slurm log, queue and accounting records with
the two receipts. Record allocated CPU slots, elapsed time, step MaxRSS
and charged node-hours separately. Receipt RSS values are process and
child high-water marks through each check. Native wall seconds include
startup and output. Verify the archive on a compatible Linux runtime
using the same deployment and original plan digest.

```bash
"$PYRITE_PILOT_PYTHON" "$runner" verify "$root" --sha256 "$digest" > "$root/report.json"
mkdir "${archive:?}/$site_run_id"
cp -a "$root/." "$archive/$site_run_id/"
"$PYRITE_PILOT_PYTHON" "$runner" verify "$archive/$site_run_id" --sha256 "$digest" \
    | cmp "$root/report.json" -
```

Verification replays both raw logs through the native control and terminal
checks, reconstructs the primary scores and checks the complete shard
inventory. Keep the site forecast and owner approval separate from this
startup result.

### Paired A/B pilot

Use the checksum-verified Geant4 `assembled-21746` records from #1666 as
the baseline. Each PyRITE invocation checks the parent request digest and
reuses the Geant4 population's score layout, including the sealed A
placeholder grid. It runs three independent CPU batches. Workload A
retains radiative recoil and records one electron terminal state per
history. Workload B tallies explicit BremsLib hard photons at creation over
4π before any photon transport. The 1 keV hard separator matches the B score
floor. The engine records retain their independent stream identities.
The PyRITE command below reproduces the existing pilot stream. Reuse its
verified records for the EGSnrc site comparison.

```bash
# Point this at the verified Geant4 assembled archive.
geant4_records=/absolute/path/to/assembled-21746
site_run_id=choose-a-fresh-site-run-id
pilot_root="scratch/issue-1897/$site_run_id"
site_namespace="1897/$site_run_id"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1

for material in silicon tungsten; do
  for workload in A B; do
    name="$material-100-$workload"
    pixi run --locked python checks/equal_precision/pyrite_forward_ab.py \
      "$material" "$workload" "$geant4_records/$name.json" "$pilot_root/pyrite/$name" || exit
    for estepe in 0.05 0.025; do
      pixi run --locked python checks/equal_precision/egsnrc_adapter.py \
        "$material" "$workload" --source "$egsnrc_root" --config "$EGS_CONFIG" \
        --binary "${EGS_HOME}bin/linux/pyrite_slab" --histories 10000 --batches 3 \
        --brems-cross-sections NIST --estepe "$estepe" \
        --namespace "$site_namespace/$name/nist/$estepe" \
        --output "$pilot_root/egsnrc-$estepe/$name" || exit
    done
  done
done
```

Verify each output directory with `sha256sum -c SHA256SUMS`. Each
`evidence.json` contains the per-primary means and their covariance
inputs, fine-bin variances, and independent batch means. Interpret sparse
bins and the ESTEPE comparison at the observed precision. Geant4 sealed
startup runs, PyRITE in-process batch times, and EGSnrc cold subprocess
times have different timing boundaries.
