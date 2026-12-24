# Matched-bounds Geant4 single-scattering benchmark (#821)

Performance comparison of PyRITE CUDA against Geant4 11.4.2 single scattering
on the same problem, with physics bounds matched so that neither engine does
work the other skips.

Numerical convergence remains unverified (#1041). Statistical equivalence,
SHIFT/tail and precision gates alone do not qualify a speed headline.
`analyze.py --plan` retains their verdicts but emits `headline=false` with
an explicit `numerical_convergence` record for every ratio.

## Bremsstrahlung angular model

New Geant4 comparisons use `G4Generator2BS`. The benchmark records the
initialized energy model and angular generator in `G4BENCH_BREM_ANGULAR` and
the adapters reject a mismatch. Standalone `geant4_bench.py` and `g4bench`
can reproduce the previous angular choice with `--brem-angular modified-tsai`.
Legacy precision plans without an angular field replay with Modified Tsai.
Plans derived from 2BS pilots carry that setting, and reductions refuse
to pool Geant4 samples across the two choices.

The [2BS amendment](forward-spectral-2bs.json) is the default for new
#1659–#1666 forward requests. It pins the original matrix by SHA-256 and
adds the Geant4 angular choice to the resolved request identity. This applies
to A and B as well as C and D because coupled radiative losses and electron
recoil stay enabled. Recollect Geant4 references and timing pilots for
the new request digest before using them for campaign qualification.
The pinned C++ source and Geant4 data version remain part of the run record.

## Historical #821/#1041 job scripts

`calib.sbatch`, `hold.sbatch`, `precision.sbatch` and `run.sbatch` record
the original qlmc allocations. The commands using those scripts below are
historical reproduction records. The hold-and-run protocol relied on former
partition CPU caps for timing isolation. For current work, see the
[#1601 matched absorbing tally](#narrow-beam-escaping-cone-tally-1601)
and the [#1660 forward spectral benchmark](#forward-spectral-design-1660).

## Narrow-beam escaping cone tally (#1601)

The v3 cone observable counts photons at creation (unit transmission). The
CLEO Figure 2 comparison instead uses a tally that includes absorption in both
engines, `cone_escape_photons_ge10kev` (bands 10–50, 50–100, ≥100 keV). It is the
number of ≥10 keV bremsstrahlung photons per primary electron created in the
cone of half-angle 3° about polar 45° (downstream, in the x–z plane), counted
only if they leave the 10 × 10 mm slab through any face without interacting.
The reported yield is integrated over the cone, in photons per primary.
Dividing it by the cone solid angle, 2π(1 − cos 3°) ≈ 0.008611 sr, gives
the cone-average density in photons per primary per sr.
The target is 5% RSE for both engines (`absorbing-cone.json`). The
owner moved the cone from 90° on 2026-12-01: 90° grazes the slab plane, where
only 5–75% of in-cone photons escape (5% for W 1 MeV) and forward-peaked
bremsstrahlung is near its minimum. A Geant4 pilot predicted 1.3–5 h per
repeat per scene there.

- **Geant4** (`geant4_bench.py --tally absorbing`; `g4bench --absorbing 1`)
  registers Livermore (EPICS2014) photoelectric, Compton, Rayleigh and
  conversion models. It tracks only ≥10 keV photons the primary creates inside the
  cone. Each photon is killed, unscored, at its first non-transport step. It is
  counted when a transport step takes it out of the slab, still in its creation
  direction. Every other secondary is killed at stacking, as before. The electron
  physics and timers are unchanged. The adapter audits the effective photon
  process list, the cone and the record size.
- **PyRITE** (`pyrite_bench.py --estimator continuous --tally absorbing`) integrates
  the continuous estimator over the same cone. The estimator is BremsLib DDCS by
  track length, attenuated along each ray's exact exit path through a face or
  the finite footprint's side by the EPDL2025 total coefficient
  (photoelectric + coherent + incoherent + pair). The 45° cone stays on one
  side of the slab plane and uses the ordinary `cone_rule`. A cone crossing
  the plane must be centred on it and uses
  `pyrite.perf.comparison.slab_split_cone_rule`: Gauss–Legendre on each side,
  because the exit face, and so the path, changes there.
  Adaptive mode doubles the order until the primary sums and sums of squares
  change by at most `--cone-rtol`. The single-direction `point` mode is
  refused.

Caveats: removal-only (narrow-beam) survival on both sides. Scattered-in
photons, fluorescence and build-up are excluded by construction. Attenuation
data differ (EPDL2025 against Geant4's Livermore/EPICS2014 tables).
Cross-engine equivalence must be recorded per scene before any timing claim.
Numerical convergence stays open (#1041).

Rare primaries dominate the tally: electrons scattered toward or near the
cone radiate into it within about 1/γ (about 29° at 1 MeV, 8° at 3 MeV), so
the per-primary score is heavy-tailed in both engines. Before its timing
counts, each engine's population is accepted only when its timed runs meet
the RSE target with VOV ≤ 0.1, falling about as 1/N. A pooled accuracy-only
run of at least 50,000 primaries must also have a Hill tail slope of at least
3 and |SHIFT/SE| ≤ 0.1 (`analyze.py`), and a mean that agrees with the timed
runs.

### Absorbing-cone pilot and run plan

Geant4 pilot job 17312 (SS, 28 threads, 1 million primaries per scene,
deployment `421e007047b3`) and PyRITE pilot job 16944 (CUDA, 2,000 per scene,
deployment `c3864e96c1b2`) populate
[the 5% RSE plan](absorbing-plan-v2.json). Regenerate it with
`pixi run --locked python checks/geant4_performance/absorbing_plan.py PILOT_DIR --output PLAN`.
It uses a 25% variance margin and v3's held-out seeds 104–106. The PyRITE pilot
selected angular order 4 for W at 1 and 3 MeV and order 8 elsewhere.
The 50,000-primary minimum applies separately to the accuracy-only tail run.

Run the Geant4 pilot with `absorbing_geant4_pilot.sbatch`. For the timed
repeats, submit `absorbing_geant4.sbatch PLAN SCENE` from the pinned
deployment. All three launchers write under `~/runs/1601/`, outside the
deployment. The launcher uses 28 threads on qlmc-queen's 28 schedulable CPUs. Plan
generation and accuracy evaluation require 28-thread Geant4 records.
[The earlier plan](absorbing-plan-v1.json) records the 32-thread campaign (pilot
16947, 30 CPUs). Its yields and run counts match v2; its Geant4 times do not
describe 28-thread runs.
Si 300 keV yielded two escapes in the pilot. Its preliminary 250-million-primary
forecast exceeds the adapter's in-memory run envelope. Use a larger
accuracy-only pilot before freezing its repeat count. The pilot mean differences
for Si at 300 keV and 3 MeV were 3.72 and 2.91 combined standard errors,
respectively. Held-out equivalence and numerical convergence remain open.

## Forward spectral design (#1660)

[The forward manifest](forward-spectral-v1.json) freezes 32 normal-incidence
Si/W candidates at 0.10 and 0.30 of the pinned ESTAR mass range. Slabs are
specified in millimetres in an entrance-at-zero frame. Catalog W uses
19.261064912240354 g/cm³. The legacy v3 and #1601 evidence families retain their
own inputs, including W at 19.3 g/cm³.

Use `pyrite.perf.comparison.resolve_spectral_request` to resolve an A–D workload,
scene, SS or mixed/MSC arm, width, cone and score floor into a hashed request.
The resolved request supplies both adapters with absolute geometry and
binary64 edges. At 300 keV, 10 keV is edge 64 of the master grid and belongs
to the bin above it. The
10 keV floor leaves bins below that edge exactly zero at every resolution.
Coarse bins sum groups of four or eight master bins. Energy sums use each
photon's actual energy. Forward acceptance is inclusive in momentum cosine
and applies at every escape face. The pilot retains exit-face attribution
and uses the same rays for source and escape co-tallies.

Rebuild the design and audit the installed PyRITE tables with:

```bash
pixi run --locked python checks/equal_precision/build_matrix.py --forward-spectral
pixi run --locked python checks/equal_precision/build_matrix.py --forward-spectral \
    --audit-pyrite --output /tmp/forward-spectral-pyrite-table-audit.json
```

[The PyRITE audit](forward-spectral-pyrite-table-audit-v1.json) records the Si
and W payloads, the 1–1.25 MeV ELSEPA join, the staged photon grids, held-out
radiative-moment checks and EPDL2025 probes on both sides of each in-band edge.
It covers the nominal table envelope. Each runtime must still disclose its
actual table and numerical identities.

The legacy Geant4 harness fixes a 10 mm width and the historical W density.
Its optional spectrum uses 24 bins above 10 keV. Its dump exposes effective
cut-table energies, electron tracking cutoff, EM grid, step and MSC parameters.
The spectral harness also probes the initialized bremsstrahlung model at the
incident electron energy. It records the converted gamma production cut,
model minimum and restricted and total radiative stopping powers in keV/mm.
The probe runs after the measured intervals. It uses the model directly,
independent of the scoring floor and energy-loss table interpolation.
See [Geant4's model manager](https://github.com/Geant4/geant4/blob/v11.4.2/source/processes/electromagnetic/utils/src/G4EmModelManager.cc#L439-L536)
and [Seltzer–Berger implementation](https://github.com/Geant4/geant4/blob/v11.4.2/source/processes/electromagnetic/standard/src/G4SeltzerBergerModel.cc#L243-L283).
[#1663](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1663)
owns the matched request path and the expanded effective-process audit.
[#1662](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1662)
and [#1664](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1664)
own the PyRITE scoring paths needed to measure this pilot.

The planned pilot compares 15°, 30°, 45° and 90° cones and 10 versus 40 mm
slabs for deep Si at 10 MeV and W at 30 keV. Suitability uses absolute accepted
yield, occupancy, batch variance and projected cost. Use
`validate_spectral_amendment` to carry forward all candidate IDs with a
disposition, reason, and evidence digests where applicable.

The [2BS #1665 request](forward-spectral-w300-d-ss-2bs.json) selects 300 keV
electrons on W at 0.10 ESTAR CSDA range for SS workload D, with a 10 mm slab
width, a 30° cone and a 10 keV score floor. Pass the file as PyRITE's
`--forward-request`. For Geant4, resolve
`spectral-v1-tungsten-300kev-tr0.1-0deg --workload D --arm ss --width 10 --half-angle 30 --floor 10`.
Both engines bind the population's `scene` to the JSON's `request_sha256`.
Use a fresh population and stream namespace for the renewed qualification.
The earlier [Modified Tsai request](forward-spectral-w300-d-ss-v1.json)
can be reproduced with `geant4_spectral.py run --manifest` pointing to
`forward-spectral-v1.json`.

The [pilot amendment](forward-spectral-pilot-amendment-v1.json) preserves the
32 candidates and records the matched evidence from jobs 17711 and 17710.
Those pilot and profiling populations used the original request. Its
four-batch integrated forecast exceeds the PyRITE warm wall budget at the
observed rates. Confirmation still requires scorer qualification, saturation
evidence, and an affordable precision plan.

The [2BS pilot amendment](forward-spectral-pilot-amendment-2bs.json) records
the Geant4-only forecast from 16 independent 80,000-primary shards and seven
warm profiles. For the W 300 keV D/SS request, the 256-bin spectrum target
requires an estimated 1.563 billion primaries per repeat. The
projected 38.74 warm hours across three repeats exclude setup, output and
allocation overhead. The largest repeated profiling shard was one million
primaries. The timing and paired confirmation remain unqualified.

### Plot the two-engine escape pilots

Use `compare_forward_spectra.py` for a first visual comparison of W at
300 keV and Si at 1 MeV. Both requests use single scattering, a slab at
0.10 ESTAR CSDA range, a 30° forward half-angle and a 10 keV score floor.
PyRITE captures the electron tracks with the CPU FP64 per-electron core
and replays the continuous escape score. Geant4 scores discrete photons
that leave the slab before their first interaction.

With the Geant4 11.4.2 Release+MT benchmark binary and its data environment:

```bash
pixi run --locked python checks/geant4_performance/compare_forward_spectra.py \
    --geant4-executable /path/to/g4bench --output scratch/forward-spectra
```

Use `--geant4-record W_RECORD.json SI_RECORD.json` in place of the binary to
reuse the archived 2BS tallies. Keep each record next to its tally directory.
Multiple records for one scene must cover a contiguous population from
primary zero. Add `--plot-only` to regenerate an existing figure from the
saved PyRITE replay and the same Geant4 inputs.

The PNG and CSV show absolute photons per incident electron per keV on the
contract's 32 display bins, using primary-level standard errors. Both engines
score the 256 master bins before rebinning. `comparison.json` records the
inputs and integrated yields. The defaults are 48 PyRITE and 500,000 Geant4
histories per scene for fresh measurements. PyRITE uses a pilot quadrature
rule. Treat the figure as a visual pilot.

### Review the six-scene D profiles

The [attempt index](forward-profiles-2bs.csv) retains all 18 Geant4
profiles (array 22843), 18 failed PyRITE startups (22850, missing CUDA
headers) and 18 successful PyRITE retries (22886). The failed attempts
share the retried population IDs and contribute no measured primaries.
The archive covers Si and W at 300 keV, 1 MeV and 10 MeV, 0.10 CSDA
range, 10 mm width, single scattering, 30° cone and 10 keV floor.
Geant4 used 28 CPU threads on a Ryzen 9 9950X3D at `c78dcd48b26a`.
PyRITE used an RTX 5080 at `4006a89e70e6`. The warm intervals are
exploratory. No speed or equivalence verdict follows from these profiles.

Set `archive` to the original `1666-six-c78dcd48b26a` directory. Use
a fresh output path. The review verifies the pinned inventory, checks
the effective Geant4 angular model and PyRITE rule, and reassembles
each successful population before exporting the measurements.

```bash
bench=checks/geant4_performance
out=scratch/six-scene-review
pixi run --locked python "$bench/review_forward_profiles.py" "$archive" "$out"
(cd "$out" && sha256sum -c SHA256SUMS)
```

`attempts.csv` reports integrated escape yield and escaped energy (keV)
per incident electron with primary-level standard errors, diagnostics,
seeds, peak memory in bytes and warm seconds. Read large seeds as text
to preserve every digit. Device memory was sampled across the device.
`spectra.csv` gives absolute bin totals per incident electron and marginal
standard errors with edges in keV and as fractions of beam energy.
`residuals.csv` subtracts Geant4 from PyRITE at each matching request,
repeat label and bin. The streams are independent. Observed zeros in
sparse bins do not establish a physical zero. Each PyRITE repeat used
only 32, 16 or 4 primaries in ascending energy order. These escape-only
records cannot establish source–escape covariance or survival ratios.

## Bounded spectral recording (#1663)

`geant4_spectral.py run CASE --workload A|B|C|D` lowers one resolved #1660
request to `g4bench --workload`: single-element material from Z, A and
density, the requested slab width, the 257 binary64 edges, the score floor and
the acceptance cosine. A keeps coupled radiative loss (`eBrem`) and scores only
electron terminals. B and C score primary photons at creation and kill them at
birth. D tracks the admitted forward photons, removes each at its first
non-transport interaction and scores it on leaving the slab, with the face
(entrance, downstream, side; exact ties in that order). Reference purposes
co-tally the D source on the same rays; timing purposes (`tuning`,
`confirmation`, `profiling`) run only the declared escape request.

Each worker reduces every primary at end of event into a fixed-size tally
(`g4bench/spectral_tally.hh`): 15 aggregates, nested 32-bin and 256-bin count
and actual-energy fields, exact covariance over aggregates and coarse bins,
fine power sums and nonzero counts, `id mod batches` batch sums, fourth-order
aggregate moments, top primaries and order-independent identity and score
checksums. Tally format 2 also feeds every field to `g4bench/primary_moments.hh`,
a port of the #1665 reducer (see [Forward spectral inference](#forward-spectral-inference-1665)).
Memory is independent of N; nothing is written inside `BeamOn`. `--raw-audit` adds bounded per-worker raw rows (created,
escaped and removed photons and terminals). The adapter recomputes every
accumulator from them with `spectral_bin_indices` and refuses on any
difference or on a capacity overflow. Use it for small N only.

Workload D removes photons through Geant4's Livermore photoelectric, Compton,
Rayleigh and conversion models on the `G4LEDATA` tables (EMLOW 8.8, EPICS2014
lineage). PyRITE's escape weight is the EPDL2025 narrow-beam total. The two
libraries differ, and the audit does not separately identify the
electron-field pair term in Geant4's conversion model. Channel-level
differences are reported, not reconciled. Geant4 also replaces the requested
atomic weight with its natural-isotope value (W: 183.8416 vs 183.84). The
adapter holds the contract's atom number density, so the effective mass density
moves by the same relative amount. Both values are recorded under
`material_deviation`.

Shards are independent processes with their own seed and global primary range
(`--first-primary`, `--shard-index`). `geant4_spectral.py merge` adds shard
tallies without raw concatenation. It refuses gaps, overlaps, duplicate shard
indices, reused seeds, request-digest drift, shards from different `g4bench`
binaries, sources or Geant4 data, tally checksum mismatch and identity checksums that disagree with the declared range. Geant4 event counts
are signed 32-bit: each shard has at most 2³¹ − 1 primaries, and global IDs
stay below 2⁵².

The audit reads back the material, slab half-lengths, EM flags, the electron
and photon processes and their models with energy limits, production
thresholds, step and grid parameters, `G4LEDATA`, the build (Geant4 version,
`G4MULTITHREADED`, `NDEBUG`, optimization), the worker count and each worker's
CPU and affinity size. It refuses any build other than an optimized
Release+MT build. Timings are separate intervals: `init`, `warmup_run`,
`transport` (measured `BeamOn` with per-primary reduction), `reduce` (worker
merge in memory) and `output` (serialization). `warm_request` is transport
plus reduce, reported only when `--warmup` is positive. `cold_serialized_request` is init + transport + reduce + output,
and it is reported only when `--warmup 0`. Peak RSS, the per-worker
reservation and tally bytes are recorded with them.

## Accuracy-only CPU references (#1041)

`accuracy-reference-plan-v1.json` derives the two missing Si cone populations
at epsilon = 2% from the frozen v3 plan, with disjoint seeds starting at
200001 and at most one million primaries per shard. The 8-thread CPU shards
may run on Hoffman2; their times cannot be compared with qlmc timings.
`accuracy-reference.sbatch` limits each shard to 4 GiB and 30 minutes; submit
at most four concurrently after validating the runtime on a compute node.
The runtime and Python environment must already be staged and verified.

```bash
pixi run python checks/geant4_performance/accuracy_reference.py plan \
    checks/geant4_performance/precision-plan-v3.json --output reference-plan.json
# LAST is len(plan["tasks"]) - 1. RUNTIME is an absolute shared-filesystem path.
sbatch --array=0-LAST%4 checks/geant4_performance/accuracy-reference.sbatch \
    reference-plan.json "$RUNTIME" evidence/accuracy-reference/shards
pixi run python checks/geant4_performance/accuracy_reference.py summarize \
    reference-plan.json evidence/accuracy-reference/shards --output reference-summary.json
```

The reducer requires every planned shard, disjoint planned seeds, consistent
binary identity, retained raw-score SHA-256 checks and exact incident-primary
counts. Missing or mismatched shards fail rather than produce a partial
reference. These records carry `purpose="accuracy-only"`; the timing analyzer
rejects them as inputs to `T(epsilon)`. Achieved RSE is reported separately
from numerical convergence, which these reference runs do not establish.

`evidence-inventory-v1.json` inventories the unpublished local backup of the
pilot and v2/v3 evidence plus the original v3 source snapshot. The archives
were SHA-256 verified after transfer; the inventory does not satisfy the
issue's requirement for raw evidence in the repository or release assets.
No release publication is authorized.

## Geant4 numerical controls (#1041)

The adapter accepts invocation-local `--electron-cutoff-kev` (default 10),
`--bins-per-decade` (7), `--step-dr` (0.2), and `--step-final-um` (1000).
The two step controls vary independently. For `--elastic gs|wvi`,
`--msc-range-factor` overrides the nominal 0.08/0.04 respectively; it is
rejected for single scattering. Invalid or nonfinite controls fail before
output creation. Photon production/scoring thresholds stay fixed.

Rebuild `g4bench` before using this adapter. After transport, its
`G4BENCH_NUMERICS` line reads back the effective cutoff, table density and
MSC parameters from Geant4. The adapter checks these and the effective step
function against the request and stores them in `bounds.numerics`.
A missing audit (including an older executable) or a silently ignored
setting fails the run. Existing retained records are unchanged.

Refined settings are automatically marked `purpose="accuracy-only"` and
excluded from `T(epsilon)` analysis. Use `--accuracy-only` also for nominal
settings run as convergence references. These controls are prerequisites for
the convergence ladder, not evidence that any ladder or cross-engine accuracy gate passes.
The design manifest below retains source-table limitations; measured numerical
gates and an executable submission manifest remain separate work under #1041.

## Frozen numerical design (#1041)

`convergence-design-v1.json` freezes **7,074** expected comparisons across
60 scene/arm configurations: six scenes, PyRITE SS/mixed scattering on CPU
FP64 and CUDA FP64/mixed precision, Geant4 SS/WentzelVI/GS, and PenRed.
The six-scene W density is **19.3 g/cm3**, distinct from the 44-case matrix.
PenRed retains its straggling-on identity and needs a separately frozen
matched family before any cross-engine equivalence comparison.

This is a numerical **design**, with `submission_ready=false`,
`numerical_gate="unmeasured"` and `headline=false`. `available` means an
adapter override exists, not that its numerical effect is qualified. Runtime
identities, effective-parameter audits, staged generated tables, same-track
replay, per-shard seed maps, resource forecasts and confirmation populations
remain explicit blockers. No scheduler submission or transport is performed.

Common positive scales come from the original v3 planning pool (seeds
101–103): PyRITE discrete transport means and continuous cone means, shared
by all arms. Headline membership is the union of the v3 plan's members across
arms; rare cones remain required and existing diagnostic exclusions remain.
The compiler verifies all four original v2 archives against the retained
inventory, then hashes every v3 input JSON and raw-score NPZ. These hashes
identify the unpublished backup; they do not satisfy durable raw publication.
No accuracy-reference or confirmation means enter scale selection.

At epsilon=2%, each absolute numerical budget is `S*0.02/3`. Four families
receive one quarter each, split equally among their active primitive controls.
Unsupported native meshes remain in the allocation and Bonferroni count;
inapplicable detector controls on transport consume no allowance and none is
reassigned. The three contrasts per primitive and the all-fine corner are
explicit. The point-cone approximation has one direct comparison against
the integrated L3 scorer, since it has no intermediate refinement levels.
All intervals use the frozen `0.05/7074` row alpha, subject to the issue's
count, VOV, tail, SHIFT and pairing eligibility rules. No interval evaluator
or measured verdict is supplied by this compiler.

```bash
# Read-only reproducibility check; no archives, tables, GPU or histories needed.
pixi run python checks/geant4_performance/convergence_manifest.py --check
# Reconstruct from the original backup into a new file; compare before adoption.
pixi run python checks/geant4_performance/convergence_manifest.py \
    --archives /path/to/verified/archives --output scratch/reconstructed-design.json
```

An existing different output is never overwritten. `--check` compares the
entire design with its compiler and pinned inputs, including the expected-row
list; it does not re-read the original archives. Changes require an explicit
version/amendment before confirmation, preserving failed and missing cells.
The compiler's `confirmation_count` helper implements the 1.25 variance margin,
half-allowance CI-width target, three equal repeats and 20k-per-repeat minimum.
It rejects zero/nonfinite variance; counts still require eligible pilot
evidence and forecasts under the frozen CPU/GPU ceilings.

### Owner amendment v1.1

`amend_convergence_design.py` derives `convergence-design-v1.1.json` from the
committed v1 file (checked to reproduce, cited by SHA-256); it never edits v1,
whose freeze hashes its own compiler. The owner decided on 2026-11-24, before
any confirmation run:

- epsilon 2% → **5%**; every allowance is recomputed as `S*0.05/3/4/k` with
  the same family split, so allowances grow 2.5× and counts fall 6.25×;
- `elsepa_energy_density` becomes `unsupported`: whether the production
  ELSEPA energy grid is converged is a physics-data question, split to #1426
  with the nine generated refinements. Its rows keep their multiplicity and
  family share, like every unsupported control, and are never reported as a
  pass;
- audited common-random-number pairing is admitted (next section);
- **exact-agreement rule** (`EXACT_AGREEMENT`): for an audited `crn-paired`
  transport contrast with allowance `b`, a primary is discordant when
  `|D| > b/2`. With zero discordances among `N` primaries,
  `|E D| <= b/2 + R*p_U`, where `p_U = 1 - (row_alpha/2)**(1/N)` is the exact
  zero-event binomial bound. `R` is the frozen per-primary score support: 1
  for fates, the beam energy for transmitted energy. The row passes when that
  bound is at most `b`. A single discordance makes the rule not-applicable.
  Cone rows have no frozen bound and are excluded;
- **parity rows** (`PARITY`, owner 2026-11-25): each carried arm
  (CPU-fp64 and CUDA-mixed, SS and mixed scattering) gets one nominal row per
  scene headline member against its CUDA-fp64 reference. Each row has
  allowance `S*eps/3/4`. A carried arm inherits the reference ladder only if
  its parity row passes and the reference's summed nominal:L3 bounds plus the
  parity bound stay within `B`;
- the confirmation GPU-hour ceiling is extended to the recorded value, and
  the 256 CPU core-hour ceiling covers CPU-only jobs
  (`cpu_ceiling_scope: cpu-only-jobs`). GPU jobs count against the GPU-hour
  ceiling only; their CPU allocation is reported separately.

Existing row IDs and allowances are unchanged. The 108 parity rows are
appended (IDs `comparison-07074` onward), so the multiplicity grows from
7,074 to 7,182 and the row alpha becomes `0.05/7182`.

```bash
pixi run python checks/geant4_performance/amend_convergence_design.py --check
```

## PyRITE numerical and table controls (#1041)

`pyrite_bench.py` accepts invocation-local `--electron-cutoff-kev`,
`--radiative-cutoff-ev`, `--elsepa-level 0|1|2|3`, repeatable
`--elsepa-table FILE.npz`, `--sbethe-table FILE.npz`, and
`--radiative-moments table|exact`. Defaults retain the frozen scene settings.
Photon scoring bands remain at their existing thresholds; the radiative
separator changes transport's soft/hard split. Numerical changes and explicit
table selections are accuracy-only and excluded from the nominal timing plan.
Use `--accuracy-only` also for nominal convergence references.

ELSEPA L1/L2/L3 insert one/two/three rounds of log-energy midpoints,
preserving all original nodes and endpoints. Each level requires fresh
generator evaluations, using the same source, target and physics options.
`pyrite.perf._benchmark_tables.nested_energy_grid` defines the exact requested
nodes. Generate those nodes with the existing `xsgen.elsepa.generate`
functions in an isolated table store before running the benchmark; transport
never launches a generator. Both free-atom and muffin-tin tables are required
where the nominal material uses both. The existing joining rule is preserved.
The native angular mesh stays fixed and remains unresolved.

The default lookup requires the exact refined keys; a missing refinement
fails rather than substituting nominal data. Explicit NPZ paths require
adjacent JSON manifests and override lookup only for this invocation. Every
explicit key must be used. The loader verifies request/manifest/payload hashes,
source/model/target identity and grid agreement. Preserve generator inputs and
raw outputs separately: these identity checks cannot prove that independently
evaluated generator data were used.

The current SBETHE generator has no independent grid-density control.
`--sbethe-table` admits a pinned regeneration of the same scientific request
on the same native grids; it rejects changed grids. Interpolating native
SBETHE or BremsLib knots onto denser arrays is not convergence evidence.
The BremsLib source mesh and ELSEPA angular mesh remain unresolved in the audit.
`--moment-level 0|1|2|3` selects the derived radiative-moment tolerance ladder:
rtol = 2e-4 divided by 1/2/4/8, with each nominal absolute tolerance
(1e-10, 1e-14, 1e-10) divided by the same factor. The node cap (32768) and
held-out probe count (8191) stay fixed. Explicit L0 is also accuracy-only;
omitting the flag preserves the nominal timing path. The private transport
override reaches the existing preparation routine and is part of its cache key.
A cap/refinement failure raises; it never substitutes nominal moments.

Diagnostic transport results record a separate model label, effective policy,
actual per-layer energy nodes and packed-buffer SHA-256. Benchmark cold/warm
work records retain distinct table identities across their blocks. The source
BremsLib data and exact photon sampler remain unchanged. `--tables-only`
records the requested policy but does not build moment tables. `exact` selects
the existing quadrature oracle and cannot be combined with `--moment-level`.
These controls enable a convergence study; they do not certify an error bound,
backend parity or a numerical gate. The explicit manifest and measurements
remain required.

`--cone-energy-order 4|8|16|32` independently sets the energy quadrature
(`2*q_E` Gauss nodes per existing edge-split panel) for continuous fixed/point
scoring. Hold it at 32 while varying `--cone-order` for angular tests; hold
`--cone-order 32` while varying energy order for energy tests. Point versus
integrated comparisons must use the same energy order and the same saved
histories. Omitting the new option preserves the coupled angular/energy rule.
Every explicit value, including 8, is accuracy-only; the record retains it in
`cone_scoring.energy_order`. Discrete, adaptive and table-only uses are rejected
before table loading or CUDA access. The v1 design predates this override;
its energy-control row remains unresolved until same-track replay evidence
exists. This option alone does not implement saved-track capture/replay or
qualify the point approximation.

## Confirmation resource forecasts (#1041)

`prepare_convergence_resources.py` converts pilot summaries into conservative
confirmation forecasts. This is a planning reference, not a submission or
numerical gate. It never runs histories, allocates seeds, submits jobs, or
changes the frozen design. Every expected row and the original multiplicity
remain present, including unsupported, unresolved and missing rows.

```bash
pixi run python checks/geant4_performance/prepare_convergence_resources.py \
    --pilots path/to/pilot-summary.json --output scratch/confirmation-resources.json
```

The pilot-summary JSON uses schema
`pyrite.geant4-performance.convergence-pilot-summary.v1` and fields:

| Field | Meaning |
| --- | --- |
| `design_sha256` | Exact SHA-256 of the frozen design JSON |
| `phase`, `seeds` | `"pilot"`, nonempty unique subset of `[301,302,303]` |
| `evidence_files_sha256` | Relative file paths beside the summary mapped to SHA-256; each is verified |
| `rows` | Summaries keyed by an expected comparison's `id`; omitted rows remain missing |

Each row supplies `id`, `sampling`, `variance`, `evidence_files` and `arms`.
`variance` is per incident primary: `Var(D)` for `sampling="paired"`,
`Var(Y_right-Y_left)` over primaries aligned by seed and global index for
`sampling="crn-paired"`, or the **sum** `Var(Y_left)+Var(Y_right)` for
`sampling="independent"`. Paired scoring uses one costed replay population;
common-random-number pairs and independent transport use two costed arms,
each with the full calculated confirmation count. `crn-paired` rows are refused
unless the summary cites a pairing audit (`pairing_audit_sha256`); the label
alone does not establish pairing.
`evidence_files` is a nonempty subset of the top-level hashed paths. Hashes
verify retention integrity; the planner does not parse raw scores to certify
summary statistics, seed provenance, diagnostics or scientific identity.

Each arm supplies positive `histories`, `elapsed_seconds`, `cpus`,
`peak_memory_bytes`, and `memory_margin_factor` (at least one), plus nonnegative
`overhead_seconds`, `gpus` (zero or one) and `peak_vram_bytes`. GPU arms require
positive peak VRAM; CPU arms require zero VRAM. Explicit `hardware_identity`
and `runtime_identity` strings identify the pilot environment. Memory requests
round the observed peaks times the declared margin up to bytes.

Counts use the frozen row alpha and allowance: `ceil(1.25*4*z²*variance/b²)`,
rounded up to three equal repeats with at least 20,000 histories each.
Zero variance remains unresolved. Each repeat is split into balanced shards
under the 30-minute ceiling using pilot `elapsed_seconds/histories`; measured
overhead is **additionally** charged to every shard. This deliberately avoids
subtracting unverified setup costs from the pilot rate. CPU core-hours include
CPU allocation during GPU work. The planner charges every contrast separately;
shared-run scheduling and cost deduplication need a separate audited plan.

The aggregate is compared with the frozen 256 CPU core-hour and 8 GPU-hour
confirmation ceilings. An incomplete forecast cannot report `within-ceilings`;
known cost above a ceiling reports `over-budget` even if other rows are missing.
Pilot spend is separate. Input/source hashes and per-row evidence references
are retained; an existing output is never replaced. No measured forecast is
committed by this implementation. Actual audited pilots, collision-checked
seed/substream maps, runtime/table identities and memory qualification remain
required; `submission_ready=false`, `numerical_gate="unmeasured"` and
`headline=false` are unconditional.

### Pilot summaries from bench records

`summarize_convergence_pilot.py RECORD.json... --root DIR --cpus N --hardware H
--runtime R --output DIR/summary.json` builds the planner input above from
PyRITE CUDA bench records, plus CPU per-electron records (`--transport-core
per-electron`, costed with `--cpu-arm-cpus` and `--cpu-arm-hardware`), on pilot seeds 301–303. Scene, arm, workload and
the level of every design control are derived from each record's effective
settings, not file names; a record refining two primitives, an off-ladder
value or another seed fails. Raw NPZ hashes are verified before pooling.
Without `--pairing-audit`, different levels are independent populations, so
`variance` is the sum of both arms' per-primary variances. With an audit that
verifies both arms' (config, setting, observable) cells and matching seeds and
histories, the row is `crn-paired` and also keeps `independent_variance`. Only `available` per-control contrasts
(`nominal:L3`, `L1:L2`, `L2:L3`) and parity rows (nominal carried arm minus
nominal reference) with both arms present become rows. Under v1.1, paired
rows also record their discordant-primary count and largest `|D|`;
unavailable controls and all-fine corners stay missing. Rate is summed warm
request time over pooled histories; per-shard overhead is the largest
`process_total - warm_request`. Peak VRAM comes from the bench's sampled
`cudaMemGetInfo` telemetry, a device-wide upper bound including the CUDA
context. Summaries are planning evidence, never convergence verdicts.

### Primary pairing audit

`audit_primary_pairing.py RECORD.json... --root DIR --output DIR/audit.json`
checks, from bench records only, that a PyRITE CUDA or CPU configuration's
per-primary score depends on `(seed, global primary index, configuration)`
alone. That is the design's precondition for paired variances (a common seed
is not enough):

- **Replay invariance:** the same configuration, seed and histories rerun
  with a different `--block`, `--rows-per-round` and `--seg-capacity` must
  give bitwise-identical arrays for every design transport observable.
- **Alignment:** one finite score per primary in index order, and exactly
  one terminal fate per primary, so zero scores are retained.
- **Seed separation:** nominal scores for different pilot seeds must not be
  identical, and `|r|·sqrt(N)` must stay under a Bonferroni normal bound.

A cell is `verified` only when its replay is bitwise equal and its
configuration's seed separation passes. The structural basis is the counter
addressing in `docs/computation/random-streams.md`. Confirmation shards must
still give both arms the same seed and global primary offsets; the per-shard
map is audited separately.

## Whole-primary scorer capture/replay (#1041)

`pyrite_bench.py --estimator continuous --capture-tracks NEW_DIRECTORY`
retains the warm request's source-cone track fields in whole-primary shards.
The option always makes the sample accuracy-only. Cold/warmup and audit
requests are not captured. Capture requires the existing PXR/CBS audit; it
preserves explicit global incident-primary IDs, including primaries without
rows, local row IDs, original numeric dtypes, representative energies,
geometry and coupled-radiative metadata. Source Python, harness and table
identities are retained. Channeling-weighted/callback-based tracks are refused.

The total NPZ payload ceiling defaults to 512 MiB (`--capture-max-bytes`).
Reduce `--score-rows` and the declared population for bounded capture work;
exceeding the total ceiling fails without truncating histories. Existing
directories are refused. A partial/failed request leaves no `capture.json`
completion marker and cannot be replayed. Capture I/O is diagnostic overhead;
its wall time must never enter nominal `T(epsilon)` analysis.

```bash
# Retention audit only: no scorer/table imports, GPU or histories.
pixi run python checks/geant4_performance/replay_cone.py path/to/capture \
    --audit-only --output scratch/capture-audit.json
# Explicit scorer computation on existing tracks; schedule remotely when heavy.
PYRITE_MC_BACKEND=numpy pixi run python checks/geant4_performance/replay_cone.py \
    path/to/capture --output scratch/cone-replay.json
```

Replay validates the complete shard inventory, payload hashes, incident IDs,
array shapes and byte ceilings before scoring. Actual replay also requires
matching package/harness sources and matching BremsLib tables; the production
scorer checks the coupled partition. Output uses a distinct accuracy-only
schema with the capture digest, replay backend/precision, raw-score hash,
per-primary scores and signed differences for all three angular and energy
contrasts, both point candidates (energy orders 8/32), and the detector corner.
All angular tests hold energy order at 32; energy tests hold angular order
at 32. The detector corner is not the full transport all-L3 interaction check.
Zero-score incident primaries remain in every population. All-zero differences
remain statistically unresolved; no numerical verdict/interval gate is
computed. Same-byte deterministic scorer pairing does not establish transport
common-random-number pairing or CPU/GPU parity. No capture or real replay
measurement is supplied by the implementation tests.

### Forward source and escape replay (#1664)

On a CUDA compute node, capture the coupled transport rows for an accuracy
study. Capture-only mode records the audited tracks under a separate sample
schema and skips cone scoring.

```bash
pixi run --locked python checks/geant4_performance/pyrite_bench.py si-300keV-100um \
    --histories 16 --seed 301 --capture-only \
    --capture-tracks scratch/forward-tracks --output scratch/forward-capture.json
```

In the matching checkout, replay a cone centered on the incident beam (+z).
Supply the bin edges in eV as a JSON array. This example uses three diagnostic
bins.

```bash
printf '%s\n' '[1000, 10000, 100000, 300000]' > scratch/forward-edges.json
PYRITE_MC_BACKEND=cpu pixi run --locked python checks/geant4_performance/replay_cone.py \
    scratch/forward-tracks --bin-edges scratch/forward-edges.json \
    --half-angle-deg 30 --angular-order 8 --energy-order 6 --photon-tile 128 \
    --output scratch/forward-replay.json
```

Refine one order at a time on the same capture. The angular order sets the
Gauss rule in detector polar cosine and twice as many azimuths. The energy
order sets the Gauss nodes per panel, with cuts at EPDL2025 edges and the
incident endpoint. Set `--score-floor-ev` to raise the scoring floor while
retaining the common bin edges and zero scores below the floor.
The FP64 scorer refuses physics fallbacks. It writes paired
count and energy sums (eV) per primary and bin, with source (C) and ray-dependent
uncollided escape (D) evaluated on the same nodes. The JSON contains binwise
and aggregate primary moments. The accuracy-only output remains outside
warm-request timing and cross-engine precision gates.

Use `--source-angular-frame electron-relative` to integrate C in the
electron's frame. This applies the analytic accepted azimuth at each electron
polar angle and splits the integral at cone tangencies and BremsLib angular
knots. The angular order then sets Gauss nodes per C angular panel. D retains
its detector-frame ray quadrature unless an escape frame is selected. The two
arms share the same energy rule.

Detector-frame rays under-resolve the forward bremsstrahlung lobe at high
electron energy. In job 17310, the 10 MeV Si D total changed by 1.5% between
angular orders 8 and 16. `--escape-angular-frame electron-relative` integrates D
on the same exact DDCS rings as C. It interpolates the arc-mean survival
through `--survival-order` nodes per ring region, defaulting to the angular
order. The nodes use the cosine coordinate on cut rings to regularize their
tangency edges. With zero attenuation the result equals C. Exit-face switches
put kinks in survival, so the interpolant converges algebraically: on the
synthetic W face test, order 16 agrees with 32-order lab rays within 6e-4.
This route needs no escape angle tile. On FP64 CUDA, the host prepares the
angular basis, exit paths and attenuation coefficients. Scoring retains the
BremsLib tables, row contractions and ordered primary reduction on device,
with one score readback per capture shard. Electron-relative C also
contracts and reduces on the selected FP64 backend.

Each scoring row's cross section drops to zero at its kinematic endpoint
k = T, inside one output bin. Shared Gauss nodes integrate that jump with an
error that does not fall with energy order. In the thin-Si 300 keV pilot,
the final bin holds 68 separate row endpoints, and the unsplit order-8 and
(16,16) results bracket the endpoint-split value by +0.95% and -1.94%.
The default `--photon-endpoint row-clipped` integrates each row's endpoint bin over
`[low, T]` on that bin's own panels clipped at T and keeps every other bin on
the shared nodes. Output bins and indices are unchanged. It applies to the
electron-relative C and D routes; D evaluates attenuation at each row's
clipped nodes. On the synthetic W fixture the row-clipped energy order 4 is
within 3e-5 of order 24, while the shared rule still differs by more than 1%
at order 12. In job 17440, on matched thin-Si 300 keV tracks, row-clipped
energy order 8 was within 3.2e-5 of order 16 per primary and bin. The shared
rule still differed by 1.9% per primary and bin at order 16, and the
row-clipped warm C+D replay was 5.3% slower. Row-clipped is the default
whenever every requested stage uses the electron-relative frame. Lab routes
keep the shared rule and refuse `row-clipped`. Pass `--photon-endpoint shared`
to reproduce earlier records. Replay JSON files written before this option
mean `shared` when reused as a forward rule.

Use `--escape-angle-tile 8` to batch D across up to eight rays per packet.
On CPU this runs a portable comparison route. On CUDA, run with
`PYRITE_MC_BACKEND=cuda PYRITE_FP64=1` and select both the electron-relative
source and the escape angle tile. The fused band kernel scores the prepared
ray pieces and the ordered primary reduction holds count and energy sums on
device until the end of each capture shard. The geometry and EPDL lookups run
on the host. CUDA out-of-memory errors identify the effective ray, photon
and row tile sizes. CUDA timing and parity qualification are separate from
this accuracy study.

Add `--warm-repeats 3` to time replay after one warmup, with separate capture
read and scoring times. Set `--workload C` or `--workload D` to time just that
arm and retain its count and energy arrays. Replay reuses the captured trajectories for every
repeat.

Compare a candidate and a refined replay for one arm using their JSON records
and adjacent score archives.

```bash
pixi run --locked python checks/geant4_performance/compare_cone_replay.py \
    scratch/forward-candidate.json scratch/forward-refined.json \
    --arm D --significant-fraction 0.001
```

The comparison verifies capture identity, primary IDs, score-archive digests,
bin edges, score floor and cone acceptance. It reports signed total and bin
bias for counts and energy, plus errors for primary-bin scores and primary
sample variance. Relative maxima use values above the chosen fraction of
each reference measure's peak. Absolute errors and zero mismatches include
every value.

To time fresh transport and forward scoring together, pass a replay JSON
with both batched routes to the CUDA harness. Use the same scene and choose
the pool policy explicitly for each timing arm.

```bash
PYRITE_MC_BACKEND=cuda PYRITE_FP64=1 pixi run --locked python \
    checks/geant4_performance/pyrite_bench.py si-300keV-100um \
    --histories 16 --seed 301 --transport-precision fp64 \
    --forward-rule scratch/forward-batched-replay.json --forward-pool persistent \
    --output scratch/forward-request.json
```

Use `--forward-pool clear` for the paired pool screen. Both arms use the
same configured pool cap. The forward sample records full warm request,
transport and scoring time plus per-primary bins, under its own schema.

For a matched scene, pass the resolved #1660 request JSON as
`--forward-request` and use its scene ID. The request supplies transport
geometry, composition, acquisition cone, score floor, bin edges and the
individual C or D workload. The replay rule supplies the quadrature and
batch sizes. Capture-only mode also accepts the resolved request and records
its identity with the tracks.

Electron-relative D replays accept `--escape-route packed` for larger CUDA
row tiles and fused arc survival. `--escape-route slab` adds a downstream-only
lab-cosine contraction when every row in a tile satisfies the side-clearance
and optical-depth bounds. Other tiles use the packed electron-relative
calculation. For a fresh forward request, put `escape_route` in the
`spectral_rule` object. The optional field is covered by the rule digest.
Archived rules without it use the legacy arithmetic and row tiling.
Compare per-primary count and energy arrays with the original rule before
using either route in a precision study. The slab derivation and admission
bounds are in the [validation record](../../docs/validation/radiation-physics/forward-cone-downstream-slab.md).

## ELSEPA regeneration preparation (#1041)

`elsepa-refinement-plan-v1.json` retains the exact nine L1/L2/L3 requests for
the six scenes' three native tables (free-atom and muffin-tin where used).
It pins the nominal payloads, request/source/target/physics identities, angular
node counts and freshly requested nested energy grids, with joined coverage
checked down to the ladder's 1.25 keV cutoff. It preserves W=19.3 g/cm3 in the
scene family. All requests remain `requires-independent-generation`; output
payload and raw-generator-evidence hashes are null. No generator was run.

```bash
pixi run python checks/geant4_performance/prepare_convergence_tables.py \
    --levels 1 2 3 --output scratch/new-elsepa-request-plan.json
```

The planner only reads installed native tables. It deduplicates requests,
preserves source/target/model options, and emits the same exact keys required
by benchmark table admission. It neither builds a generator nor writes to
catalog/table stores, and refuses existing output files. Generation must use
an isolated store and retain source/build/deck/raw-panel evidence separately.
Interpolating native knots into these requested grids cannot satisfy that
requirement. Native angular/inverse-CDF convergence remains unsupported.

For a CPU-only, read-only preflight before requesting a GPU:

```bash
pixi run python checks/geant4_performance/pyrite_bench.py si-300keV-100um \
    --histories 2 --seed 301 --tables-only --electron-cutoff-kev 1.25 \
    --output scratch/table-audit.json
```

The preflight checks actual joined elastic, stopping and staged radiative
coverage over the requested electron range before importing CUDA or launching
histories. Its distinct audit schema cannot enter timing analysis. Transport
records retain effective bounds, complete table/source hashes and grid nodes.
Neither preflight success nor a successful transport run passes a numerical gate.

## What is compared

Three arms share one transport problem; they differ only in how bremsstrahlung
photons are produced and scored.

| Arm | Transport | Photons ≥ 1 keV | Scored observable |
|---|---|---|---|
| **Geant4 discrete** | DPWA single scattering, eIoni, eBremSB | sampled discrete eBremSB secondaries | counted per primary at creation, then killed |
| **PyRITE discrete** | ELSEPA single scattering, SBETHE, coupled BremsLib soft/hard | sampled discrete hard events (energy and direction) | counted per primary at creation, then dropped |
| **PyRITE continuous** | identical to PyRITE discrete (the hard events still debit energy) | not counted | production weighted per-segment estimator: expected photons from the BremsLib DDCS by track length along every segment (`mc_coupled_brem_spectrum`) |

In every arm, radiative loss below 1 keV is a continuous energy loss.

Two observables:

1. **4π yields** (photons ≥ 10 keV per primary in bands, emitted energy):
   discrete arms only. Transport plus discrete brem in both programs.
2. **Detector-cone yield**: ≥ 10 keV photons emitted at creation into a cone
   centred 90° from the beam (x-z plane), 10° half-angle, unit transmission
   (`scenes.json` `cone`). All three arms. Comparing Geant4 discrete with
   PyRITE continuous is the "transport + discrete brem in Geant4 versus
   transport + continuous per-segment brem in PyRITE" comparison. Its fair
   metric is the figure of merit, because the estimators have different
   variance for the same mean.

The continuous arm integrates the cone with one of three paths of existing
code, chosen by measured speed (`--cone-mode`):

- `adaptive`: angular/energy Gauss rule refined until per-primary sums and
  sums of squares change by `rtol` (1e-3);
- `fixed`: one evaluation at the order the adaptive rule converged at;
- `point`: the cone axis only, times the cone solid angle (the production
  point-detector convention). Its bias against `adaptive` on identical
  trajectories is measured and reported.

No PXR/CBS, characteristic, coherent, line or detector-response computation
runs in any arm, and no photon or secondary electron is transported. Each
PyRITE process runs one extra untimed request under a call profiler and fails
if any `pyrite.montecarlo.spectrum.cxr` or `.lines` computation executes. The
only exceptions are three segment-geometry helpers the brem estimator imports
(`_clip_segments_to_cutoff`, `_observation_direction`,
`_validate_groove_escape_direction`).

## Matched bounds

| Bound | PyRITE | Geant4 |
|---|---|---|
| Electron tracking cutoff | `E_cut_keV=10` | `lowestElectronEnergy 10 keV` |
| Elastic scattering | ELSEPA single scattering, all angles | `G4eDPWACoulombScatteringModel`, single scattering, μ ∈ [0, 1] |
| Atomic-electron angular deflection | Kawrakow | DPWA scattering-power correction (elastic σ × scp(1+1/Z)) |
| Collision loss | SBETHE continuous, no straggling | `eIoni`, fluctuations off |
| Delta rays | none | none: electron cut 1 m (≈1 GeV threshold) |
| Photon threshold | 1 keV hard cutoff | γ cut exactly 1 keV (cut-table lower edge 1 keV) |
| Other processes | none | removed: ePairProd, PIXE, Auger, fluorescence, γ/e⁺ physics |
| Step control | `max_dE_frac=0.05` | default step function (0.2, 1 mm) |
| Geometry | 10 × 10 mm slab in vacuum, normal incidence | same |
| Termination | first slab exit or cutoff | same, primary killed on exit |

`geant4_bench.py` refuses a run whose dumped electron process list, γ/e⁻
thresholds, lowest energy or fluctuation flag differ. Process-resolved step
counts (Geant4) and row kinds (PyRITE) are recorded to show which limits bind.

Residual model differences remain and are reported, not hidden: SBETHE versus
Geant4 Bethe–Bloch stopping, BremsLib versus Seltzer–Berger DCS and angular
generator, the two atomic-electron deflection treatments, and different
step-integration schemes. `analyze.py` reports the agreement of each observable.

## Timing contract

- **Warm request**: PyRITE, a complete measured request after a same-size
  warmup request, CUDA-synchronized, including per-block score reduction.
  Geant4, the measured `BeamOn` after initialization and a warmup run.
- **Cold**: PyRITE imports/tables plus the first request; Geant4
  initialization, warmup run and measured run.
- **Time to precision (headline)**: #510 `T(ε)`, the warm request time of a
  held-out run at the history count the arm needs for every headline observable
  of a set to reach RSE ε. See "Time to precision" below.
- **Figure of merit (diagnostic)**: 1 / (RSE² · T_warm) for the ≥ 10 keV 4π
  yield (discrete arms) and the ≥ 10 keV cone yield (all arms), from
  equal-history samples. It predicts the `T(ε)` ratio only in the
  1/√N regime with fixed costs negligible, so it is not reported as a speed ratio.
- PyRITE warm/cold times include block score reduction and, in the continuous
  arm, the estimator. `work.*.scoring_s` separates scoring from transport.

PyRITE runs the production `auto` (bounded continuation) schedule, which never
replays a history. The full-history fallback is also replay-free: initial
segment capacity 16384 (above the longest observed track), no probe batch,
per-scene `max_steps` (block × max_steps ≤ 5×10⁸ host rows; well above the longest track), 4 GiB scratch. The arm fails if launched and retained rows
differ.

## Time to precision

`scenes.json` `precision` freezes the protocol: targets ε = 5% and 2% (1%
optional), held-out seeds 101–103, and three observable sets:

- `transport`: transmitted, backscattered and stopped fractions, and
  transmitted energy per primary;
- `source_4pi`: ≥ 10 keV photons per primary and the 10–50, 50–100 and
  ≥ 100 keV bands;
- `cone`: ≥ 10 keV photons per primary into the 90°/10° cone.

Every Geant4 configuration and PyRITE discrete run all three sets. PyRITE
continuous runs only `cone`: its transport is the discrete arm's, and it counts
no 4π photons. Fractions below 2%, transmitted energy when transmission is
below 2%, 4π bands below 10⁻³ photons per primary, and bands at or above the
beam energy are diagnostics. The cone yield is always headline: it is rare by
design, and its cost is the point of the comparison.

1. **Variance pilot** (any fixed-history evidence: `run.sbatch`,
   `pilot3.sbatch`, `pilot4.sbatch`). `precision_plan.py` estimates each
   observable's per-primary CV per engine arm (Geant4 thread counts pooled) and
   freezes `N(ε) = ⌈(CV/ε)²⌉` (at least 2000) per (scene, configuration, set,
   ε), the largest over the set's headline observables binding. Predicted warm
   time scales the pilot's warm seconds per primary. Items above `--max-run-s`
   are kept as `over-budget` and not run.
2. **Held-out runs** (`precision.sbatch`, whole node held). Each planned
   (scene, configuration, N) runs once per held-out seed in a rotated order.
   PyRITE warms up on one block (`--warmup-histories`) instead of a
   full-size request; Geant4 warms up on N/100 (at least 100).
3. **Verification** (`analyze.py --plan`). A run counts only if every headline
   observable of its set achieved RSE ≤ ε. Otherwise the item is
   `precision-unmet`; it is never extrapolated. `T(ε)` speed ratios against
   each Geant4 thread count (median and range over all seed pairs) are given
   only between met items. PyRITE rows also carry the transport/scoring
   split.

```bash
pixi run python checks/geant4_performance/precision_plan.py evidence/run/2835 \
    evidence/pilot3/2864 evidence/pilot4/JOB --output precision-plan.json
hold=$(sbatch --parsable checks/geant4_performance/hold.sbatch)
sbatch --dependency=after:$hold checks/geant4_performance/precision.sbatch $hold precision-plan.json
```

Since #1041 the Geant4 arms can run on the CPU host instead (`qlmc-queen`, the
same Ryzen 9 9950X3D as the GPU host). The `cpu` partition caps a node at 16
CPUs and jobs are not CPU-pinned, so one 16-CPU job owns that node and its
Geant4 runs see all 32 hardware threads without a hold. The PyRITE arms keep
the GPU host and its hold. `analyze.py --plan` then reads both evidence
directories:

```bash
ENGINES=geant4 sbatch -p cpu -w qlmc-queen --gres=none --mem=20G -c 16 \
    checks/geant4_performance/precision.sbatch none precision-plan.json 101
hold=$(sbatch --parsable checks/geant4_performance/hold.sbatch)
ENGINES=pyrite sbatch --dependency=after:$hold checks/geant4_performance/precision.sbatch \
    $hold precision-plan.json 101 102 103
```

#1041 v3 re-plans from held-out evidence with a variance margin, records the
trims in the plan, and adds 200 000-history continuous cone runs for the tail
slope. `analyze.py` then applies `scenes.json` `amendment_v3` (floor, skew,
tail and FOM rules; see the equal-precision protocol):

```bash
pixi run python checks/geant4_performance/precision_plan.py evidence/precision/{14460,14462,14463,14464} \
    --variance-margin 1.10 --max-run-s 1800 --drop-config geant4-16t --only-at geant4-1t=0.05 \
    --tail-histories 200000 --protocol-version 3 --output precision-plan-v3.json
```

## Spectral-grid sensitivity (#278)

The continuous arm's cone scoring does not use a photon grid. For each
≥10 keV band it splits the band at the slab's EPDL absorption edges, cuts
panels wider than 100 keV into equal pieces, and places `2 × --cone-order`
Gauss–Legendre nodes per panel. For W at 1 MeV this gives 15 panels and 240
nodes at order 8. Each band is one `mc_coupled_brem_spectrum` call with
per-electron band weights.

Two repeatable flags also score every transported block with the production
continuum, `mc_coupled_brem_spectrum`, toward the cone axis with unit
transmission and the runner's brem chunk policy:

- `--spectrum-step-ev STEP`: the uniform grid `STEP, 2·STEP, … < E0`. The
  production `E_grid_brem` step is 25 eV.
- `--spectrum-geometric-nodes N`: `refined_continuum_grid`, `N` log-spaced
  nodes from the medium's continuum floor to `E0`. The grid is refined at
  absorption edges and at the endpoint (`continuum-node-refinement`).

Each grid is timed separately and excluded from the request timings.
`work.<request>.grid_spectra.<label>` records the seconds, node count and
chunk. It also records the cone-band yields and the ≥10 keV centroid in the
point convention, piecewise-linear in energy, which check each grid against
the arm's quadrature and the 25 eV grid. The densities go to
`<output>.grid.npz`. `gridsens.sbatch` runs W 1 MeV.

## Historical #821 submission commands

From a synced lab checkout (`PYRITE_REMOTE_DIR=~/pyrite-821/repo pixi run pyrite remote sync`):

```bash
sbatch checks/geant4_performance/pilot.sbatch
hold=$(sbatch --parsable checks/geant4_performance/hold.sbatch)
sbatch --dependency=after:$hold checks/geant4_performance/run.sbatch $hold 100000 1 2 3
pixi run python checks/geant4_performance/analyze.py evidence/run/JOB --output summary.json
```

`hold.sbatch` takes the cpu partition's 16 CPUs on the GPU host while
`run.sbatch` takes the gpu partition's 8; partition caps leave the remaining 8
unallocatable, so the host runs nothing else during measurement. Geant4 runs at
1, 16 and 32 threads (16 cores, SMT 2).

### ELSEPA sampler identity (#1426)

The geometric quantile law carries `elsepa_sampling_model = geometric-quantile-v1`
in PyRITE case identity and resolved physics. Mixed elastic transport carries
`penelope-random-hinge.v4`. Table keys alone cannot distinguish these runs
from earlier #1041 results. Use the pinned PyRITE revision to identify the
sampler when comparing benchmark artifacts. The frozen v1.1 design keeps
`elsepa_energy_density` marked `unsupported`.

### Retained ELSEPA refinement generation (#1041)

`generate_convergence_table.py PLAN KEY --output NEW_DIRECTORY` evaluates one
exact free-atom or muffin-tin request from `elsepa-refinement-plan-v1.json`. Run remotely in a
bounded CPU allocation with the matching installed native tables and Fortran
toolchain. The runner validates the nested grid, native manifest/payload pins,
source digest and every deck model field before building a fresh binary. It
never selects a cached refined payload or modifies a catalog.

The new directory retains generator sources and atomic data, compiler command
and streams, executable, one fresh-process deck and raw output per energy, and
the NPZ/JSON table pair under `tables/`. `generation.json` records their hashes,
requested and actually printed panel energies, and completion only after all
panels parse and preserve the native angular mesh. Native Fortran energy
rounding and the existing parser tolerance remain explicit; no equation, deck
format or interpolation policy changes. A failure leaves incomplete evidence
without that completion record. Existing directories are never reused. The
default retained-file ceiling is 256 MiB, each generator process times out after
120 s, and the scheduler must bound aggregate runtime/memory. Compilation and
intermediate parser allocations are not hard-limited by the retained-file cap.

A muffin-tin request is rebuilt through the production elementary-solid path
(`elemental_solid_for_composition` and `muffin_tin_request`) from the one planned
scene composition that uses its baseline; the derived radius, density identity
and code pin must reproduce the frozen key. Si scenes join muffin-tin rows up to
1 MeV with free-atom rows above it, so admitting level N needs both the
free-atom and muffin-tin level-N tables. Fresh evaluations do not resolve the native angular/inverse-CDF limitation or qualify
numerical convergence. Admit the resulting explicit table pairs through
`pyrite_bench.py --elsepa-level N --elsepa-table FILE.npz` before transport.
Copy and checksum-verify the complete evidence directory into durable storage;
a generated remote directory alone does not meet raw-publication acceptance.

## Offline legacy startup pilots (#1661)

The first shard is Si at 300 keV. The remaining shards are W at 300 keV and
1 MeV. Each shard measures 256 PyRITE or 1,000 Geant4 primaries following a
64-primary warmup on a separate seed. All outputs carry the accuracy-only
marker. Smoke ceilings are ten minutes per shard, 4 GiB and one CPU thread on
CPU, or 8 GiB, two CPU threads and one full CUDA device on GPU. A ceiling
is an administrative bound. Measure startup and scheduler elapsed time before
estimating tuning costs.

### Stage outside the allocation

From a clean checkout, select the bundled catalog and run
`pyrite remote sync --pin`. Stage the matching locked `runtime-cpu` or
`runtime-nvidia` profile on a compute-visible filesystem. Use the
[offline remote target workflow](../../docs/reference/cluster-execution.md#offline-environments-for-ssh-remote-targets)
for packed targets. Retain the SHA-256 of the lock used to stage that runtime,
the pack or install receipt, and the wheel digest for packed targets. On the
login host enter the pinned deployment, apply the sync exports, and set
`PYRITE_PILOT_PYTHON` to the staged interpreter's absolute path,
`PYRITE_PILOT_ENV` to the profile, and `PYRITE_PILOT_LOCK_SHA256` to the
recorded lock digest. Preview checks the revision, runtime profile, interpreter
and lock digest. It also checks the staged inventory digest for Geant4.
Run preview and `sbatch` from this same shell. The compute job verifies the
deployment and uses this interpreter directly with no package install or build.
For `runtime-nvidia` the wrappers set `CONDA_PREFIX` to the interpreter's prefix,
where CuPy finds the staged CUDA headers. They refuse to start if
`targets/<arch>-linux/include/cuda_runtime.h` is missing. Do not replace the
wrappers with a bare interpreter call; QLMC job 22850 failed this way.

Stage Geant4 separately using the [11.4.2 source and package pins](../full_track_bremslib/GEANT4_BUILD.md).
Configure the existing `g4bench` CMake target with
`-DCMAKE_BUILD_TYPE=Release -DPYRITE_PINNED_PILOT=ON` and the staged
`Geant4_DIR`. Install the resulting `bin/g4bench`, its runtime library closure
under `lib/`, and the exact `data/EMLOW8.8` and `data/ENSDFSTATE3.0` trees.
Record `ldd` and resolve dependencies against that closure on the target.
Create `build.json` with the fields below, using SHA-256 of the actual inputs
and executable. Generate the manifest inside the staged runtime directory.

```json
{
  "version": "11.4.2",
  "build_type": "Release",
  "multithreaded": true,
  "source_sha256": "<g4bench.cc SHA-256>",
  "cmake_sha256": "<CMakeLists.txt SHA-256>",
  "binary_sha256": "<bin/g4bench SHA-256>"
}
```

```bash
# From the staged Geant4 runtime root. Include symlink targets in the inventory.
find -L ./bin ./lib ./data ./build.json -type f -print0 |
  sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum SHA256SUMS
```

### Review, submit and archive

```bash
# Run from the pinned deployment. SCRATCH is compute-visible and writable.
pilot=checks/geant4_performance/benchmark_pilot.py
"$PYRITE_PILOT_PYTHON" "$pilot" plan pyrite-cpu cpu "$CODE_SHA" "$SCRATCH" > "$SCRATCH/pilot-cpu.json"
"$PYRITE_PILOT_PYTHON" "$pilot" preview "$SCRATCH/pilot-cpu.json"
```

For a GPU preview use `pyrite-cuda` with exactly one of `a100-40`,
`a100-80` or `h200`. For Geant4 use `geant4 cpu`, supply
`--geant4-sha256sums` when freezing the plan and `--geant4 /absolute/runtime`
when previewing. Supply the confirmed site account, partition/QOS and node
constraints before the batch-script path in the printed `sbatch` command.
The pilot binds individual hardware threads and fails if the actual affinity size, visible GPU count,
model or HBM differs from the plan. Site constraints must select CPU-only
or the intended GPU class. Keep the original plan when retrying. Preview
defaults to shard 0. After shard 0 completes, run `verify PLAN --first` and
archive the evidence. Then `preview PLAN --all` lists the unfinished shard IDs.
Preview and execution check the first shard's receipt before allowing later
shards. Submit at most one active array per plan, with a concurrency cap of one.
Use `verify PLAN` for the full legacy set.

Retain queue and allocation records, stdout/stderr and the post-run
`sacct -P -j JOBID --format=JobID,State,ExitCode,ElapsedRaw,AllocNodes,AllocCPUS,AllocTRES,MaxRSS`
output. Use each top-level array element's elapsed seconds and allocation
to derive allocated node-hours, allocated CPU-slot-hours and allocated
GPU-hours separately. Keep application elapsed time, scheduler elapsed time
and site-reported charged usage separate. CPU-slot-hours count scheduler
CPUs, which can represent hardware threads. For Perlmutter, record the CPU
or GPU charge against the corresponding Iris pool. Verify copied artifacts
with `verify PLAN --evidence /archive/path/to/pilot-shard-directory` before
scratch purge, adding `--first` for a single completed shard. Archive the
plan, runtime/build identity and scheduler records alongside the shard data.

Use the first smoke to choose calibration sizes. For CPU calibration,
record topology, hold the scene and work fixed, and compare one hardware
thread per core, SMT siblings, one socket versus cross-socket placement,
and Geant4 MT versus independent shards. For GPU calibration, record device
class, transfers and pool/device peaks as batch size increases. Cap
calibration jobs at 5–30 minutes and stop on unexpected binding, memory
pressure, missing data or an unverifiable receipt. Queue access, profiler
permission and measured memory/runtime determine which calibration jobs
are eligible. The new 100 keV/1 MeV/5 MeV requests depend on the accepted
spectral paths in #1660, #1662 and #1663.

## Perlmutter forward benchmark handoff (#1661, #1665, #1666)

Start with the [W 300 keV D/SS 2BS request](forward-spectral-w300-d-ss-2bs.json).
It fixes a 30° cone, 10 keV score floor, 256 master bins, and W thickness of
0.10 CSDA ranges. Run the first pair on this contract before expanding to
other anchors. Use the same request digest for both engines.

1. In [Iris](https://iris.nersc.gov/), verify the project's CPU and GPU
   balances, charging accounts, and expiration. Check scratch quota and
   identify the durable project archive. Perlmutter's GPU nodes have A100s
   with 40 or 80 GB HBM. Choose one class for the first comparison. The
   site bills in CPU and GPU node-hours. Record the site's charges separately
   from `sacct` elapsed, allocated CPUs/GPUs, and the measured request.
   See [NERSC's scheduler and charge policy](https://docs.nersc.gov/jobs/policy/)
   and [GPU constraints and binding](https://docs.nersc.gov/systems/perlmutter/running-jobs/).
2. Stage a clean `pyrite remote sync --pin` deployment and apply the printed
   exports. Follow [offline staging](#stage-outside-the-allocation) for
   `runtime-cpu`, `runtime-nvidia` and Geant4 11.4.2 Release+MT. Check
   the installed driver against the locked CUDA runtime. Run and verify the
   [first legacy shard](#review-submit-and-archive) for Geant4, PyRITE CPU
   and the selected GPU class. The Geant4 smoke must report
   `AngularGen2BS`. Use these receipts to choose application and Slurm
   limits. The workflow supports one-thread PyRITE CPU C/D requests through
   portable FP64 scoring as well as the one-device CUDA route.
3. Freeze populations on the login host using the staged CPU interpreter.
   The example below creates one bounded **warm workflow check** per engine.
   Use it to verify binding, runtime, checksums and archive layout. Use fresh
   disjoint populations for the independent variance and timing ladders.

```bash
# Run from the pinned deployment in Bash. Choose a fresh namespace and directory.
bench=checks/geant4_performance
request="$PWD/$bench/forward-spectral-w300-d-ss-2bs.json"
run_root=$(mktemp -d "${SCRATCH:?}/forward-w300.XXXXXX")
"$PYRITE_PILOT_PYTHON" - "$request" "$run_root" <<'PY'
import json
import sys
from pathlib import Path
from pyrite.perf._spectral_primary import admit_populations, freeze_population

request_path, root = map(Path, sys.argv[1:])
request = json.loads(request_path.read_text())
populations = []
for variant, engine, n in (
    ("geant4", "geant4", 1000),
    ("pyrite-cpu", "pyrite", 2),
    ("pyrite-cuda", "pyrite", 8),
):
    pop = freeze_population(
        scene=request["request_sha256"],
        arm=engine,
        role="profiling",
        namespace=f"perlmutter/w300/workflow/{root.name}/{variant}",
        edges_keV=request["fine_edges_keV"],
        exact=["escape_yield", "escape_energy"],
        fine=["escape_count", "escape_energy_keV"],
        projections={
            "escape_yield": dict(fine="escape_count", bins=[0, 256]),
            "escape_energy": dict(fine="escape_energy_keV", bins=[0, 256]),
        },
        shards=[dict(id="check", batch="check", stream="check", start=0, count=n)],
    )
    populations.append(pop)
    (root / f"{variant}.json").write_text(json.dumps(pop, indent=2) + "\n")
admit_populations(*populations)
PY
```

The [W D pilot rule](forward-spectral-w300-d-pilot-rule.json) pins the
quadrature and tiles used in the #1665 saturation ladder. It is bound to
this request digest and records the source replay checksum.

The sender should verify both original QLMC inventories before copying
the six files in the [transfer manifest](forward-spectral-w300-held.sha256).
Preserve the `17768/` and `17793/` directories under a single `held/` directory.
The saved tracks carry the [original request](forward-spectral-w300-d-ss-v1.json).
The 2BS amendment changes the Geant4 angular setting and the contract and
request digests. All PyRITE request fields are unchanged. Use these tracks
only to check the PyRITE scorer. Keep the original digest intact and use
the 2BS request for every fresh workflow population.
The rule's `source_replay_sha256` identifies job
`17793`'s `candidate.json`. Its rule matches `17663-D.json`, and the two
score NPZs have identical SHA-256 digests. Use the `17768` replay JSON with
the `17768` tracks so the capture digests match. Verify the transferred
files against the reviewed manifest before replay. Use an absolute path
for `held`. On one allocated A100 with the staged CUDA interpreter and
pinned catalog, run:

```bash
manifest="$PWD/$bench/forward-spectral-w300-held.sha256"
(cd "${held:?set the staged held directory}" && sha256sum -c "$manifest") || exit 1
held_capture="$held/17768/17663-tracks"
archived_replay="$held/17768/17663-D.json"
rule="$PWD/$bench/forward-spectral-w300-d-pilot-rule.json"
jq '.spectral_rule.bin_edges_eV' "$rule" > "$run_root/w300-edges.json"
export PYRITE_MC_BACKEND=cuda PYRITE_FP64=1
# Unactivated interpreter: point CuPy at the staged CUDA headers.
export CONDA_PREFIX="$(dirname "$(dirname "$PYRITE_PILOT_PYTHON")")"
test -f "$CONDA_PREFIX/targets/$(uname -m)-linux/include/cuda_runtime.h" || exit 1
"$PYRITE_PILOT_PYTHON" "$bench/replay_cone.py" "$held_capture" \
    --held-track-reference "$archived_replay" --output "$run_root/w300-parity.json" \
    --bin-edges "$run_root/w300-edges.json" --workload D --half-angle-deg 30 \
    --source-angular-frame electron-relative --escape-angular-frame electron-relative \
    --angular-order 4 --survival-order 8 --energy-order 8 --photon-tile 32 \
    --photon-endpoint row-clipped --score-floor-ev 10000 --warm-repeats 2
```

This checks identical primary IDs and per-primary count and energy arrays
against the archived result at every replay. Exact scores preserve zero
support and variance on these tracks. A mismatch leaves parity open.
Archive the parity JSON, score NPZ, runtime and device receipts. Apply the
same check on the staged CPU profile if using archived scorer evidence for
the CPU arm. Switch to `PYRITE_MC_BACKEND=cpu` and use a distinct output
such as `w300-cpu-parity.json`. Keep CPU and GPU parity decisions separate.

After setting the account variables and staging paths, preview the commands
with `sbatch --test-only` in place of `sbatch`. The wrapper runs the deployment
preflight, uses the staged interpreter directly, and preserves each attempt
under its own output directory. The examples allocate one CPU task, use a
short debug QOS allocation, and request a single 40 GB A100 for the CUDA task.
Verify routing with the collaborator's account before executing.

```bash
scene=spectral-v1-tungsten-300kev-tr0.1-0deg
script="$bench/spectral-campaign.sbatch"
rule="$PWD/$bench/forward-spectral-w300-d-pilot-rule.json"
cpu=(--account="${cpu_account:?}" --constraint=cpu --qos=debug
     --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=4G --time=00:10:00)
gpu=(--account="${gpu_account:?}" '--constraint=gpu&hbm40g' --qos=debug
     --nodes=1 --ntasks=1 --cpus-per-task=2 --gpus-per-task=1 --mem=8G --time=00:10:00)

# In the shell with the staged runtime-cpu exports. The Geant4 digest
# is the reviewed SHA-256 of the staged Geant4 runtime's SHA256SUMS file.
export PYRITE_SPECTRAL_RUNTIME_RECEIPT="${cpu_receipt:?}"
export PYRITE_SPECTRAL_GEANT4="${g4_runtime:?}" PYRITE_SPECTRAL_GEANT4_SHA256="${g4_sha256:?}"
sbatch "${cpu[@]}" --output="$run_root/geant4-%j.log" "$script" \
    "$run_root/geant4-check" geant4 "$scene" --workload D --arm ss \
    --half-angle 30 --width 10 --floor 10 --warmup 64 --purpose profiling \
    --population "$run_root/geant4.json" --population-shard check
sbatch "${cpu[@]}" --output="$run_root/pyrite-cpu-%j.log" "$script" \
    "$run_root/pyrite-cpu-check" pyrite-cpu "$scene" \
    --forward-request "$request" --forward-rule "${rule:?}" --warmup-histories 1 \
    --purpose profiling --population "$run_root/pyrite-cpu.json" --population-shard check

# Switch PYRITE_PILOT_ENV and PYRITE_PILOT_PYTHON to the staged runtime-nvidia profile.
export PYRITE_SPECTRAL_RUNTIME_RECEIPT="${cuda_receipt:?}" PYRITE_SPECTRAL_GPU_CLASS=a100-40
sbatch "${gpu[@]}" --output="$run_root/pyrite-cuda-%j.log" "$script" \
    "$run_root/pyrite-cuda-check" pyrite-cuda "$scene" \
    --forward-request "$request" --forward-rule "${rule:?}" --warmup-histories 1 \
    --purpose profiling --population "$run_root/pyrite-cuda.json" --population-shard check
```

Inspect the actual CPU affinity and visible GPU/HBM against the allocation.
After all three jobs succeed, use the staged CPU interpreter to verify and
assemble the three workflow checks. For a retry, substitute its selected
attempt directory for the corresponding `-check` directory.

```bash
for variant in geant4 pyrite-cpu pyrite-cuda; do
    attempt="$run_root/$variant-check"
    (cd "$attempt" && sha256sum -c SHA256SUMS) || exit 1
    "$PYRITE_PILOT_PYTHON" "$bench/precision_plan.py" --assemble-spectral \
        "$run_root/$variant.json" "$attempt/run.json" \
        --output "$run_root/$variant-evidence.json" || exit 1
done
```

On a recoverable failure, use a new attempt directory with the original
population and shard ID. Use one verified attempt per shard in assembly.
Keep the exact request, rule, population JSON, completed job IDs, receipts,
application and Slurm logs, and `sacct` output in the archive. Record the
actual core/SMT layout and GPU class with the timing specification. Archive
failed attempts as well. The warm timing digest includes the CPU model and
bound threads per core, grouped by NUMA domain and socket. Equivalent
bindings can use different CPU IDs. For simultaneous shards, retain elapsed
group time and allocation use alongside the sum of the warm request intervals.

GPU runs of `pyrite_bench.py` sample the device the process uses (NVML by
PCI bus ID, or AMD SMI) every `--gpu-telemetry-interval` seconds (default
0.2; `0` disables) into `run.gpu.ndjson` beside `run.json`. The record's
`gpu_telemetry.windows.cold_request` and `.warm_request` hold the sample
count, min/mean/max utilization, power, clocks, temperature and device
memory, plus integrated energy in joules. Driver utilization is a coarse
busy fraction, not occupancy. When the warm request is scoring-bound, add a
warmed-window Nsight capture (`pyrite-dev performance capture`) on a
separate allocation. Keep it out of the timing populations.

Before planning confirmation, calibrate Geant4 MT versus independent shards
on the site's CPU cores, and PyRITE block, row tile and pool sizes on the
selected A100. Use separate plans for Geant4 versus PyRITE CPU and Geant4
versus PyRITE CUDA. Keep equal-core and tuned-throughput results explicit.
The warm interval includes transport, scoring and in-memory reduction.
Keep startup, serialization, queue time and charged use alongside it.
Size fixed-N, fixed-budget and equal-precision scenarios from independent
variance and saturated timing populations. The #1665 QLMC forecast
(job 21840) projects about 1.572 billion Geant4 and 5,213 PyRITE primaries
per repeat for W 300 keV D/SS. Three repeats project to 38.97 and 25.38 warm
hours respectively, before overhead, on the archived hardware and software.
The 256-bin spectrum target binds both arms. Keep the 40-hour warm planning
ceiling per arm and the uncapped total-primary policy. Confirm execution
capacity per shard separately. Perlmutter needs its own measured warm rates,
memory limits and charge forecast.

[PR #1874](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/pull/1874)
changed DDCS interpolation and survival in electron-relative CUDA D.
The W RTX 5080 replay passed exact parity in #1664 job 21903. Main
`e519cd3bb2d9` also contains CPU elastic selection and CUDA transport
arithmetic changes. Treat held-track parity as scorer evidence. Before
reusing PyRITE pilot variance, audit the fresh transport identity and
compare a predeclared pilot on the selected runtime, including variance
and zero support. Use fresh independent variance populations if transport
identity or parity fails. Re-measure the complete warm request, saturation,
capacity and memory on A100, including fresh transport. Keep the selected
A100, driver, lock and scorer rule fixed for confirmation. The initial
SS/SS pair uses unsplit scoring with CXR and transition radiation disabled.

Release confirmation after the owner reviews projected charged CPU and GPU
usage, concurrency and archive size, and freezes physical margins and
independent confirmation streams. For D, a speed ratio requires both
held-out precision and spectral equivalence. Report unsuccessful cells
with their disposition. Expand the scene set only after the first anchor
has a defensible outcome, including an unresolved or over-budget outcome
where applicable.

### EGSnrc CPU companion pilot (#1897)

The first W 300 keV D/SS workflow uses the PyRITE and Geant4 pair. The
EGSnrc companion uses the exact Si and W 100 keV A/B requests at 0.10 CSDA
range from the sealed 2BS reference campaign. Compare its NIST
cross-section arm with their matching records. Retain the original BH
pilot under its own runtime identity. At 30,000 primaries per setting,
the NIST tungsten count and photon energy totals were within 1.1 combined
standard errors of both baselines. Silicon B was sparse.

- After CPU account and offline-runtime preflight, stage EGSnrc v2026
  and the standalone scorer using the [pinned build](../equal_precision/README.md#egsnrc-arm)
  and [NIST workflow smoke](../equal_precision/README.md#nist-workflow-smoke).
  Inventory the source pin, compiler and options, scorer binary, runtime
  libraries, NIST data, catalog and lock. Run one bound CPU workflow smoke
  with 200 W primaries for A and 200 for B at ESTEPE 0.05. Verify the NIST
  flag, request digests, CPU binding, seed readback, zero CH steps, first
  exit or stop accounting, and checksummed readback. A 200-primary B
  smoke can have no accepted photons and still verify record admission.
- After smoke admission, prepare an owner-reviewable CPU manifest for
  Si/W × A/B × ESTEPE 0.05/0.025 with three fresh 10,000-primary
  batches per cell (24 native batches, 240,000 primaries). Start with
  one bound worker. Freeze the RANMAR seed pairs and audit for collisions
  across cells and previously used streams. Reserve warm-up and held-out
  namespaces separately. Use receipts and measured site capacity to set
  wall, memory, concurrency and archive limits and estimate charged CPU
  node-hours. Preserve completed shard identities on retry and verify
  the copied artifacts against the archive inventory before scratch expiry.
- Report terminal fractions and transmitted energy for A. For B publish
  count and energy spectra on the frozen bins, with primary and independent
  batch uncertainty, numerical sensitivity, and unresolved comparisons.
  Track silicon precision and tungsten transport attribution in #1666.
  The serial EGSnrc adapter measures cold process wall time. Time-to-precision
  requires a matched warm boundary, qualified numeric controls and spectra,
  and fresh held-out repeats. Workload D needs its own EGSnrc scoring and
  admission work after A/B. The EGSnrc CPU allocation is independent of the
  A100 allocation for the initial pair.

## Forward spectral inference (#1665)

The sampling unit is an incident primary. Each adapter accumulates its
correlated photons into one row of count bins and one row of actual
energy-weighted bins in keV, including zero rows for primaries with no
accepted photons. Bind the scene/tally contract digest and exact edges in
`pyrite.perf._spectral_primary.freeze_population`. Its shard rows declare
`id`, `batch`, `stream`, `start`, and `count`. Give each role its own RNG
namespace and map the frozen namespace/stream pair to the adapter's actual
RNG before scoring. Use arm IDs `geant4` and `pyrite` for cross-population
engine checks in the planner. The audit checks distinct Geant4 seed inputs
and disjoint PyRITE primary key ranges, including reservations for warm-up
and PyRITE audit histories. Frozen PyRITE warm-ups can use up to the measured
shard count. The Geant4 check covers adapter inputs to the RNG. Engine-level
event seed verification still requires Geant4 runtime evidence.

Declare a fine field for each spectrum used by the study. Exact fields
may be supplied directly or projected from a named fine field by a
predeclared half-open bin range. Declare `integrated_yield` over the full
yield spectrum and `integrated_energy_keV` over its energy spectrum for
energy targets. Declare both source and escape fields on the **same** row
to retain their cross-covariance. Declare coarse and cumulative ranges
before reduction for exact covariance among those quantities. Feed each
block of complete primaries to `reduce_block`; block JSON can be saved
and restored with no photon rows. Seal one record per shard with
`finish_shard` and call `comparison.spectral_comparison_record` with the
complete set. Missing shards, overlapping ranges, repeated substreams,
and digest mismatches fail admission.

The reducer stores central sums M2–M4, exact-field scatter, marginal
fine-bin variance, zero counts, and the top 201 scores per field. The
population retains independent batch mean vectors, even when each batch
was emitted by multiple shards. The fine diagonal supports marginal
errors and the covariance trace. Fine cross-bin projections use batch
means, with batch-level degrees of freedom. Exact projections use the
total number of primaries. Their covariance and the survival ratio's
source–escape covariance are calculated before bin or shard pooling.
VOV trend uses positive VOV at the frozen second-half batch endpoints.
SHIFT, FOM and the Hill density slope use the adaptive scalar definitions.
Hill is a diagnostic for a sampled Pareto-like tail. Large scores,
effective count and variance concentration are also reported.

Generate a plan and analyze the held-out JSON submissions with the
spectral mode of the existing scripts.

```bash
pixi run --locked python checks/geant4_performance/precision_plan.py \
  --assemble-spectral POPULATION.json RUN_0.json RUN_1.json --output EVIDENCE.json
pixi run --locked python checks/geant4_performance/precision_plan.py \
  --spectral SPEC.json PILOT_A.json PILOT_B.json --output PLAN.json
pixi run --locked python checks/geant4_performance/analyze.py \
  --spectral --plan PLAN.json HELD_OUT_A.json HELD_OUT_B.json --output REPORT.json
```

Pass the adapter run records with their sealed primary files alongside them.
Assembly requires a complete frozen population. For pilots it emits merged
evidence. For profiling it emits one `timing_repeats` entry. For confirmation
it emits an `analyze.py --spectral` submission. Warm assembly verifies the
adapter boundary and consistent runtime settings within the population,
sums shard times, and keeps the largest host and device memory observations.
It emits a `runtime_sha256` digest of the recorded adapter settings.
Profiling repeats with a digest must all share it, and the held-out
submission must match it for timed precision and equivalence admission.
Archived profiling sets with no digest still use timing-boundary admission.

- `core` declares `yield_field`, `energy_field` and `groups`. Groups
  partition the frozen edges by half-open bin-index ranges. This freezes
  any sparse-bin merging before the pilot. For each pilot and quantity,
  select the highest-mass groups until the coverage target is reached.
  Take the union across quantities and arms. The default is 95%.
- `options` declares `fixed_n`, `batches` (at least three), `repeats`,
  `alpha`, `confirmation_namespace`, and `limits` with `max_n`,
  `max_host_bytes`, `max_device_bytes` and total per-arm repeat `budget_s`.
  Use `max_n: null` to plan without a fixed total-primary ceiling.
  Optional `other_populations` registers frozen tuning, numerical,
  accuracy-reference, profiling and stress-test populations for the
  substream audit.
  Set `allow_multi_shard_batches` to `true` to split a confirmation batch
  into balanced shards with distinct streams. Each shard must be between
  the measured saturation count and admitted shard capacity. The batch
  count remains fixed, and the planner budgets the sum of shard intervals.
  Fixed-N planning requires an exact partition, fixed-budget planning
  takes the largest partition within the limits, and equal-precision
  planning may round up to a feasible partition within those limits.
  The default uses one shard per batch.
- `targets` in `options` can add `energy` and `energy_spectrum` or
  specify another design's thresholds. Baseline D uses 2% integrated-yield
  RSE, 2% spectrum uncertainty and 5% max core-bin RSE. Spectrum uncertainty
  is the square root of the covariance trace of the mean divided by the
  L2 norm of the mean. The planner sizes to the maximum across all
  targets. Pilot variance forecasts take the larger of the primary
  estimate and the batch-based upper variance bound. The latter uses
  a chi-square approximation for independent, approximately normal,
  equal-size batch means. Mean denominators use the pilot estimates.
  Sparse or heavy-tailed pilots can leave precision unresolved.
- `timings` maps arm IDs to `timing_repeats`, measured `saturation_n`,
  `memory_margin`, `hardware`, `runtime`, and `timing_boundary`.
  Supply each repeat's ID, status, frozen `profiling` population, count `n`, `elapsed_s`,
  `peak_memory_bytes` and `peak_device_bytes`. The timing boundary records
  synchronized start/stop and which phases are included or excluded.
  The adapters emit a common warm-request kind with engine-specific
  endpoints. Include that boundary in each profiling repeat. Geant4 measures
  from warm-up completion through worker tally
  merge. PyRITE starts after its warm-up and audit and stops after the last
  in-memory reduction and CUDA synchronization. Both include transport,
  scoring and reduction and exclude setup, warm-up and serialization.
  Sum individual warm-shard times within a repeat. The planner uses the
  slowest measured saturated seconds per primary and the largest observed
  memory footprint with its margin. Every profiling shard must reach the
  declared saturation count. Confirmation shards may be at most the smallest
  of the profiling repeats' largest shard counts. A successful submission
  carries `evidence`, `elapsed_s` and its adapter's `timing_boundary`.
  The report retains all planned repeats, including absent and failed runs.
  Profiles must use the pilot's exact score layout and bin edges. Each
  sized scenario gives the rounded primary and shard totals across repeats,
  total warm seconds, the break-even budget in seconds per primary and
  any exceeded limits. These are per-arm estimates before scheduler charges.
  The held-out `resources` summary sums admitted intervals and takes peak
  host and device bytes across repeats. A missing repeat or peak leaves
  the budget check incomplete. Any observed breach still reports
  `over-budget`. Check this disposition separately from achieved precision
  and physical equivalence. Failed attempts need separate site accounting.
  Set `saturation_n` to `null` for an exploratory timing ladder without an
  established saturation count. The plan keeps measured rates, memory and
  pilot precision forecasts. Timed scenarios and confirmation counts require
  qualified timing.
- Optional `comparisons` entries bind `left`, `right`, `scenario`, `alpha`
  and a list of tests to the frozen confirmation repeats. Every test has
  an ID and kind. Use `linear` with exact-field weights for yield, cumulative
  or energy contrasts, or `ratio` with exact numerator/denominator fields
  for survival. The physical `margin` is in absolute score units. Welch
  TOST uses an approximate Student interval, with delta-method variance
  for ratios and a weak-denominator check. `l1` and `tv` require a fine
  field and a physical per-primary support bound in each bin. Their
  simultaneous Hoeffding boxes bound the distance between true mean
  spectra, accounting for the positive bias of plug-in absolute
  residuals. TV uses unit-integral spectra and requires positive
  denominator bounds. Use `exact-zero` with an exact field only for a
  declared physical zero. An observed zero with positive physical
  support can leave stochastic precision unresolved.

### Reliable-precision replay (#1938)

Use `pyrite.perf._reliable_precision.freeze_reliable_precision` to bind one
arm's request, independent confirmation populations, observable targets, look
schedule and timing boundary before replay. The boundary includes final
scoring, reduction and a synchronized usable output write. Each observable
declares its population, independent unit, interval and variance estimators,
absolute target, and any relative target based on independent calibration.
The larger tolerance applies, giving an absolute floor near zero. Keep the
case's actual route, grid, reflection policy and scientific tables in the
request pins.

Supply the frozen contract and attempt records to
`analyze_reliable_precision`. Include each attempted run and its terminal
status. A success includes the output digest and elapsed time through the
write at the first passing look. Supply one-time setup and calibration costs
separately. The report includes the budgeted success fraction with an exact
binomial interval and completion quantiles over all attempts. A quantile
beyond the observed successes remains unresolved at the campaign budget.
When a frozen independent reference interval is available, the report
counts containment, misses and unresolved overlap at the selected look.
Procedure qualification requires independent coverage and repeatability
evidence for the intended schedule.

For complete-realization campaigns, call `evaluate_realization_look` with
the exact admitted prefix at a permitted look. Use its decision to begin
the final write and preserve the look record for replay. Record
`terminal_elapsed_s` when an elapsed cap interrupts completion after a
passing look.

A two-sample IID control-variate realization pins the fine and independent
proxy draw counts and uses distinct stream keys for the proxy. Include the
frozen coefficient and training evidence in the request's `control_variate`
pin. Each record supplies the paired residual mean in `scores` and the
coefficient-scaled independent proxy mean in `proxy_scores`. Replay uses the
sum for the interval and tail checks and reports each component's variance
of the mean across complete realizations. For roulette, supply the complete
family score after the inclusion draw, including signed outcomes.

Each numerical certificate declares its bound, scope, compatible interval
estimator and evidence digest. A matched-sample certificate can transfer a
valid full-estimator interval on those histories. Applying the pruned
estimator's interval to the full population requires a population/uniform
bound. Numerical allowance and reference coverage are reported separately
from statistical work attribution.

Use `fixed_budget_variance_calibration` on sealed complete original-primary
reductions from independent campaigns at a common fixed count. The ratio
uses between-campaign variance divided by mean reported estimator variance.
The helper reports calibration uncertainty as unresolved. Replicate-based
RQMC or nonlinear estimates need their own admitted campaign-level
uncertainties before using `campaign_variance_ratio`.

### Recheck the forward D pilot before scheduling confirmation

Use the frozen [W 300 keV D/SS request](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1660)
with thickness 0.10 CSDA ranges, a 10 mm slab width, a 30° acceptance
half-angle and a 10 keV scoring floor. The QLMC archives for Geant4 job
17711 and PyRITE job 17710 contain the identical request, adapter JSON,
companion `.primary.json` shards, population manifests and checksums.
Keep the archives intact. For replay, set `artifacts` to the directory
containing the two job directories and `frozen_request` to the resolved
request from #1660. Run from the checkout root in Bash.

```bash
set -euo pipefail
out=$(mktemp -d)
planner=checks/geant4_performance/precision_plan.py
for job in 17711 17710; do
    directory="$artifacts/$job"
    (cd "$directory" && sha256sum -c SHA256SUMS)
    cmp "$frozen_request" "$directory/request.json"
    mkdir "$out/$job"
    for name in pilot profile-{0,1,2,3}; do
        pixi run --locked python "$planner" \
            --assemble-spectral "$directory/$name-population.json" \
            "$directory/$name"-b[0-9].json --output "$out/$job/$name.json"
    done
done
```

Use the four reassembled profiles for each arm's `timing_repeats` and
set `saturation_n` to `null`. Use the existing 32 groups of eight fine
bins, the 95% yield and energy coverage rule, and the Baseline D targets
on the 256-bin grid. With that spec saved as `spec.json`, generate the
exploratory plan and run the empty-submission interpretation.

```bash
pixi run --locked python "$planner" --spectral spec.json \
    "$out/17711/pilot.json" "$out/17710/pilot.json" --output "$out/plan.json"
pixi run --locked python checks/geant4_performance/analyze.py \
    --spectral --plan "$out/plan.json" --output "$out/analysis.json"
```

The archived four-batch variance bounds for the 2% spectrum target
forecast about 2.95e11 Geant4 primaries and 9.94e5 PyRITE primaries.
The largest warmed profiling shards were 80,000 and 16, respectively.
Keep the exploratory timing status unqualified and the confirmation
lists empty. The four-hour warm budget applies to all three repeats
for each arm. For the next planning pass, use a qualified #1664
scoring rule, independently sized pilot batches and repeated saturated
profiles that measure usable shard capacity and memory. Freeze physical
equivalence margins, counts and independent seed namespaces before
running the affordable confirmation repeats.

### Geant4 shards as primary evidence

`g4bench` reduces its own primaries, so it emits the reducer's sums instead
of per-primary rows. `primary_moments.hh` buffers each worker's nonzero
scores in blocks of `--moment-block` primaries (default 512). It reduces each
block about the block mean, with zero scores added analytically. It then
merges blocks and workers with the `_Moments.merge` update. Every field keeps
its mean, M2–M4, zero count and top 201 scores. Aggregates and coarse bins
also keep their centered scatter.

The per-primary cost is O(nonzero scores). On one i7-13620H thread, a
synthetic loop with 6–40 nonzero fields per primary took 0.27–1.0 µs per
primary. Each worker holds 0.4 MB of fixed arrays plus at most 2.6 MB of
top-score and block buffers. The tally header records the merged buffer
size.

Run one frozen shard with `geant4_spectral.py run ... --population POP.json
--population-shard ID`. The primary range comes from the shard. The seed is
`1 + key mod (2³¹ − 10⁶ − 1)`, where `key` is the 64-bit
`stream_key(namespace, stream)`, so the warm-up seed (seed + 10⁶) stays in
range. The purpose must equal the population role, and the population
`scene` must be the resolved `request_sha256`. Conflicting
`--first-primary`, `--histories` or `--seed` values are refused. The run
writes `<output>.primary.json`, sealed by `native_shard`, and records its
digest. Admit the shard set with `merge_population`.

The adapter maps exact fields to tally columns. A field can be an aggregate
name or a projection of a fine field over all 256 bins or one nested 8-bin
coarse bin. Other projections are refused. Fine fields must be source or
escape count/energy spectra on the population's exact edges. With the raw
audit on, the moments must equal a single direct pass over the raw rows to
`1e-9` relative tolerance. Zero counts and top scores must match exactly.

### PyRITE replay shards as primary evidence

PyRITE forward scoring (#1664) keeps per-primary `(count, bins)` arrays from
`replay_cone_spectrum`: `source_photons`, `source_energy_eV`,
`escape_photons` and `escape_energy_eV`. `_spectral_primary.replay_shard`
maps them to the Geant4 fine-field names (`source_count`,
`source_energy_keV`, `escape_count`, `escape_energy_keV`) and converts
energies from eV to keV. It reduces the arrays through `reduce_block` in
bounded blocks and seals the shard with `finish_shard`.

The shard must meet these conditions:

- It uses the frozen stream's `pyrite_seed`, which is `stream_key mod 2⁶²`.
  This leaves room for the harness's warm-up seed offsets.
- `primary_ids` run `0..count-1` in local order.
- The eV edges equal 1000 × the population's keV edges.

The replay has no electron aggregates, so exact fields must be fine-field
projections. With a layout containing only projections and shared fine
names, the two engines' confirmation populations satisfy
`freeze_spectral_comparison`. The cross-engine test feeds the same raw
primaries through both adapters and obtains identical estimates.

The direct-array anchors are in
[`test_primary_spectral_inference.py`](../../tests/performance/test_primary_spectral_inference.py).
The Geant4 shard anchor in
[`test_geant4_spectral_tally.py`](../../tests/performance/test_geant4_spectral_tally.py)
compares native block, worker and shard reductions with `reduce_block` on
the same raw primaries. This workflow has its own frozen populations and tests alongside the
legacy #1041 design and margins. Cross-engine timing and equivalence
need admitted runs under the forward scene contract (#1660).

### Continuous angle-integrated source B (#1662)

Use the same capture and explicit shared photon-bin edges, but select the
separate 4π source estimator (no angular quadrature, attenuation or sampled
hard-event addition):

```bash
pixi run --locked python checks/geant4_performance/replay_cone.py CAPTURE \
    --source-4pi --bin-edges edges-eV.json --energy-order 8 \
    --score-floor-ev 1000 --warm-repeats 3 --output source-B.json
```

Use order 24 (separate output) for the refined FP64 replay. The JSON binds
workload `B`, its SDCS estimator identity and controls; the NPZ contains only
`primary_ids`, `source_photons` and `source_energy_eV`. Freeze a B population
with only the two source fine fields; do not compare it with a C cone or D
escape population. Warm timing splits row preparation, transfer, table
staging, bin integration and reduction. Captures must originate from the
matching checkout with `E_repr_keV`, coupled table/cutoff identity, and
primary-only single-layer transport: capture refuses layered, cascade,
cone-split and channeling-weighted rows. B always scores in FP64 on the CPU
and records that backend in its JSON. The score floor is independent of the
transport hard cutoff. The replay records the numerical gate as unmeasured.
End-to-end statistical qualification is tracked under #1666.

### Fine covariance collection benchmark

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python \
  checks/geant4_performance/benchmark_spectral_covariance.py
```

This check compares covariance collection on identical synthetic inputs,
one dense representation and a CSR conversion from the same input. It
rotates the method order, keeps all five warmed repeats, and checks exact
full scatter or diagonal against direct batched scatter. Inputs have
8,192 primaries × 256 bins, batches of 1,024, and correlated bin values
with fixed seed 1665. Timing excludes input generation and allocation
tracing. Temporary allocation peaks exclude the shared input and are
measured in separate calls. This isolates the covariance calculation
from transport, data transfer and the shared moment and tail summaries.

On one Intel i7-13620H CPU thread with NumPy 2.5.5 and SciPy 1.18.1,
the five-repeat medians and ranges were as follows.

| Nonzero cells | Dense batches, ms | Sparse Gram, ms | Diagonal + batches, ms |
| --- | ---: | ---: | ---: |
| 0.40% | 14.41 (13.93–14.82) | 9.05 (8.75–9.42) | 4.53 (4.01–4.80) |
| 10.01% | 14.54 (14.25–14.80) | 25.15 (24.42–25.41) | 4.65 (4.58–4.93) |

Full scatter retained 512 KiB per spectrum. Diagonal plus batch vectors
retained 18 KiB, before the common moment and tail summaries. Peak traced
temporary allocations were 4.57 MiB for dense batches, 1.26–6.41 MiB for
the sparse Gram, and 4.02 MiB for diagonal plus batches. The sparse
conversion has a lower temporary peak in the sparsest case. These
measurements support the diagonal-plus-batch default for fine fields
and retaining exact scatter for declared coarse and aggregate fields.
