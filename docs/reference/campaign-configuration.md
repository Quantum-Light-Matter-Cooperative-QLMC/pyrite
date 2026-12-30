# Campaign configuration contracts

For a runnable edit-and-inspect exercise, use [Configure a campaign](../guides/configuration-cookbook.md).
The [profile settings reference](../repo-design/profile-settings.md) owns field
names, units, setters, creation/cloning and reporting-bin forms. The
[catalog schema](../repo-design/materials-catalog-schema.md) owns TOML structure;
[configuration resolution](../repo-design/configuration-resolution.md) owns
precedence. This page covers the behavior of those settings together.

## Calculation numerics and presets

`pyrite profile numerics show PROFILE` reports sampling, reflection/mosaic sampling,
transport integration and [math mode](../repo-design/profile-settings.md#math-mode).
`pyrite profile physics show PROFILE` reports interaction models
and cutoffs. Each reports explicit and effective values and their sources.
`set` writes profile fields; `reset` removes explicit fields; `--dry-run`
previews without writing. Per-run overrides win over explicit profile values,
then named presets, then built-in workload/model defaults.

Named physics presets hold emission, model selectors and physical cutoffs.
Numerics presets hold scalar history counts, integration, math mode, reflection/mosaic
quadrature and optional adaptive-sampling and cxr-grid policies. Bundled presets are
read-only. Clone one and attach it to an editable profile:

```bash
pyrite physics create low-angle --from electron-standard
pyrite physics set low-angle --elastic-model mott --straggling
pyrite profile set lab-scan --physics low-angle
pyrite profile physics show lab-scan
```

Numerics uses `pyrite numerics` and `profile set PROFILE --numerics NAME`.
Explicit profile physics fields override their preset. Any profile sampling
value supersedes the preset's entire sampling policy; fixed counts and adaptive
stopping are never mixed. History-count presets hold scalar values; a profile can
sweep counts with `profile set|add --cxr-histories/--brem-histories`.
A history is one transported primary electron and everything it produces,
distinct from physical bunch charge. Line and brem counts select shared transport histories and are
not added to obtain a transport count.

`preset adopt PROFILE NAME --dry-run` previews moving effective settings into
a reusable preset without changing result identity; multi-value count grids
stay on the profile. Edits affect future runs of all referencing profiles.
Renames update references, deletion refuses referenced objects, and
`profile remove PROFILE --physics` (or `--numerics`) detaches a preset.
Names do not enter scientific identity; runs record preset names and definition
digests as provenance. Python uses `pyrite.config.load_physics` / `pyrite.config.load_numerics`
to obtain frozen configurations. See [named presets ADR](../adr/0021-named-physics-numerics-presets.md).

### Detector-cone splitting

Detector-cone splitting is an experimental, opt-in transport estimator that
targets rare elastic scatters into the detector direction. Prefer analog
transport at 5 MeV through 1 mm of h-BN with a 15° detector and 10°/100°
sample tilt/azimuth. The #1533 monitor study qualifies none of the 5, 10,
30 or 100 MeV cases at either 0.1 or 1 mm for full scoring.

Enable splitting on the profile. Omitted cone factors and target weights
use the beam energy and detector angle. To reproduce the previous fixed
defaults, set both `--cone-factor 8` and `--target-weight 0.001`.

```bash
pyrite profile numerics cone-split enable lab-5mev
pyrite profile numerics cone-split set lab-5mev --cone-factor 6
pyrite profile numerics cone-split show lab-5mev
```

Without the key, transport is analog, and neither cases nor the dataset
identity change. With it, every case carries the same `cone_split` record as
`Numerics(variance_reduction=VarianceReduction(cone_split=ConeSplitting(...)))` in Python. The record joins the
case and dataset identity, so a split run never resumes into an analog
checkpoint.

The CuPy core (`PYRITE_MC_TRANSPORT_CORE=cuda`) uses exact FP64 ELSEPA
transport on CUDA and ROCm. Automatic selection follows the analog GPU
history threshold and uses the per-electron CPU core below it. Lockstep
and the transport LUT have no split specialization.

Catalog validation refuses these profiles and writes nothing: coherent or
`both` emission, temporal profiles, channeling, secondary/pair/positron
cascades, transition radiation, mixed transport, the Mott elastic model, a
physical pixel detector, and a beam energy where `cone_factor / γ0` reaches
π/2. GDF beams and grooved faces are refused when cases are built. An
automatic cone needs the detector angle. At run time it requires a positive
radius satisfying the tenfold enhancement criterion and a half-angle below π/2. Below 3 MeV the commands warn
that #203 measured near-unit gain. Runs also warn when the detector is fewer
than 5 lobe widths (`1/γ0`) off the beam. For the
estimator and its evidence, see [detector-cone splitting](../computation/statistical-methods.md#detector-cone-splitting).
Field names and defaults: [profile settings](../repo-design/profile-settings.md#detector-cone-splitting).

### Absorption pruning

Absorption pruning is an experimental, opt-in approximation of the final
bremsstrahlung continuum for thick, high-Z targets. It is a profile key, not
a preset field:

```bash
pyrite profile numerics absorption-pruning enable thick-w
pyrite profile numerics absorption-pruning set thick-w --threshold 1e-10
pyrite profile numerics absorption-pruning show thick-w
pyrite profile numerics absorption-pruning set mose2-thick --lines
```

Without the key, scoring is analog, and neither cases nor the dataset
identity change. With it, every case carries the same `absorption_pruning`
record as `Numerics(variance_reduction=VarianceReduction(absorption_pruning=AbsorptionPruning(...)))` in Python,
and that record joins the case and dataset identity. Remote runs of the
profile (`pyrite remote`) carry it the same way.

Escape pieces whose transmission toward the detector is at most `threshold`
at every node of a photon block are dropped, so the continuum can only drop,
by at most `threshold` times the omitted *unattenuated* source. This is not a
relative or per-energy error bound. Only FP64 GPU BremsLib calls above the
workload admission floor prune; other calls score the analog continuum and
`provenance.absorption_pruning` records why. Characteristic X-rays,
adaptive monitors, reflection selection and grid certification are never
pruned; CXR lines stay analog unless `--lines` (`lines = true`) also drops
final incoherent CXR lines below the threshold. The line route is CuPy only, and selection metrics and
line-yield audits stay analog. Catalog validation refuses channeling profiles,
and with lines also coherent/`both` emission and temporal profiles; it writes
nothing.
See [Python scene recipes](python-scene-recipes.md#skip-opaque-continuum-escape-experimental)
and the [escape bound](../validation/radiation-physics/absorption-pruning-escape-bound.md).
Field names and defaults: [profile settings](../repo-design/profile-settings.md#absorption-pruning).


## Photon aperture transport

A singleton profile can select the same ideal planar aperture supported by
`Physics(photon_transport=PhotonTransport(...))`. Use a named detector with
`distance_mm` and `size_mm = [width, height]`, all in mm. The optional pose
fields are `polar_deg`, `azimuth_deg`, `roll_deg` and `offset_mm`.
An aperture has no pixel shape, scorer, response or acquisition.

```toml
[detectors.photon_aperture]
distance_mm = 10.0
polar_deg = 0.0
size_mm = [1.0, 1.0]

[profiles.photon_example]
materials = ["silicon"]
beam = "trajectory_demo"
detector = "photon_aperture"
energy_keV = { values = [40.0] }
thickness_ang = { values = [100.0] }
tilt_deg = { values = [5.0] }
tilt_azim_deg = { values = [0.0] }
cxr_histories = { values = [100] }
brem_histories = { values = [100] }
energy_model = "midpoint"
bremsstrahlung_model = "bremslib"
radiative_model = "bremslib-soft-hard"

[profiles.photon_example.photon_transport]
source = "brem"
edges_eV = [1000.0, 3000.0, 10000.0]
n_samples = 256
seed = 341
charged_feedback = false
```

`edges_eV` holds the exact increasing histogram edges. Leave out `seed`
to use the Case seed. The photon and electron cutoffs each default to
1000 eV. The bremsstrahlung proposal ceiling defaults to 1 MeV. Set them
with `photon_cutoff_eV`, `electron_cutoff_eV` and `source_ceiling_eV`.
Use a positive `n_samples` for `brem` and omit it for
`characteristic` or `annihilation`. Event sources use equal CXR and brem
history counts, shell-soft-hard inelastic transport and a secondary
threshold equal to the electron cutoff. Annihilation also requires pair
conversion and positron transport. See the production admission rules in
[photon aperture observations](../repo-design/compute/photon-aperture.md).

```bash
pyrite run photon_example -m silicon -o json
pyrite run photon_example -m silicon --ephemeral --photon-seed 42 --output-file aperture.npz
pyrite checkpoint aperture STEM -o json
```

CLI photon flags override the corresponding profile values for one run.
Use `--photon-source none` to use ordinary run behavior. Photon runs
require one material, singleton grids and a local fixed-count execution.
Use `--detector ID` when the profile has multiple aperture detectors.

The `photon_aperture` JSON object and NPZ carry the aperture identity digest,
exact bin edges in eV, direct and redistributed bin-mean densities and
their total in photons per incident electron per eV. Integrated detected
and unbinned detected values use photons per incident electron. Local
runs write a component checkpoint with a photon-qualified stem. Read
that stem from the run output and pass it to `pyrite checkpoint aperture`.
Supply the same `--checkpoint-dir` on both commands if you override the
workspace default. Use `--ephemeral` for a run without checkpoint I/O.

## Adaptive electron counts

Eligible profiles without fixed counts or an `adaptive_sampling` table use adaptive
sampling: target relative standard error 0.05 on the CXR yield and, independently,
on the bremsstrahlung yield, 200–20,000 histories each, checked at decision points
10 % apart, with heavy-tail guards. A case stops when the CXR yield meets its target
and the guards pass, or at the maximum with a statistics-limited flag. Brem stops on
its own rule (below). Brem never enters the CXR stopping test; because brem is a prefix (`Ne_brem <= Ne`), the CXR stop is the first CXR-passing decision point at or after `Ne_brem`. Both components use one
transported population.
`pyrite profile numerics adaptive-sampling show PROFILE` reports the policy, fixed counts,
blockers and line-grid source.

Fixed counts apply when a profile or material override sets
`cxr_histories`/`brem_histories`, or for unsupported adaptive routes: coherent or
`both` emission, GDF beams, grooved entrances, physical pixel detectors, or
channeling. An explicit policy on an unsupported route is refused. Particle
cascades (secondaries, pairs, positrons) run adaptive; each sample is one
primary with all its descendants (#1240). Trajectory capture also needs fixed counts.
Bundled `trajectory_demo`, `coherent_demo`, and detector demos provide bounded
fixed-count examples; clone a demo before editing it.

```bash
pyrite profile numerics adaptive-sampling enable lab-scan
pyrite profile numerics adaptive-sampling set lab-scan --target-rse 0.02
pyrite profile numerics adaptive-sampling show lab-scan
pyrite profile numerics adaptive-sampling disable lab-scan --cxr-histories 500 --brem-histories 100
```

`enable` removes fixed profile counts, then stores supplied policy options;
it never changes beam, physics, geometry or grids. It refuses material count
overrides, which must be removed from catalog TOML by hand, and unsupported
routes, writing nothing. `set` retains unspecified policy fields, starts new
policies from defaults, and refuses fixed-count profiles with an `enable` hint.
`--observable` replaces the watched set. `reset PROFILE FIELD...` restores
individual defaults; `reset PROFILE` drops the table and returns an eligible
profile to implicit adaptive sampling. It does not add fixed counts.

`disable` removes the policy and stores fixed counts. Supplied counts replace
existing ones; unspecified existing counts, including sweep grids, remain.
Missing counts prompt on a terminal; non-interactive, `--yes` and `--dry-run`
use the workload defaults (300 line, 150 brem). Setting counts with
`profile numerics set` while a policy exists is refused; use
`adaptive-sampling disable`. All adaptive-sampling commands support `--dry-run`.

Default guards are maximum electron share 0.05, minimum effective electrons
100, maximum variance of variance 0.01, stability checks 3 and stability
fraction 0.5. `--band-ev START,STOP`
selects the monitor band (default: case line band); `--batch-means-band-ev`
adds reported bin errors without controlling stopping.

**Decision points and transport chunks.** The rule is checked at
`--min-histories` and then at counts `--decision-growth` (default 0.1) apart,
relative, up to `--max-histories`; the pilot count and its projection are
checks of their own. A case at its final count is the fixed-count run bit for
bit, and the count does not depend on the device or on how electrons are
grouped for transport (#1253). The earliest stop is about
`min × 1.1³ ≈ 1.33 × min`, since the stability guard needs three earlier checks.

Transport chunks are sized automatically: at least one CUDA launch's fill
(~7k histories, #1252) or 1024 on CPU, reaching the next check when that is
farther, and capped so the stopping check stays within about 4 GiB at the
scene's measured rows per electron. A stop inside a chunk transports that
chunk's prefix again, so a chunk never adds electrons to the result.


The CXR variance gate has its own threshold, `--max-variance-of-variance`
(default 0.01; #1262), separate from the ESS floor `--min-effective-histories`.
Raising it to 0.1, the MCNP/Geant4 convention, stops heavy-tailed scenes
sooner. In the #1254 replays, 0.1 admitted early stops at 1 MeV, so keep 0.01
for final runs; 1 disables the gate.

The rule cannot see a heavy class it has not sampled. With a small
`--min-histories`, 1 MeV thin-target cases have stopped after a few thousand
electrons and reported an error 10–100× too small (#1254); the stability window
of three checks (about a quarter of the sample) refuses those in the measured
`cleo_sub` cases, but for heavy-tailed scenes a larger `--min-histories` remains
the reliable remedy.

The shared stop is the CXR rule only (#1398): brem never enters the
CXR stopping test; because brem is a prefix (`Ne_brem <= Ne`), the CXR stop is the
first CXR-passing decision point at or after `Ne_brem`. Brem stopping is requested by listing `brem` next to `cxr` in
`--observable`, or by setting any of `--brem-target-rse`,
`--brem-min-histories` and `--brem-max-histories`, and then always runs as
independent brem-prefix stopping. The brem keys mirror the CXR keys:

| Brem key | Mirrors | Rule |
| --- | --- | --- |
| `--brem-target-rse` | `--target-rse` | required |
| `--brem-max-histories` | `--max-histories` | required; at most `--max-histories` |
| `--brem-min-histories` | `--min-histories` | default 100, at most `--brem-max-histories` |

Brem uses a prefix of the shared transport and freezes when its target and
guards pass or its maximum is reached; CXR work continues until the CXR stop
and the brem prefix have both finished, so the brem count never exceeds the
CXR count. Guards, `--decision-growth` and the pilot are shared (the brem
pilot is clipped to the brem bounds). Without a brem request
(`--observable cxr`), brem is scored on every history and not monitored.
`--observable brem` alone, for a `cxr_source="none"` run, applies the shared
rule to brem. The CLI fills omitted brem target and maximum with the CXR
values when it writes a policy, the minimum included; with the brem target and
maximum both given, an omitted brem minimum keeps the default above; `--observable cxr` withdraws the request and its
brem keys. Resetting the required brem keys while brem stopping is requested is
refused.

As of 0.39.0, a Python or catalog policy that requests independent brem
stopping must specify `brem_target_rse` and `brem_max_histories`. To preserve
the old inherited settings, copy the corresponding CXR settings into those
fields and set the previously inherited `brem_min_histories` to the CXR
minimum capped at the brem maximum. See [compatibility](python-api/compatibility.md).

Eligible automatic-grid joint-history HOPG sweeps resolve a confidence-first
default at run time. They monitor 100 true-energy bands over 500–1,500 eV,
target 1% RSE and allow up to 100 million CXR histories. The profile-wide
sampling display describes the fallback policy before a material sweep is
resolved. Explicit adaptive-sampling tables and fixed history counts take
precedence.

The requested policy enters dataset/case identity. Stored policies (catalog tables, checkpoints, case payloads) spell the `cxr` observable as `"line"` for identity stability; `"line"` stays accepted as an alias of `cxr` and the stored spelling never changes. Realized counts and errors
live separately in `adaptive_sampling`, so stopping does not change resume
identity. Count grids cannot combine with adaptive sampling. The Python
policy is `Numerics(sampling=AdaptiveSampling(...))`; configured campaigns also
accept `Settings(precision=policy)`. See [statistical methods](../computation/statistical-methods.md#adaptive-electron-counts)
for normalization, rare-electron limits and replay semantics.

## Photon grids

Ordinary runs need no preparation batch. Automatic line grids stop where the
case's own resonance population leaves at most 1e-4 of the line yield above
the axis (`resonance-population`, the default since #1243), never above the
closed-form kinematic bandwidth capped by kinetic energy and the Chantler
coupling-data limit (about 966 keV); spacing is the measured sinc-Nyquist step
divided by 8 (`sinc-oversampled`, the default since #1214).
Cases with feature windows, coherent emission, channeling, transition
radiation, mixed transport or a positive `max_dE_frac`, and
cases whose measured axis fails its post-transport truncation audit (rescored
with the same trajectories, with a warning), use that closed-form
`kinematic-ceiling` axis, which at MeV
energies can need hundreds of thousands of nodes. The selector combinations and
tolerances belong to
[profile settings](../repo-design/profile-settings.md#line-grid-policy).

Per-case line-grid precedence, highest first:

1. Any explicit profile line-grid policy, even default-valued selectors: resolve
   automatically from that case, ignoring inline/stored line coordinates.
2. Explicit `E_grid_cxr` on the profile or material override.
3. Stored rows from `energy_grid_refs` or the catalog grid store. Automatic-grid
   environment controls outrank this layer, but not explicit coordinates.
4. Default automatic resolution when no stored row covers the energy.

A policy changes line coordinates only; stored brem grids still apply.
`pyrite profile numerics cxr-grid show PROFILE` displays sources; `set` changes
selectors and `reset` removes them. Cloning copies the policy; fresh creation
does not set one. Policy edits enter dataset identity.

An omitted continuum grid uses 25 eV uniform spacing. Each case raises its
start to the medium's photon-continuum floor on that lattice and replaces its
stop with beam energy plus one step. Explicit uniform grids select spacing and
can request a higher start; their stop is still case-local. Nonuniform grids
are used as stored. This is not automatic continuum refinement. Profile
inspection groups defaults, inline overrides and artifacts under Energy grids.

Optional derivation requires material and energy selections:
`pyrite numerics energy-grid derive --material hopg --energy 30,60 --profile lab-scan`.
Geometry/spacing controls are per invocation; omitted angles use profile
geometry. Use remote derivation for heavy cases. Install full artifacts with
`pyrite-dev energy-grid add PATH --profile lab-scan --material hopg` and verify
with `pyrite-dev energy-grid verify`. Do not paste reduced bounds into TOML.
Manual brem edits preserve resolved spacing unless `--step` is supplied.

Automatic coherent grids require `[cxr_grid_policy] windows = true` in the
profile object file and an adequate `max_points` budget (default 600000).
Plans above the budget refuse with their node count. `bin-mean` refuses positive
`max_dE_frac`. The windowed coherent path warns that complete-spectrum sampling
and dispersion remain uncertified; see its [validation record](../validation/beam-transport/coherent-line-grid-windowed-resolution.md).
Measured-bandwidth runs record a truncation audit and per-electron yield error
in `line_grid_resolved`; relative error above 0.1 raises
`CxrYieldStatisticsWarning` and flags statistics-limited output.

### Automatic line-grid diagnostics

The resolved line-grid tolerance, coordinates and source are recorded under
`line_grid_policy` and `line_grid_resolved`. The following environment controls
select automatic resolution when a stored
line-grid row would otherwise be used. An explicit API
`EnergyBins.line` still supplies its own coordinates; profile policy,
inline coordinates and stored-row precedence are described above.

| Variable | Purpose |
| --- | --- |
| `PYRITE_ENERGY_GRID_RTOL` | Global fallback relative tolerance. |
| `PYRITE_ENERGY_GRID_RTOL_INTRINSIC_SOURCE` | Per-observable override (default `1e-3`). |
| `PYRITE_ENERGY_GRID_RTOL_DETECTED_COUNTS` | Per-observable override (default `1e-2`). |
| `PYRITE_ENERGY_GRID_MAX_SPACING_EV` | Coarsest allowed spacing (default `3.0` eV). |
| `PYRITE_ENERGY_GRID_ULPS` | Coordinate-precision safety factor. |
| `PYRITE_ENERGY_GRID_MAX_POINTS` | Point budget (default `600,000`). |

If the requested tolerance is impossible within the point budget or the
backend ULP floor, the run **raises** and names the unmet constraint. Relax
that observable's tolerance, narrow the window, raise the point budget or
use `PYRITE_FP64=1`; the grid is never silently coarsened.

Local line windows remain opt-in while their convergence is being measured
(issue #101). `line_grid_policy={"windows": True}` on a `Sweep`
retains a backbone at the maximum spacing while refining around PXR/CBS
resonances from sampled segments, absorption edges and characteristic lines.
A mapping can supply `samples_per_feature` (default `8`),
`tail_widths` (default `2.0`) and `providers`; `False` disables
stored windows. The plan is recorded in `line_grid_resolved` and changes
case identity. Windowed grids are nonuniform, so
`EagleXO(resolve_energy=True)` and `LegacyEDS(convolve=True)`
refuse them.

The optional `pyrite numerics energy-grid derive --profile NAME` command
measures a 95%-integrated-coverage **bandwidth**, not a convergence or
accuracy target. It installs immutable grid artifacts and repoints the profile.
With `--remote`, detached submission returns before installation: attach
or rerun without `--detach` to resume, pull and install. Verify with
`pyrite-dev energy-grid verify`. Do not paste survey-cropped bounds into
the catalog; any later grid reduction is a separate decision.

## Named beams and explicit instruments

A profile attaches `beam = "NAME"`; an inline `[profiles.NAME.beam]` table has
the same meaning. `pyrite beam create|set` owns phase-space edits;
`profile set --beam NAME` attaches a reference. Rename updates references and
delete refuses referenced beams. Labels and object names are excluded from
resolved identity. Identical resolved cases may share cached arrays; distinct
profile datasets need not share a directory stem.

Longitudinal/transverse tables decode into `BeamSpec`. Their units, defaults
and exclusions belong to [beam phase space](../physics/beam-transport/beam-phase-space.md).
Non-default policies enter identity; inert defaults preserve it. CLI flags
include `--emittance`, `--twiss-beta`, `--twiss-alpha`, `--energy-spread` and
`--transverse-fwhm-mm`. An emittance table replaces the default spot FWHM;
explicitly declaring both is an error. `emittance_demo` supplies a normalized
0.1 mm·mrad waist at beta 0.05 m with 0.1% energy spread;
`hopg_emittance_demo` uses that same physical beam at 30 and 100 keV.
For imported particles and charge normalization, see the [GDF input contract](gdf-beams.md).

Complete-catalog profiles must name a beam; profiles read over the bundled
catalog retain the example-beam fallback. Runs require explicit scalar
observation angle, polar acceptance and solid angle, or pixel geometry.
The bundled `reference` detector is an ideal scalar Timepix3 aperture;
[profile settings](../repo-design/profile-settings.md#instruments-and-emission)
owns its exact acceptance. Partial custom scalar geometry must have its missing
fields filled without replacing its existing pose. There is no implicit count
acquisition. A complete catalog must supply any referenced detector object.

## Detector collections, filters, and counting observations

`[profiles.NAME.detectors]` maps IDs to named detectors, or
`[profiles.NAME.detectors.ID]` declares inline geometry. IDs begin with a
lowercase letter, followed by lowercase letters, digits, `_` or `-`. Scalar
acceptance and pixel geometry cannot mix in one detector. Pixel pose/grid
fields and optional scorer, response and acquisition belong to that ID;
profile filters are shared and ordered. Pixel acceptance derives from geometry,
including without acquisition. `profile show` prints the projection.

```bash
pyrite profile create lab-scan --from quickstart
pyrite detector create planar sensor --distance-mm 400 --shape 256 256 \
  --angular-shape 2 2 --response ideal --exposure-s 1 --reporting-bins native
pyrite profile detector add lab-scan camera --detector sensor --dry-run
pyrite profile detector add lab-scan camera --detector sensor --yes
pyrite profile detector list lab-scan
pyrite profile detector show lab-scan camera -o json
pyrite profile detector set lab-scan camera --inline-copy --roll-deg 5
pyrite run lab-scan
```

Named detector creation uses `scalar`, `planar`, or `clone --from SOURCE`;
`set` edits reusable objects. `profile detector list|show` inspects ID-resolved
geometry/references. `add PROFILE ID --detector REF` attaches another detector
while preserving existing IDs. It converts legacy storage as needed, previews the TOML and
checkpoint changes, and asks for confirmation. In scripts, use `--yes` to
apply the conversion; `--dry-run` previews it. `set --detector REF` replaces
one ID's reference. Profile-local field edits of a named reference require
`--inline-copy`, preserving all settings before the local edit.
`detector reset REF scorer|response|acquisition` clears optional sections;
`profile detector reset PROFILE ID SECTION...` clears inline sections.
`rm PROFILE ID` must leave one detector. Removal and migration require
confirmation (`--yes` for scripts); `--dry-run` previews without writing.

Legacy `detector` and `physical_detector` are exposed as IDs `default` and
`physical`; they cannot coexist with a collection. Targeting those IDs preserves
storage until `add` converts it or explicit `migrate` is requested.
`profile detector migrate PROFILE --dry-run` previews conversion alone.
Migration preserves detector settings/order,
previews exact TOML and checkpoint variants, and confirms before writing.
Converting one legacy detector into a collection adds `detector-ID` to the
variant and changes identity. Multiple legacy detectors already use these
variants. Existing checkpoints remain in place. Profiles with no declaration
still need explicit acceptance after migration. The `profile set --detector`
shortcut updates a sole collection entry; multiple entries need ID-targeted edits.

`list`/`show` JSON use `cxr.profile.detector.list` / `cxr.profile.detector.show`
envelopes. List contains `profile` and ID-keyed `detectors`; show contains
`profile`, `id`, `kind`, `reference`, `settings` and projected `acceptance`;
`kind` is `scalar`, `point` (a `kind = "point"` row with zero acceptance) or
`pixel`.
Each `[[profiles.NAME.filters]]` is one `FilterPlate`, edited in declared order
with `profile filter add|set|rm|list|show`.

A run executes every detector ID for each material, with separate identity-
qualified datasets. Acquisition adds a factorized observation under
`pyrite-output/observations/<stem>/`. Pose and grid changes alter projection
and dataset; angular shape and filters re-evaluate observations with new
transport while scalar cache records remain; response, acquisition and beam
normalization rescore observations without transport. Remote observation
transfer and garbage collection are not implemented.

`two_detector_demo` provides scalar apertures at 90° and 135° with identical
ideal Timepix3 acceptance, without counts. `pixelated_detector_demo` uses a
256×256, 0.055 mm pitch camera at 400 mm/90°, 2×2 angular scoring and ideal
counts for 1 s in 100 eV bins over 0–30 keV. Those reporting bins do not broaden
the scalar source spectrum. `detector_demo` adds filtering and Poisson counts.
Each demo uses one 30 keV HOPG case, 500 line and 100 brem trials. Inspect
pixel observations with `pyrite app pixels launch hopg`.

## Single-scene pixel runs

`pyrite run NAME -m MATERIAL --ephemeral` resolves one local in-memory scene.
Thickness, energy, polar, azimuth and electron-count axes must be singleton.
It selects the sole pixel detector; `--detector ID` selects among several.
Put beam, geometry and workload inputs in the profile. Output is a compact
summary, tab-separated `-o wide`, or the versioned `cxr.material.simulate` v1
JSON envelope (including total counts for acquisitions).

`--output-file PATH` writes complete factorized spatial arrays to NPZ:
per-tile intrinsic lines, pixel-to-tile mapping, solid angles, filter paths and
line attenuation coefficients. Background remains a 1D summary. The exact path
is used, with no implicit suffix and no overwrite. Ephemeral mode never reads
or writes campaign checkpoints, shared case cache or observation stores.
An ordinary `--no-cache` run still writes its campaign checkpoints.

`--detector`/`--output-file` require ephemeral mode, which requires explicit
`-m MATERIAL`. Catalog/profile/output controls work; remote/preset workflows,
checkpoint/cache controls, trajectories, profiling, quick-grid changes,
worker/reflection overrides, resume/wall-clock controls and CLI beam/GDF
overrides are refused. Usage errors exit 2, runtime failures exit 1; JSON
failures use the same envelope and diagnostics stay on stderr.

Compare matched observations and resolved grids: checkpoint source spectra
use one projected direction, while ephemeral pixel spectra average angular
tiles with solid-angle weights and finite-filter attenuation. Automatic pixel
line grids resolve jointly over tile directions. Their totals can differ even
at equal seeds/counts. Keep explicit grids and transport controls matched when
testing command parity; do not infer parity from unlike scalar/pixel totals.

## Identity and storage

Resolved physics, workload, grids and detector variants determine dataset
identity; labels and execution-only tuning have separate rules. Checkpoint
manifests retain exact inputs. Use [dataset identity and storage](../repo-design/storage/dataset-identity-and-storage.md)
for hashing, compatibility stems, case reuse, archive and cleanup contracts.
For experimental channeling settings/restrictions and its separate component,
use [planar channeling](../guides/experimental-planar-channeling.md) and
[ADR-0018](../adr/0018-quantum-channeling-zone.md), rather than a generic sweep recipe.
