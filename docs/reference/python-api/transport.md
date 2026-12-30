(electron-transport)=
# Electron transport API

Use {py:func}`pyrite.simulate` for a complete scene. The advanced-stable
operations below run transport and summarize captured trajectories.

See [saved trajectories](../../guides/saved-trajectories.md) for the analysis
workflow, [electron transport](../../physics/beam-transport/electron-transport.md)
for the model and [transport checks](../../validation/beam-transport/index.md)
for the evidence.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.transport.Case
   pyrite.transport.simulate_trajectories
   pyrite.transport.Trajectories
   pyrite.transport.ScoringRefusedError
   pyrite.transport.summarize_trajectories
   pyrite.transport.iter_primary_summaries
   pyrite.transport.depth_loss_profile
   pyrite.transport.capture_secondary_energy_balance
```

## Advanced runner compatibility paths

These individually governed runner imports remain supported. Their presence
does not make other implementation-module exports supported. Prefer
`pyrite.simulate` for scene workflows and `pyrite.transport` for capture work.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.montecarlo.runner.run_case
   pyrite.montecarlo.runner.run_cases
```

## Advanced transport and radiation

Use `pyrite.transport` for trajectory simulation and saved-capture reductions;
use `pyrite.radiation` for source-level spectra. These lazy facades resolve to
the same implementation objects. The trajectory function now takes typed
inputs; equivalent resolved engine inputs preserve numerical outputs, RNG
streams, provenance, serialization and scientific identities. Importing
either namespace loads no engines or material datasets; resolving a function loads its implementation, and calling it may read tables,
select an accelerator or perform the documented artifact I/O.

```python
from pyrite.transport import Case, simulate_trajectories, summarize_trajectories
from pyrite.radiation import photon_energies, mc_cxr_spectrum, mc_brem_spectrum

# Provisional directional API; no stability promotion:
from pyrite.radiation import directional_source, directional_sources
from pyrite.results.directional import DirectionalSpectrum
```

`pyrite.simulate(scene)` remains the supported high-level one-scene operation.
`Case` is the frozen, validated lowered record with `to_dict()` serialization;
it remains advanced-stable for existing advanced callers. Prefer `Scene` for
new scene construction. No engine package becomes stable as a whole.

## Scientific contracts and migration

All transport facade entries below are **advanced-stable**. Units in keyword
and table-column names are literal: angstroms, keV and radians. Optional model
controls should be passed by keyword. The linked function docstrings define
full defaults, supported combinations and exceptions.

The [transport-output contract](../../physics/beam-transport/transport-outputs.md)
defines returned segment fields, event codes, units and normalization. For
stored trajectories, see the
[saved-capture observables](../../physics/beam-transport/transport-outputs.md#saved-capture-observables)
and [capture workflow](../trajectory-workflows.md).

| Canonical import (`pyrite.transport.`) | Previous import | Input/output and effects |
| --- | --- | --- |
| `Case` | `pyrite.montecarlo.Case` | Validated lowered simulation/configuration record; field-specific units, frozen mapping serialization. Invalid fields raise validation errors; no transport on construction. |
| `simulate_trajectories` | `pyrite.montecarlo.transport.simulate_trajectories` (removed, #936) | Typed Beam/Target/Physics/Numerics inputs, explicit electron cutoff in keV; segment positions and lengths in angstroms; returns segment arrays and incident `Ne`/fate metadata. Samples transport with the supplied seed; may resolve elastic/stopping tables and backend. Unsupported model combinations/table coverage raise errors; incomplete step-limited histories raise. No detector response or photon tally. |
| `summarize_trajectories` | `pyrite.montecarlo.trajectory_summary.summarize_trajectories` | Reads a saved capture and explicit depth/energy/angle edges; returns histogram DataFrames. Fate fractions divide by stored incident `Ne`, including missed entries. Depth loss is keV/bin without primary, mass or volume normalization. Invalid edges/missing row fields raise. |
| `iter_primary_summaries` | `pyrite.montecarlo.trajectory_summary.iter_primary_summaries` | Streams capture DataFrames: primary fate, depth/range (angstrom), terminal pre-event energy (keV), angle (rad). Descendants do not determine primary fate; missed entries have no material rows. Artifact validation and file errors propagate. |
| `depth_loss_profile` | `pyrite.montecarlo.trajectory_summary.depth_loss_profile` | Stored segment mapping plus depth edges (angstrom) to continuous-loss keV/bin by layer. Excludes cutoff residuals/hard transfers; no primary normalization or file I/O. Invalid edges raise. |
| `capture_secondary_energy_balance` | `pyrite.montecarlo.trajectory_balance.capture_secondary_energy_balance` | Reads secondary-transport capture, reuses its canonical energy ledger; returns `term, energy_keV`. Requires secondary metadata and positive block limit; propagates artifact/file errors. No resimulation. |

For source grids, normalization and radiation import compatibility, see the
[radiation contracts](radiation.md#source-contracts-and-migration).

## Other documented engine operations

These remain at their current owners; listing them does not promote other
engine internals. All retain their existing support level.

| Entry | Owner / status | Scientific contract and effects |
| --- | --- | --- |
| `run_case`, `run_cases` | Runner orchestration, advanced-stable compatibility paths | Lowered `Case`/case mappings, field-specific units; execute transport and scoring, resolving tables/backend and retaining existing result/provenance contracts. Batch scheduling/collection and existing errors remain runner concerns; use `simulate` for public scene orchestration. No new transport facade aliases. |

The experimental keyword `pyrite.montecarlo.runner.run_case(case, finite_screen=options)`
returns a separate `"finite_screen"` convergence report for a PEC disc or upstream annulus.
For a batch, the experimental `run_cases(cases, finite_screens=requests)` takes
one mapping or `None` per case and selects serial scoring. Each mapping
can request `auto_grid=True` in place of the four spatial grid parameters.
The optical geometry, energy range and tolerances remain explicit. Omit both keywords
for ordinary scheduling and results. Requests stay outside case identity
and checkpoints. See
[finite-screen options and limits](../../physics/radiation-physics/optical-wavefront-and-detectors.md#single-case-disc-observation).

See [detector response contracts](detectors.md#response-contracts),
[saved beam diagnostics](beams.md#saved-beam-diagnostics), and
[quantum solver diagnostics](quantum.md#solver-diagnostic-contracts) for
other reviewed engine operations.

## Typed trajectory inputs

`simulate_trajectories(beam, target, *, physics=None, numerics=None, ...)`
replaces the former scalar argument surface (#936). Use the same `Beam`,
`Target`/`Slab`/`Stack`, `Physics`, and `Numerics` objects as `pyrite.simulate`.
Scene lowering resolves target composition, layer geometry, phase space, and
identity-matched SBETHE/ELSEPA/BremsLib tables. No spectrum or detector response
is evaluated. Omitted policies use their constructor defaults, including
production automatic interaction-model resolution; these differ from the
former direct function's analytic-stopping/continuous-inelastic defaults.

```python
from pyrite.beams import Beam, PointBunch, PointSpot
from pyrite.config import FixedSampling, KernelTuning, Numerics, Physics
from pyrite.geometry import Slab
from pyrite.transport import simulate_trajectories

trajectories = simulate_trajectories(
    Beam(30.0, transverse=PointSpot(), longitudinal=PointBunch()),
    Slab("silicon", 1000.0, tilt_deg=30.0, width=None, height=None),
    physics=Physics(
        inelastic_model="continuous", radiative_model="uncoupled", bremsstrahlung_model="eedl"
    ),
    numerics=Numerics(
        sampling=FixedSampling(100, 100),
        seed=4,
        execution=KernelTuning(transport_core="per-electron"),
    ),
)
segments = trajectories.segments
```

The result is a `Trajectories` (#1162): `segments` holds the transport-output
arrays, and the object also carries the resolved scene, policies and case so
{py:func}`pyrite.score_spectra` can score it
([two-step scoring](../trajectory-workflows.md#simulate-once-score-many-times)). Indexing the
object itself, as the former dict, still works with a `DeprecationWarning`.
The incident population is the larger of the two fixed sampling counts.
By default the transport is the production transport phase of
`pyrite.simulate`: per-history cutoffs (`E_cut_lines_keV`, 5 keV, for line
histories; `E_cut_brem_keV`, 1 keV, for continuum histories; the lower for
shared ones) and the retrying step budget. Before #1162 the default was one
5 keV cutoff for every primary. An explicit positive `E_cut_keV` applies to
every primary and an explicit `max_steps` fixes the step limit; such results
are not scorable. `keep_segments_on_device`,
`collect_diagnostics`, and `transport_progress` remain output/execution controls.
An optional scalar `detector` supplies observation geometry for target-dependent
bunch timing; omission uses the canonical detector-free source direction.
Adaptive sampling, channeling/quantum entry states, streamed scoring and photon
aperture tallies require `pyrite.simulate`. Spectral policies do not produce any
spectral output here. Old flat arguments, prepared table injection, and internal
electron-block/cascade controls are no longer public inputs. The function is owned by `pyrite.campaign.trajectories`; the former
`pyrite.montecarlo.transport.simulate_trajectories` and
`pyrite.montecarlo.simulate_trajectories` paths are removed. Repository engine
probes use the private `_simulate_trajectories` boundary; it is not a migration
API for applications. Analytic `"sr"` elastic reference runs remain private;
public `Physics` selects ELSEPA or the deprecated Mott model.

## Coupled radiative moment evaluation

Coupled BremsLib transport uses the case's radiative moment policy, resolved by
canonical scene lowering. Prepared float64 tables interpolate soft stopping in
eV/Å and hard-event rate in Å⁻¹ using linear weights in log kinetic energy,
with relative budget `2e-4` and explicit coverage checks. Exact conditional
photon sampling and the sampled photon energy debit remain in both modes.
The former `radiative_moments` transport keyword is private; the case replay
policy retains its existing contract.

New coupled cases include `radiative_moment_model` in content/replay identity;
legacy cases without that field retain exact evaluation. Advanced callers can
use `dataclasses.replace(case, radiative_moment_model="exact")` to select an
exact case explicitly. Result `radiative` metadata include `moment_model` and,
for tables, `moment_table_sha256`. The latter pins the actual packed numerical
buffer, including coverage and physical plasma values. The existing source
and physical table identities are retained separately.

Default activation was explicitly requested before ensemble qualification was
complete. See [radiative moment evidence](../../validation/radiation-physics/radiative-moment-interpolation.md)
for passed component/replay checks and the remaining scope of issue #788.

## Transport scheduling

The production process defaults to the `auto` transport schedule. Every
supported exact-CUDA pass, whatever its size, uses bounded continuation with
256 rows per round. Other passes retain full-history with an INFO-level
reason. Set `PYRITE_MC_TRANSPORT_SCHEDULE=full-history` before importing
PyRITE to force the reference schedule; `continuation` forces continuation
and rejects unsupported modes. `pyrite remote` forwards this override.

Advanced callers configure scheduling with
`Numerics(execution=KernelTuning(transport=TransportKernelTuning(...)))`.
Internal `PerElectronTransportConfig` values keep the existing
`schedule=None` rule (continuation exactly when a continuation config is
provided). Scheduling does not change scientific case/checkpoint identity.
Live scratch is bounded; retained trajectories still scale with total rows
and can exhaust host RAM. See the
[production qualification and limits](../../validation/beam-transport/equal-precision-pilot.md#production-continuation-qualification-799).

## Local electron dose

Experimental `score_dose` accepts host trajectories, including files opened
with `pyrite.storage.load_trajectories(path, stream=True)`. Streaming keeps
whole histories together. The row limit excludes shared track metadata,
the per-primary ledger and one full column for fingerprint checks.
From a checkout, run `pixi run --locked marimo edit docs/examples/local_dose_notebook.py`
to explore the effect of lateral aperture on dose. For a flat
slab or planar stack, supply Cartesian edges in slab-frame Å. For example,
score a normally incident 20 keV beam over the full footprint.

```python
import numpy as np
from pyrite import Physics
from pyrite.beams import Beam, PointBunch, Spot
from pyrite.config import FixedSampling, Numerics
from pyrite.geometry import Footprint, Slab
from pyrite.transport import score_dose, simulate_trajectories

tracks = simulate_trajectories(
    Beam(20.0, transverse=Spot(), longitudinal=PointBunch()),
    Slab(
        "silicon", 100000.0, tilt_deg=0, allow_normal_incidence=True, footprint=Footprint(5.0, 5.0)
    ),
    physics=Physics(radiative_model="uncoupled", inelastic_model="continuous", straggling=False),
    numerics=Numerics(sampling=FixedSampling(cxr_histories=256, brem_histories=256), seed=488),
    E_cut_keV=1.0,
)
depth = np.r_[np.linspace(0.0, 32483.617602263417, 5), 100000.0]
score = score_dose(tracks, x_ang=[-25e6, 25e6], y_ang=[-25e6, 25e6], z_ang=depth)
print(score.depth_keV, score.dose_Gy, score.totals_keV)
score.save("dose.npz")
```

Array order is x, y, z. Each voxel averages over its intersected material
mass, so the full footprint dilutes a narrow beam. Use smaller lateral
bins for local structure. Face hits stay on the incident side. A tangent
uses the higher bin at an internal edge. The final edge is included.

`energy_keV` and `stderr_keV` are the mean and standard error per primary,
including missed entries. `dose_Gy` is Gy per primary. Vacuum dose and
single-history standard errors are undefined (NaN). `scaled_dose(1e-12)`
gives Gy for 1 pC or Gy/s for 1 pA. The NPZ stores numeric arrays, JSON
`provenance` and raw `history_<term>_keV` ledger arrays readable with
`numpy.load(..., allow_pickle=False)`.

The incident ledger splits into missed, escaped, binding reserved and
deposited energy. Deposited energy splits into continuous, cutoff and
subthreshold terms, or equivalently inside and outside the scoring grid.
Layer totals include both regions. A residual over 1e-8 keV per primary
raises an error. Use a common tracking cutoff for comparable histories.

Only uncoupled midpoint electron transport is supported. Shell soft/hard
transport requires explicit secondary tracking. Descendants contribute
once to their originating history. Continuous losses are uniform along
each row and cutoff residuals and subthreshold kinetic energies stay local.
Binding, photon transport and atomic relaxation are excluded. This
approximation can bias small voxels and surfaces. See the
[derivation and silicon comparison](../../validation/beam-transport/electron-local-dose.md).

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.transport.score_dose
   pyrite.transport.DoseResult
```
