# Python scene recipes

Use these recipes to run a simulation in memory and inspect its spectra.
For a guided example with plots, see
[Your first X-ray spectrum](../notebooks/fundamentals/01-first-spectrum.ipynb).
For exact signatures and defaults, see the [Python API](python-api/index.md).

To save and resume named profiles, [run the CLI quickstart](../guides/getting-started.md#run-the-quickstart-profile).
To read an existing checkpoint, [plot a saved case](../guides/working-with-results.md#plot-one-saved-case).

## Choose physical-input imports

| What you are describing | Import from |
| --- | --- |
| Beam energy and analytic or GDF source distributions | `pyrite.beams` |
| Slabs, layered stacks, crystal cuts, footprints, bodies, and target/filter roles | `pyrite.geometry` |
| Catalog materials and their properties | `pyrite.materials` |
| Detector geometry and response | `pyrite.detectors` |
| Scene composition and sweep axes | `pyrite` (`Scene`, `Sweep`) |

The [namespace policy](../development/api-policy.md#canonical-domain-facades-first-migration-slice)
lists every beam and geometry export. `Spot` remains the supported alias of
`TransverseSpot`. Domain imports resolve to the same objects as their historical
root and implementation imports, with the same units and defaults.

## Run one scene in memory

Install `pyrite-mc` in your [Python environment](../guides/getting-started.md#install-pyrite-on-cpu)
and [fetch the reference data](../guides/getting-started.md#fetch-reference-data) once.
Build a beam, target and detector with explicit units. `simulate` accepts
these components or a configured `Scene`. This small run uses fixed
sampling for inspection. Check [convergence](../notebooks/designing/07-sampling-convergence-performance.ipynb)
before using the spectra quantitatively.

```python
import pyrite as pr
from pyrite.beams import Beam, PointBunch, TransverseSpot
from pyrite.config import CxrReflections, FixedSampling, RadiationNumerics
from pyrite.geometry import Footprint, Slab

beam = Beam(
    energy_keV=30.0,
    transverse=TransverseSpot(fwhm_x_mm=1.0),
    longitudinal=PointBunch(),
)
target = Slab(
    "hopg",
    thickness_ang=10_000.0,
    tilt_deg=30.0,
    footprint=Footprint(5.0, 5.0),
)
detector = pr.Detector()

result = pr.simulate(
    beam,
    target,
    detector,
    physics=pr.Physics(),
    numerics=pr.Numerics(
        sampling=FixedSampling(cxr_histories=450, brem_histories=100),
        radiation=RadiationNumerics(cxr_reflections=CxrReflections(n_families=4)),
    ),
)
cxr = result.cxr.incoherent
print(cxr.photon_energy_eV.shape, cxr.density.shape)
```

Expect two matching one-dimensional shapes. Each photon energy has one
source-density value. A `CxrGridTruncationWarning` reports an upper bound
on yield beyond the [line grid ceiling](../validation/beam-transport/line-grid-emission-ceiling.md).
Review that bound against the accuracy you need.

Beam energy is in **keV**, target thickness in **Å**, lateral dimensions in
**mm**, and scene angles in **degrees**. `Beam` needs both transverse and
longitudinal descriptors. Give `Slab` a footprint or dimensions. For a
laterally infinite slab, use `width=None, height=None`. `simulate` returns
a `Result` without creating checkpoints.

For reusable numerical/physics settings, load a named preset with
`pyrite.config.load_numerics("default")` or
`pyrite.config.load_physics("electron-standard")`.

## Interpret the result

`Result` keeps radiation components on their own energy grids:
`result.cxr.incoherent`, optional `result.cxr.coherent`,
`result.characteristic`, `result.brem`, and optional channeling or transition
radiation. Each `SpectralDensity` has `photon_energy_eV` and `density`.
Scalar-detector source density is **photons/(incident electron · eV · sr)**,
without detector response or acceptance weighting.

```python
from pyrite.units import Q_

continuum = result.brem
accepted = result.accepted_spectra(assume_uniform=True)
flux = accepted["cxr"].rate(current=Q_(20, "nA")).to_energy("keV")
flux_table = flux.to_dataframe()  # native CXR grid, photons/(s keV)
native = result.to_dataframe()  # Polars, one row per native energy node
combined = result.combined_cxr()  # CXR + applicable line components; no brem

digest = result.provenance.identity_digest
backend = result.provenance.backend
device = result.provenance.device
resolved_case = result.case
```

`combined_cxr()` adds the applicable line components once; bremsstrahlung
remains separate because its energy grid can differ. Mixed node/bin-mean sums
refuse integration: use `result.integrated_yield()` to integrate native parts
and add their represented yields, preserving uncovered-window metadata.
`accepted_spectra` requires the uniform-density acknowledgment for scalar
source results and uses matching pixel acceptance for observation averages.
`to_dataframe` preserves native samples without interpolation.
`result.dataframe_units()` and `flux.dataframe_units()` return JSON-ready `{column: {"unit": ..., "basis": ...}}` metadata for those
tables without changing their columns. Units are Pint-parsable strings;
`basis` records what Pint cannot, such as photons per incident electron.
Write it next to a CSV or Parquet export when another program must read the
units. Save the identity
digest and software revision with derived plots. For checkpoint analysis and
persistence, see [Working with results](../guides/working-with-results.md).

## Apply detector response explicitly

A scalar `Detector` does not automatically fold its response into the
returned source spectrum. Score a detector response when you need it:

```python
from pyrite.detectors import Timepix3

timepix = pr.Detector(response=Timepix3(thickness_um=500.0, bias_v=100.0))
detected_cxr = timepix.score(
    result.cxr.incoherent.photon_energy_eV,
    result.cxr.incoherent.density,
    scale=1.0,
)
```

`scale` is an explicit conversion factor: choose the appropriate incident
flux, solid angle, and exposure for the quantity you want. See
[Detector response](../physics/detectors/detector-response.md).

## Expand a path-addressed sweep

Use a `Sweep` for a Cartesian product of scalar scene parameters:

```python
scene = pr.Scene(beam, target, detector)
sweep = pr.Sweep(
    base=scene,
    axes={
        "beam.energy_keV": [30.0, 45.0, 60.0],
        "target.tilt_deg": [15.0, 30.0, 45.0],
    },
)
expanded = sweep.expand()  # nine (label, Scene) pairs
cases = sweep.cases()  # nine resolved Monte Carlo cases
```

These methods *construct* cases; they do not run or persist a sweep. For large
studies use [Campaign configuration](campaign-configuration.md) and
[Running on a cluster](../guides/running-on-a-cluster.md).

## Compare HOPG mosaic grades

Vary only the target's catalog grade. The geometry, beam, detector acceptance,
and deterministic mosaic quadrature below match the
[named-profile comparison](../guides/configuration-cookbook.md#compare-hopg-mosaic-grades).

```python
import numpy as np
from scipy.signal import find_peaks, peak_widths

import pyrite as pr
from pyrite.beams import Beam, PointBunch, TransverseSpot
from pyrite.config import CxrReflections, FixedSampling, Numerics, RadiationNumerics
from pyrite.detectors import AngularAcceptance, Detector
from pyrite.geometry import Footprint, Slab


def source_linewidth(energy_eV, density, lo_eV, hi_eV):
    peaks, _ = find_peaks(density)
    peaks = peaks[(energy_eV[peaks] >= lo_eV) & (energy_eV[peaks] <= hi_eV)]
    if not peaks.size:
        return None
    peak = peaks[density[peaks].argmax()]
    _, _, left, right = peak_widths(density, [peak], rel_height=0.5)
    left_eV, right_eV = np.interp([left[0], right[0]], np.arange(len(energy_eV)), energy_eV)
    return right_eV - left_eV


beam = Beam(30.0, transverse=TransverseSpot(fwhm_x_mm=0.001), longitudinal=PointBunch())
target = Slab(
    "hopg",
    thickness_ang=20_000.0,
    tilt_deg=45.0,
    tilt_azim_deg=180.0,
    footprint=Footprint(5.0, 5.0),
    mosaic=True,
)
detector = Detector(
    90.0,
    acceptance=AngularAcceptance(polar_deg=2.016603235051288, solid_angle_sr=0.00123904),
)
sweep = pr.Sweep(pr.Scene(beam, target, detector), {"target.mosaic_grade": ["ZYA", "ZYB", "ZYH"]})
numerics = Numerics(
    sampling=FixedSampling(100, 100),
    radiation=RadiationNumerics(cxr_reflections=CxrReflections(mosaic_route="mc", mosaic_nodes=3)),
)

for label, scene in sweep.expand():
    line = pr.simulate(scene, numerics=numerics).cxr.incoherent
    print(label, source_linewidth(line.photon_energy_eV, line.density, 800, 900))
```

The function uses the strongest local peak in the selected energy window.
Inspect the spectra to verify that the window tracks the same isolated line
for every grade. Width is measured at half prominence and interpolated on the
photon-energy grid. It describes the response-free spectrum within the fixed
angular acceptance. For a measured rocking curve, set `mosaic_fwhm_deg`
instead of `mosaic_grade`. Both selectors are inactive with `mosaic=False`.

## Compare photon energies

Use the [scientific calculators](python-api/calculators.md) in `pyrite.tools`
to compute vacuum CXR line-centre energies without transport. Unlike
`Beam.energy_keV`, this function accepts electron kinetic energy in **eV**.

```python
import numpy as np
from pyrite.tools import photon_energies

angles = np.linspace(20.0, 160.0, 141)
energies_eV = photon_energies(
    ["hopg", "mos2"],
    beam_energy_eV=30_000.0,
    tilt_deg=30.0,
    theta_obs_deg=angles,
)
```

The default broadcast mode retains a leading material axis. Use `mode="grid"`
for a Cartesian product of one-dimensional numerical axes, or pass `hkl=`
for an explicit reflection. This is a kinematic line position, **not** a
prediction of line strength, width, or detected spectrum.

## Separate physical and execution controls

`Physics` chooses physical models; `Numerics` specifies sampling,
discretization, reflection truncation, and local computation. Typed groups
make the distinction explicit:

```python
from pyrite.config import (
    CxrReflections,
    FixedSampling,
    KernelTuning,
    RadiationNumerics,
    TransportNumerics,
)

numerics = pr.Numerics(
    sampling=FixedSampling(cxr_histories=400, brem_histories=200),
    transport=TransportNumerics(energy_model="midpoint", max_dE_frac=0.01),
    radiation=RadiationNumerics(cxr_reflections=CxrReflections(n_families=6)),
    execution=KernelTuning(transport_core="per-electron", cxr_chunk=256, brem_chunk=256),
)
print(numerics.describe_numerics())
```

`TransportNumerics` and `RadiationNumerics` concern numerical accuracy;
`KernelTuning` controls local kernels and batches, **not** a cluster
scheduler. Named local/SLURM/Dask executor profiles are separate: see
[Running on a cluster](../guides/running-on-a-cluster.md). Change one section of
an existing immutable configuration with `dataclasses.replace(numerics,
radiation=...)`. The flat `Numerics` fields and the `with_*()` helpers are
deprecated (see [Numerics sections](python-api/config.md#numerics-sections)).

## Choose adaptive sampling

Use fixed history budgets for reproducible fixed-count runs, or request
adaptive stopping on supported incoherent scalar-detector cases:

```python
from pyrite.config import AdaptiveSampling

adaptive = pr.Numerics(
    sampling=AdaptiveSampling(
        target_rse=0.05,
        min_histories=200,
        max_histories=20_000,
        observables=("cxr", "brem"),
    ),
)
# After simulating with `adaptive`, inspect result.provenance.adaptive_sampling.
```

Adaptive limits are budgets, not promised sample counts; check
`statistics_limited` and the realized counts in provenance. Coherent emission,
pixel detectors, and several advanced transport modes are not eligible.
`AdaptiveSampling` is the only public adaptive policy; budgets count Monte
Carlo histories (transported primary electrons). See
[Adaptive electron counts](../computation/statistical-methods.md#adaptive-electron-counts)
for estimator limitations.

## Reduce line-scoring cost (experimental)

When a few primaries carry nearly all the line yield, roulette spends scoring
time on them and scores the rest with a probability floor:

```python
from pyrite.config import FixedSampling, LineRoulette, VarianceReduction

screened = pr.Numerics(
    sampling=FixedSampling(cxr_histories=4096),
    variance_reduction=VarianceReduction(
        line_roulette=LineRoulette(floor=0.05, keep_fraction=0.1, pilot_histories=128)
    ),
)
# After simulating with `screened`, inspect result.provenance.line_roulette.
```

The estimate stays unbiased for incoherent lines, but the option enters case
identity and its cost gain depends on the case, so measure it before relying on
it. Coherent emission, temporal profiles, channeling, `max_dE_frac > 0`, two-beam
transition radiation and pixel detectors are refused. See
[Line-scoring roulette](../computation/statistical-methods.md#line-scoring-roulette).

## Split rare detector-bound scatters (experimental)

When a few electrons that elastically scatter toward the detector dominate a
tally (for example 5 MeV brem through 1 mm of a light crystal), split them:

```python
from pyrite.config import ConeSplitting, VarianceReduction

split = pr.Numerics(
    variance_reduction=VarianceReduction(cone_split=ConeSplitting())
)  # #203 defaults
# Use ELSEPA elastic scattering and inspect result.provenance["cone_split"].
```

At fixed counts, the weights preserve expected additive intensities.
Each primary plus its weighted copies is one history. Nonlinear quantities
such as the RMS width of a finite run can change. The option enters case
identity, runs on the per-electron CPU core or the FP64 GPU core,
warns below 3 MeV, and refuses cascades, coherent and temporal scoring,
channeling and planar detectors. Measure the gain against a long analog
reference, not a short one. See
[Detector-cone splitting](../computation/statistical-methods.md#detector-cone-splitting).

### Check splitting and roulette together on HOPG

Start with analog scoring. In the [CPU comparisons](../validation/beam-transport/line-scoring-roulette.md#measured-stopping-on-cpu),
analog reached the precision targets fastest at 30 keV. At 300 keV all
four configurations missed two width targets at 128 seeds. Extending
the comparison to 3,072 seeds showed no speedup. Use this example to check
the settings and provenance. Expect a low-gain warning at this energy.

```python
import numpy as np
import pyrite as pr
from pyrite.beams import Beam, PointBunch, Spot
from pyrite.config import (
    ConeSplitting,
    CxrReflections,
    FiberAverage,
    FixedSampling,
    LineRoulette,
    RadiationNumerics,
    VarianceReduction,
)
from pyrite.detectors import EnergyBins
from pyrite.geometry import Slab

scene = pr.Scene(
    Beam(30.0, transverse=Spot(), longitudinal=PointBunch()),
    Slab("hopg", 10_000.0, tilt_deg=30.0, mosaic=True, width=None, height=None),
    pr.Detector(),
)
numerics = pr.Numerics(
    seed=1,
    sampling=FixedSampling(cxr_histories=16, brem_histories=16),
    radiation=RadiationNumerics(
        cxr_reflections=CxrReflections(
            fiber=FiberAverage(cutoff_invang=4, roll_sampling="history"),
            mosaic_route="mc-sampled",
            mosaic_nodes=2,
        ),
        energy_bins=EnergyBins(cxr=np.arange(200.0, 12_000.0, 10.0)),
    ),
    variance_reduction=VarianceReduction(
        cone_split=ConeSplitting(cone_factor=1.0, target_weight=0.05, min_energy_fraction=0.0),
        line_roulette=LineRoulette(
            model="split-primary-two-stratum-v3", floor=0.5, pilot_histories=2
        ),
    ),
)
physics = pr.Physics(bremsstrahlung_model="bremslib", radiative_model="uncoupled")
record = pr.simulate(scene, physics=physics, numerics=numerics).provenance
print(record["cone_split"]["copies"], record.line_roulette["primaries_scored"])
print(record.brem_lattice_share["layers"][0]["reflections"])
```

Each of the 16 incident primaries shares its roll, two tilt draws and
roulette decision with all its copies. The last count covers the full
reflection set used for continuum subtraction. For an analog comparison,
omit `variance_reduction`. For roulette alone, omit `cone_split` and the
`model` argument so that `LineRoulette` uses its default.

Use fixed counts, an explicit bin-mean grid in eV and a scalar detector.
For deterministic tilt quadrature, switch to `mosaic_route="mc"`.
Sampled tilt with fiber requires history roll. For fixed reflections,
replace `fiber=...` with `n_families=2`. Keep coherent emission, temporal
profiles, channeling, cascades and grouped flights off. Durable block
restart requires disabling roulette. Trajectory capture requires disabling
splitting. The [orientation checks](../validation/beam-transport/line-scoring-roulette.md#combined-detector-cone-splitting-experimental)
cover these CPU cases. They establish no GPU performance or turbostratic
model support.

## Skip opaque continuum escape (experimental)

Thick, high-Z targets spend much of their FP64 GPU continuum time on emitters
too deep to escape toward the detector. Drop those escape pieces from the
final BremsLib continuum:

```python
from pyrite.config import AbsorptionPruning, VarianceReduction

pruned = pr.Numerics(
    variance_reduction=VarianceReduction(absorption_pruning=AbsorptionPruning(threshold=1e-8))
)
# Inspect result.provenance.absorption_pruning for admissions and bypasses.
```

A dropped piece transmits at most `threshold` at every scored photon energy,
so the continuum can only drop, by at most `threshold` times the omitted
*unattenuated* source. This is not a relative or per-energy error bound.
Pruning runs only where it was measured to help: FP64 CuPy BremsLib calls with
at least 10⁶ row–photon cells. Other backends, FP32, EEDL and small calls score
the analog continuum and record why. Lines, characteristic, adaptive monitors,
reflection selection and grid certification are never pruned. The option
enters case identity; channeling and photon transport are refused.

Crystal targets spend most of their GPU line time reducing lines that cannot
escape. `AbsorptionPruning(threshold=1e-8, lines=True)` also drops final
incoherent CXR lines whose escape transmission at their resonance energy is
below `threshold`. #1569 measured 2.0–3.6× faster line scoring on 1 mm MoSe2
and W. A dropped line loses less than `threshold` times its unattenuated
area. Only the CuPy backend prunes lines. Selection and line-yield audits
always see every line, and coherent emission, temporal profiles and line
roulette are refused. Catalog
profiles opt in with `pyrite profile numerics absorption-pruning enable
PROFILE` ([campaign configuration](campaign-configuration.md#absorption-pruning)). See
[Absorption-pruning escape bound](../validation/radiation-physics/absorption-pruning-escape-bound.md).

## Line-axis resolution

The automatic CXR line axis defaults to `"sinc-oversampled"`: the measured
sinc-Nyquist step divided by 8, which converges line peak height and FWHM.
When that axis exceeds the point budget, the resolver keeps the ÷8 step only
around the scored lines and the 3 eV maximum spacing elsewhere; the resolved
grid record's `local_axis` says so. If even that axis exceeds the budget, the
run refuses before scoring and names the coarser opt-out, which keeps line area
but not line shape:

```python
from pyrite.config import RadiationNumerics

area_only = pr.Numerics(radiation=RadiationNumerics(line_resolution="sinc-nyquist"))
```

`None` (the default) keeps `"sinc-oversampled"` and leaves case identity
unchanged; an explicit value enters it. `line_resolution` cannot be combined
with an explicit `EnergyBins(cxr=...)` grid. See
[Energy-grid semantics](../physics/radiation-physics/energy-grid-semantics.md).

## Scalar detector acceptance

Use angular spans for a central-direction detector, or physical size and
distance for a flat sensor:

```python
from pyrite.detectors import AngularAcceptance, SensorAcceptance

angular = pr.Detector(
    observation_angle_deg=135.0,
    acceptance=AngularAcceptance(polar_deg=2.0, azimuthal_deg=4.0),
)
finite = pr.Detector(
    observation_angle_deg=135.0,
    acceptance=SensorAcceptance(distance_mm=400.0, width_mm=14.08, height_mm=14.08),
)
```

Scalar scoring uses the central direction; it does not integrate a rapidly
varying radiation pattern over the acceptance. For that use a physical
`PlanarDetector`. See [Detector solid angle](../physics/detectors/detector-solid-angle.md).

## Place a finite filter over detector pixels

A `PlanarDetector` scores angular tiles and can project downstream
attenuation across a pixel grid:

```python
from pyrite.config import AngularSampling, FixedSampling
from pyrite.detectors import PlanarDetector, PlanarPose
from pyrite.geometry import FilterPlate
from pyrite.observations import Observation

pose = PlanarPose.from_observation(distance_mm=400.0, polar_deg=90.0)
pixels = PlanarDetector.timepix3_chip(
    pose,
)
plate = FilterPlate(
    "silicon",
    thickness_mm=0.1,
    size_mm=(7.04, 14.08),
    pose=PlanarPose.from_observation(distance_mm=200.0, polar_deg=90.0),
)
pixel_result = pr.simulate(
    beam,
    target,
    pixels,
    filters=(plate,),
    numerics=pr.Numerics(sampling=FixedSampling(100, 50)),
    observation=Observation(detector="detector", sampling=AngularSampling((2, 2))),
)
image = pixel_result.spatial.image((1_000.0, 10_000.0), component="cxr")
```

`spatial.spectra(pixels=[...])` reads selected pixels without materializing
the full pixel × energy cube. Filters use primary Beer–Lambert attenuation;
they do not model scattered or fluorescent secondary photons. Pixel-centre
rays and finite angular tiles limit spatial/angular accuracy. To model
registered photon counts, configure `Observation.response` and an
`Observation.acquisition`, then use `result.acquire(...)` or
`result.acquisition_image(...)`. See the
[detector model](../physics/detectors/detector-response.md) and
[pixel-count how-to](../guides/detector-observations.md) for acquisition steps
and the linked runnable notebook.

## Compose independent observations

Keep the detector's geometry in a scene and put its readout and numerical
scoring choices in an `Observation`:

```python
from dataclasses import replace

from pyrite.config import AngularSampling, FixedSampling
from pyrite.detectors import IdealPhotonCounter, PixelGrid, PlanarDetector, PlanarPose
from pyrite.observations import Acquisition, Observation

panel = PlanarDetector(
    PlanarPose.from_observation(100.0, 60.0),
    pixels=PixelGrid((16, 16), (0.055, 0.055)),
)
scene = pr.Scene(beam, target, panel)
observation = Observation(
    detector="detector",
    response=IdealPhotonCounter(),
    acquisition=Acquisition.native(exposure_s=1.0),
    sampling=AngularSampling((4, 4)),
    name="counts",
)
controls = pr.Numerics(sampling=FixedSampling(100, 50))
counts = pr.simulate(scene, numerics=controls, observation=observation)

longer_exposure = replace(observation, acquisition=Acquisition.native(exposure_s=2.0))
more_counts = pr.simulate(scene, numerics=controls, observation=longer_exposure)
```

Both calls use the same unchanged scene. `detector="detector"` resolves the
registered geometry; a planar value is also accepted when its geometry matches.
For a virtual angular measurement, use
`Observation(detector=AngularDetector(...))` with `AngularDetector` from
`pyrite.detectors`.
Observation names do not affect digests. Response or acquisition changes retain
compatible source and true-spatial identities, while changed angular sampling
invalidates affected spatial factors. `simulate` performs transport on each
call; persisted observation production can reuse compatible true-spatial factors.
`Sweep.cases(numerics=controls, physics=models, observation=observation)` binds
the same request to every expanded scene without executing transport. Common
run overrides apply before sweep axes; detector references follow each point's
physical geometry. `channeling=` uses the same inherit/override/disable rules.

Legacy Scene run settings and detector response/scorer constructor arguments
remain supported through compatibility adapters. Observation omission inherits
those values; differing explicit settings raise before transport. Starting with
geometry-only detector construction, as above, allows independent requests
without those conflicts.

### Select execution independently

Pass an existing executor without changing the scene or observation:

```python
from pyrite.execution import LocalExecutor

if __name__ == "__main__":
    counts = pr.simulate(
        scene,
        numerics=controls,
        observation=observation,
        executor=LocalExecutor(),
    )
```

The guard allows the batch runner to start CPU worker processes safely.
Omitting `executor` keeps the direct single-case path. Explicit executors
currently require automatic transport-core selection; kernel chunks remain
part of `Numerics`. Scheduler requests are recorded separately in
`result.provenance["execution"]` and do not alter case or observation identity.
See [Scene simulation](../reference/python-api/core.md#scene-simulation) for worker-artifact checks
and distributed-executor requirements.

### Named CLI pixel profiles use the same composition

For a singleton pixel profile, `pyrite run PROFILE --ephemeral --material MATERIAL`
resolves the physical beam, target, detector geometry, and ordered filters into
a physical `Scene`. The named detector's response, acquisition, and angular
sampling become an independent `Observation`; the profile's physics and
numerics are supplied separately to `simulate`. The profile's detector ID
is an observation label, not a source or observation identity field.

This normalization preserves the existing TOML schema, CLI JSON and artifact
contracts, and equivalent per-case numerical values. Batch CLI runs and the
scan app continue to use `build_configured_cases`, which resolves the
configured sweep through the same simulation-composition boundary while
retaining historical sweep ordering and checkpoint identities.

## Reuse bodies as targets and filters

`RectangularBody` defines reusable material and dimensions in **mm**;
`Target` and `Filter` give it different roles and geometry:

```python
from pyrite.detectors import PlanarPose
from pyrite.geometry import Filter, RectangularBody, SubstanceRef, Target

body = RectangularBody(
    substance=SubstanceRef(kind="crystal", key="silicon"),
    size_mm=(10.0, 10.0),
    thickness_mm=0.1,
)
source_target = Target(body=body, tilt_deg=30.0)
window = Filter(body=body, pose=PlanarPose((0.0, 0.0, 50.0)), name="window")
```

For existing flat slabs or stacks, use `Slab`/`Stack` directly. Filters are
primary-attenuation-only; the body does not itself determine the object's
role or placement.

`SubstanceRef(kind="crystal", key="silicon")` selects a catalog crystal;
`kind="medium"` selects a catalog medium. The body describes substance and
dimensions independently of placement. `Target` gives a crystalline body its
source-target orientation; `Filter` places a body downstream with a `PlanarPose`.
Reusing the body shares its material description without coupling these roles.

## Tilt the bunch front and crystal cut

`BunchFrontTilt` specifies a position–time correlation independently of the
beam's propagation direction. `Scene.phase_matched_bunch_front_tilt(...)`
returns a tilt that cancels the calculated transverse phase mismatch for a
particular reflection and observation direction; it does not modify the scene
or establish detector-integrated gain.

```python
from dataclasses import replace

from pyrite.beams import BunchFrontTilt

source = replace(
    beam,
    bunch_front_tilt=BunchFrontTilt(tilt_deg=45.0, azimuth_deg=0.0),
)
```

Supported analytic sources and approximations are described under
[coherent emission](../physics/radiation-physics/coherent-emission.md).

### Crystal cuts

Specify a flat crystal's lattice orientation relative to its surface with
`CrystalCut`, separately from the incident beam angle:

```python
from pyrite.geometry import CrystalCut, Footprint, Slab

cut = CrystalCut(surface_hkl=(1, 0, 1), roll_deg=17.0)
cut_target = Slab(
    "hopg",
    thickness_ang=500.0,
    tilt_deg=30.0,
    footprint=Footprint(5.0, 5.0),
    cut=cut,
)
```

`surface_hkl` (or, alternatively, `beam_uvw`) selects the lattice axis;
`roll_deg` and optional `miscut_deg`/`miscut_azim_deg` refine its orientation.
The cut moves with the slab under `tilt_deg` and `tilt_azim_deg`.
