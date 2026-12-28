# Model a private flat-field spectrometer

Forward-model a scored spectrum through an entrance slit, a flat-field grating
and a greateyes ALEX-s 2k512 CCD, keeping restricted vendor data in a private
catalog layer. Use an analytic slit kernel for a single spectrum or
[resolve the entrance slit by row](#resolve-the-entrance-slit-by-row)
to keep angular structure. Both use a flat focal plane without ray tracing.
The model's scope and limits are in the
[grazing-incidence grating note](../research/instrumentation/grazing-grating.md).

Every number below is illustrative. Put your vendor's values only in your
private layer.

## 1. Put the grating and its curves in the private layer

Set up the user layer as described in
[private instrument catalogs](../reference/catalogs-and-workspaces.md#private-instrument-catalogs),
then add the grating record with its mount at the two band ends:

```toml
# instrument-catalog/gratings/lab-ff.toml
label = "Lab flat-field grating"
groove_density_per_mm = 1000
order = 1
order_convention = "sum"        # or "difference"; PyRITE maps it to its own sign
efficiency_curve = "lab-ff-efficiency"

[mount]
r_mm = 300.0                    # slit to grating
alpha_deg = 86.0
band_nm = [6.0, 24.0]
beta_deg = [-82.55, -76.80]     # diffraction angles at the band ends
beta_H_deg = -86.5              # focal-plane normal
r_H_prime_mm = 280.0            # grating to focal plane, along that normal
focal_plane_length_mm = 28.56
```

The efficiency curve is the vendor's **absolute** efficiency, coating included,
in `curves/lab-ff-efficiency.csv` or `.toml` with `quantity = "efficiency"`
and `confidential = true`. The file format is in the
[schema reference](../repo-design/materials-catalog-schema.md#instrument-curves-and-gratings).

## 2. Check the mount against its table

```python
from pyrite.detectors.grating import Grating

grating = Grating.from_catalog("lab-ff")
print(grating.mount_residuals())
```

`beta_error_deg` compares the grating equation with the tabulated band-end
angles; `focal_plane_length_rel_error` compares the computed band-end
separation on the focal plane with the tabulated length. Small residuals
(below about 0.05° and 1 %) confirm the order sign, angle convention and
focal-plane geometry. To keep this check in your tests without committing
data, run PyRITE's own check with
`PYRITE_INTERNAL_USER_CATALOG=<layer> PYRITE_INTERNAL_GRATING=lab-ff`.

## 3. Form the ALEX-s image

`photons_per_eV` is the photon spectrum entering the slit during the exposure:
a scored source spectrum multiplied by the slit's accepted solid angle, the
beam rate and the exposure time.

```python
import numpy as np

from pyrite.detectors import AlexS
from pyrite.detectors.grating_image import (
    AlongSlitSpread,
    SlitImage,
    alexs_spectrometer_image,
)

response = AlexS(readout_rate_hz=1.0e6, gain_mode="standard")  # QE fallback
slit = SlitImage(width_mm=0.02, resolving_power=500.0)
astigmatism = AlongSlitSpread(energy_eV=(60.0, 200.0), height_mm=(15.0, 25.0))

frame = alexs_spectrometer_image(
    energy_eV,
    photons_per_eV,
    grating,
    response,
    slit,
    exposure_s=10.0,
    along_slit=astigmatism,
    rng=np.random.default_rng(1),
    shot_noise=True,
    read_noise=True,
)
frame.adu  # (515, 2048) ADU
frame.row_summed()  # 1D dispersion-axis view
```

Take the astigmatic height `H(λ)` from the vendor's spot diagrams, or pass
`AlongSlitSpread(capture_fraction=...)` when the vendor tabulates the captured
fraction. Energies outside the efficiency curve or the spread table are not
delivered: tabulated data are never extrapolated.

Without a digitized QE curve, `AlexS` uses the Beer-Lambert model with the
datasheet 15 µm epitaxial layer, an approximation. Once the curve is in the
layer, reference it from the detector record (`response.qe_curve`) and lower
the detector with `physical_detector_from_config(row, curves=catalog.curves)`,
or pass `AlexS(qe=TabulatedEfficiency.from_catalog("lab-ccd-qe"))`.

## 4. View the source directly

Without a grating, the ALEX-s can score the source through the pixelated
detector path:

```python
from pyrite.detectors import AlexS, PlanarDetector, PlanarPose

pose = PlanarPose.from_observation(500.0, 90.0, 0.0, 0.0, (0.0, 0.0))
detector = PlanarDetector.alexs_2k512(pose, response=AlexS())
```

`SpatialResult.image(..., measured=True)` then returns noise-free ADU per
incident electron. The ALEX-s integrates charge, so it cannot drive a
photon-counting `[acquisition]`; frame noise comes from
`pyrite.detectors.alexs_response.alexs_frame`.

## Resolve the entrance slit by row

Use this alternative when the source spectrum varies with angle. Run the
block independently of the private catalog example. It uses an illustrative
30 µm opening, a 50 nm graphite target, a synthetic mount and the fallback
ALEX-s response. Four histories exercise the workflow. They cannot establish
the expected signal or resolution of a real instrument.

The slit centre is 100 mm from the source. Its downstream face is at
100.025 mm. A virtual plane at 100.03 mm samples three columns across the
opening and five rows along it, plus a border on the jaws and ends. At zero
roll, local x follows the polar tangent. Set the same roll on both poses.

```python
import numpy as np
from scipy.constants import elementary_charge

import pyrite as pr
from pyrite.beams import PointBunch, PointSpot
from pyrite.config import AngularSampling, FixedSampling, RadiationNumerics
from pyrite.detectors import AlexS, EnergyBins, PixelGrid, PlanarDetector, PlanarPose
from pyrite.detectors.grating import FlatFieldMount, Grating
from pyrite.detectors.grating_image import alexs_spectrometer_image
from pyrite.geometry import Footprint, Slab, Slit
from pyrite.observations import Observation

beam = pr.Beam(30.0, transverse=PointSpot(), longitudinal=PointBunch())
target = Slab(
    "hopg",
    thickness_ang=500.0,
    tilt_deg=82.0,
    tilt_azim_deg=180.0,
    footprint=Footprint(5.0, 5.0),
)
entrance = Slit(
    "tungsten",
    thickness_mm=0.05,
    size_mm=(4.0, 6.0),
    pose=PlanarPose.from_observation(100.0, 90.0, roll_deg=0.0),
    width_mm=0.030,
    length_mm=2.5,
)
pixels = PixelGrid(shape=(7, 5), pitch_mm=(0.5, 0.010))
plane = PlanarDetector(PlanarPose.from_observation(100.03, 90.0, roll_deg=0.0), pixels=pixels)
scene = pr.Scene(beam, target, plane, filters=(entrance,))
observation = Observation(detector="detector", sampling=AngularSampling(pixels.shape))
grid = EnergyBins(cxr=np.linspace(130.0, 180.0, 501))
numerics = pr.Numerics(
    radiation=RadiationNumerics(energy_bins=grid),
    sampling=FixedSampling(4, 4),
    seed=17,
)
result = pr.simulate(scene, observation=observation, numerics=numerics)
energy_eV, rows = result.spatial.row_spectra(component="cxr")

grating = Grating(
    1000.0,
    np.deg2rad(86.0),
    mount=FlatFieldMount(300.0, 280.0, np.deg2rad(-86.5)),
)
exposure_s = 10.0
primaries = beam.rep_rate_hz * exposure_s * beam.bunch_charge_pc * 1e-12 / elementary_charge
frame = alexs_spectrometer_image(
    energy_eV,
    rows * primaries,
    grating,
    AlexS(),
    exposure_s=exposure_s,
    row_edges_mm=np.linspace(-1.75, 1.75, pixels.shape[0] + 1),
    dark=False,
)
print(frame.adu.shape, frame.expected_photons.sum())
```

The frame has 515 rows and 2048 dispersion columns. Inspect
`frame.expected_photons` for the mean absorbed signal and `frame.row_summed()`
for the integrated ADU spectrum. Replace the synthetic grating with
`Grating.from_catalog("lab-ff")` and supply your measured QE when available.

- **Normalization.** The slit-plane rows already include pixel solid angle
  and all filter transmission. Multiply by the incident electron population
  once. Keep the slit plane response-free and omit `SlitAcceptance`,
  `SlitImage` and `AlongSlitSpread` in this path.
- **Sampling.** Resolved spectra require positive, uniformly spaced energy nodes. The
  dispersion Jacobian is a finite difference. Check convergence in energy,
  particularly for narrow lines. Avoid passing bin means or mixed samples
  as node densities. Use one angular tile per pixel as a reference. A single
  tile across the opening loses angular structure even on a fine pixel grid.
  Refine pixel pitch and angular tiles together until line area, centroid
  and width stabilize in each row.
- **Projection.** The example assumes unit magnification along the slit.
  Supply the projected strip edges in increasing focal-plane mm, centred
  on the CCD origin. Light outside the active height is lost. Omitting
  `row_edges_mm` stretches the strips over the full sensor height. Set
  `center_mm` to a fixed dispersion coordinate to compare different runs.
- **Grating acceptance.** A second `Slit` can approximate the projected
  clear aperture of the grating. Put both bodies in `Scene.filters`, move
  the virtual scoring plane just beyond the second, and scale its pixel
  pitch with distance to keep the same angular field. Map the resulting
  rows back to the entrance slit before applying the optical magnification.
  Use a dispersive order with a monotonic energy-to-position map.
- **Limits.** This ideal mapping preserves row-dependent line shapes and
  sums the spectra across the opening. It omits the position-dependent
  displacement of each column in the slit image, astigmatic mixing between
  rows and wave propagation. This example uses a point source. See
  [slit transmission and sampling](../physics/detectors/detector-solid-angle.md#resolved-entrance-slit)
  for the physical assumptions.

## Include a finite emitting spot

Use `SlitSampling` when the spectrometer sees different parts of a
collimated beam through the opening. The following continues the example
above with Gaussian lab-plane FWHM values in mm. It approximates emission
at the entrance face of the crystal. The default observation keeps its
point source even when electron transport has a finite spot.

```python
from pyrite.beams import TransverseSpot
from pyrite.config import SlitSampling

beam = pr.Beam(
    30.0,
    transverse=TransverseSpot(0.12, 0.08),
    longitudinal=PointBunch(),
)
scene = pr.Scene(beam, target, plane, filters=(entrance,))
sampling = SlitSampling.from_beam(beam, target, angular_shape=pixels.shape, source_shape=(3, 3))
observation = Observation(detector="detector", sampling=sampling)
result = pr.simulate(scene, observation=observation, numerics=numerics)
energy_eV, rows = result.spatial.row_spectra(component="cxr")
print(rows.shape, sampling.opening_fraction(entrance, entrance.pose.normal))
```

Pass the new `rows` to the same frame calculation. The second printed
value is the probability that an emitted ray travelling along the slit
normal clears the opening. It omits leakage and bypass. **Do not multiply
the rows by it.** The simulation already weights each pixel by the source
probability, solid angle and transmission through the actual material.

- **Spot and depth.** Use `depth_mm` for a uniform range of normal depths
  starting at the surface. Explicit `depth_mm=None` uses the entire slab.
  Check that the beam footprint and paths fit the sample. For an absorbing
  slab, compare the escape depth with the projected spot before choosing
  a source range. Energy-dependent emission depth and position-dependent
  spectra require a more detailed model.
- **Convergence.** Compare adjacent odd and even `source_shape` orders
  (lab y, x), then refine the pixel grid, tile grid and `depth_nodes`.
  For a narrow slit ahead of a distant pixel, first try
  `sampling = sampling.with_slit_edges(entrance, plane.pose.center_mm)`
  before constructing the observation. This inserts integration boundaries
  at the two jaw faces for the central ray bundle. Check other rows too.
  Each added interval increases the number of evaluated directions.
- **Which plane.** A pixel row represents a strip on the chosen detector
  plane. With a finite source there is no single magnification that turns
  a distant pupil row back into a slit row. Keep the scoring plane close
  to the entrance slit when its rows feed the CCD. A downstream grating
  can still clip that illumination. This workflow does not trace photons
  through the grating or predict astigmatic losses.

For dispersion along the scattering plane, use the polar tangent across
the gap and orient the long axis parallel to the grooves. Rotate both
poses together if the instrument is rolled. Compare the projected source
rms width divided by source distance with the gap divided by that distance.
The single-slit first-minimum scale $\lambda/w$ concerns illumination of
the grating. Applying it again as an independent CCD blur can double-count
diffraction. Check the illuminated groove count and the projected slit
image against pixel pitch. See [Howells, X-Ray Data Booklet section 4.3D following
Eq. (23)](https://xdb.lbl.gov/Section4/Sec_4-3.pdf#page=8).
