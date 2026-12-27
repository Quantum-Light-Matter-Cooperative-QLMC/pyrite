# Results and analysis

Inspect computed spectra, provenance, acquired counts and analysis reductions. `pyrite.results` is the canonical conceptual owner; historical root aliases remain supported.

The entries below use generated docstrings, signatures, and source links. API support and scientific validation are separate contracts.

## Computed outputs

Use `pyrite.results` for computed values. Historical root object pages remain linked here to preserve their published URLs; those root spellings retain compatibility. See [core simulation](core.md) for `Result` creation.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.PixelMetadata
   pyrite.PixelRayMap
   pyrite.SpectralFactors
   pyrite.SpatialResult
   pyrite.Result
   pyrite.Provenance
   pyrite.CxrSpectra
   pyrite.SpectralDensity
   pyrite.results.SpectralYield
   pyrite.results.BinnedSpectrum
   pyrite.results.TotalSpectrum
   pyrite.results.TemporalIntensity
   pyrite.results.directional.DirectionalSpectrum
```

## Optical window

`Result.optical` is `None` unless the [disk measurement](../../guides/cherenkov-observation.md)
is selected. The matching plane shares this mapping through
`Result.spatial.optical`. Integrate `cherenkov_internal`, `optical_joint`
or `collected` separately over `energy_eV` to get photons per incident
primary. The window already includes its angular and area acceptance.
`optical_detected` reports the calibrated pulse. See the
[stored fields and units](../../repo-design/storage/result-schema.md#optical-measurement).

## Intrinsic CXR polarization

`result.cxr.incoherent_stokes` and `result.cxr.coherent_stokes` are
optional arrays with one row per CXR energy node and columns `I, Q, U, V`.
The units are photons per incident electron per eV per sr. The arrays
describe the kinematic PXR and CBS fields with their interference. Other
sources, including diffracted bremsstrahlung, are outside these arrays.
Checkpoint line records use `spec_stokes` and `spec_coherent_stokes`.

`pyrite.radiation.mc_cxr_spectrum(..., stokes=True)` returns these columns
directly. Supply one reflection to isolate its line, or select
`stokes="pxr"` or `stokes="cbs"` to isolate a mechanism's diagonal
contribution. For the analyzer axes and sign conventions, see
[Intrinsic CXR Stokes parameters](../../validation/radiation-physics/cxr-stokes-output.md).

## Acquired counts

`AcquisitionBatch` holds computed expected/realized counts; it is not an
acquisition request. Use `pyrite.results.AcquisitionBatch`. The root and
`pyrite.observations` compatibility imports remain identical and advanced-stable.
Quantity acquisition views below remain experimental and opt-in.

See the [generated acquisition result reference](../../_autosummary/pyrite.observations.AcquisitionBatch.rst).


## Advanced reductions and compatibility analysis

These advanced-stable operations inspect computed results. `Analysis` and `Settings` retain the compatibility presentation and dictionary-analysis contracts described [below](#result-analysis); persistence services belong to [storage](storage.md).

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.Analysis
   pyrite.results.Settings
   pyrite.results.records
   pyrite.results.filter_results
   pyrite.results.select_results
   pyrite.results.sweep_values
   pyrite.results.best_azimuth
   pyrite.results.cxr_metrics
   pyrite.results.radiation.radiation_band_metrics
   pyrite.results.summary_table
```

## Experimental quantity views

`DirectionalSpectrum` above and these explicit quantity views are experimental.
Quantity views leave numeric arrays and persisted records unchanged. Their experimental status does not change the support of the source result types.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.results.QuantifiedSpectrum
   pyrite.results.QuantifiedDirectionalSpectrum
   pyrite.results.QuantifiedApertureSpectrum
   pyrite.results.QuantifiedSpatialSpectrum
   pyrite.results.QuantifiedSpatialImage
   pyrite.results.QuantifiedAcquisitionBatch
```

## Result analysis

Single simulations return `Result`; resumable campaigns store result mappings
in [component checkpoints](../../repo-design/storage/dataset-identity-and-storage.md).
`Settings` is the compatibility surface for checkpoint analysis. `Analysis`
holds presentation controls and legacy conversions; `simulate` does not
consume it.

## Read pixel geometry with units

`spatial.pixel_metadata(pixels=[(row, column), ...])` returns
`pyrite.results.PixelMetadata` in selection order. Its `local_position`,
`center`, `distance` and `path_length` properties return quantities in mm;
`polar` and `azimuth` return degrees, and `solid_angle` returns sr. For example:

```python
assert result.spatial is not None  # Result from a planar-detector scene.
metadata = result.spatial.pixel_metadata(pixels=[(0, 0)])
position_cm = metadata.center.to("cm")
polar_rad = metadata.polar.to("radian")
acceptance = metadata.solid_angle
```

Each property returns a fresh array through the shared Pint registry. Shapes,
lab/detector frames and filter order match the numeric fields documented on
`PixelMetadata`. Unit conversion does not change acceptance or photon scoring.
Directions, pixel coordinates and tile indices remain numeric; angle conversion
does not create a density Jacobian. Existing unit-suffixed fields and stored
observations remain numeric. Pint loads on quantity access only.

## Convert spectral display units

`SpectralDensity.quantify()` and the experimental
`DirectionalSpectrum.quantify()` return independent quantity views. Call
`.to_energy("keV")` to convert energy nodes and their density together:
per-keV density is 1000 times per-eV density, preserving the integrated yield.
The numeric source fields and legacy tables keep their existing units.

Directional views retain `(angle, photon_energy)` axis order, component identity,
and a copied `supported` mask. `view.angle.to("radian")` converts angular point
coordinates; density remains per steradian. Angles are not solid-angle bins.
These views perform no current, exposure or acceptance normalization and retain
unsupported NaNs. Array read-back returns fresh copies; case and provenance
remain on the numeric source. Reconstruct views after loading numeric results.
See the [output contract](../../repo-design/quantity-output-contract.md) for
measure and normalization details.

## Combine all radiation families on a common energy grid

`Result.total_spectrum()` conservatively rebins one CXR mode, bremsstrahlung,
and any calculated characteristic, channeling and transition radiation onto
explicit target edges. It integrates node-sampled linear interpolants and
uses exact overlap for native bin means, rather than interpolating all
components as point samples. Coherent and incoherent CXR are alternatives,
not additive contributions. The experimental `TotalSpectrum` carrier
preserves each family's represented mass, coverage and cropped tails.

```python
import numpy as np
from pyrite.units import ureg

edges = np.linspace(0.1, 3.7, 3601) * ureg.keV
summed = result.total_spectrum(edges, boundary="clip")
# By default, bins not fully covered by every family are NaN.
view = summed.quantify().to_energy("keV")
# For a deliberately partial plot, request only represented emission:
available = summed.quantify(represented=True).to_energy("keV")
ax.stairs(
    available.density.magnitude, available.photon_energy_edges.magnitude, label="Total represented"
)
```

Use `boundary="raise"` (the default) to refuse any target window outside a
family's declared support. With `boundary="clip"`, `summed.fully_supported`
is a per-bin mask across **all** included families; `summed.components`
provides the original per-family `BinnedSpectrum` diagnostics. The represented
view divides available mass by the full target-bin width; it never establishes
zero emission beyond support. Bins with no family coverage remain NaN.
`summed.total` includes the cropped `below` and `above` yields, and agrees
with `result.integrated_yield()["total"].total` up to numerical roundoff.

To plot the accepted photon rate, explicitly supply mean current and, for
scalar source densities, acknowledge the uniform angular approximation:

```python
rate = (
    result.accepted_total_spectrum(
        edges,
        boundary="clip",
        represented=True,
        assume_uniform=True,
    )
    .rate(current=mean_current)
    .to_energy("keV")
)
ax.stairs(rate.density.magnitude, rate.photon_energy_edges.magnitude, label="Total represented")
```

For a planar observation average, matching acceptance is applied without
replaying transmission. Neither method applies detector response or exposure,
and neither includes the separate photon aperture tally. Unit conversion
changes the density as well as the energy edges. For integrated totals only,
prefer `Result.integrated_yield()` without resampling.

## Binned photon-aperture histograms

`PhotonContinuumTally.quantify()` and `PhotonEventTally.quantify()` return an
experimental `pyrite.results.QuantifiedApertureSpectrum`. This is a distinct
**bin-mean** histogram, not a node-sampled spectrum. Its `photon_energy_edges`
contain N+1 boundaries; `bin_widths`, `density`, `direct_density` and
`redistributed_density` have N elements. Convert with `.to_energy("keV")`:
energy edges and widths shrink by 1000 and densities grow by 1000, but
`counts` (the in-range integral per bin) are invariant.

`detected_counts` includes `unbinned_counts` (out-of-range events), which are
never redistributed into reported bins. Counts are dimensionless Pint values
with explicit `count_basis="photons_per_incident_electron"` metadata, **not**
electric charge or a beam-current rate. The view is already
`normalization="aperture-integrated"` and has no per-steradian measure; it does
not reapply detector acceptance. The numeric tally and the existing
`Result.aperture_dataframe(current_nA=...)` are unchanged, as are checkpoint
identities and optional event relaxation-energy budgets.

## Selected pixel spectra

`SpatialResult.quantify_spectra(pixels=[(row, column), ...])` (or `region=...`)
returns an experimental `QuantifiedSpatialSpectrum` with native energy nodes,
`(pixel, photon_energy)` density, an ordered `pixel_coordinates` array and the
component's declared `sampling`; `bin-mean` views add `photon_energy_edges`.
Unlike source and directional spectra, each pixel spectrum has **already been
multiplied by pixel solid angle** and filter transmission. Its dimensional
measure is therefore `1/energy`, **not** `1/energy/sr`; the semantic metadata
is `normalization="pixel-accepted"` and `count_basis="photons_per_incident_electron"`.

```python
view = result.spatial.quantify_spectra(pixels=[(0, 0)], component="cxr")
converted = view.to_energy("keV")
# Both view.density and converted.density are per incident electron and pixel.
# The per-keV density is 1000 times the corresponding per-eV density.
```

`measured=True` applies the detector response exactly once, when selecting
spectra; `.to_energy()` only changes presentation units. Both the original
numeric spectrum and detached quantity view remain independent. This method
materializes **only the requested pixels**, never a full detector × energy cube.
Integrated `SpatialResult.image()` yields remain numeric and distinct from
registered acquisition counts; both now offer independent quantity views.

## Spectra by detector row

`energy_eV, rows = result.spatial.row_spectra(component="cxr")` sums the
accepted spectra over local x in bounded pixel chunks. The output has shape
`(ny, n_energy)` in photons per incident electron per eV, ordered from
negative to positive local y. It includes solid angle and transmission.
The component retains its native energy sampling. The reduction applies
neither exposure nor detector response.

For a slit aligned along y, each row feeds one strip of the
[flat-field spectrometer image](../../guides/flat-field-spectrometer.md).

## Integrated pixel images

`SpatialResult.quantify_image((low_eV, high_eV), component="cxr")` performs the
same window integration as numeric `image()` and returns a detached
`QuantifiedSpatialImage`. Its `photon_yield` is a `(row, column)` Pint
**dimensionless** array, with `count_basis="photons_per_incident_electron"` and
`normalization="pixel-accepted"`. The per-pixel solid angle and transmission
have already been applied; there is no remaining per-eV or per-sr density.

`photon_energy_window` gives the requested inclusive node-selection bounds,
not interpolated bin edges. Calling
`.to_energy("keV")` converts **only** these bounds: integrated pixel yields,
response application and beam normalization do not change. `measured=True`
applies the existing detector response exactly once during numeric scoring.
This is a **per-primary photon yield** image, not an exposure-normalized
registered-count image. The legacy `image()` array remains unchanged.

## Acquired pixel counts

`AcquisitionBatch.quantify()` returns a detached experimental
`QuantifiedAcquisitionBatch` view with measured-energy **bin edges** and
counts over an **acquisition exposure**, not per-primary yields, rates or
per-energy densities. `expected_counts` and optional `realized_counts` remain
separate; `counts` selects already-realized values if present. `total_counts`
sums reporting bins only. Underflow, overflow and below-threshold channels
remain separate per pixel.

```python
view = result.acquire(pixels=[(0, 0)]).quantify()
kev = view.to_energy("keV")
# Energy edges and widths convert; registered counts remain identical.
```

The snapshot preserves pixel selection, source components, observation digest
and original stochastic draws. Display conversion neither scores nor redraws
photons. The numeric acquisition and persistence schemas remain unchanged.
See the [output contract](../../repo-design/quantity-output-contract.md).

## Pixel count result alias

`PixelCountResult` is the advanced-stable alias for `AcquisitionBatch` returned
by pixel acquisition. Measurement requests remain under
[`pyrite.observations`](observations.md).

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :template: autosummary/public-alias.rst
   :nosignatures:

   pyrite.results.PixelCountResult
```
