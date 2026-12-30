# Physics and numerical configuration

Select physical models, sampling and integration settings, and local kernel controls. Scheduler profiles instead belong to `pyrite.execution`.

The entries below use generated docstrings, signatures, and source links. API support and scientific validation are separate contracts.

## Optical measurement

Set `Physics(cherenkov=...)` to an experimental `pyrite.config.Cherenkov`.
The [complete scene and replay example](../../guides/cherenkov-observation.md)
shows the required transport settings, geometry, calibration and optical
result keys. The default `None` keeps the existing transport and spectra.

## Numerics sections

`pyrite.Numerics` is a composition of typed sections (#1947). Each setting has
one owning section:

```python
from pyrite import Numerics
from pyrite.config import (
    FixedSampling,
    KernelTuning,
    RadiationNumerics,
    TransportNumerics,
    VarianceReduction,
)

numerics = Numerics(
    sampling=FixedSampling(cxr_histories=450, brem_histories=100),
    transport=TransportNumerics(energy_model="midpoint", max_dE_frac=0.0),
    radiation=RadiationNumerics(
        cxr_reflections=..., energy_bins=None, line_resolution=None, temporal_profile=False
    ),
    execution=KernelTuning(transport_core="auto", cxr_chunk=None, brem_chunk=None),
    variance_reduction=VarianceReduction(
        line_roulette=None,
        cone_split=None,
        absorption_pruning=None,
        entry_sampling=None,
    ),
    seed=None,
)
```

| Section | Class | Settings |
|---|---|---|
| `sampling` | `FixedSampling` or `AdaptiveSampling` | Monte Carlo history budget |
| `transport` | `TransportNumerics` | `energy_model`, `max_dE_frac` |
| `radiation` | `RadiationNumerics` | `cxr_reflections`, `energy_bins`, `line_resolution`, `temporal_profile`, `cxr_stokes` |
| `execution` | `KernelTuning` | `transport_core`, `cxr_chunk`, `brem_chunk`, streaming, math mode and CUDA launch controls |
| `variance_reduction` | `VarianceReduction` (experimental) | `line_roulette`, `cone_split`, `absorption_pruning`, `entry_sampling` |

An omitted section takes its defaults; change one with
`dataclasses.replace(numerics, radiation=...)`. Sections lower to the same case
fields, so case identity and checkpoints are unchanged. Profile and TOML
numerics keys stay flat and map onto these sections.

Set `RadiationNumerics(cxr_stokes=True, cxr_reflections=CxrReflections(n_families=4))`
for intrinsic PXR/CBS polarization at one scalar observation direction. The
example uses a fixed set of four reflection families. See the
[result fields](results.md#intrinsic-cxr-polarization) for the units and frame.

`Numerics` takes only these sections, `sampling` and `seed`. The flat spellings
(`Numerics(cxr_chunk=...)`, `numerics.cxr_chunk`), the `resolved_transport`,
`resolved_radiation`, `resolved_execution` and `kernel_tuning` views, and the
`with_transport`, `with_radiation`, `with_execution` and `with_kernel_tuning`
helpers were removed in 0.43.0. A removed argument raises `TypeError` naming its
section.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.config.load_physics
   pyrite.config.load_numerics
   pyrite.config.Cherenkov
   pyrite.config.CxrReflections
   pyrite.config.FiberAverage
   pyrite.config.AdaptiveSampling
   pyrite.config.FixedSampling
   pyrite.config.LineRoulette
   pyrite.config.ConeSplitting
   pyrite.config.EntrySampling
   pyrite.config.AbsorptionPruning
   pyrite.config.RadiationNumerics
   pyrite.config.TransportNumerics
   pyrite.config.VarianceReduction
   pyrite.config.Timepix3ResponseNumerics
```

(angular-sampling-and-legacy-kernel-controls)=
## Angular sampling

`AngularSampling` is the advanced-stable semantic alias for `PixelScorer`;
it controls angular quadrature, independently of physical detector geometry.
See the [observation request](observations.md#measurement-requests) for composition.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :template: autosummary/public-alias.rst
   :nosignatures:

   pyrite.config.AngularSampling
```

### Experimental finite-source slit sampling

Pass `SlitSampling.from_beam(beam, target)` to `Observation(sampling=...)`
for a pixelated detector behind a physical `Slit`. It reads one flat slab
and a collimated Gaussian or point beam. Widths and normal depths are in mm,
tilt and azimuth in degrees. Surface emission is the default. A separately
prescribed rectangular source takes `uniform_size_mm=(width_x, width_y)`
and matching slab angles. It changes downstream weights only.

Use nearest-tile reconstruction. The number of directions is the product of
the tile count and the source-node count. See the
[convergence example](../../guides/flat-field-spectrometer.md#include-a-finite-emitting-spot)
and [model limits](../../physics/detectors/detector-solid-angle.md#resolved-entrance-slit).

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.config.SlitSampling
```

## Advanced local kernel controls

`KernelTuning` is the `Numerics(execution=...)` section. It selects local
kernel controls; executor scheduling is documented in
[execution and scheduling](execution.md).

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :template: autosummary/public-alias.rst
   :nosignatures:

   pyrite.config.KernelTuning
```

`TransportKernelTuning` (experimental) is `KernelTuning.transport`: the CUDA
transport schedule, continuation row quantum, electron launch batch, device
scratch budget (`scratch_mib`) and launch threads per block (`kernel_threads`)
for in-process runs. It takes precedence over `PYRITE_MC_TRANSPORT_SCHEDULE` and
`PYRITE_MC_ELECTRON_BATCH_MAX` and never changes case identity or results.
Its `precision` field (`"fp64"`, `"mixed"`, or `None` for
`PYRITE_MC_TRANSPORT_PRECISION`, then the `mixed` default; #838) selects the exact CUDA kernel's
arithmetic. It changes trajectories at rounding scale, is recorded in run
provenance as `transport_precision`, and stays out of case identity.

`KernelTuning.math` (`"fast"`, `"reproducible"`, or `None` for `PYRITE_MATH`, then the
`numerics.math` config key, then `reproducible`; #1468) selects the floating-point math mode.
Use `KernelTuning(math="fast")` to opt into approximate arithmetic for
[final CPU spectra](../../repo-design/compute/cpu-fast-math.md#final-cpu-spectra)
and eligible CUDA and ROCm [line](../../repo-design/compute/gpu-algorithms.md#fast-line-scoring)
and [FP64 continuum](../../repo-design/compute/gpu-algorithms.md#fast-continuum-scoring) spectra.
This retains the requested energy axes. Check weak lines and narrow features against
`math="reproducible"` before relying on them. Fast mode and its kernel generation
enter case identity. Read the mode used by a run from
`result.provenance["math"]["mode"]`. See
[Floating-point math mode](../../repo-design/compute/math-mode.md).

Pass the following configuration as `numerics=` to `pyrite.simulate`.

```python
from pyrite import Numerics
from pyrite.config import KernelTuning

numerics = Numerics(execution=KernelTuning(math="fast"))
```

To share a [math setting](../../repo-design/profile-settings.md#math-mode)
with a profile, create a preset with `pyrite numerics create accelerated --math fast`
and attach it with `pyrite profile set PROFILE --numerics accelerated`.
`pyrite.config.load_numerics("accelerated")` returns a `Numerics` with
`execution.math == "fast"`. A profile override affects only that profile.

`KernelTuning.cxr_threads` and `KernelTuning.cxr_energies_per_block`
(experimental) select the CUDA CXR line-reduction launch: threads per block
and energy nodes per block. They regroup the float sum only and never enter
case identity.
`KernelTuning.stream_block_electrons` (experimental, positive integer or
`None`) opts `pyrite.simulate` into live streamed scoring in whole-electron
blocks; see [Stream spectra in electron blocks](../../guides/streamed-scoring.md).
It never enters case identity; spectra agree with the default path to rounding.
`KernelTuning.stream_spill_dir` (path or `None` for `pyrite-line-grid-spill/`
under `tempfile.gettempdir()`) and
`KernelTuning.stream_spill_mib` (non-negative integer MiB or `None` for a quarter of available host memory, at least 2048;
`0` always spills), both experimental, set where and above what evidence size
the streamed automatic line-grid pass spills to disk. They require a streaming
control, leave the grid bitwise unchanged and never enter case identity.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.config.TransportKernelTuning
```
