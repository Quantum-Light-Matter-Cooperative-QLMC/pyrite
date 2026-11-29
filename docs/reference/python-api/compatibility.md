# Compatibility and canonical imports

The public API's stability classifications and canonical owner paths are
governed by `api-surface.toml`. Domain namespaces are preferred for specialized
classes; curated root imports remain supported as documented.

See the [experimental API lifecycle](../experimental-api.md) for shorter-lived contracts.

Aliases are object-identical to their canonical implementations; a new spelling
does not modify serialized values, numerical defaults, or physical validation.

Stable and advanced-stable compatibility follows
semantic versioning: removal or an incompatible change requires a documented
deprecation or a major release. Unlisted public objects are provisional.
Entries labeled experimental follow the shorter compatibility contract in the
[experimental API lifecycle](../experimental-api.md), which also records
domain owners, bounded feature contracts, and promotion criteria. Selected
experimental interfaces are discoverable under `pyrite.experimental.radiation`,
`pyrite.experimental.observations`, and `pyrite.experimental.quantum`.
Underscore-prefixed names, CLI callbacks, app launchers, remote orchestration,
developer tools and compatibility-only re-exports are internal.

## Canonical domain imports

New code can import the supported beam, geometry, and configuration objects
from their owning domains. The package-root aliases remain supported and are
**identical objects**; no physics defaults, serialization, or caching behavior
changes when choosing these imports.

```python
from pyrite.beams import Beam, TransverseSpot, LongitudinalDistribution
from pyrite.geometry import Target, Slab, CrystalCut, RectangularBody, FilterPlate
from pyrite.config import Physics, Numerics, AngularSampling, load_physics
from pyrite.detectors import AngularDetector, PlanarDetector, PixelGrid, PlanarPose
from pyrite.detectors import Timepix3Response, IdealPhotonCounter
from pyrite.observations import Acquisition, Observation, PixelSampling, ObservationPlan
from pyrite.quantum import Channeling, TransverseStateSpec
```

The **detectors** namespace owns virtual angular acceptance, physical pixel
geometry, and response models. `AngularDetector` is a semantic alias for the
legacy scalar `Detector`; `Timepix3Response` and `EagleXOResponse` are aliases
for existing response implementations, not new physical models. The
**observations** namespace owns immutable measurement requests (`Observation`,
`Acquisition`) and retains supported legacy plans and resolved types.
`pyrite.config.AngularSampling` is the immutable numerical scoring policy
formerly named `PixelScorer`; changing its `angular_shape` does *not* change
physical `PixelGrid.shape`. `pyrite.geometry.FilterPlate` owns the passive
filter plate role while the old detector import remains supported. Computed
`AcquisitionBatch` values canonically belong to `pyrite.results` (also
available as the descriptive `PixelCountResult` alias), with the older
observation/instrument imports preserved. These are object-identical
aliases: cache payloads, class pickle paths and numerical defaults do not change.

`Timepix3Response` supports the independent immutable
`pyrite.config.Timepix3ResponseNumerics` policy via its `numerics=` constructor
argument. Its four historical flat fields remain readable and constructible;
the underlying value and response identity are unchanged. Passing inconsistent
flat and grouped settings raises an error. `NativeBinnedResponse` is an optional
measured-energy-bin interface; a continuous `DetectorResponse.score()` alone
does not guarantee native bins. Event-level photon readout/digitization remains
a separate future capability, not implied by the factorized scorer.
A detector with a response and an `Acquisition` can request expected or
realized counts; intrinsic spectra remain photons/(incident electron eV sr),
whereas pixel-integrated and acquired results have different acceptances and
normalizations (see the [spectral observables](../../physics/radiation-physics/spectral-observables.md)).

The [quantum API contracts](../quantum-api.md) documents portable specs, runtime
states, configuration, solver results, and experimental diagnostics through
`pyrite.quantum`. Existing quantum imports retain object identity, serialization,
and production admission.

Other namespaces retain their existing documented import paths. In particular,
`pyrite.config.KernelTuning` selects *local kernel controls* and is the **same
class** as `pyrite.config.ExecutionConfig` (retained for compatibility).
`Numerics(execution=KernelTuning(...))` and `with_kernel_tuning(...)` preserve
the historical lowering. This is not a scheduler profile
(`pyrite.execution.ExecutionProfile`). See the
[configuration ownership policy](../../repo-design/configuration-resolution.md#physics-numerics-and-kernel-tuning-702).
`pyrite.config.PhotonTransport` is experimental. See the
[API namespace policy](../../development/api-policy.md) for ownership and stability.

## Deprecated spellings

Removal dates live in `pyrite._util.deprecations`.

| Removed | Replacement | Notes |
| --- | --- | --- |
| `"off"` for `Physics` fields, profile and preset TOML, `[channeling] model`, and `--channeling-model`, `--transition-radiation`, `--pair-production-model`, `--secondary-threshold-ev` (deprecated in 0.36.0, removed in 0.38.0) | `"none"` / `none` | #1242. Results, checkpoints and `Settings` records that hold `off` still load with unchanged identity. |
| `AdaptiveSampling(block_histories=N)`, catalog `block_histories`, `--block-histories` (deprecated in 0.36.0, removed in 0.38.0) | omit it; transport chunks are sized automatically | #1253: checks fall on decision points (`decision_growth`); the value never changed decisions, counts, output or identity, and stored policies holding `block_electrons` load without it. Positional arguments after `max_histories` move up one place. |
| `AdaptiveSampling(stability_blocks=k)`, catalog `stability_blocks`, `--stability-blocks` (deprecated in 0.36.0, removed in 0.38.0) | `stability_checks=k`, `--stability-checks` | The window now spans the last `k` decision points. Stored `stability_blocks` keys still load as `stability_checks`; catalog files must rename the key. |
| `AdaptiveSampling(observables=("cxr", "brem"))` and brem bounds without `brem_target_rse` and `brem_max_histories`, in Python, catalog and CLI (deprecated in 0.37.0, an error in 0.39.0) | set `brem_target_rse` and `brem_max_histories` explicitly (`brem_min_histories` defaults like `min_histories`); drop `brem` from `observables` to score brem on every history without monitoring it | #1398: brem never enters the CXR stopping test and always stops independently (as a prefix it can only delay the CXR stop to the first passing decision point at or after `Ne_brem`). Until the removal the missing keys inherit `target_rse`, `max_histories` and (if omitted) `min_histories` with a `DeprecationWarning`; the policy then resolves to the explicit independent form, a new identity (`adaptive_sampling_model=decision-points-v5`). Brem-only (`observables=("brem",)`) and CXR-only policies are unchanged. |
| `pyrite.beams.BunchLength(rms_fs=σ, shape=s)` (removed in 0.27.0) | `LongitudinalDistribution("gaussian", σ, shape=s)` | `shape="uniform"` is the flat top of the same RMS. `rms_duration=` keeps its meaning. Sampled offsets and case keys are unchanged; pickled `Beam` objects holding a `BunchLength` no longer load. |

(electron-budget-migration)=
## History-budget migration

`Numerics` stores its Monte Carlo budget only as `sampling`, counted in
histories: one history is one transported primary electron and everything it
produces, not a physical beam electron. The legacy spellings were removed with
no deprecation window (#1007, a deliberate exception to the API policy's
deprecation schedule): using one raises an error naming its replacement. Change
a budget with `dataclasses.replace(numerics, sampling=...)`. Equal budgets give
identical case identities and results, and existing checkpoints and results
still load. Persisted run records and identities keep their historical keys:
`Ne`, `Ne_brem`, `adaptive_precision`, and the `*_electrons` keys of
`AdaptiveSampling.to_dict()` (`min_electrons`, `max_electrons`, ...), which
`AdaptiveSampling.from_dict()` reads.

| Removed | Replacement |
| --- | --- |
| `Numerics(cxr_trials=N)`, `Numerics(brem_trials=M)` | `Numerics(sampling=FixedSampling(cxr_histories=N, brem_histories=M))` |
| `Numerics(N, M, ...)` (positional) | `sampling=FixedSampling(N, M)`; every `Numerics` argument is keyword-only |
| `Numerics(precision=Precision(...))` | `Numerics(sampling=AdaptiveSampling(...))` |
| `pyrite.config.Precision` | `pyrite.config.AdaptiveSampling` |
| `FixedSampling(cxr_electrons=, brem_electrons=)` | `FixedSampling(cxr_histories=, brem_histories=)` |
| `AdaptiveSampling` fields `min_electrons`, `max_electrons`, `block_electrons`, `pilot_electrons`, `min_effective_electrons`, `max_electron_share`, `brem_min_electrons`, `brem_max_electrons` | `min_histories`, `max_histories`, none (removed in 0.38.0), `pilot_histories`, `min_effective_histories`, `max_history_share`, `brem_min_histories`, `brem_max_histories` |
| `numerics.cxr_trials`, `numerics.brem_trials`, `numerics.sampling.cxr_electrons`, `numerics.sampling.brem_electrons` | `numerics.sampling.cxr_histories`, `numerics.sampling.brem_histories` |
| `numerics.precision` | `numerics.sampling`, when it is an `AdaptiveSampling` |
| Sweep axes `numerics.cxr_trials`, `numerics.sampling.cxr_electrons` (and brem) | `numerics.sampling.cxr_histories`, `numerics.sampling.brem_histories` |
| `Numerics.describe_sampling()` keys `cxr_electrons`, `brem_electrons`, `maximum_cxr_electrons`, `maximum_brem_electrons` | `cxr_histories`, `brem_histories`, `maximum_cxr_histories`, `maximum_brem_histories`; adaptive `requested` uses field names |
| Catalog keys `cxr_trials`, `cxr_electrons`, `n_electrons` | `cxr_histories` |
| Catalog keys `brem_trials`, `brem_electrons`, `n_electrons_brem` | `brem_histories` |
| Catalog table `[profiles.NAME.precision]`, `[numerics.NAME.precision]` | `[profiles.NAME.adaptive_sampling]`, `[numerics.NAME.adaptive_sampling]` |
| Adaptive table keys `min_electrons`, `max_electrons`, `block_electrons`, `pilot_electrons`, `min_effective_electrons`, `max_electron_share`, `brem_min_electrons`, `brem_max_electrons` | the `*_histories` / `max_history_share` field names |
| `pyrite numerics precision ...` | `pyrite profile numerics adaptive-sampling ...` |
| `--cxr-trials`, `--cxr-electrons`, `--brem-trials`, `--brem-electrons` on `pyrite profile create\|set\|add`, `pyrite numerics set`, `pyrite numerics create\|set` and `pyrite profile numerics adaptive-sampling disable` | `--cxr-histories`, `--brem-histories` |
| `--cxr-trials` on `pyrite checkpoint recompute cxr` and `pyrite remote reline`; `--brem-trials` on `pyrite checkpoint recompute brem`, `pyrite app validation`, `pyrite app validation reproduce\|export`, `pyrite remote rebrem` and `pyrite remote check`; `--ne-brem` on `pyrite app validation`, `pyrite remote rebrem` and `pyrite remote check` | `--cxr-histories`, `--brem-histories` |
| `--min-electrons`, `--max-electrons`, `--block-electrons`, `--pilot-electrons`, `--min-effective-electrons`, `--max-electron-share`, `--brem-min-electrons`, `--brem-max-electrons` (and the matching `reset` FIELD names) on `pyrite profile numerics adaptive-sampling` | `--min-histories`, `--max-histories`, none (removed in 0.38.0), `--pilot-histories`, `--min-effective-histories`, `--max-history-share`, `--brem-min-histories`, `--brem-max-histories` |
| `fixed_counts.cxr_electrons`, `fixed_counts.brem_electrons` and `*_electrons` policy keys in `pyrite profile numerics adaptive-sampling show --output json` (schema `cxr.profile.precision.show`) | `fixed_counts.cxr_histories`, `fixed_counts.brem_histories`, `*_histories` policy keys (schema `cxr.profile.adaptive_sampling.show`) |
| `precision` object in `pyrite profile show --output json` | `adaptive_sampling`, with catalog field names |

## Root import compatibility

The forward-looking root API is `Beam`, `Target`, `Detector`, `Scene`,
`Sweep`, `Physics`, `Numerics`, `simulate`, and `Result`, plus the approved
`photon_energies` convenience exception. Use domain imports for specialized types.

Only the names below are available through `dir(pyrite)`, static editor
declarations, and star imports. Specialized root aliases due in 0.22.0 have
been removed; use their documented domain imports. **Deferred** rows remain
supported at root without a warning or removal date until their ownership
decisions are resolved.
`canonical` gives the recommended import today; deferred paths may be refined
by the linked follow-up. The governed classification is in `api-surface.toml`;
removal dates are owned by the existing deprecation registry.

`__version__` and `DATA_DIR` remain package metadata. The lazy `states` module
remains a supported compatibility exposure for the runtime factories now
available canonically from `pyrite.quantum`;
it is outside the domain-object allowlist. Logger and import plumbing are not
public API.

| Root name | Classification | Recommended import | Reason |
| --- | --- | --- | --- |
| `AcquisitionBatch` | Deferred | `pyrite.results.AcquisitionBatch` | Acquired pixel counts are result values; root migration awaits #707 facade approval. |
| `Analysis` | Deferred | `pyrite.campaign.model.Analysis` | Keep the existing import pending canonical ownership review in #707. |
| `Beam` | Retained | `pyrite.Beam` | Foundational simulation entry point. |
| `Channeling` | Deferred | `pyrite.quantum.Channeling` | Experimental channeling section (#1017); canonical in pyrite.quantum, root alias kept without warnings. |
| `ChannelingNumerics` | Deferred | `pyrite.quantum.ChannelingNumerics` | Experimental channeling section (#1017); canonical in pyrite.quantum, root alias kept without warnings. |
| `CxrSpectra` | Deferred | `pyrite.results.model.CxrSpectra` | Keep the existing import pending canonical ownership review in #707. |
| `Detector` | Retained | `pyrite.Detector` | Foundational simulation entry point. |
| `DirectionalSpectrum` | Deferred | `pyrite.results.directional.DirectionalSpectrum` | Keep the existing import pending canonical ownership review in #707. |
| `ExecutionConfig` | Deferred | `pyrite.config.ExecutionConfig` | Historical name for the same class. |
| `KernelTuning` | Deferred | `pyrite.config.KernelTuning` | Local kernel settings, not scheduling. |
| `Numerics` | Retained | `pyrite.Numerics` | Foundational simulation entry point. |
| `PhotonTransport` | Deferred | `pyrite.config.PhotonTransport` | Keep the experimental root path pending lifecycle review in #706. |
| `Physics` | Retained | `pyrite.Physics` | Foundational simulation entry point. |
| `PixelMetadata` | Deferred | `pyrite.results.model.PixelMetadata` | Keep the existing import pending canonical ownership review in #707. |
| `PixelRayMap` | Deferred | `pyrite.results.model.PixelRayMap` | Keep the existing import pending canonical ownership review in #707. |
| `Provenance` | Deferred | `pyrite.results.provenance.Provenance` | Keep the existing import pending canonical ownership review in #707. |
| `Result` | Retained | `pyrite.Result` | Foundational simulation entry point. |
| `Scene` | Retained | `pyrite.Scene` | Foundational simulation entry point. |
| `SpatialResult` | Deferred | `pyrite.results.model.SpatialResult` | Keep the existing import pending canonical ownership review in #707. |
| `SpectralDensity` | Deferred | `pyrite.results.model.SpectralDensity` | Keep the existing import pending canonical ownership review in #707. |
| `SpectralFactors` | Deferred | `pyrite.results.model.SpectralFactors` | Keep the existing import pending canonical ownership review in #707. |
| `Sweep` | Retained | `pyrite.Sweep` | Foundational simulation entry point. |
| `Target` | Retained | `pyrite.Target` | Foundational simulation entry point. |
| `TransverseStateSpec` | Deferred | `pyrite.quantum.TransverseStateSpec` | Canonical quantum ownership is resolved in #704; retain the root alias without warnings pending a separate migration decision. |
| `fetch_tables` | Deferred | `pyrite.xsgen.install.fetch_tables` | Keep the existing import pending canonical ownership review in #707. |
| `photon_energies` | Retained | `pyrite.photon_energies` | Approved deterministic line-energy convenience exception. |
| `simulate` | Retained | `pyrite.simulate` | Foundational simulation entry point. |
| `score_spectra` | Retained | `pyrite.score_spectra` | Foundational two-step simulation entry point (#1162), the scoring counterpart of simulate. |

## Selected package contracts

The root inventory is supplemented by reviewed package and leaf-module names in
`api-surface.toml` under `package_exports`. In addition to material authoring,
the inventory retains the material, transport, detector-response, and analysis
contracts documented in these namespace pages as advanced-stable, with quantum and channeling interfaces
(planar included) explicitly experimental. It also includes `pyrite.observations.ObservationPlan`,
`pyrite.observations.PixelSampling`, `pyrite.results.Result`, and
`pyrite.results.Provenance`. A declaration in `__all__` alone is **not** an
API-support promise; consult the [API policy](../../development/api-policy.md)
for status and compatibility rules.

## Scientific calculator imports

Use `pyrite.tools` for the [reviewed deterministic calculators](calculators.md).
Existing `pyrite.materials.atomic`, `.crystal`, `.attenuation`, `.quantities`,
`pyrite.detectors.response` and `.quantities` imports remain supported with
unchanged status. Each calculator alias resolves to the same function object;
signatures, units, results and scientific identities are unchanged. No deep
calculator path is deprecated by this migration. `pyrite.photon_energies` and
`pyrite.radiation.photon_energies` remain supported aliases.

Saved-capture summaries remain on `pyrite.transport`; beam diagnostics use
`pyrite.beams.capture_beam_metrics`, with the existing
`pyrite.campaign.beam_metrics.capture_beam_metrics` path retained.
