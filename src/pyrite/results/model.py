"""Returned value for the public single-shot simulation API."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from .._units import normalize_unit
from ..instrument import PlanarDetector
from ..montecarlo import Case
from .aperture import ApertureResult, aperture_dataframe
from .provenance import Provenance
from .quantified import QuantifiedSpectrum
from .spatial import (
    COMPONENTS,
    PixelMetadata,
    PixelRayMap,
    SpatialResult,
    SpectralFactors,
)
from .spectral_support import (
    BinnedSpectrum,
    BoundaryPolicy,
    SpectralYield,
    bin_mean_yield,
    combine_yields,
    interpolate_nodes,
    node_yield,
    nodes_to_bins,
    rebin_bin_means,
)
from .temporal import TemporalIntensity

FluxUnits = Literal["detector", "nA", "sr", "electron"]

#: Units of each flux ``units`` choice (``Result.spectral_flux`` was removed in 0.29.0).
FLUX_UNITS: Mapping[str, str] = MappingProxyType(
    {
        "detector": "photons / (s eV)",
        "nA": "photons / (s nA eV)",
        "sr": "photons / (s eV sr)",
        "electron": "photons / (electron eV sr)",
    }
)

_ENERGY_COLUMN = {"unit": "eV", "basis": None}

if TYPE_CHECKING:
    import polars as pl
    from pint import Quantity

    from .._numerics import Numerics
    from ..campaign.model import Scene
    from ..instrument import AcquisitionBatch
    from ..montecarlo.runner.finite_screen_emission import TransportedPlaneConvergence


@dataclass(frozen=True)
class SpectralDensity:
    """One radiation component paired with its own photon-energy grid.

    photon_energy_eV
        One-dimensional photon-energy coordinates in eV.
    density
        Density on exactly that grid, in photons / incident electron / eV / sr.
    normalization
        ``source`` means response-free source density without acceptance or
        current scaling. ``observation-average`` means filter-attenuated,
        solid-angle-weighted physical-detector average, still per sr.
    sampling
        What each value means. ``nodes`` (default): the density sampled at
        ``photon_energy_eV``. ``bin-mean``: the mean density over bin
        ``[bin_edges_eV[i], bin_edges_eV[i + 1])``, as written by the
        characteristic kernel and ``line_quadrature="bin-mean"`` PXR/CBS.
        ``mixed``: a sum of components with different conventions, which no
        single quadrature integrates; integrate its parts separately.
    bin_edges_eV
        Native bin edges in eV, required for and only for ``bin-mean``.
    """

    photon_energy_eV: np.ndarray
    """Photon-energy coordinates in eV; this component's own grid."""
    density: np.ndarray
    """Photons / incident electron / eV / sr on :attr:`photon_energy_eV`."""
    normalization: str = "source"
    """``"source"`` (scalar detector) or ``"observation-average"`` (planar detector)."""
    sampling: str = "nodes"
    """``"nodes"``, ``"bin-mean"`` (with :attr:`bin_edges_eV`) or ``"mixed"``."""
    bin_edges_eV: np.ndarray | None = None
    """Native bin edges in eV for ``bin-mean`` sampling, else ``None``."""

    def __post_init__(self) -> None:
        if np.ma.isMaskedArray(self.density) and np.ma.getmaskarray(self.density).any():
            raise ValueError("density has masked entries; masks are never filled with zero")
        energy = np.asarray(self.photon_energy_eV)
        density = np.asarray(self.density)
        if energy.ndim != 1 or density.shape != energy.shape:
            raise ValueError("density must match its one-dimensional photon_energy_eV grid")
        if self.normalization not in {"source", "observation-average"}:
            raise ValueError("normalization must be 'source' or 'observation-average'")
        if self.sampling not in {"nodes", "bin-mean", "mixed"}:
            raise ValueError("sampling must be 'nodes', 'bin-mean' or 'mixed'")
        edges = None
        if self.sampling == "bin-mean":
            if self.bin_edges_eV is None:
                raise ValueError("bin-mean sampling requires its native bin_edges_eV")
            edges = np.asarray(self.bin_edges_eV, dtype=float)
            if edges.shape != (energy.size + 1,):
                raise ValueError("bin_edges_eV must have one more entry than photon_energy_eV")
        elif self.bin_edges_eV is not None:
            raise ValueError("bin_edges_eV is only meaningful for bin-mean sampling")
        object.__setattr__(self, "photon_energy_eV", energy)
        object.__setattr__(self, "density", density)
        object.__setattr__(self, "bin_edges_eV", edges)

    def integrate(self, energy_range_eV: tuple[float, float] | None = None) -> SpectralYield:
        """Represented yield over the declared support, optionally windowed.

        Node samples integrate as a piecewise-linear function over
        ``[E_0, E_{N-1}]``; bin means as piecewise-constant over their native
        edges. Mass the window crops is returned as ``below``/``above``;
        window parts outside the support are ``uncovered_eV`` (unknown, not
        zero). Units: photons / incident electron / sr. ``mixed`` refuses.

        Validation: spectral-support-yield-conservation
        """
        if self.sampling == "bin-mean":
            return bin_mean_yield(self.bin_edges_eV, self.density, energy_range_eV)
        self._require_nodes("integrate")
        return node_yield(self.photon_energy_eV, self.density, energy_range_eV)

    def rebin(self, edges_eV: object, *, boundary: BoundaryPolicy) -> BinnedSpectrum:
        """Explicitly requested conservative resampling onto target bin edges.

        Node samples: exact integrals of their linear interpolant per bin.
        Bin means: exact overlap of their native bins. ``boundary`` is
        ``"raise"`` (refuse edges beyond the support) or ``"clip"`` (bin the
        supported part only). This density is unchanged.

        Validation: spectral-support-yield-conservation
        """
        if self.sampling == "bin-mean":
            return rebin_bin_means(self.bin_edges_eV, self.density, edges_eV, boundary=boundary)
        self._require_nodes("rebin")
        return nodes_to_bins(self.photon_energy_eV, self.density, edges_eV, boundary=boundary)

    def interpolate(self, energy_eV: object, *, outside: Literal["raise", "nan"]) -> np.ndarray:
        """Pointwise linear interpolation of node samples; not conservative.

        Coarse targets preserve neither yield nor line shape. Bin means are
        not node values and refuse; use :meth:`rebin`.
        """
        if self.sampling == "bin-mean":
            raise ValueError("bin-mean density is not node-sampled; use rebin() with edges")
        self._require_nodes("interpolate")
        return interpolate_nodes(self.photon_energy_eV, self.density, energy_eV, outside=outside)

    def _require_nodes(self, action: str) -> None:
        if self.sampling == "mixed":
            raise ValueError(
                f"cannot {action} a mixed node/bin-mean sum; use its components or "
                "Result.integrated_yield"
            )

    def quantify(self) -> QuantifiedSpectrum:
        """Return an independent, unit-aware spectrum with this sampling.

        ``photon_energy`` is a Pint quantity in eV and ``density`` is a Pint
        quantity per eV and sr, both per incident electron. Use
        ``.to_energy("keV")`` on the returned spectrum to change the energy
        coordinate and density together. Native nodes, sampling, bin edges,
        source/observation normalization, numeric fields and scientific
        identities are unchanged. Pint is loaded only when this method is called.
        """
        # __post_init__ validates this legacy string field's two supported values.
        normalization = cast(Literal["source", "observation-average"], self.normalization)
        sampling = cast(Literal["nodes", "bin-mean", "mixed"], self.sampling)
        return QuantifiedSpectrum(
            self.photon_energy_eV,
            self.density,
            normalization,
            sampling=sampling,
            _bin_edges_eV=self.bin_edges_eV,
        )


@dataclass(frozen=True, slots=True, eq=False)
class TotalSpectrum:
    """Conservative sum of one CXR mode and the available emission families.

    Obtain from :meth:`Result.total_spectrum`. Every component is rebinned
    independently; ``components`` retains its mass, support widths and cropped
    tails. Masses are photons / incident electron / sr. No aperture tally,
    detector response, acceptance or current scaling is included.

    ``mean_density`` is NaN wherever any selected family lacks full bin
    support. ``represented_density`` explicitly reports only represented mass
    divided by the *full* target-bin width; it is NaN where no family has
    support. It is not evidence that missing emission is zero.
    """

    components: Mapping[str, BinnedSpectrum]
    """Read-only mapping of component names to conservative binning results."""
    normalization: Literal["source", "observation-average"]
    mode: Literal["incoherent", "coherent"]

    def __post_init__(self) -> None:
        parts = dict(self.components)
        if not parts:
            raise ValueError("a total spectrum requires at least one component")
        edges = next(iter(parts.values())).edges_eV
        if any(not np.array_equal(part.edges_eV, edges) for part in parts.values()):
            raise ValueError("total spectrum components must share target edges")
        if self.normalization not in {"source", "observation-average"}:
            raise ValueError("invalid spectrum normalization")
        if self.mode not in {"incoherent", "coherent"}:
            raise ValueError("mode must be 'incoherent' or 'coherent'")
        object.__setattr__(self, "components", MappingProxyType(parts))

    @property
    def edges_eV(self) -> np.ndarray:
        """Common, read-only bin edges in eV."""
        return next(iter(self.components.values())).edges_eV

    @property
    def photon_energy_eV(self) -> np.ndarray:
        """Target-bin midpoints in eV (not point samples of the spectrum)."""
        edges = self.edges_eV
        return edges[:-1] + 0.5 * np.diff(edges)

    @property
    def mass(self) -> np.ndarray:
        """Sum of represented photon yields in each target bin."""
        return np.sum([part.mass for part in self.components.values()], axis=0)

    @property
    def below(self) -> float:
        """Represented yield cropped below the target window."""
        return sum(part.below for part in self.components.values())

    @property
    def above(self) -> float:
        """Represented yield cropped above the target window."""
        return sum(part.above for part in self.components.values())

    @property
    def total(self) -> float:
        """Full represented yield, including both cropped tails."""
        return float(self.mass.sum()) + self.below + self.above

    @property
    def fully_supported(self) -> np.ndarray:
        """True in bins fully supported by *every* selected family."""
        widths = np.diff(self.edges_eV)
        return np.logical_and.reduce(
            [part.supported_width_eV == widths for part in self.components.values()]
        )

    @property
    def mean_density(self) -> np.ndarray:
        """Complete bin-mean sum; NaN where any family has incomplete support."""
        return np.where(self.fully_supported, self.mass / np.diff(self.edges_eV), np.nan)

    @property
    def represented_density(self) -> np.ndarray:
        """Available mass/full bin width; NaN where no family has any support."""
        supported = np.logical_or.reduce(
            [part.supported_width_eV > 0.0 for part in self.components.values()]
        )
        return np.where(supported, self.mass / np.diff(self.edges_eV), np.nan)

    def quantify(self, *, represented: bool = False) -> QuantifiedSpectrum:
        """Independent, unit-aware bin means, per electron and steradian.

        By default incomplete bins are NaN. Pass ``represented=True`` to
        explicitly plot only the available yield in each bin. Keep this
        numeric carrier for coverage diagnostics and cropped yields; the
        quantity view does not carry those diagnostics.
        """
        if not isinstance(represented, bool):
            raise TypeError("represented must be boolean")
        density = self.represented_density if represented else self.mean_density
        return QuantifiedSpectrum(
            self.photon_energy_eV,
            density,
            self.normalization,
            sampling="bin-mean",
            _bin_edges_eV=self.edges_eV,
            component="total",
        )


@dataclass(frozen=True)
class CxrSpectra:
    """PXR/CBS densities in photons / incident electron / eV / sr.

    incoherent
        Incoherent CXR density paired with its photon-energy grid in eV.
    coherent
        Optional coherent CXR density on the same photon-energy grid; ``None``
        when not calculated. Neither component includes atomic characteristic
        radiation. Both carry their source/observation normalization.
    """

    incoherent: SpectralDensity
    """Incoherent PXR/CBS density; always present."""
    coherent: SpectralDensity | None = None
    """Coherent PXR/CBS density on the same grid, or ``None`` if not requested."""
    incoherent_stokes: np.ndarray | None = None
    """Intrinsic kinematic PXR/CBS density with columns ``I, Q, U, V``."""
    coherent_stokes: np.ndarray | None = None
    """Intrinsic coherent kinematic PXR/CBS Stokes density, when requested."""

    def __post_init__(self) -> None:
        if not isinstance(self.incoherent, SpectralDensity):
            raise TypeError("incoherent must be a SpectralDensity")
        if self.coherent is not None:
            if not isinstance(self.coherent, SpectralDensity):
                raise TypeError("coherent must be a SpectralDensity or None")
            if (
                not np.array_equal(self.incoherent.photon_energy_eV, self.coherent.photon_energy_eV)
                or self.incoherent.normalization != self.coherent.normalization
            ):
                raise ValueError("CXR modes must share their photon-energy grid and normalization")
        for key, spectrum in (
            ("incoherent_stokes", self.incoherent),
            ("coherent_stokes", self.coherent),
        ):
            values = getattr(self, key)
            if values is None:
                continue
            array = np.asarray(values, dtype=np.float64)
            if spectrum is None or array.shape != (spectrum.photon_energy_eV.size, 4):
                raise ValueError(f"{key} must have four columns on its CXR energy grid")
            if not np.isfinite(array).all():
                raise ValueError(f"{key} must contain finite Stokes densities")
            object.__setattr__(self, key, array)


def _validate_collected_observations(aperture, finite_screen, transition, optical, spatial):
    """Check the separate aperture tallies and optical bands outside the spectral grid."""
    if spatial is not None and spatial.optical is not optical:
        raise ValueError("spatial and scalar results must share a single optical score")
    if optical is not None and (aperture is not None or finite_screen is not None):
        raise ValueError("cherenkov requires a single optical observation")
    if finite_screen is not None:
        from ..montecarlo.runner.finite_screen_emission import TransportedPlaneConvergence

        if not isinstance(finite_screen, TransportedPlaneConvergence):
            raise TypeError("finite_screen must be a TransportedPlaneConvergence or None")
        if transition is not None or not finite_screen.converged:
            raise ValueError("finite_screen requires a converged band without planar TR")
    if aperture is not None:
        from ..photon_event_observation import PhotonEventTally
        from ..photon_observation import PhotonContinuumTally

        if not isinstance(aperture, (PhotonContinuumTally, PhotonEventTally)):
            raise TypeError("aperture must be a photon aperture tally or None")


@dataclass(frozen=True, init=False)
class Result:
    """One simulated scene: spectra, the inputs behind them, and how they were made.

    Layout::

        result
        ├── cxr.incoherent      SpectralDensity  PXR/CBS, CXR grid
        ├── cxr.coherent        SpectralDensity | None
        ├── characteristic      SpectralDensity | None   atomic lines, CXR grid
        ├── channeling          SpectralDensity | None   planar CR, CXR grid
        ├── transition          SpectralDensity | None   transition radiation, CXR grid
        ├── optical             joint film and finite window, separate eV grid | None
        ├── finite_screen       optical collection | None   photons per eV per pulse
        ├── brem                SpectralDensity  continuum, own wider grid
        ├── scene, numerics     what you asked for (shortcuts into provenance)
        ├── case                low-level resolved transport input (Case)
        ├── provenance          Provenance: identity, models, diagnostics, env
        ├── spatial             SpatialResult | None  per-pixel factors
        └── aperture            photon tally | None  ordinary hits, integrated over aperture

    Every :class:`SpectralDensity` holds photons / incident electron / eV / sr
    on its own grid; no family includes another. Derived views:
    :meth:`to_dataframe` (long, native grids), :meth:`accepted_spectra`
    (explicit acceptance and current transforms), :meth:`total_spectrum`
    (conservative common-bin sum of all available families), and
    :meth:`combined_cxr` (CXR plus characteristic, channeling and transition radiation). Displaying a result in a
    notebook renders this layout with grid sizes and ranges.
    """

    cxr: CxrSpectra
    """PXR/CBS emission: ``incoherent`` always, ``coherent`` when requested."""
    brem: SpectralDensity
    """Bremsstrahlung continuum on its own (usually wider, coarser) grid."""
    characteristic: SpectralDensity | None
    """Atomic characteristic lines on the CXR grid, excluded from both CXR modes."""
    channeling: SpectralDensity | None
    """Planar channeling radiation on the CXR grid (ADR-0018), or ``None`` when off."""
    transition: SpectralDensity | None
    """Planar-stack transition radiation on the CXR grid (#103), or ``None`` when off."""
    optical: dict[str, Any] | None
    """Independent optical grid, three photon densities and calibrated pulse readout."""
    finite_screen: TransportedPlaneConvergence | None
    """Experimental transient PEC band and refinement report, excluded from spectral sums."""
    temporal: TemporalIntensity | None
    """Opt-in, response-free PXR/CBS intensity-versus-arrival-time diagnostic."""
    case: Case
    """Fully resolved low-level transport input; prefer :attr:`scene` for inputs."""
    provenance: Provenance
    """Inputs, identity digests, physics-model markers, diagnostics, environment."""
    spatial: SpatialResult | None
    """Factorized per-pixel data for pixelated planar detectors, else ``None``."""

    aperture: ApertureResult | None
    """Opt-in ordinary-hit tally, photons/(electron eV) integrated over the aperture."""

    def __init__(
        self,
        *,
        cxr: CxrSpectra,
        brem: SpectralDensity,
        characteristic: SpectralDensity | None = None,
        channeling: SpectralDensity | None = None,
        transition: SpectralDensity | None = None,
        temporal: TemporalIntensity | None = None,
        case: Case,
        provenance: Mapping[str, Any],
        spatial: SpatialResult | None = None,
        aperture: ApertureResult | None = None,
        optical: dict[str, Any] | None = None,
        finite_screen: TransportedPlaneConvergence | None = None,
    ) -> None:
        if not isinstance(cxr, CxrSpectra) or not isinstance(brem, SpectralDensity):
            raise TypeError("Result requires cxr=CxrSpectra and brem=SpectralDensity")
        extras = (
            ("characteristic", characteristic),
            ("channeling", channeling),
            ("transition", transition),
        )
        for label, component in extras:
            if component is None:
                continue
            if not isinstance(component, SpectralDensity):
                raise TypeError(f"{label} must be a SpectralDensity or None")
            if not np.array_equal(component.photon_energy_eV, cxr.incoherent.photon_energy_eV):
                raise ValueError(f"{label} must use the CXR photon-energy grid")
            if component.normalization != cxr.incoherent.normalization:
                raise ValueError(f"{label} and CXR normalization must match")
        if brem.normalization != cxr.incoherent.normalization:
            raise ValueError(
                "brem and CXR normalization must match "
                f"({brem.normalization!r} != {cxr.incoherent.normalization!r}); "
                "their photon-energy grids may differ"
            )
        if spatial is not None and not isinstance(spatial, SpatialResult):
            raise TypeError("spatial must be a SpatialResult or None")
        if temporal is not None and not isinstance(temporal, TemporalIntensity):
            raise TypeError("temporal must be a TemporalIntensity or None")
        _validate_collected_observations(aperture, finite_screen, transition, optical, spatial)
        if case is None or provenance is None:
            raise TypeError("Result requires case and provenance")
        if case.get("cherenkov") is not None or optical is not None:
            from ._optical import validate_optical_spectra

            validate_optical_spectra(case, optical, cxr, brem, dict(extras))
        for name, value in (
            ("cxr", cxr),
            ("brem", brem),
            ("characteristic", characteristic),
            ("channeling", channeling),
            ("transition", transition),
            ("temporal", temporal),
            ("case", case),
            (
                "provenance",
                provenance if isinstance(provenance, Provenance) else Provenance(provenance),
            ),
            ("spatial", spatial),
            ("aperture", aperture),
            ("finite_screen", finite_screen),
            ("optical", optical),
        ):
            object.__setattr__(self, name, value)

    def aperture_dataframe(
        self, *, current_nA: float | None = None, current: Quantity | None = None
    ) -> pl.DataFrame:
        """Aperture histogram; per electron by default, or per second at ``current_nA``.

        Densities/counts and their units remain separate from :meth:`accepted_spectra`.
        ``current=Q_(...)`` accepts an explicit mean current quantity instead
        of ``current_nA``; supplying both is an error. Uses exact histogram
        edges and widths; no acceptance factor is reapplied.
        """
        if self.aperture is None:
            raise ValueError("this Result has no photon aperture observation")
        return aperture_dataframe(self.aperture, current_nA=current_nA, current=current)

    def accepted_spectra(
        self,
        *,
        mode: Literal["incoherent", "coherent"] = "incoherent",
        assume_uniform: bool = False,
    ) -> dict[str, QuantifiedSpectrum]:
        """Native component photon yields integrated over matching acceptance.

        Source densities require ``assume_uniform=True`` to acknowledge the
        central directional density is uniform over the case's solid angle.
        Observation averages use the matching summed pixel solid angle, with
        transmission already included. They remain observation averages and
        cannot recover intrinsic source densities. No response, current or
        exposure is applied. Select one CXR mode; no union grid or total.
        Coherent rates retain the stored bunch population/shape; an explicit
        mean current does not recompute charge-dependent radiation.

        Validation: spectral-explicit-rate-normalization
        """
        if not isinstance(assume_uniform, bool):
            raise TypeError("assume_uniform must be boolean")
        if mode not in {"incoherent", "coherent"}:
            raise ValueError("mode must be 'incoherent' or 'coherent'")
        parts = self._components(mode)
        if self.cxr.incoherent.normalization == "source" and not assume_uniform:
            raise ValueError("source acceptance requires assume_uniform=True")
        solid_angle = self.accepted_solid_angle_sr()
        return {
            name: QuantifiedSpectrum(
                part.photon_energy_eV,
                part.density * solid_angle,
                cast(Literal["source", "observation-average"], part.normalization),
                sampling=cast(Literal["nodes", "bin-mean", "mixed"], part.sampling),
                measure="per_energy",
                _bin_edges_eV=part.bin_edges_eV,
                acceptance_applied=True,
                accepted_solid_angle_sr=solid_angle,
                component=name,
                mode=cast(Literal["incoherent", "coherent"] | None, component_mode),
            )
            for name, component_mode, part in parts
        }

    def total_spectrum(
        self,
        edges_eV: object,
        *,
        boundary: BoundaryPolicy = "raise",
        mode: Literal["incoherent", "coherent"] = "incoherent",
    ) -> TotalSpectrum:
        """Sum all available spectral families on explicit common energy bins.

        ``edges_eV`` accepts numeric eV edges or a Pint energy quantity.
        Rebin node samples by exact integration of their linear interpolant
        and bin means by exact overlap. Select one CXR mode, never both;
        include brem and available characteristic, channeling and transition
        radiation. Transition adds as intensity without a TR-line cross term.

        ``boundary='raise'`` requires each family to support the full target
        window; ``'clip'`` retains only represented mass, with per-family
        coverage and cropped tails available on the returned
        :class:`TotalSpectrum`. The result retains the original per-electron,
        per-sr normalization; no detector acceptance or current is applied.

        Validation: spectral-support-yield-conservation
        """
        if mode not in {"incoherent", "coherent"}:
            raise ValueError("mode must be 'incoherent' or 'coherent'")
        edges = normalize_unit(edges_eV, "eV", field="edges_eV", expected="energy")
        parts = {
            name: part.rebin(edges, boundary=boundary) for name, _, part in self._components(mode)
        }
        normalization = cast(
            Literal["source", "observation-average"], self.cxr.incoherent.normalization
        )
        return TotalSpectrum(parts, normalization, mode)

    def accepted_total_spectrum(
        self,
        edges_eV: object,
        *,
        boundary: BoundaryPolicy = "raise",
        mode: Literal["incoherent", "coherent"] = "incoherent",
        assume_uniform: bool = False,
        represented: bool = False,
    ) -> QuantifiedSpectrum:
        """Common-bin sum with matching detector acceptance, per electron.

        Same support and mode policy as :meth:`total_spectrum`; same
        acceptance contract as :meth:`accepted_spectra`. Source densities
        require ``assume_uniform=True``. Observation averages already include
        transmission. No response, current or exposure is applied. Use
        ``.rate(current=...)`` and ``.to_energy(...)`` on the result.
        Incomplete bins are NaN unless ``represented=True`` explicitly
        requests available mass/full bin width. Obtain coverage diagnostics
        separately from :meth:`total_spectrum`.

        Validation: spectral-explicit-rate-normalization
        """
        if not isinstance(assume_uniform, bool):
            raise TypeError("assume_uniform must be boolean")
        if not isinstance(represented, bool):
            raise TypeError("represented must be boolean")
        if self.cxr.incoherent.normalization == "source" and not assume_uniform:
            raise ValueError("source acceptance requires assume_uniform=True")
        total = self.total_spectrum(edges_eV, boundary=boundary, mode=mode)
        density = total.represented_density if represented else total.mean_density
        solid_angle = self.accepted_solid_angle_sr()
        return QuantifiedSpectrum(
            total.photon_energy_eV,
            density * solid_angle,
            total.normalization,
            sampling="bin-mean",
            measure="per_energy",
            _bin_edges_eV=total.edges_eV,
            acceptance_applied=True,
            accepted_solid_angle_sr=solid_angle,
            component="total",
        )

    def combined_cxr(
        self,
        *,
        mode: str = "incoherent",
        include_characteristic: bool = True,
        include_channeling: bool = True,
        include_transition: bool = True,
    ) -> SpectralDensity:
        """Return the selected CXR mode plus optional atomic, channeling and TR emission.

        The returned density is photons / incident electron / eV / sr, with
        the selected mode's source/observation normalization. Brem is excluded
        because it may use another photon-energy grid. Transition radiation
        adds as an intensity (``tr-line-cross-term``): its interference with a
        reflection ``g`` along the surface normal is not included. Summing
        node-sampled and bin-mean parts returns ``sampling="mixed"``, which
        values are unchanged by but refuses integration; use
        :meth:`integrated_yield` for yields.
        """
        if mode not in {"incoherent", "coherent"}:
            raise ValueError("mode must be 'incoherent' or 'coherent'")
        component = getattr(self.cxr, mode)
        if component is None:
            raise ValueError("coherent spectrum is not available")
        parts = [component]
        if include_characteristic and self.characteristic is not None:
            parts.append(self.characteristic)
        if include_channeling and self.channeling is not None:
            parts.append(self.channeling)
        if include_transition and self.transition is not None:
            parts.append(self.transition)
        density = parts[0].density
        for part in parts[1:]:
            density = density + part.density
        samplings = {part.sampling for part in parts}
        edges = component.bin_edges_eV
        if (
            samplings == {"bin-mean"}
            and edges is not None
            and all(
                part.bin_edges_eV is not None and np.array_equal(part.bin_edges_eV, edges)
                for part in parts
            )
        ):
            return SpectralDensity(
                component.photon_energy_eV,
                density,
                component.normalization,
                "bin-mean",
                edges,
            )
        sampling = "nodes" if samplings == {"nodes"} else "mixed"
        return SpectralDensity(
            component.photon_energy_eV, density, component.normalization, sampling
        )

    @property
    def scene(self) -> Scene | None:
        """Resolved beam, target, detector, filters, emission, and acquisition."""
        return self.provenance.scene

    @property
    def numerics(self) -> Numerics | None:
        """Resolved sampling and execution controls."""
        return self.provenance.numerics

    def _components(self, mode: str | None = None) -> list[tuple[str, str | None, SpectralDensity]]:
        """``(component, mode, density)`` families; ``mode=None`` keeps both CXR modes."""
        if mode not in {None, "incoherent", "coherent"}:
            raise ValueError("mode must be 'incoherent' or 'coherent'")
        parts: list[tuple[str, str | None, SpectralDensity]] = []
        if mode in {None, "incoherent"}:
            parts.append(("cxr", "incoherent", self.cxr.incoherent))
        if mode in {None, "coherent"}:
            if self.cxr.coherent is not None:
                parts.append(("cxr", "coherent", self.cxr.coherent))
            elif mode == "coherent":
                raise ValueError("coherent spectrum is not available")
        if self.characteristic is not None:
            parts.append(("characteristic", None, self.characteristic))
        if self.channeling is not None:
            parts.append(("channeling", None, self.channeling))
        if self.transition is not None:
            parts.append(("transition", None, self.transition))
        parts.append(("brem", None, self.brem))
        return parts

    def to_dataframe(self) -> pl.DataFrame:
        """Return the separate spectral arrays as a tidy long-form polars DataFrame.

        Columns are ``component`` (``cxr``, ``characteristic``, ``channeling``,
        ``transition``, ``brem``),
        ``mode`` (CXR ``incoherent``/``coherent``, null for other families),
        ``photon_energy_eV`` (eV), ``density`` (photons / incident electron /
        eV / sr), and ``normalization`` (``source`` or ``observation-average``).
        Each array keeps its own grid; nothing is interpolated or padded, and
        no totals are added. Use :meth:`accepted_spectra` and explicit quantity
        current transforms for native tables with physical units; use
        :meth:`integrated_yield` for represented totals. Case and provenance stay on
        this result; spatial pixel data stays on :attr:`spatial`.
        """
        import polars as pl

        parts = self._components()
        families = list(dict.fromkeys(name for name, _, _ in parts))
        return pl.concat(
            [
                pl.DataFrame(
                    {
                        "component": [name] * len(component.density),
                        "mode": [mode] * len(component.density),
                        "photon_energy_eV": np.asarray(
                            component.photon_energy_eV, dtype=np.float64
                        ),
                        "density": np.asarray(component.density, dtype=np.float64),
                        "normalization": [component.normalization] * len(component.density),
                    },
                    schema={
                        "component": pl.Enum(families),
                        "mode": pl.Enum(["incoherent", "coherent"]),
                        "photon_energy_eV": pl.Float64,
                        "density": pl.Float64,
                        "normalization": pl.Enum(["source", "observation-average"]),
                    },
                )
                for name, mode, component in parts
            ]
        )

    def dataframe_units(self) -> dict[str, dict[str, str | None]]:
        """Machine-readable units of :meth:`to_dataframe`'s physical columns.

        Each entry is ``{"unit": <Pint-parsable string>, "basis": <count
        basis or None>}``. ``basis`` carries what Pint cannot: ``density`` is
        photons per incident electron, not Pint's electron charge. Categorical
        columns are omitted. The returned dictionary is fresh and JSON-ready,
        e.g. for a sidecar file next to a CSV/Parquet export.
        """
        return {
            "photon_energy_eV": dict(_ENERGY_COLUMN),
            "density": {"unit": "1 / eV / sr", "basis": "photons_per_incident_electron"},
        }

    def accepted_solid_angle_sr(self) -> float:
        """Solid angle in sr that turns this result's per-sr density into accepted flux.

        A scalar detector uses the case acceptance ``domega_sr`` (the detector's
        ``solid_angle_sr``, or the default when unset). A planar detector uses
        the summed pixel solid angle, so the observation-average density times
        this value is the flux summed over the detector.
        """
        if self.cxr.incoherent.normalization == "source":
            return float(self.case["domega_sr"])
        if self.spatial is not None:
            return float(np.sum(self.spatial.ray_map.solid_angle_sr))
        from ..instrument.geometry import planar_detector_rays

        detector = getattr(self.scene, "detector", None)
        if not isinstance(detector, PlanarDetector):
            raise ValueError("observation-average result needs its planar detector in scene")
        return float(np.sum(planar_detector_rays(detector).solid_angle_sr))

    def integrated_yield(
        self,
        energy_range_eV: tuple[float, float] | None = None,
        *,
        mode: str = "incoherent",
    ) -> dict[str, SpectralYield]:
        """Represented yield per family plus ``total``, in photons / electron / sr.

        Each family integrates on its own native support with its declared
        sampling (:meth:`SpectralDensity.integrate`); ``total`` sums those
        native integrals (:func:`~pyrite.results.spectral_support.combine_yields`).
        No family is interpolated onto another's grid or zero-filled beyond
        its support. ``energy_range_eV`` clips every family to one window;
        cropped mass is reported as ``below``/``above`` and window parts a
        family does not support as its ``uncovered_eV``.

        Validation: spectral-support-yield-conservation
        """
        # Result.__init__ already guarantees one normalization across families.
        yields = {name: part.integrate(energy_range_eV) for name, _, part in self._components(mode)}
        return {**yields, "total": combine_yields(yields.values())}

    def _summary_rows(self) -> list[tuple[str, str, str]]:
        def grid(part: SpectralDensity | None) -> str:
            if part is None:
                return "—"
            energy = part.photon_energy_eV
            return f"{energy.size} pts, {energy.min():g}–{energy.max():g} eV"

        scene = self.provenance.scene
        spatial = "—" if self.spatial is None else f"{self.spatial.shape} pixels"
        kind = "per-pixel factors"
        if self.spatial is not None and self.optical is not None:
            spatial, kind = "one optical window", "finite, unpixelated acceptance"
        rows = [
            ("cxr.incoherent", grid(self.cxr.incoherent), "incoherent PXR/CBS"),
            ("cxr.coherent", grid(self.cxr.coherent), "coherent PXR/CBS"),
            ("characteristic", grid(self.characteristic), "atomic lines, CXR grid"),
            ("channeling", grid(self.channeling), "planar channeling radiation, CXR grid"),
            ("transition", grid(self.transition), "transition radiation, CXR grid"),
            (
                "temporal",
                "—" if self.temporal is None else f"{self.temporal.time_fs.size} time samples",
                "response-free PXR/CBS intensity in photons / (electron sr fs)",
            ),
            ("brem", grid(self.brem), "bremsstrahlung continuum"),
            (
                "scene",
                "—"
                if scene is None
                else f"{type(scene.target).__name__}, "
                f"{type(scene.detector).__name__}, {self._emission_policy()}",
                "resolved inputs",
            ),
            ("case", f"Case, {len(self.case)} keys", "low-level transport input"),
            ("provenance", f"{len(self.provenance)} keys", "identity, models, diagnostics, env"),
            ("spatial", spatial, kind),
        ]
        if self.optical is not None:
            voltage = self.optical["optical_detected"]["reported_voltage_v"]
            rows.extend(
                [
                    (
                        "optical",
                        "33 pts, 1.5–3 eV",
                        "internal diagnostic and joint film estimate per primary",
                    ),
                    (
                        "optical_detected",
                        f"{voltage:.6g} V",
                        "reported pulse voltage after finite acceptance",
                    ),
                ]
            )
        return rows

    def __repr__(self) -> str:
        digest = self.provenance.identity_digest
        head = (
            f"Result({self.cxr.incoherent.normalization} normalization"
            f"{'' if digest is None else f', identity {digest[:12]}…'})"
        )
        width = max(len(name) for name, _, _ in self._summary_rows())
        return "\n".join(
            [head] + [f"  {name:<{width}}  {value}" for name, value, _ in self._summary_rows()]
        )

    def _repr_markdown_(self) -> str:
        """Notebook display: the result layout with grid sizes and ranges."""
        units = "photons / (electron eV sr)"
        rows = "\n".join(
            f"| `{name}` | {value} | {description} |"
            for name, value, description in self._summary_rows()
        )
        return (
            f"**Result** — {self.cxr.incoherent.normalization} normalization, "
            f"densities in {units}\n\n| attribute | contents | meaning |\n|---|---|---|\n" + rows
        )

    def _emission_policy(self):
        physics = self.provenance.get("physics")
        if physics is None:
            physics = getattr(self.provenance.scene, "physics", None)
        return "incoherent" if physics is None else physics.emission_policy

    def _acquisition_context(self):
        scene = self.provenance.get("scene")
        acquisition = (
            self.provenance["acquisition"]
            if "acquisition" in self.provenance
            else getattr(scene, "acquisition", None)
        )
        beam = getattr(scene, "beam", None)
        if acquisition is None or beam is None:
            raise ValueError("result was not produced with an acquisition configuration")
        if self.spatial is None:
            raise ValueError("result does not contain spatial factors")
        digest = self.provenance.get("observation_identity_digest")
        if not isinstance(digest, str):
            raise ValueError("result does not contain an observation identity digest")
        from ..instrument import Acquisition, NativeAcquisition

        if isinstance(acquisition, NativeAcquisition):
            acquisition = Acquisition(
                **dict(self.provenance["observation"]["acquisition"]["config"])
            )
        return acquisition, beam, digest, scene

    def acquire(
        self,
        *,
        pixels=None,
        region=None,
        components: tuple[str, ...] | None = None,
    ) -> AcquisitionBatch:
        """Score selected pixels using this result's frozen acquisition identity."""
        acquisition, beam, digest, _scene = self._acquisition_context()
        assert self.spatial is not None
        selected = (
            (("coherent", "brem") if self._emission_policy() == "coherent" else ("cxr", "brem"))
            if components is None
            else components
        )
        return self.spatial.acquire(
            acquisition,
            rep_rate_hz=beam.rep_rate_hz,
            bunch_charge_pc=beam.bunch_charge_pc,
            observation_digest=digest,
            pixels=pixels,
            region=region,
            components=selected,
        )

    def acquisition_image(
        self,
        energy_range_eV: tuple[float, float] | None = None,
        *,
        components: tuple[str, ...] | None = None,
        pixel_chunk: int = 1024,
    ) -> np.ndarray:
        """Return the configured total or reporting-window detector count image."""
        acquisition, beam, digest, _scene = self._acquisition_context()
        assert self.spatial is not None
        selected = (
            (("coherent", "brem") if self._emission_policy() == "coherent" else ("cxr", "brem"))
            if components is None
            else components
        )
        return self.spatial.acquisition_image(
            acquisition=acquisition,
            rep_rate_hz=beam.rep_rate_hz,
            bunch_charge_pc=beam.bunch_charge_pc,
            observation_digest=digest,
            energy_range_eV=energy_range_eV,
            components=selected,
            pixel_chunk=pixel_chunk,
        )


__all__ = [
    "COMPONENTS",
    "CxrSpectra",
    "FLUX_UNITS",
    "FluxUnits",
    "PixelMetadata",
    "PixelRayMap",
    "Result",
    "SpatialResult",
    "SpectralDensity",
    "SpectralFactors",
]
