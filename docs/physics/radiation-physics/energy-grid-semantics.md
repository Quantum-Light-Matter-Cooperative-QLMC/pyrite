# Energy-grid semantics

Source spectra use photon-energy coordinates in eV. Correct integration depends on whether each stored value is a sampled density, a bin-averaged density, or a bin mass. These conventions are shared by [spectral observables](spectral-observables.md), the radiation kernels, and [detector response](../detectors/detector-response.md).

Automatic continuum grids are graded. Detector broadening, Poisson scoring and Timepix input rebinning accept nonuniform nodes. See [detector and result grids](#uniform-only-consumers).

## Evaluation nodes are not bin edges

Two different objects are both spelled "an energy grid" in array form, and they are not interchangeable.

```{list-table} The two energy-coordinate roles.
:name: tbl-grid-roles
:header-rows: 1

* - Role
  - Array of length
  - Meaning of entry $i$
  - Correct use
* - Evaluation nodes $E_i$
  - $N$
  - The spectral function is *sampled* at $E_i$
  - Sampled densities: PXR/CBS lines, bremsstrahlung continuum
* - Bin edges $\epsilon_i$
  - $N+1$
  - Bin $i$ spans $[\epsilon_i, \epsilon_{i+1})$
  - Histogram quantities: detector channels, counts, integrated line masses
```

A sampled spectral function carries no information about bin boundaries; a histogram carries no information about where inside a bin its content sits. Converting between them is an approximation, never a relabelling.

Where centres must be turned into edges, the conversion is explicit and uses midpoints with one-sided outer half-widths:

```{math}
:label: eq-grid-midpoint-edges

\epsilon_i = \tfrac{1}{2}\left(E_{i-1} + E_i\right),
\qquad
\epsilon_0 = E_0 - \tfrac{1}{2}\left(E_1 - E_0\right),
\qquad
\epsilon_N = E_{N-1} + \tfrac{1}{2}\left(E_{N-1} - E_{N-2}\right).
```

{eq}`eq-grid-midpoint-edges` holds for nonuniform centres as written; `montecarlo/spectrum/characteristic.py::_energy_bin_edges_and_widths` uses this construction with the low edge additionally clamped to 0 eV. Its bin widths, including that clamp, must also be used when integrating characteristic and bin-mean PXR/CBS spectra.

## Density units

The primary quantity is a spectral density, $\mathrm{d}^2N/\mathrm{d}E\,\mathrm{d}\Omega$, in photons eV⁻¹ sr⁻¹ electron⁻¹. Putting the samples on a logarithmic grid does not convert the quantity to photons per decade, per $\ln E$, or per bin; it only changes where the same density is evaluated.

A stored spectrum needs its coordinates and quadrature convention to be integrated. A density is not a per-bin photon count.

## Integrate in physical energy with local widths

The yield over a range is

```{math}
:label: eq-grid-physical-integral

N = \int \frac{\mathrm{d}N}{\mathrm{d}E}\,\mathrm{d}E
\;\approx\;
\sum_i w_i \, \frac{\mathrm{d}N}{\mathrm{d}E}\bigg|_{E_i},
\qquad
w_i = \tfrac{1}{2}\left(E_{i+1} - E_{i-1}\right)
```

with the one-sided half-widths $w_0 = \tfrac{1}{2}(E_1 - E_0)$ and $w_{N-1} = \tfrac{1}{2}(E_{N-1} - E_{N-2})$ at the ends. Each node carries **its own** local width. A single $\Delta E$ reused across the grid is a special case of {eq}`eq-grid-physical-integral`, valid only when the grid is uniform.

### Log-energy integration needs the Jacobian

Sampling uniformly in $u = \ln E$ is a convenience for placing nodes. It does not change the integrand. The change of variable carries a Jacobian:

```{math}
:label: eq-grid-log-jacobian

\int \frac{\mathrm{d}N}{\mathrm{d}E}\,\mathrm{d}E
=
\int \frac{\mathrm{d}N}{\mathrm{d}E}\, E \,\mathrm{d}u,
\qquad u = \ln E .
```

Summing a photons/eV density against a constant $\Delta u$ — the mistake a uniform-looking log grid invites — omits the factor $E$ in {eq}`eq-grid-log-jacobian` and misweights the spectrum by orders of magnitude across a wide band. Either integrate in physical energy with {eq}`eq-grid-physical-integral`, or integrate in $u$ with the explicit $E$ factor. Both are correct; mixing them is not.

### Sampled densities and bin-integrated masses

A trapezoidal integral approximates the area under a function sampled at nodes. It can miss a line narrower than the node spacing.

An analytically integrated line profile instead gives the probability or yield inside each bin. Dividing that mass by the bin width produces a valid bin-averaged density, as the characteristic kernel does. Recover the mass by multiplying by the same width. Applying node-based trapezoid weights to that array changes the endpoint weights and need not preserve its yield.

Keep the quadrature convention with each component when combining a sampled continuum with bin-integrated lines.

(sinc-bin-mean-quadrature)=

### Bin-mean quadrature for PXR/CBS lines

The incoherent PXR/CBS line density is a sum of finite-time profiles $\operatorname{sinc}^2\!\left(a_j (E - E_{\mathrm{res},j})/\pi\right)$ with $a_j = (1 - \mathbf{v}\cdot\hat{\mathbf{n}})\, t_{L,j} / (2\hbar c)$ ([finite-time lineshape](../../validation/radiation-physics/finite-time-lineshape.md)). By default each profile is *sampled* at the nodes; a profile narrower than the node spacing then aliases and the trapezoid of {eq}`eq-grid-physical-integral` misses or double-counts its yield. The opt-in `line_quadrature="bin-mean"` instead writes, at each node, the profile's mean over that node's bin from {eq}`eq-grid-midpoint-edges`:

```{math}
:label: eq-grid-sinc-bin-mean

\bar S_{ij}
= \frac{\pi}{a_j\,(\epsilon_{i+1} - \epsilon_i)}
\left[F(x_{i+1,j}) - F(x_{i,j})\right],
\qquad
x_{i,j} = \frac{a_j\,(\epsilon_i - E_{\mathrm{res},j})}{\pi},
```

with the antiderivative of the normalized sinc squared

```{math}
:label: eq-grid-sinc-antiderivative

F(x) = \int_0^x \operatorname{sinc}^2 u\,\mathrm{d}u
= \frac{\operatorname{Si}(2\pi x)}{\pi} - x\operatorname{sinc}^2 x,
\qquad
F(\pm\infty) = \pm\tfrac12 .
```

Differentiating {eq}`eq-grid-sinc-antiderivative` returns $\sin(2\pi x)/(\pi x) - \sin(2\pi x)/(\pi x) + \sin^2(\pi x)/(\pi x)^2 = \operatorname{sinc}^2 x$; $x\operatorname{sinc}^2 x$ is the $\sin^2(\pi x)/(\pi^2 x)$ term with its removable $x = 0$ point made explicit. The result is a bin-averaged density in photons/eV. Consumers must preserve that interpretation; its yield is $\sum_i \bar S_i\,(\epsilon_{i+1} - \epsilon_i)$, which is the in-window line mass exactly, at any spacing and on nonuniform (windowed) grids alike.

Assumptions and scope:

* **Bin mean, not node value.** $\bar S_i$ is a bin average, so bin-mean spectra must be integrated with the bin widths of {eq}`eq-grid-midpoint-edges`. Those equal the trapezoid weights of {eq}`eq-grid-physical-integral` except in the two end bins, where the trapezoid takes half; a line within one bin of either end of the grid is misweighted by a trapezoid.
* **Truncation is reported, not folded back.** Mass beyond the outer edges is dropped, as for the characteristic Lorentzians; the dropped part is returned by `montecarlo/spectrum/cxr/_bin_quadrature.py::sincsq_window_mass`, and captured plus truncated equals $\pi / a_j$. This is the bookkeeping the distinction between node values and bin means protects: a bin-mean array is a bin mass per width, the same object `characteristic.py` writes, and it must not be resampled as if it were a node value.
* **Yield only.** Averaging over a bin smooths the profile: peak height falls and apparent width grows once the bin is comparable to $\pi / a_j$. Peak heights and FWHM keep the node quadrature and its resolution policy.
* **Incoherent only.** The coherent route squares a sum of amplitudes, and the flight-grouped reduction (numerical substeps) adds substep amplitudes before squaring; neither has a per-line bin mass, and both refuse `bin-mean`, as does `sinc_cutoff` truncation.

Limiting cases: as $\epsilon_{i+1} - \epsilon_i \to 0$, $\bar S_i$ tends to the node sample of a uniform grid, whose node is the bin centre; as $a_j \to \infty$ all of $\pi / a_j$ lands in the bin containing $E_{\mathrm{res},j}$.

Numerics. $F$ is evaluated through its tail complement $R(x) = F(x) - \tfrac12\operatorname{sgn}^{+}(x)$ (with $\operatorname{sgn}^{+}(0) = +1$), which decays like $-1/(2\pi^2 x)$; a bin mass is $R(x_{i+1}) - R(x_i)$ plus one whole line when $x_i < 0 \le x_{i+1}$. $\operatorname{Si}(t) - \pi/2$ is computed directly, never by subtracting from $\pi/2$, and everything is FP64 until the finished bin mean is cast to the working precision, so narrow bins and far tails do not cancel in float32. $\operatorname{Si}$ has one host evaluator (`scipy.special.sici` below $t = 48$, the auxiliary-function asymptotic series above) and one C evaluator shared by the CuPy fallback and the fused CUDA reduction (power series, continued fraction of $E_1(it)$, the same asymptotic series); the C evaluator is within $7\times10^{-16}$ of 40-digit `mpmath` for $t \le 4$ and within $2.1\times10^{-15}/t$ beyond.

[Validation: `sinc-bin-integration`](../../validation/radiation-physics/sinc-bin-integration.md).

#### Quadrature selection

The line-grid policy's `quadrature` field accepts `node` or `bin-mean`. It resolves from the per-call value, then stored configuration, then the `node` default; there is no environment override. The case's `line_quadrature` key preserves the choice when recomputation pins explicit coordinates and drops the policy.

A `bin-mean` policy uses payload schema 3 and participates in case, checkpoint, and cache identity. Selecting it does not change the automatic `sinc-oversampled` resolution policy (the sinc-Nyquist step divided by 8, #1214), which still targets node-sampled shape observables.

(spectral-support-integration)=

## Support-aware yields and explicit resampling

A stored component represents yield only over its **declared support**: $[E_0, E_{N-1}]$ for node samples, $[\epsilon_0, \epsilon_N]$ for bin means. A computational domain does not establish that emission is zero beyond it. `pyrite.results.spectral_support` and the `SpectralDensity.integrate`, `SpectralDensity.rebin` and `Result.integrated_yield` methods follow this contract; the legacy `Result.spectral_flux` table does not (see [below](#legacy-union-table)).

### Declared sampling

Producers declare each component's convention in `SpectralDensity.sampling`; consumers never infer it from the array shape. Results built by `pyrite.simulate` declare:

```{list-table} Declared sampling of Result families.
:name: tbl-result-sampling
:header-rows: 1

* - Family
  - Sampling
  - Native edges
* - `cxr.incoherent`
  - `bin-mean` with `line_quadrature="bin-mean"`, else `nodes`
  - `characteristic.py::_energy_bin_edges_and_widths` (midpoints, low edge clamped at 0 eV)
* - `characteristic`
  - always `bin-mean`
  - same edges
* - `cxr.coherent`, `channeling`, `transition`, `brem`
  - `nodes`
  - none
```

An observation-average density keeps its family's convention: it is a per-node, solid-angle-weighted average whose filter transmission is evaluated at the node, which for a bin mean approximates the transmission's mean over the bin. A `SpectralDensity` constructed without `sampling` keeps its historical meaning, node samples. `Result.combined_cxr` returns `sampling="mixed"` when it adds node and bin-mean parts; values are unchanged, but no single quadrature integrates such a sum. The planar per-pixel and directional quantity views (`QuantifiedSpatialSpectrum`, `QuantifiedDirectionalSpectrum`) report the same family convention, with native edges as `photon_energy_edges`, and `to_energy` converts edges with the density. A pixel `cxr_total` or `coherent_total` follows the `combined_cxr` rule: all-node parts retain `nodes`, equal-edge bin-mean parts retain `bin-mean`, and other sums report `mixed`. `measured=True` pixel spectra are always `nodes`, including an identity response: the detector-response contract reads and returns density at the energy coordinates, so native edges do not describe its output.

Observation true-object schema v2 stores each factor's sampling declaration and native bin edges as metadata, preserving numerical datasets and scientific identities. Finite-source slit observations use v3, which also stores per-origin solid angles and filter paths. `ObservationStore.load` reads all three schemas. For legacy v1 files, characteristic sampling follows from its component, but CXR sampling is unavailable (`SpectralFactors.sampling is None`): numeric spectra and scoring remain readable, while unmeasured CXR quantity views raise an actionable error. Reusing the observation through a resolved source plan restores the declaration; saving that known result upgrades the metadata atomically under the same identity.

### Coordinate and value requirements

Integration and resampling require finite, strictly increasing coordinates: duplicates and reordered nodes are refused rather than sorted or merged. A single node declares no interval and is refused; one bin with two edges is valid. Empty arrays, `NaN` or infinite densities and masked entries are refused, never zero-filled.

### Integrating node samples

Node samples integrate as the piecewise-linear interpolant over their support. For a window $[a, b]$, let $a' = \min(\max(a, E_0), E_{N-1})$ and $b'$ likewise. With $h_k = E_{k+1} - E_k$, the cumulative yield at $x \in [E_k, E_{k+1}]$ is

```{math}
:label: eq-grid-linear-cumulative

C(x) = \sum_{j<k} \tfrac{1}{2} h_j \left(f_j + f_{j+1}\right) + f_k \left(x - E_k\right) + \frac{f_{k+1} - f_k}{2 h_k} \left(x - E_k\right)^2 ,
```

the exact integral of the interpolant from $E_0$. The window yields are

```{math}
:label: eq-grid-support-split

N_\mathrm{in} = C(b') - C(a'), \qquad
N_\mathrm{below} = C(a'), \qquad
N_\mathrm{above} = C(E_{N-1}) - C(b'),
```

so $N_\mathrm{in} + N_\mathrm{below} + N_\mathrm{above} = C(E_{N-1})$, the trapezoid of {eq}`eq-grid-physical-integral` over the whole grid. Parts of $[a, b]$ outside the support are reported as `uncovered_eV`, not as zero yield. Bin means use the same split with the piecewise-constant cumulative $C(x) = \sum_{j<k} \bar S_j (\epsilon_{j+1} - \epsilon_j) + \bar S_k (x - \epsilon_k)$, which is exact under the assumption of uniform density within each bin.

Families combine by **summing native integrals**, $N = \sum_c N_c$. Each family is integrated on its own support; none is interpolated onto another's grid. The combined support is the union of family supports, and a window part that no family supports is uncovered.

*Limiting cases.* A window equal to the support returns the full integral with zero cropped mass. A window disjoint from the support returns zero inside mass, the full integral as cropped mass, and the whole window as uncovered. For a linear density, {eq}`eq-grid-linear-cumulative` is exact for any node placement, including nonuniform nodes and nonzero endpoint values.

### Three separate operations

Resampling is never implicit. Native samples, including narrow lines, remain unchanged unless one of these operations is requested. Each takes explicit target coordinates or edges and a boundary policy:

* **Target-node interpolation** (`SpectralDensity.interpolate`, `outside="raise"` or `"nan"`) evaluates the linear interpolant at target nodes. It is pointwise only: a coarse target grid preserves neither integrated yield nor line shape. Bin means refuse it.
* **Node-to-bin integration** (`SpectralDensity.rebin` of node samples) applies {eq}`eq-grid-linear-cumulative` at every target edge, $M_i = C(e_{i+1}) - C(e_i)$.
* **Bin-mean overlap rebinning** (`SpectralDensity.rebin` of bin means) reuses `_grid_semantics.py::rebin_piecewise_constant_density`, the detector-input overlap integral. Finer target bins inherit their parent's mean and do not recover unresolved structure.

Both rebinning operations conserve represented mass: $\sum_i M_i + N_\mathrm{below} + N_\mathrm{above}$ equals the source integral. `boundary="raise"` refuses target edges beyond the support. `boundary="clip"` bins only the supported part, reports each bin's `supported_width_eV`, and makes `mean_density` `NaN` wherever a bin is only partly supported.

A change of energy unit (`QuantifiedSpectrum.to_energy`) scales coordinates, native edges and density together and preserves every integral; it is not resampling.

Acquisition reporting bins (`instrument/acquisition.py`) partition detected event mass, a different measure with its own underflow and overflow channels; they are not reused here.

(legacy-union-table)=

### Removed legacy union table

`Result.spectral_flux` (removed in 0.29.0) interpolated every family onto the union of all native nodes and filled zero outside each family's grid. It was a display table, not a yield representation, which is why it was retired in favour of native-grid views and `integrated_yield`:

* Between a family's own nodes, union nodes preserve its piecewise-linear integral.
* Beyond its support, the zero fill adds a bridging triangle from each nonzero endpoint to the next union node. For CXR $(100, 300)\,\mathrm{eV} \mapsto (2, 4)$, characteristic $(100, 300) \mapsto (0.5, 0.5)$ and brem, all declared as node samples, $(100, 200, 400) \mapsto (1, 1, 1)$, the native integrals are 600, 100 and 300 (1000 in total); the trapezoid of the union `total` column is 1225, including triangles of 200 and 25 between 300 and 400 eV. A producer-built characteristic is a bin mean on edges $(0, 200, 400)$ and represents 200, not 100.
* Bin-mean families are read as node samples.

[Validation: `spectral-support-yield-conservation`](../../validation/physics-validation-ledger.md).

## A logarithmic grid cannot contain zero

$\ln 0$ is undefined, so a log grid has a strictly positive lower bound. That bound is a physical choice, not a numerical one: it is the low-energy edge of the modelled band, set by the data support of the attenuation and form-factor tables and by where the model stops being meaningful. The [bremsstrahlung](bremsstrahlung.md) infrared rise makes the choice observable — the integrated background depends on it.

A small positive epsilon would impose an arbitrary infrared cutoff. `_photon_continuum_floor.py::photon_continuum_floor_eV` instead uses the larger of a material-dependent plasma-energy scale and the data-support floor.

### Continuum floor

**The modelled band.** A continuum node is only meaningful where the medium's optics is. `materials/crystal.py::optical_constants` writes the medium as $n = 1 - \delta - i\beta$ with $\delta = (r_e \lambda^2 / 2\pi)\, n_a f_1$. In the high-frequency limit every electron responds freely, $f_1 \to Z$, and that expression is *identically* the free-electron result

```{math}
:label: eq-grid-plasma-floor

\delta(\omega) = \frac{\omega_p^2}{2\omega^2},
\qquad
\omega_p = \sqrt{\frac{n_e e^2}{\varepsilon_0 m_e}},
\qquad
n_e = \sum_i n_i Z_i ,
```

with $n_i$ the catalog number densities. The implementation uses $\hbar\omega_p$ as a material-dependent lower-bound scale, computed by `materials/attenuation.py::plasma_energy_eV`. Extrapolating the weak-refraction expression to $\omega=\omega_p$ gives $\delta=1/2$, outside its small-$\delta$ regime.

This is a free-electron estimate, not an exact optical threshold for each crystal. It assumes all $Z$ electrons respond freely in a homogeneous, isotropic, undamped bulk medium. Near the resulting scale, binding, collective response, and band structure limit that approximation.

*Limiting case.* $n_e \to 0$ gives $\hbar\omega_p \to 0$: an empty medium imposes no low-energy bound, and the floor falls back to pure table support.

**Data support.** The second bound is the lowest energy at which every table the continuum pipeline evaluates carries a real tabulated value rather than an extrapolation, measured from the packaged data and recorded with its provenance in `_photon_continuum_floor.py::DATA_SUPPORT_LIMITS_EV`: EEDL MF=26/MT=527 photon spectra reach 0.1 eV for every transport element, the EPDL2025 attenuation cross sections start at 1 eV, Chantler/FFAST (still read by the Si sensor models) reaches 1.01 eV (admitted on the strict interior, so 1.01 eV itself reads as out of range), and the digitized Eagle XO QE curve is documented valid from 12 eV. The QE table therefore binds, at 12 eV.

The plasma-energy term sets a material-dependent floor where it exceeds the data-support bound. Node placement above the floor is handled separately.

Uniform production bremsstrahlung grids apply the floor when material and requested band are resolved together in `campaign/sweep.py::build_cases`. If the declared start is too low, `floored_lattice_start_eV(material, step)` raises it to the first step multiple at or above the floor. A declared start above the floor is retained. A profile default of `0.0` means no additional lower bound beyond the material's floor.

The diagnostic band used to derive the upper endpoint, `energy_grid/derive.py::wide_brem_grid`, uses the same floor helper.

[Validation: `photon-continuum-floor`](../../validation/physics-validation-ledger.md).

Detector channels are a separate coordinate from the source mesh, and a real instrument does have a channel that starts at zero recorded energy — the Timepix output histogram begins at 0 eV so that charge-loss events below the input energy are still scored. Represent that channel with an **explicit edge at zero** in the detector's own edge array. Do not try to obtain it by lowering a log source grid toward zero.

`_grid_semantics.py::zero_based_detector_edges` builds exactly that, and keeps the two coordinates distinct once the source mesh carries a positive floor. Its first edge is always exactly 0 eV, reached one of two ways, because the two are physically different:

* the midpoint reflection of the first node lands **below** zero — there is no negative-energy half-bin, so the outer edge is clamped up to zero and the first node keeps one narrower bin;
* the reflection lands **above** zero, the ordinary case for a floored grid — the first node's bin is already correct and must **not** be widened, since stretching it down to zero would multiply that node's density by the extra width and invent photons. A *separate* explicit channel $[0, \epsilon_0)$ is prepended instead, carrying no source mass because the continuum model has no support below its floor. Callers prepend one zero to the density to stay aligned.

So a detector whose channel physically starts at 0 eV keeps its own boundary rather than inheriting the continuum's positive floor.

(continuum-node-refinement)=

### Continuum-node refinement

The floor fixes where a continuum grid *starts*. Where its nodes go between floor and ceiling is a second derived choice, and `_continuum_grid.py::refined_continuum_grid` (re-exported from `pyrite.energy_grid.refine`) makes it.

**Geometric baseline.** Multiplying a density by its local midpoint width {eq}`eq-grid-midpoint-edges` approximates midpoint quadrature for sufficiently fine cells. Its error on an interval of width $h$ is $(h^3/24)\,|n''|$, so the *relative* error contributed by that interval is

```{math}
:label: eq-grid-quadrature-error

\varepsilon_i \simeq \frac{h_i^2}{24}\,\left|\frac{n''(E_i)}{n(E_i)}\right| .
```

On a fine grid uniform in $u = \ln E$, the local spacing is approximately $h_i = E_i\rho$ with $\rho = \ln(E_\mathrm{stop}/E_\mathrm{floor})/(N-1)$, and for a local power law $n \propto E^{-p}$ the combination $h_i^2\, n''/n$ is *independent of $E$*. A geometric grid therefore equidistributes {eq}`eq-grid-quadrature-error` across the smooth parts of the band. Edges and endpoints need separate treatment.

**Edges and endpoints.** {eq}`eq-grid-quadrature-error` assumes $n$ has a bounded second derivative across the interval. The modelled escaping continuum $n(E) = S(E)\,e^{-\mu(E)\ell}$ can have unresolved structure at absorption edges and kinematic endpoints. An unresolved jump produces a first-order quadrature error:

* **Absorption edges.** $\mu$ steps by a finite ratio across an interval far narrower than the local $E\rho$. The emitted $S$ is smooth there — bremsstrahlung has no feature at an absorber's edge — so the whole discontinuity sits in the escape factor.
* **Kinematic endpoints.** $S$ is identically zero above the highest instantaneous electron energy $E^\ast$, which for a run that only loses energy is the incident energy. At $E^\ast$ the density steps to zero: a jump of relative size 1.

**The rule.** Put a grid coordinate *on* the discontinuity, and refine no further than the resolution at which the model itself represents it.

* **Absorption edges.** Each jump is located in the table its attenuation is read from (`montecarlo/spectrum/cxr_seeds.py::absorption_edge_brackets`, shared with the line-window seeds so one locator serves both axes). Since #274 the medium's escape $\mu$ comes from EPDL2025, so its edges are the EPDL photoionization edges, anchored as a pair straddling each edge; the silicon detection path still attenuates with Chantler $f_2$, whose jump is the steepest adjacent $f_2$ ratio near each xraydb edge energy. Both nodes of each located bracket become exact grid coordinates, so the jump lies inside a single interval bounded by tabulated energies, and the surrounding native nodes are sampled at their own median spacing. Below that spacing the model carries no information, so refinement stops. Where marks overlap (the S $L_2$ doublet, Ta $M_2$ beside S $K$, a gold substrate's $M$ edges under a W or Pt film), every anchor survives the merge: no other mark's sample and no baseline node is kept strictly inside an anchor pair (#1171). An EPDL pair (and the endpoint pair) is centred on its feature, so what it must deliver is a bin edge — a node midpoint — on that feature. When two centred pairs overlap, no grid holds both as adjacent nodes, so they are re-anchored as one chain $x_0<x_1<x_2$ with $x_k+x_{k+1}=2E_k$ and a shared node $x_1=(E_1+E_2)/2$; each edge then still lies exactly on a bin edge. A Chantler pair is two native nodes with the jump between them and is never moved. Elements come from the catalog composition of every medium of the target — the film and, in a layered target, each layer beneath it, since each radiates and absorbs and its escape $\mu$ is EPDL like the film's (#1164) — plus the detection path, which in this repository is the silicon sensor shared by both detector models.
* **Kinematic endpoints.** Placing a bin *edge* exactly at $E^\ast$ removes the first-order term outright, and with midpoint edges that is one node pair straddling $E^\ast$ at the grid's own local spacing: a local pair of nodes. The bin below then carries the tip and the bin above is exactly empty.

*Assumptions.* The target's media are the absorbers whose edges enter the escape factor (detector-path edges act through the response instead, not through $\ell$); the emitted $S$ is smooth across an absorber edge; the edge locator uses the native Chantler tabulation; and the modelled cutoff at $E^\ast$ is sharp — which it is in EEDL, where the photon spectrum is tabulated to $k = T$ and is zero above.

*Limiting case.* A band containing no located edge and no interior kinematic endpoint returns the geometric baseline **identically, node for node**. Adding structure adds nodes; adding none changes nothing. Equally, an edge whose jump falls outside $[E_\mathrm{floor}, E_\mathrm{stop}]$ is reported and dropped, never refused: it places no requirement on a grid over a band it is not in.

**Production default (#278).** A profile that declares no `E_grid_brem` leaves the sweep's continuum bins empty, and each case resolves `automatic_continuum_grid(medium, E0)`: this refinement on a geometric baseline of fixed step $\rho = 0.0025$ from the medium floor to $E_0 e^{\rho}$, so the kinematic endpoint is always interior and anchored. For a layered target the floor is the highest floor over the film and every layer beneath it: each layer radiates and lies on some escape path, so a node below any layer's floor is outside that layer's model domain. Nodes are $E_\mathrm{floor}\,r^k$ with $r=e^{\rho}$ evaluated once by a fixed Taylor sum, built by repeated multiplication and closed exactly at $E_0 r$, using only correctly rounded IEEE-754 basic operations: case identity hashes the node bits, and `log`/`exp`/`geomspace` differ by an ulp or two between CPUs. The node count grows only logarithmically with $E_0$ (about 2.8k nodes at 30 keV and 5.5k at 30 MeV for HOPG, against 1.2 M for the former uniform 25 eV band at 30 MeV). A declared grid, uniform or exact, is used as declared. The policy string `CONTINUUM_GRID_MODEL` enters the dataset identity only for automatic sweeps, so declared-grid digests are unchanged; a layered target's automatic sweep carries `STACK_CONTINUUM_GRID_MODEL` instead, so bare-slab digests are unchanged too.

Refinement preserves the band endpoints and concentrates nodes around the located features. The derivation, assumptions, and checks are recorded in [Validation: `continuum-node-refinement`](../../validation/physics-validation-ledger.md).

(uniform-only-consumers)=

## Detector and result grids

The fixed-width EDS blur in `convolve_detector` uses a zero-padded Gaussian filter on uniform grids. It truncates the kernel at four standard deviations, so the discrete edge loss can differ slightly from the continuous tails reported by `return_outside=True`.

On graded grids the [EDS blur](../../validation/detectors/detector-gaussian-blur.md) weights each source density by its midpoint-cell width. It scales the sampled Gaussian to the probability inside the outer cell edges. [Eagle XO photon counting](../../validation/detectors/eaglexo-energy-redistribution.md) uses this rule on both uniform and graded grids, with a separate width for each incident energy. Integrating the output with the same cell widths and adding both tails recovers the detected input mass. Coarse cells can still obscure the line shape.

`detectors/_si_sensor.py::poisson_core` converts density to bin mass with each node's local midpoint-cell width. `TimepixResponse` uses the same explicit source edges and overlap integrals when aggregating a nonuniform source mesh onto its independent, uniform response-input channels. Uniform grids use scalar-width arithmetic. The `sinc_cutoff` line window searches the actual energy coordinates and is also nonuniform-safe.

`results/metrics.py::cxr_metrics` is nonuniform-safe: it maps `scipy.signal.peak_widths`' fractional sample crossings to energies by interpolating `E` directly (`_sample_energy`, `_integrate_energy_window`), so the dominant-line window and its integral use the actual energy coordinates. This supports nonuniform grids without making unresolved features exact.

Grid identity is a related contract: a cache key of (size, first node, last node) does not identify a grid, because a linear and a logarithmic grid over the same interval with the same node count share all three. Detector response caches key on the complete coordinates through `pyrite.energy_grid.semantics.grid_identity`.

The uniformity check tolerates the rounding jitter a grid built by `numpy.linspace` or `numpy.arange` unavoidably carries, including the case where the step is small compared with the absolute energy (a 2.5 × 10⁻⁵ eV step at 1600 eV is only ~10⁸ float64 ulp wide). It is not a physics tolerance and must not be used as one.
