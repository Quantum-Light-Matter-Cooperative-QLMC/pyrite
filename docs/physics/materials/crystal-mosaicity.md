# Crystal mosaicity

Real crystals are **mosaic**: an incoherent ensemble of small, slightly misoriented perfect crystallites whose orientations follow a Gaussian distribution about the mean. The width is the **mosaic spread** η, quoted as a rocking-curve FWHM (e.g. HOPG grades ZYA 0.4° / ZYB 0.8° / ZYH 3.5°; good bulk TMDs ~0.2–0.5°; CVD/exfoliated flakes up to a few degrees). Because the PXR/Bragg coherence angular width is far smaller than η, the crystallites radiate **incoherently**, and the observable is the single-crystal spectral-angular distribution **averaged over the orientation distribution** (i.e. over the spread of the reciprocal vector **g**).

This is the standard kinematical mosaic-crystal treatment (Darwin mosaic-block model; in PXR specifically: Nasonov; Feranchuk–Ivashin; and the 2026 *Rad. Phys. Chem.* paper "The Effect of Crystalline Mosaicity on the Spectral-Angular Distribution of Parametric X-ray Radiation").

Two implementations are available: **analytic detector broadening** and an explicit **Monte-Carlo mosaic average.**

**Default route (#1207).** `mosaic_route="auto"` is the default. It resolves per run:
- incoherent emission on a mosaic crystal uses the sampled crystallite average (`"mc-sampled"`) at 256 draws per history, unless `mosaic_nodes` is set. These cases record `mosaic_route_model = "mc-sampled-k256-v1"`.
- coherent and `"both"` emission keep the analytic detector-stage width and warn that the source spectrum is not mosaic-broadened. A coherent sum cannot mix crystallites across histories.
- full-fiber runs keep `"analytic"`, which they refuse with a mosaic, so their mosaic needs an explicit `"mc"`.
- perfect crystals are unaffected and keep their historical identity.

The analytic route leaves the intrinsic source spectrum unbroadened. On HOPG at the catalog 0.8°, even its detector-stage Gaussian is about 2.6 % narrow in FWHM against the sampled reference. Sampled `K = 256` meets every #1143 margin from 1024 to 16384 histories, at 1.8× the perfect-crystal scoring cost. See the [default qualification](mosaic-default-qualification-1207).

## HOPG mosaic grades (#1497)

HOPG mosaic is a named commercial grade, not one fixed value. Catalog `hopg` keeps the ideal Bernal fiber and names its default grade, `mosaic_grade = "ZYB"`; its `mosaic_fwhm_deg` (0.8°) follows from that grade. The cited table is `mosaic_grades` in `crystals/hopg.toml`:

| Grade | Nominal FWHM | Source |
|---|---|---|
| ZYA | 0.4° | SPI Supplies, *Technical Note HOPG*, Table 1: 0.4 ± 0.1° |
| ZYB (default) | 0.8° | same table: 0.8 ± 0.2° |
| ZYH | 3.5° | same table: 3.5 ± 1.5° |
| HAPG | 0.056° | Legall (2006), (002) mosaic rocking-curve FWHM of one 15 µm film (a Lorentzian mosaic fit gives 0.042°) |

The ZYA/ZYB/ZYH values are nominal vendor centres. The manufacturer (Momentive) quotes typical ranges of 0.3–0.5°, 0.5–1.0° and 1.0–5.0°, and a single sample can lie anywhere in them. HAPG is one measured film, not a specification. Ohler et al. (2000) measured 0.15–0.25° local spreads in HOPG domains. Use an explicit FWHM when your sample's rocking curve is measured.

Select a grade or a value per run on a mosaic target (`Slab(..., mosaic=True)`) with the campaign-compatibility `pyrite.campaign.sweep.Sweep`. The supported scene API (`pyrite.Sweep`, `Numerics`) has no grade field and runs the catalog default grade:

```python
Sweep(target=Slab("hopg", 5000.0, mosaic=True, footprint=...), mosaic_grade="ZYH")
Sweep(target=Slab("hopg", 5000.0, mosaic=True, footprint=...), mosaic_fwhm_deg=0.25)
```

`mosaic_grade` and `mosaic_fwhm_deg` are mutually exclusive. An unknown grade, or a grade on a crystal with no grade table, is refused at construction (even without `mosaic=True`) and the error lists the available grades. Without `mosaic=True` the grade is ignored and does not enter the dataset identity. The default grade leaves every identity and output unchanged. An explicit grade adds `mosaic_grade` and its resolved `mosaic_grade_fwhm_deg` to the dataset identity. Its mosaic cases record `mosaic_grade` as provenance, excluded from the content key, so a grade and the equal explicit FWHM share cached case results. The dataset-level identity still differs between the default, an explicit grade and an explicit FWHM. From #1485, 0.4–0.8° changes integrated yield by at most 0.1 % but line shapes by 1–17 %, and 3.5° adds up to +6.6 %.

For the experimental full-fiber model, the direct scorer (`FiberReflectionSet.spectrum`, `score_fiber_case`) accepts `mosaic_sampling="history"` with the deterministic roll quadrature (#1497). At 2 eV the Gauss–Hermite tilt rule is not converged (3² against 5² differs by 4–15 % at 0.8° and 5–33 % at 3.5°), while per-history sampling costs 1.3–1.7× the Bernal arm (#1485). Campaign fiber runs sample mosaic through the joint history roll (`FiberAverage(roll_sampling="history")` with `mosaic_route="mc-sampled"`, #1527); a campaign with quadrature rolls still requires `mosaic_route="mc"`.

For fixed counts and an explicit bin-mean grid, detector-cone copies
inherit the incident primary's roll and tilt draws. [Line-scoring
roulette](../../validation/beam-transport/line-scoring-roulette.md)
uses the same orientations to measure and score the whole primary.
The full fiber domain still determines continuum subtraction.


---

## Analytic broadening

### What it does

A mosaic tilt rotates **g**, and only the numerator `v·g` of the resonance `E_res = ħc·(v·g)/(1 − v·n̂)` depends on g. To first order a tilt δ shifts the line by `dE/E = −tan(ψ)·δ`, ψ = ∠(v, g). A Gaussian mosaic of rocking-curve FWHM η therefore broadens the line by a Gaussian of energy width

```{math}
\mathrm{FWHM}_\mathrm{mosaic} = E \cdot |\tan \psi| \cdot \eta
```

added **in quadrature** with the energy-dispersive spectrometer (EDS) resolution and detector-aperture widths and applied through the same Gaussian convolution path. The **unbroadened source** spectrum is untouched — mosaicity enters only the detector-convolution FWHM, so a record computed with `mosaic=False` can be re-broadened at plot time.

### Where it lives

- `montecarlo.mosaic_fwhm_eV(E, ψ, η_rad)` — the formula above.
- `montecarlo.mosaic_psi_rad(case, E_pk)` — $\psi$ for the reflection whose nominal (unscattered-beam) resonance is nearest the peak; uses the shared `montecarlo._orientation_R` (extracted from `mc_cxr_spectrum`).
- `results.store_result` — adds the term in quadrature, gated on `case["mosaic_fwhm_rad"]`, capped at `E_pk`.
- `data/catalog/crystals/<key>.toml` — optional per-crystal `mosaic_fwhm_deg`; the immutable `materials.CATALOG` and `materials.crystal.load_crystals` surface it.
- `Scene(target=Slab(…, mosaic=True), …)` → public case lowering → `case["mosaic_fwhm_rad"]`. `mosaic` is target state; the width comes from the catalog crystal. Route and quadrature controls live under `Numerics.convergence`.
- `plots.plot_mosaic_comparison` — overlay grades from one record.
- Tests: `tests/montecarlo/spectrum/test_mosaic.py`.

### Model Limitations

- **Energy-shift only.** It holds the amplitudes (polarization projection `g·e`, the PXR detuning `|k+g|²−ω²`, the CBS braced products) fixed across the mosaic cone — these all depend on g *direction*. Good while the line is narrow; approximate once it is broad.
- **Diverges at grazing.** `tan ψ → ∞` as $\psi$ → 90° (g grazing v), so the term is capped at `E_pk` and is unreliable at steep tilts near grazing.
- **Often sub-dominant.** The electron multiple-scattering Doppler spread already broadens the line in thick/bulk crystals, so mosaic broadening is mostly visible in thin / near-perfect samples and for the high-mosaic ZYH grade.
- **Single representative ψ.** It uses the nominal beam direction (like `aperture_fwhm_eV` uses nominal θ_obs), not the per-segment scattered velocities.
- **No comparison to measurement.** The broadening has not been compared with measured HOPG rocking-curve or line widths.

---

## Monte-Carlo mosaic average

### What it does

`mc_cxr_spectrum(..., mosaic_fwhm_rad=<rad>, mosaic_nodes=<n>)` replaces the post-hoc Gaussian with a true incoherent average **inside** the spectrum: it sums the per-reflection block over a set of crystallite orientations drawn from the mosaic distribution, recomputing the polarization pair `e_s/e_p`, `E_res`, the amplitudes `A_PXR/A_CBS` and the sinc lineshape at each orientation, weighted by the mosaic PDF. The structure-factor tabulations (`chi_g`/`U_g`) depend on hkl + energy, **not** orientation, so they are computed once per reflection and reused; the self-absorption geometry is mosaic-independent (only its `μ(E_res)` is re-evaluated, cheaply).

`mosaic_fwhm_rad=None` **or** `mosaic_nodes ≤ 1` is the **perfect-crystal fast path**, which returns the single-orientation result bit-for-bit.

### Orientation quadrature

The mosaic average is a 2-D integral of a *smooth* integrand (spectrum vs crystallite tilt) against a Gaussian weight — textbook **Gauss-Hermite**. The implementation (`montecarlo._mosaic_quadrature`) uses a 2-D product Gauss-Hermite rule over the tilt of the crystallite normal: per-axis σ = η_FWHM / 2.3548 (the rocking curve is the 1-D projection), `mosaic_nodes` nodes per axis, **K = mosaic_nodes² orientations**, weights summing to 1. Each node's tilt rotates **g** by a Rodrigues rotation (`_small_tilt_R`) at the existing `_orientation_R` hook.

Deterministic quadrature is used instead of randomly drawn orientations: it **converges in far fewer evaluations** for a smooth integrand and needs **no RNG sub-stream** (so it never couples to the transport `seed`). The single-node (K=1) rule sits exactly at zero tilt, which makes the perfect-crystal path bit-for-bit.

### Convergence: moments vs lineshape

The **moments converge fast.** Integrated yield, mean energy and the second-moment width are converged by `mosaic_nodes ~ 5` (nodes 5 vs 9 agree to a few × 10⁻⁶ on the HOPG ZYH line integral). For a width-vs-rocking-curve comparison this is enough.

The **detailed lineshape converges slowly when the mosaic spread ≫ the unbroadened source-line width.** Each node contributes a shifted copy of the narrow base line; for HOPG (00l) the energy shift is essentially 1-D in the in-plane tilt, so a handful of nodes gives a handful of discrete copies and the summed line is *lumpy* until the node spacing in energy drops below the unbroadened core width. A smooth broad lineshape needs `mosaic_nodes` scaling with (mosaic width / unbroadened source width): HOPG ZYH (3.5°) on a thin film needs ~30–40 nodes/axis for a smooth core; ZYA/ZYB (0.4/0.8°) are smooth by ~9–13. Cost is K = `mosaic_nodes²` evaluations of the line hot loop, **serial under CuPy**, so the broad-lineshape regime is genuinely expensive. The Gauss–Hermite default (`mosaic_nodes=None`, which resolves to 5 for `"mc"`) targets converged moments; raise it for a publication-quality broad lineshape, or use the sampled route.

### Sampled crystallites (`mosaic_route="mc-sampled"`)

The sampled route estimates the same incoherent average without the node set (#1185). Each electron **history** is one crystallite: it gets `K = mosaic_nodes` tilts drawn from the mosaic Gaussian, and every row of that history and every reflection is scored at each tilt with weight `1/K` (one crystallite rotates every **g**). Because the observable is linear in the single-orientation spectrum,

$$
\mathbb{E}\Big[\tfrac1K \textstyle\sum_k S(E;\,\mathbf t_{e,k})\Big] = \int S(E;\mathbf t)\,p_\eta(\mathbf t)\,d^2\mathbf t ,
$$

so the estimator is unbiased for the `mosaic-mc` average. The tilts are continuous, so the replica bias disappears. The error is statistical and falls with the number of histories, and the cost is `K` rather than `nodes²` evaluations of the line loop.

- **Draws.** Draw `k` of history `e` is `σ Φ⁻¹((p_k + s_e) mod 1)` per axis. `p_k` is a `K`-point rank-1 (Fibonacci-type) lattice, and `s_e` is a per-history Cranley–Patterson shift. Each draw is an exact Gaussian sample, and the lattice stratifies a history's `K` draws. `K = 1` is plain Monte Carlo.
- **RNG.** The shift is counter draws 0 and 1 in the `SeedSequence(seed).spawn(8)[7]` child ([random streams](../../computation/random-streams.md)), keyed by `elec_id`. It never touches transport. It depends only on `(seed, elec_id)`, never on chunking, electron blocks or backend. The tilts are formed on the host in float64 and gathered per row on the device.
- **Granularity.** Per history means a crystallite larger than the electron track, which was the decision recorded on #1185. All granularities share the same mean; only the error bars and the seed-level correlations differ.
- **Scope.** The sampled route covers incoherent emission, including the flight-grouped reduction (a flight's substeps share their history's crystallite). The coherent route refuses it, because a phase-coherent sum across histories would interfere different crystallites. `η → 0` returns the perfect crystal bit-for-bit. Line-grid window seeds use the same per-history tilts.
- **Validation.** Ledger row `mosaic-mc-sampled`; tests in `tests/montecarlo/spectrum/test_mosaic_sampled.py`.
- **Convergence and cost.** On HOPG at 0.8°, sampled `K = 256` meets the #1143 shape margins, where Gauss–Hermite `N = 65` is still 5–32 % narrow in FWHM. At production populations (16384 histories) one mosaic shift suffices. See the [production-scale studies](../../validation/materials/mosaic-mc-sampled.md#production-scale-studies-1185).

### Where it lives

- `montecarlo._mosaic_quadrature(fwhm_rad, nodes)` / `_small_tilt_R(dx, dy)` — the quadrature and the tilt rotation.
- `montecarlo.mc_cxr_spectrum(..., mosaic_fwhm_rad, mosaic_nodes)` — the orientation loop.
- `montecarlo.run_case` / `_spectrum_case` — read `case["mosaic_mc_fwhm_rad"]` / `case["mosaic_mc_nodes"]`, and `case["mosaic_mc_sampling"] == "history"` for the sampled route.
- `montecarlo/spectrum/cxr/_mosaic_sampled.py` — the per-history tilts (`mc_cxr_spectrum(..., mosaic_sampling="history", mosaic_seed=seed)`).
- `Scene(target=Slab(…, mosaic=True), …)` with `Numerics(cxr_reflections=CxrReflections(mosaic_route="mc", mosaic_nodes=…))` sets the `mosaic_mc_*` case keys **and turns the analyti `store_result` term off** — the two routes are mutually exclusive (applying both double-counts the broadening).
- Checks: `checks/mosaic_mc_check.py`; synthetic unit tests (quadrature + wiring): `tests/montecarlo/spectrum/test_mosaic_mc.py`.

```python
import pyrite as pr
from pyrite.config import RadiationNumerics

beam = pr.Beam(
    energy_keV=30.0, transverse=pr.beams.Spot(fwhm_x_mm=1.0), longitudinal=pr.beams.PointBunch()
)
target = pr.geometry.Slab("hopg", thickness_ang=10_000.0, width=None, height=None, mosaic=True)
detector = pr.Detector()
numerics = pr.Numerics(
    radiation=RadiationNumerics(
        cxr_reflections=pr.config.CxrReflections(mosaic_route="mc", mosaic_nodes=35)
    )
)
result = pr.simulate(beam, target, detector, numerics=numerics)
```

The supported high-level API uses the catalog's `mosaic_fwhm_deg`. Campaign compatibility helpers still permit explicit run-level width overrides, but they are not part of the supported scene API.

### Behavior (`checks/mosaic_mc_check.py`; HOPG (002), 30 keV, θ_obs 90°)

- K=1 / `fwhm=None` reproduce the perfect crystal bit-for-bit; η→0 converges to it.
- The line broadens monotonically with grade (core FWHM 10 → 12 → 17 → 53 eV for perfect / ZYA / ZYB / ZYH) and the peak drops.
- The added width matches the analytic `E·|tan ψ|·η` to within ~10% in the small-η limit, where the analytic route is valid.
- The integrated yield is nearly conserved (ZYH/perfect = 0.999) for this fixed-detector, whole-line observable; broadening, not a yield change, dominates. Yield changes reported in the literature arise in other geometries and observables (fixed narrow window, divergent beam). The energy-shift-only analytic route cannot reproduce any yield change.

### Relation to the detector solid-angle integral

Mosaic averaging shares the "incoherently sum over a distribution of a direction" structure with the [detector solid-angle integral](../detectors/detector-solid-angle.md): **g** for mosaic, n̂ for the aperture. Combining them multiplies the cost (K × N_dir).
