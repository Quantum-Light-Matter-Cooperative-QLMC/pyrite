# Detector forward models (downstream — lower risk)

Part of the [physics validation ledger](physics-validation-ledger.md). See the [validation methodology](methodology.md) for the status lifecycle and the [domain inventories](domain-inventories.md) for a claim-by-claim index.

## `detector-angular-acceptance`

- **Claim:** a centred spherical patch has $\Omega=2\Delta\phi\sin\theta\sin(\Delta\theta/2)$, with its missing span or solid angle uniquely resolved from any two specified values
- **Code:** `detectors/acceptance.py::AngularAcceptance.resolve`
- **Source:** unit-sphere area element $d\Omega=\sin\vartheta\,d\vartheta\,d\phi$, integrated over constant-polar/constant-azimuth bounds
- **Status:** anchored
- **Checks:** positive units, near-pole inversions, full-sphere boundary, unattainable spans rejected, small-patch limit, independent latitude quadrature
- **Anchor:** `tests/detectors/test_acceptance.py::test_angular_acceptance_round_trip`; `tests/detectors/test_acceptance.py::test_angular_acceptance_analytic_reference_and_small_patch`
- **Notes:** angles are full spans; polar interval stays in $[0,\pi]$, azimuth spans at most $2\pi$. Positive centred patches at either pole are impossible. Fresh-context source-to-code derivation matches, with independent quadrature and limiting-case regression anchors; [derivation](detectors/detector-angular-acceptance.md).

## `detector-sensor-acceptance`

- **Claim:** a centred source-facing rectangle has exact $\Omega=4\arctan[wh/(2d\sqrt{4d^2+w^2+h^2})]$ and local polar/azimuthal full spans $2\arctan[h/(2d)]$, $2\arctan[w/(2d)]$
- **Code:** `detectors/acceptance.py::SensorAcceptance.resolve`
- **Source:** [PNNL-19616](https://digital.library.unt.edu/ark:/67531/metadc829646/m2/1/high_res_d/1023130.pdf), §2.3.2a, p. 9, centred specialization of the four-corner expression; projected-area definition of solid angle
- **Status:** anchored
- **Checks:** positive finite lengths, scale invariance, small-sensor limits, cube-face reference, independent projected-area quadrature for large rectangles
- **Anchor:** `tests/detectors/test_acceptance.py::test_sensor_acceptance_exact_rectangle`; `tests/detectors/test_acceptance.py::test_sensor_acceptance_small_sensor_and_scale_invariance`
- **Notes:** height is polar, width is along the local azimuthal tangent; local opening angles are not global longitude intervals. Scalar central-direction scoring remains an approximation for nonuniform intensity. The legacy `PlanarDetector.scalar_detector()` approximation is unchanged. Fresh-context source-to-code derivation matches, with independent quadrature and limiting-case regression anchors; [derivation](detectors/detector-sensor-acceptance.md).

## `detector-slit-acceptance`

- **Claim:** a centred source-facing slit of narrow width $w$ and length $\ell$ at distance $L$, rolled by $\psi$ from its length axis to the local azimuthal tangent, has roll-invariant $\Omega=4\arctan[w\ell/(2L\sqrt{4L^2+w^2+\ell^2})]$ and local polar/azimuthal full spans $2\arctan[h/(2L)]$, $2\arctan[b/(2L)]$ with projected extents $h=w|\cos\psi|+\ell|\sin\psi|$, $b=\ell|\cos\psi|+w|\sin\psi|$
- **Code:** `detectors/acceptance.py::SlitAcceptance.resolve`
- **Source:** the centred-rectangle projected-area integral of `detector-sensor-acceptance` ([PNNL-19616](https://digital.library.unt.edu/ark:/67531/metadc829646/m2/1/high_res_d/1023130.pdf), §2.3.2a, p. 9), invariant under rotation about the line of sight; extents of a rotated rectangle's projection onto the tangent axes
- **Status:** anchored
- **Checks:** units, roll-invariant $\Omega$, $\psi\to180^\circ-\psi$ symmetry, $\psi=0$ and $90^\circ$ equal `SensorAcceptance`, small-slit limits $\Omega\to w\ell/L^2$ and $\Delta\theta\to h/L$, independent quadrature over the rolled rectangle
- **Anchor:** `tests/detectors/test_slit_acceptance.py::test_roll_zero_equals_sensor_with_width_polar`; `tests/detectors/test_slit_acceptance.py::test_roll_ninety_swaps_to_sensor_height_length`; `tests/detectors/test_slit_acceptance.py::test_projected_extents_use_opening_angles`; `tests/detectors/test_slit_acceptance.py::test_small_slit_limits`
- **Notes:** idealized point source on the slit normal; no line curvature, source size, diffraction or grating coupling. Scoring still uses the central direction times $\Omega$ with the Gaussian polar-span broadening, which treats the polar span as uniform; the true polar distribution is trapezoidal for $0<\psi<90^\circ$, so the broadening is exact only at $\psi=0^\circ$ and $90^\circ$. At intermediate roll the uniform-span model overestimates the aperture rms by $(a+c)/\sqrt{a^2+c^2}\in[1,\sqrt2]$ with $a=w|\cos\psi|$, $c=\ell|\sin\psi|$. Fresh-context source-to-code derivation matches (2026-11-10), with independent quadrature and limiting-case regression anchors; [derivation](detectors/detector-slit-acceptance.md); physics note: [slit section](../physics/detectors/detector-solid-angle.md#slit-acceptance).

## `positioned-filter-attenuation`

- **Claim:** primary photons reaching pixel centre `p` through finite plates have factor `T_p(E) = exp[-Σ_j μ_j(E)ℓ_pj]`, where each `ℓ_pj` is the exact source-to-pixel ray length inside plate `j`; pixel flux is `F_p(E) = I_q(p)(E) ΔΩ_p T_p(E)`
- **Code:** `materials/attenuation.py::linear_attenuation_inv_mm`; `_planar_geometry.py::planar_rays`; `instrument/geometry.py::{ray_box_path_lengths,_round_paths,_boolean_paths}`; `instrument/attenuation.py::primary_transmission`
- **Source:** Bouguer--Beer exponential attenuation; `μ_j` is the narrow-beam total of `narrow-beam-total-attenuation`, sourced from EPDL2025 since issue #274 (Henke et al. 1993 `f₂` convention / Chantler tabulation before it)
- **Status:** rederived
- **Checks:** implementation-side units, positive optical depth, zero-filter identity, uncovered-ray identity, normal-incidence thickness, compound additivity, plate-order invariance; fresh-context derivation and external numerical oracle pending
- **Anchor:** `tests/materials/test_attenuation.py`; `tests/instrument/test_attenuation.py`; `tests/instrument/test_geometry.py`; `tests/campaign/test_assembly_photon.py::{test_round_filter_simulate_pixel_chords,test_round_filter_clips_transverse_chord_at_pixel,test_drilled_filter_pixel_chords}`
- **Notes:** **Issue #274:** `μ_j` now comes from EPDL2025 (photoelectric + coherent + incoherent + pair), defined to 100 GeV; the geometry claim and its re-derivation are unchanged, while the `f₂`-based numeric cross-checks quoted below refer to the retired Chantler + Elam coefficient. homogeneous passive primary attenuation only; no fluorescence, diffraction, or secondaries; centre rays do not integrate finite pixel area. **2026-09-13 fresh-context re-derivation matches** with no divergent factor, sign, exponent, unit, or convention; largest code-traceable divergence is `1.28e-08`, fully attributed to two truncated literals (`HC_EV_ANG`, `3.5e-09`; `R_E_ANG`, `9.3e-09`). Reference side used CODATA constants plus `xraydb.f2_chantler` and the independent Elam compilation — no PyRITE helper; geometry checked against an 8e6-sample arc-length quadrature of the box indicator over normal, oblique, tilted-plate, side-escape (`10.008 mm`, **not** `t/cos θ = 20.016`), miss, parallel-outside, pixel-interior, beyond-pixel, and corner-grazing cases. Sole ownership of `ΔΩ_p` was confirmed rather than assumed: `SpatialResult.spectra(measured=True)` calls `detector.score(..., scale=1.0)`, and `scale` is the only flux-normalisation hook in `detectors/spec.py`; the Eagle `Ω×QE` reading belongs to the legacy scalar path and never composes with `ray_map.solid_angle_sr`. Unpixelated `PlanarDetector` faces now use exact finite-rectangle acceptance, including oblique poses; pixel grids retain the centre-ray approximation, with convergence anchored by `tests/instrument/test_geometry.py`. **The quantified `f₂` bias recorded here is fixed** ([#104](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/104)): `μ_j` is now the narrow-beam total, photoabsorption plus coherent plus incoherent, owned by `narrow-beam-total-attenuation`. The 2026-09-13 re-derivation's arithmetic is unaffected — it was a scope gap in the cross-section, not an error in `T_p = exp[-Σⱼ μⱼ ℓ_pj]` — but the numbers it quoted for the missing fraction (`1.6%` Al 8 keV, `9.9%` Al 20 keV, `7.3%` C 8 keV, `50.8%` C 20 keV) are now inside `μ`, not outside it. What remains is the geometry condition the row never stated: the narrow-beam form still assumes scattered photons leave the collection solid angle, and no build-up factor is applied, so a plate close to the detector over-counts small-angle coherent scatter as removal. Plate additivity assumes disjoint plate interiors, which `instrument/model.py::validate_downstream_scene` does not enforce ([#105](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/105)). **2026-09-26 implementation extension, not covered by the re-derivation above** (#23): a grid node at exactly `E = 0` (the standard profile's default bremsstrahlung grid starts there) takes the limit `μ_j → +∞` as `E → 0⁺`, so `T_p = 0` wherever `ℓ_pj > 0` and `T_p = 1` is kept exactly for `ℓ_pj = 0`; finite `μ` keeps the unchanged closed form bit-for-bit. Needs a fresh-context check of that branch. Author-prepared verification packet plus the independent Part I–III derivation: [positioned filter attenuation](detectors/positioned-filter-attenuation.md). Independent re-derivation confirmed finite-segment clipping and summed material length for repeated visits through bounded Boolean Scene filters. Human sign-off pending.

## `detector-eaglexo`

- **Claim:** `solid_angle(Ω) × QE(E)` CCD operator
- **Code:** `detectors/eaglexo_response.py::EagleResponse`
- **Source:** `eaglexo_qe.csv`
- **Status:** filtered
- **Checks:** units, zero/far-field limits, exact rectangular solid angle, QE bounds/tail continuity, and single ownership of `Ω` checked
- **Anchor:** —
- **Notes:** operator matches; digitized manufacturer QE ordinates still require source-datasheet comparison; [validation write-up](detectors/detector-eaglexo.md)

## `detector-timepix`

- **Claim:** Si charge model, diffusion, ~1.9 keV counting threshold
- **Code:** `detectors/timepix_response.py::TimepixResponse`
- **Source:** Henke `f₂` convention, Chantler/FFAST tabulation via xraydb (Si)
- **Status:** unverified
- **Checks:** native measured-bin batch application matches one-spectrum application; output bins are explicit and nonnegative; detected event mass cannot exceed incident event mass in the focused regression; source cells split by overlap onto the same fixed input channels in both scoring paths; an exactly represented line has partition-independent native mass, and Gaussian native counts on uniform and resonance-local axes agree within 1e-5
- **Anchor:** `tests/instrument/test_acquisition_core.py`; `tests/detectors/test_timepix_native_rebin.py`
- **Notes:** **hardware params are placeholders** — can't sign off until real quad values land. The native-bin checks cover operator bookkeeping only, not hardware accuracy. Issue #219 replaces native node assignment with the same piecewise-constant overlap integral as `apply`; interpolation of measured density back onto source nodes has its own quadrature/truncation error. Transport/checkpoint and observation identity payloads are unchanged: stored observations contain true-spatial factors and rescore native counts at read time, so rescoring updates expected counts and fixed-seed Poisson draws without rerunning transport. No native-count golden is stored. Fresh-context overlap derivation and independent numeric references match; the bookkeeping subclaim is rederived, while the full hardware claim remains unverified. [Resampling verification](detectors/detector-timepix.md).

## `pixel-acquisition-counting`

- **Claim:** accepted event mass per incident electron scales to expected counts with $N_e=t_{exp}f_{rep}Q_{bunch}10^{-12}/e$; reporting bins plus disjoint underflow, overflow, and below-cut channels conservatively partition native measured event mass
- **Code:** `instrument/acquisition.py::electron_count`; `instrument/acquisition.py::score_acquisition`
- **Source:** SI definitions of coulomb, picocoulomb, hertz, and the exact elementary charge; `scipy.constants.elementary_charge`
- **Status:** rederived
- **Checks:** units; analytic one-electron-per-bunch normalization; exact zero-charge limit; hand-computed fractional-overlap partition; component-additive totals; fixed-seed selection/chunk invariance; 2026-11-11 fresh-context re-derivation matches: N_e equals exact-rational references (relative difference 0); 2000 random layouts agree with an independent loop reference to 8.9e-16 and conserve mass to 4e-16; [write-up](detectors/pixel-acquisition-counting.md)
- **Anchor:** `tests/instrument/test_acquisition_core.py`; `tests/results/test_spatial_model.py`
- **Notes:** Uniform density within each native measured bin is the conservative-rebin assumption. Side-channel convention is range-first: underflow $[0,e_0)$ and overflow $[e_M,\infty)$ lie outside the reporting window and take precedence over below-cut; below-cut is in-window sub-threshold mass $[e_0,\min(E_{th},e_M))$ (now stated in the `score_acquisition` docstring; reporting bins and totals are convention-independent). Detector native response (`native_score`) is out of scope. `Result.spectral_flux` (removed in 0.29.0) was the former carrier of the per-electron-to-rate scaling; explicit current and acceptance scaling now lives in `Result.accepted_spectra` and spectral `.rate(current=...)`, validated under `spectral-explicit-rate-normalization`. No hardware calibration claim is made. Only a human may mark this row `signed-off`.

## `pixel-angular-interpolation`

- **Claim:** under `PixelScorer(reconstruction="bilinear_tile")` pixel `p` takes intrinsic density `I_p(E) = Σ_k w_pk I_k(E)` over at most four angular tiles, with separable weights `w_pk = (1-t_y)(1-t_x), (1-t_y)t_x, t_y(1-t_x), t_y t_x`; `t_x = clip((x_p - X_j)/(X_{j+1} - X_j), 0, 1)` (and `t_y` likewise), where `x_p` is pixel `p`'s detector-local centre coordinate and knot `X_j` is the mean over tile rows of the local `x` of tile column `j`'s detector-plane intersections `t d_k`, `t = (c·n)/(d_k·n)`, of the tile representative directions `d_k`; pixel flux is then `F_p(E) = I_p(E) ΔΩ_p T_p(E)` as in `positioned-filter-attenuation`
- **Code:** `instrument/geometry.py::angular_tile_weights`; `results/spatial.py::SpatialResult._materialize`
- **Source:** tensor-product (bilinear) linear interpolation on a rectilinear grid, Press et al., *Numerical Recipes* 3rd ed. (2007) §3.6.1, Eq. 3.6.5; ray–plane intersection; tile representatives from `instrument/geometry.py::angular_tiles`
- **Status:** anchored
- **Checks:** implementation-side: weights non-negative and summing to 1 (oblique, rolled pose, uneven grids); knots strictly increasing; exact one-hot weight at a pixel on a tile centre; bit-identical to `nearest_tile` when `angular_shape` equals the pixel shape and for 1×1; one-tile axis constant; linear field in knot coordinates reproduced to 1e-13 inside the knot hull and clamped outside; store round-trip preserves the mode; default `nearest_tile` identity digests unchanged; **2026-10-05 fresh-context re-derivation matches** (verdict `rederived`): each projected representative is the $r^{-4}$-weighted convex combination of its own pixel centres, so knots are strictly increasing; weights match an independent loop/closed-form numpy reference to ≤2.2e-14 across 6 oblique/rolled/offset cases; write-up [pixel angular interpolation](detectors/pixel-angular-interpolation.md)
- **Anchor:** `tests/instrument/test_geometry.py`; `tests/results/test_spatial_model.py`; `tests/observations/test_store.py`
- **Notes:** issue #212. Assumes the intrinsic density varies smoothly, close to linearly, in projected direction between tile representatives. Blending mixes spectra at fixed energy: an angle-dependent line (coherent/Bragg) is broadened or doubled, not shifted, so accuracy is claimed only for smooth components (characteristic, bremsstrahlung). Clamping keeps edge pixels at the edge-knot value (no extrapolation), so a gradient beyond the outermost tile centres is flattened there. Knots are row/column means of projected representatives, so the representative points themselves need not lie on the knot grid; the reconstruction is exact only at knots, not at each representative. Convergence against a direct per-pixel evaluation is measured by `checks/pixel_reconstruction_oracle.py --geometry tpx-test` (decision evidence, not an anchor). **2026-10-05 local smoke** (5 electrons, seed 1; tile and pixel spectra share one transported population, so the error is angular rather than MC noise): at `angular_shape=[5, 5]` the interior-pixel characteristic-flux error falls from `+1.30%` (nearest) to `-0.03%` (bilinear), continuum `+0.23%` to `-0.01%`; edge and corner pixels lie outside the knot hull, where clamping equals nearest-tile (`≤1.8%` characteristic, `≤0.34%` continuum). Higher-statistics multi-seed evidence is pending a remote run. Knot snapping within `1e-9` of an interval absorbs plane-projection round-off up to a distance-to-pitch ratio of about `1e8`; `nearest_tile` bit-identity at full angular resolution also requires finite neighbour spectra (`0·∞` is NaN). Human sign-off pending (#277).

## `detector-line-broadening`

- **Claim:** EDS polar-aperture line broadening `FWHM = (2√(2ln2)/3)·(∂Ep/∂θobs)·Δθobs`
- **Code:** `montecarlo/detector.py::aperture_fwhm_eV`
- **Source:** Zhai et al. 2025 SI Eq. (14)
- **Status:** rederived
- **Checks:** units (eV); limiting case FWHM→0 as Δθobs→0 or β→0; prefactor pinned against an independent `2*sqrt(2*log(2))/3` computation; fresh-context re-derivation: Eq. (14) azimuthal reduction for v∥z confirmed term-for-term (rtol 1e-14 spot check), Zhai's 0.785 prefactor reproduced exactly by the span=3σ Gaussian-equivalence reading
- **Anchor:** `tests/detectors/test_response.py`
- **Notes:** **2026-07-11 fix**: prefactor was `2·sqrt(2ln2/3)` (√3× too large, misplaced parenthesis) prior to this fix; corrected to `2·sqrt(2ln2)/3` per Eq. (14); the 0.785 factor is Zhai's own convention (~15% wider than a uniform-span variance match, ≈0.68) — we follow the paper; write-up `detectors/detector-line-broadening.md`

## `alexs-adu-conversion`

- **Claim:** charge-integrating CCD conversion $\mathrm{ADU}=g\,\min\!\big(\sum N\,\mathrm{QE}(E)\,E/W+I_\mathrm{dark}t,\;\mathrm{FW}\big)$ plus zero-mean Gaussian read noise of variance $(g\sigma_\mathrm{read})^2$ ADU²; optional Poisson draw of absorbed photons (fixed mean charge per photon) and dark electrons
- **Code:** `detectors/alexs_response.py::{signal_electrons, alexs_frame}`; `detectors/spec.py::AlexS`
- **Source:** greateyes DS-ALEXs datasheet Rev05 (May 2025), 2k512 BI UV1: $W=3.66$ eV/e⁻, FW $=100$ ke⁻, $g=1$ (standard) or $0.34$ (high capacity) ADU/e⁻, $\sigma_\mathrm{read}=3.5/6.8/10.7$ e⁻ at 50 kHz/1 MHz/3 MHz, $I_\mathrm{dark}=0.00025$ e⁻/px/s at −100 °C; photon-to-charge conversion at the mean pair-creation energy (Janesick, *Scientific Charge-Coupled Devices*, SPIE 2001)
- **Status:** anchored
- **Checks:** monochromatic line integrates to $N\,\mathrm{QE}\,E/3.66\cdot g$ in both gain modes; full-well clipping before gain; read-noise variance in ADU; dark charge $=I_\mathrm{dark}t$ (mean and Poisson variance); photon shot-noise variance $N(E/W)^2$; unit-photon and zero-QE limits. 2026-11-10 fresh-context re-derivation matches (verdict `rederived`): clip → read noise → gain order, $g^2\sigma^2$ read variance, Poisson dark charge with mean = variance = $I_\mathrm{dark}t$, photon-count shot noise, score integral $N\,\mathrm{QE}\,E\,g/W$; independent Monte Carlo within its error
- **Anchor:** `tests/detectors/test_alexs_response.py::test_monochromatic_adu_is_n_qe_e_over_w_times_gain`, `::test_full_well_clipping`, `::test_read_noise_variance`, `::test_dark_charge_is_rate_times_exposure`, `::test_photon_shot_noise_keeps_mean_charge_per_photon`, `::test_signal_electrons_unit_photon_and_zero_qe_limits`
- **Notes:** QE is the catalog `qe_curve` (zero outside its band) or, until the user digitizes it, the `alexs-qe-absorption` Beer-Lambert fallback with the datasheet 15 µm epitaxial layer. Fano fluctuations, ADC saturation and register-well (binning) limits are not modelled; the dark rate is the −100 °C datasheet value. ADU are bias-subtracted (no offset or ADC floor; read noise may go negative). Shot noise gives each photon its pixel's mean charge: exact for one photon energy per pixel, underestimating the variance by $\bar q^2/\overline{q^2}$ when a pixel mixes energies. Datasheet constants were not re-read from the PDF during verification. Not part of any default simulation output. [Derivation](detectors/alexs-adu-conversion.md).


## `cxr-photon-detector-estimator`

- **Claim:** For a specified synthetic escaped measure and at most one carbon interaction, zero-collision quadrature plus a conditional disk score has the same expectation as stratified ordinary hits in each exit-energy bin.
- **Code:** `checks/cxr_detector_2080.py::score`
- **Source:** Law of total expectation by first event, Beer–Lambert free paths as in the [carbon fixture](../research/physics/cxr-carbon-first-interaction-411.md), projected solid angle of a plane area, Geant4 Physics Reference Manual 11.4 Livermore Rayleigh and Compton angular laws, EPDL2025 and EADL2025 MF=28 radiative branching.
- **Assumptions:** Synthetic unit escaped photon per primary, unpolarized, isolated atoms, one collision with daughter removal, discrete angular density approximation, free Compton recoil. No physical CXR source.
- **Limiting cases:** Zero removal recovers vacuum. An off-cone source has no direct hits.
- **Status:** anchored
- **Checks:** First-event partition, matched disk and energy bins, off-cone support.
- **Anchor:** `tests/checks/test_cxr_detector_2080.py::{test_vacuum_and_disabled_are_exclusive,test_pure_absorber_no_second_direct_or_invented_line,test_ordinary_hits_match_conditional_by_channel,test_isotropic_line_yield_and_escape}`
- **Notes:** Independent re-derivation matched the synthetic single-interaction estimator. Offline tests pin the analytic limits, daughter escape and paired ordinary-hit comparison. [Derivation](detectors/cxr-photon-detector-estimator.md).
