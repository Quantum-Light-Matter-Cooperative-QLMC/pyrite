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

## `slit-aperture-transmission`

- **Claim:** For a finite homogeneous plate with a centred rectangular through-hole, $\ell_p=\ell_{\rm outer}-\ell_{\rm opening}$ on each source-to-pixel segment and $T_p(E)=\exp[-\mu(E)\ell_p]$. The material comprises the two side jaws and the two closed ends.
- **Code:** `instrument/geometry.py::_slit_paths`; `instrument/model.py::_material_boxes`
- **Source:** Line integral of the difference of nested box indicators and the Bouguer–Beer law in `positioned-filter-attenuation`.
- **Status:** anchored
- **Checks:** Independent re-derivation matches the chord and material partition. A rational midpoint check of 200 segments in two orientations gave a maximum absolute error of $1.25\times10^{-14}$ mm. Tests cover clear rays, missed plates, finite ends, grazing contact, side escape, two-jaw crossings, filter disjointness, attenuation and the narrow-slit solid angle.
- **Anchor:** `tests/instrument/test_slit.py::test_oblique_slit_chord_and_transmission`, `::test_tilted_slit_sums_two_separate_jaw_chords`, `::test_shallow_ray_grazing_a_rolled_opening_is_clear_only_at_the_lip`, `::test_jaw_end_and_shared_seam_match_plate`, `::test_overlap_checks_actual_jaws_including_ends`, `::test_opaque_slit_matches_opening_and_narrow_scalar_acceptance`
- **Notes:** Point source, straight centre rays, narrow-beam primary attenuation. A ray that stays within the opening or misses the body is transmitted unchanged. The opening includes its boundary. [Derivation](detectors/slit-aperture-transmission.md).

## `slit-finite-source-kernel`

- **Claim:** Under separable escaped emission, the directional clear fraction integrates the two-face opening over a normalized spot and normal depth. Fixed physical pixels instead sum $w_i\Omega_{ip}I_{i,q(p)}(E)\exp[-\sum_j\mu_j(E)\ell_{ipj}]$ over emission nodes. The point limit recovers the centre ray.
- **Code:** `instrument/slit_source.py::{SlitSampling._origins, SlitSampling.opening_fraction, SlitSampling.with_slit_edges, _split_nodes}`, `instrument/_slit_overlap.py::rectangle_probability`, `observations/plan.py::{_source_rays, PixelSampling._ray_map}`, `results/spatial.py::SpatialResult._source_spectra`
- **Source:** Line-plane intersection, normalized Gaussian and uniform measures, projected solid angle and Bouguer–Beer attenuation as in `slit-aperture-transmission`.
- **Status:** anchored
- **Checks:** Fresh-context derivations matched projection, finite-pixel scoring and split quadrature. Independent polygon integrations agreed within $8\times10^{-15}$ absolute probability. Tests cover roll, common depth, point and narrow-opening limits, partial and opaque chords, edge refinement and row identity.
- **Anchor:** `tests/instrument/test_slit_source.py::test_projection_of_gaussian_on_tilted_slab`, `::test_depth_is_normal_to_slab_and_shared_between_axes`, `::test_roll_preserves_correlations_for_uniform_and_elliptical_spots`, `::test_source_and_opening_limits`, `::test_point_on_rolled_exit_lip_matches_the_clear_chord`, `::test_symmetric_spot_straddles_lip_even_as_it_shrinks`, `::test_split_nodes_resolve_a_narrow_opaque_jaw`, `::test_coincident_lips_do_not_create_a_zero_probability_cell`, `::test_finite_pixel_chords_and_spectral_weights_are_coupled`, `tests/observations/test_store.py::test_slit_source_round_trip_retains_each_node_and_identity`
- **Notes:** Collimated beam on a flat slab, no sample-edge truncation or energy-dependent source profile. Check convergence when the jaws select a narrow subset of the spot. [Derivation](detectors/slit-finite-source-kernel.md).

## `positioned-filter-attenuation`

- **Claim:** primary photons reaching pixel centre `p` through finite plates have factor `T_p(E) = exp[-Σ_j μ_j(E)ℓ_pj]`, where each `ℓ_pj` is the exact source-to-pixel ray length inside plate `j`; pixel flux is `F_p(E) = I_q(p)(E) ΔΩ_p T_p(E)`
- **Code:** `materials/attenuation.py::linear_attenuation_inv_mm`; `_planar_geometry.py::planar_rays`; `instrument/geometry.py::{ray_box_path_lengths,_round_paths,_boolean_paths}`; `instrument/attenuation.py::primary_transmission`; `instrument/attenuation.py::attenuation_matrix`; `instrument/geometry.py::{planar_detector_rays,filter_path_lengths}`; `instrument/model.py::FilterPlate.corners_mm`
- **Source:** Bouguer--Beer exponential attenuation; `μ_j` is the narrow-beam total of `narrow-beam-total-attenuation`, sourced from EPDL2025 since issue #274 (Henke et al. 1993 `f₂` convention / Chantler tabulation before it)
- **Status:** rederived
- **Checks:** implementation-side units, positive optical depth, zero-filter identity, uncovered-ray identity, normal-incidence thickness, compound additivity, plate-order invariance; fresh-context derivation and external numerical oracle pending
- **Anchor:** `tests/materials/test_attenuation.py`; `tests/instrument/test_attenuation.py`; `tests/instrument/test_geometry.py`; `tests/campaign/test_assembly_photon.py::{test_round_filter_simulate_pixel_chords,test_round_filter_clips_transverse_chord_at_pixel,test_drilled_filter_pixel_chords}`
- **Notes:** **Issue #274:** `μ_j` now comes from EPDL2025 (photoelectric + coherent + incoherent + pair), defined to 100 GeV; the geometry claim and its re-derivation are unchanged, while the `f₂`-based numeric cross-checks quoted below refer to the retired Chantler + Elam coefficient. homogeneous passive primary attenuation only; no fluorescence, diffraction, or secondaries; centre rays do not integrate finite pixel area. **2026-09-13 fresh-context re-derivation matches** with no divergent factor, sign, exponent, unit, or convention; largest code-traceable divergence is `1.28e-08`, fully attributed to two truncated literals (`HC_EV_ANG`, `3.5e-09`; `R_E_ANG`, `9.3e-09`). Reference side used CODATA constants plus `xraydb.f2_chantler` and the independent Elam compilation — no PyRITE helper; geometry checked against an 8e6-sample arc-length quadrature of the box indicator over normal, oblique, tilted-plate, side-escape (`10.008 mm`, **not** `t/cos θ = 20.016`), miss, parallel-outside, pixel-interior, beyond-pixel, and corner-grazing cases. Sole ownership of `ΔΩ_p` was confirmed rather than assumed: `SpatialResult.spectra(measured=True)` calls `detector.score(..., scale=1.0)`, and `scale` is the only flux-normalisation hook in `detectors/spec.py`; the Eagle `Ω×QE` reading belongs to the legacy scalar path and never composes with `ray_map.solid_angle_sr`. Unpixelated `PlanarDetector` faces now use exact finite-rectangle acceptance, including oblique poses; pixel grids retain the centre-ray approximation, with convergence anchored by `tests/instrument/test_geometry.py`. **The quantified `f₂` bias recorded here is fixed** ([#104](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/104)): `μ_j` is now the narrow-beam total, photoabsorption plus coherent plus incoherent, owned by `narrow-beam-total-attenuation`. The 2026-09-13 re-derivation's arithmetic is unaffected — it was a scope gap in the cross-section, not an error in `T_p = exp[-Σⱼ μⱼ ℓ_pj]` — but the numbers it quoted for the missing fraction (`1.6%` Al 8 keV, `9.9%` Al 20 keV, `7.3%` C 8 keV, `50.8%` C 20 keV) are now inside `μ`, not outside it. What remains is the geometry condition the row never stated: the narrow-beam form still assumes scattered photons leave the collection solid angle, and no build-up factor is applied, so a plate close to the detector over-counts small-angle coherent scatter as removal. Plate additivity assumes disjoint plate interiors, which `instrument/model.py::validate_downstream_scene` does not enforce ([#105](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/105)). **2026-09-26 implementation extension, not covered by the re-derivation above** (#23): a grid node at exactly `E = 0` (the standard profile's default bremsstrahlung grid starts there) takes the limit `μ_j → +∞` as `E → 0⁺`, so `T_p = 0` wherever `ℓ_pj > 0` and `T_p = 1` is kept exactly for `ℓ_pj = 0`; finite `μ` keeps the unchanged closed form bit-for-bit. Needs a fresh-context check of that branch. Author-prepared verification packet plus the independent Part I–III derivation: [positioned filter attenuation](detectors/positioned-filter-attenuation.md). Independent re-derivation confirmed finite-segment clipping and summed material length for repeated visits through bounded Boolean Scene filters. Human sign-off pending.

## `detector-eaglexo`

- **Claim:** `solid_angle(Ω) × QE(E)` CCD operator
- **Code:** `detectors/eaglexo_response.py::EagleResponse`; `detectors/spec.py::EagleXO`
- **Source:** `eaglexo_qe.csv`
- **Status:** filtered
- **Checks:** units, zero/far-field limits, exact rectangular solid angle, QE bounds/tail continuity, and single ownership of `Ω` checked
- **Anchor:** —
- **Notes:** operator matches; digitized manufacturer QE ordinates still require source-datasheet comparison; [validation write-up](detectors/detector-eaglexo.md)

## `detector-timepix`

- **Claim:** Si charge model, diffusion, ~1.9 keV counting threshold
- **Code:** `detectors/timepix_response.py::{TimepixResponse,TimepixResponse._input_channel_masses,TimepixResponse.apply_native}`; `detectors/spec.py::Timepix3`
- **Source:** Henke `f₂` convention, Chantler/FFAST tabulation via xraydb (Si)
- **Status:** unverified
- **Checks:** native measured-bin batch application matches one-spectrum application; output bins are explicit and nonnegative; detected event mass cannot exceed incident event mass in the focused regression; source cells split by overlap onto the same fixed input channels in both scoring paths; an exactly represented line has partition-independent native mass, and Gaussian native counts on uniform and resonance-local axes agree within 1e-5
- **Anchor:** `tests/instrument/test_acquisition_core.py`; `tests/detectors/test_timepix_native_rebin.py`
- **Notes:** **hardware params are placeholders** — can't sign off until real quad values land. The native-bin checks cover operator bookkeeping only, not hardware accuracy. Issue #219 replaces native node assignment with the same piecewise-constant overlap integral as `apply`; interpolation of measured density back onto source nodes has its own quadrature/truncation error. Transport/checkpoint and observation identity payloads are unchanged: stored observations contain true-spatial factors and rescore native counts at read time, so rescoring updates expected counts and fixed-seed Poisson draws without rerunning transport. No native-count golden is stored. Fresh-context overlap derivation and independent numeric references match; the bookkeeping subclaim is rederived, while the full hardware claim remains unverified. [Resampling verification](detectors/detector-timepix.md).

## `pixel-acquisition-counting`

- **Claim:** accepted event mass per incident electron scales to expected counts with $N_e=t_{exp}f_{rep}Q_{bunch}10^{-12}/e$; reporting bins plus disjoint underflow, overflow, and below-cut channels conservatively partition native measured event mass
- **Code:** `instrument/acquisition.py::electron_count`; `instrument/acquisition.py::score_acquisition`; `instrument/acquisition.py::{AcquisitionBatch.window_counts,combine_acquisitions}`
- **Source:** SI definitions of coulomb, picocoulomb, hertz, and the exact elementary charge; `scipy.constants.elementary_charge`
- **Status:** rederived
- **Checks:** units; analytic one-electron-per-bunch normalization; exact zero-charge limit; hand-computed fractional-overlap partition; component-additive totals; fixed-seed selection/chunk invariance; 2026-11-11 fresh-context re-derivation matches: N_e equals exact-rational references (relative difference 0); 2000 random layouts agree with an independent loop reference to 8.9e-16 and conserve mass to 4e-16; [write-up](detectors/pixel-acquisition-counting.md)
- **Anchor:** `tests/instrument/test_acquisition_core.py`; `tests/results/test_spatial_model.py`
- **Notes:** Uniform density within each native measured bin is the conservative-rebin assumption. Side-channel convention is range-first: underflow $[0,e_0)$ and overflow $[e_M,\infty)$ lie outside the reporting window and take precedence over below-cut; below-cut is in-window sub-threshold mass $[e_0,\min(E_{th},e_M))$ (now stated in the `score_acquisition` docstring; reporting bins and totals are convention-independent). Detector native response (`native_score`) is out of scope. `Result.spectral_flux` (removed in 0.29.0) was the former carrier of the per-electron-to-rate scaling; explicit current and acceptance scaling now lives in `Result.accepted_spectra` and spectral `.rate(current=...)`, validated under `spectral-explicit-rate-normalization`. No hardware calibration claim is made. Only a human may mark this row `signed-off`.

## `pixel-angular-interpolation`

- **Claim:** under `PixelScorer(reconstruction="bilinear_tile")` pixel `p` takes intrinsic density `I_p(E) = Σ_k w_pk I_k(E)` over at most four angular tiles, with separable weights `w_pk = (1-t_y)(1-t_x), (1-t_y)t_x, t_y(1-t_x), t_y t_x`; `t_x = clip((x_p - X_j)/(X_{j+1} - X_j), 0, 1)` (and `t_y` likewise), where `x_p` is pixel `p`'s detector-local centre coordinate and knot `X_j` is the mean over tile rows of the local `x` of tile column `j`'s detector-plane intersections `t d_k`, `t = (c·n)/(d_k·n)`, of the tile representative directions `d_k`; pixel flux is then `F_p(E) = I_p(E) ΔΩ_p T_p(E)` as in `positioned-filter-attenuation`
- **Code:** `instrument/geometry.py::angular_tile_weights`; `results/spatial.py::SpatialResult._materialize`; `instrument/geometry.py::angular_tiles`
- **Source:** tensor-product (bilinear) linear interpolation on a rectilinear grid, Press et al., *Numerical Recipes* 3rd ed. (2007) §3.6.1, Eq. 3.6.5; ray–plane intersection; tile representatives from `instrument/geometry.py::angular_tiles`
- **Status:** anchored
- **Checks:** implementation-side: weights non-negative and summing to 1 (oblique, rolled pose, uneven grids); knots strictly increasing; exact one-hot weight at a pixel on a tile centre; bit-identical to `nearest_tile` when `angular_shape` equals the pixel shape and for 1×1; one-tile axis constant; linear field in knot coordinates reproduced to 1e-13 inside the knot hull and clamped outside; store round-trip preserves the mode; default `nearest_tile` identity digests unchanged; **2026-10-05 fresh-context re-derivation matches** (verdict `rederived`): each projected representative is the $r^{-4}$-weighted convex combination of its own pixel centres, so knots are strictly increasing; weights match an independent loop/closed-form numpy reference to ≤2.2e-14 across 6 oblique/rolled/offset cases; write-up [pixel angular interpolation](detectors/pixel-angular-interpolation.md)
- **Anchor:** `tests/instrument/test_geometry.py`; `tests/results/test_spatial_model.py`; `tests/observations/test_store.py`
- **Notes:** issue #212. Assumes the intrinsic density varies smoothly, close to linearly, in projected direction between tile representatives. Blending mixes spectra at fixed energy: an angle-dependent line (coherent/Bragg) is broadened or doubled, not shifted, so accuracy is claimed only for smooth components (characteristic, bremsstrahlung). Clamping keeps edge pixels at the edge-knot value (no extrapolation), so a gradient beyond the outermost tile centres is flattened there. Knots are row/column means of projected representatives, so the representative points themselves need not lie on the knot grid; the reconstruction is exact only at knots, not at each representative. Convergence against a direct per-pixel evaluation is measured by `checks/pixel_reconstruction_oracle.py --geometry tpx-test` (decision evidence, not an anchor). **2026-10-05 local smoke** (5 electrons, seed 1; tile and pixel spectra share one transported population, so the error is angular rather than MC noise): at `angular_shape=[5, 5]` the interior-pixel characteristic-flux error falls from `+1.30%` (nearest) to `-0.03%` (bilinear), continuum `+0.23%` to `-0.01%`; edge and corner pixels lie outside the knot hull, where clamping equals nearest-tile (`≤1.8%` characteristic, `≤0.34%` continuum). Higher-statistics multi-seed evidence is pending a remote run. Knot snapping within `1e-9` of an interval absorbs plane-projection round-off up to a distance-to-pitch ratio of about `1e8`; `nearest_tile` bit-identity at full angular resolution also requires finite neighbour spectra (`0·∞` is NaN). Human sign-off pending (#277).

## `detector-line-broadening`

- **Claim:** EDS polar-aperture line broadening $\mathrm{FWHM}=(2\sqrt{2\ln 2}/3)\,\lvert\partial E_p/\partial\theta_{\rm obs}\rvert\,\Delta\theta_{\rm obs}$
- **Code:** `montecarlo/detector.py::aperture_fwhm_eV`
- **Source:** Zhai et al. 2025 SI Eq. (14)
- **Status:** rederived
- **Checks:** units (eV); limiting case FWHM→0 as Δθobs→0 or β→0; prefactor pinned against an independent `2*sqrt(2*log(2))/3` computation; fresh-context re-derivation: Eq. (14) azimuthal reduction for v∥z confirmed term-for-term (rtol 1e-14 spot check), Zhai's 0.785 prefactor reproduced exactly by the span=3σ Gaussian-equivalence reading
- **Anchor:** `tests/detectors/test_response.py`
- **Notes:** **2026-07-11 fix**: prefactor was `2·sqrt(2ln2/3)` (√3× too large, misplaced parenthesis) prior to this fix; corrected to `2·sqrt(2ln2)/3` per Eq. (14); the 0.785 factor is Zhai's own convention (~15% wider than a uniform-span variance match, ≈0.68) — we follow the paper; write-up `detectors/detector-line-broadening.md`

## `alexs-adu-conversion`

- **Claim:** charge-integrating CCD conversion $\mathrm{ADU}=g\,\min\!\big(\sum N\,\mathrm{QE}(E)\,E/W+I_\mathrm{dark}t,\;\mathrm{FW}\big)$ plus zero-mean Gaussian read noise of variance $(g\sigma_\mathrm{read})^2$ ADU²; optional Poisson draw of absorbed photons (fixed mean charge per photon) and dark electrons
- **Code:** `detectors/alexs_response.py::{signal_electrons, alexs_frame}`; `detectors/spec.py::AlexS`; `detectors/alexs_response.py::{read_noise_e,gain_adu_per_e,quantum_efficiency}`; `detectors/grating_image.py::alexs_spectrometer_image`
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

## `si-sensor-absorption`

- **Claim:** a photon at normal incidence on active silicon of thickness $t$ is photoabsorbed with probability $\varepsilon(E)=1-\exp[-t/L_\mathrm{abs}(E)]$; the Eagle XO cross-check curve multiplies this by a constant peak
- **Code:** `detectors/timepix_response.py::absorption_efficiency`; `detectors/eaglexo_response.py::qe_absorption_model`
- **Source:** Beer–Lambert law; $L_\mathrm{abs}$ from `absorption-length` (Chantler/FFAST $f_2$, silicon density 2.329 g/cm³)
- **Assumptions:** normal incidence; homogeneous fully active silicon; photoabsorption only, with no scattering, dead layer or fluorescence escape
- **Limiting cases:** $\varepsilon\to t/L_\mathrm{abs}$ for a thin sensor; $\varepsilon\to1$ for a thick one
- **Status:** anchored
- **Checks:** units; thin and thick limits; agreement with an independent CODATA and `xraydb` evaluation at 16 and 300 µm
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::test_si_absorption_matches_independent_beer_lambert`; `tests/detectors/test_detector_physics_limits.py::test_si_absorption_thin_and_thick_limits`
- **Notes:** The table is finite from 1.01 eV to 966 keV, and the reference test shares its $f_2$ values. Outside the $f_2$ table `absorption_efficiency` returns NaN and `qe_absorption_model` returns 0. The default thicknesses are placeholders. The ALEX-s form has its own row, `alexs-qe-absorption`. Fresh-context derivation matches (2026-12-23); [derivation](detectors/si-sensor-absorption.md).

## `timepix-charge-diffusion`

- **Claim:** a charge cloud drifting the full sensor thickness $d$ under bias $V$ reaches the pixels with per-axis transverse rms $\sigma=d\sqrt{2k_BT/(qV)}$
- **Code:** `detectors/timepix_response.py::sigma_diffusion_um`
- **Source:** Einstein relation $D=\mu k_BT/q$ and uniform-field drift time $d^2/(\mu V)$
- **Assumptions:** full depletion; constant field $V/d$; field-independent mobility; generation at the back face; no charge repulsion
- **Limiting cases:** $\sigma\to0$ for $d\to0$ or $V\to\infty$; $\sigma\propto V^{-1/2}$
- **Status:** anchored
- **Checks:** units; mobility cancels; CODATA evaluation; bias scaling
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::test_charge_diffusion_is_mobility_free_einstein_drift`
- **Notes:** Thickness, bias and temperature defaults are placeholders. A photon absorbed at depth $z$ drifts only $d-z$, so the back-face assumption overestimates $\sigma$ for penetrating photons: in 300 µm of silicon the depth-averaged rms is 0.98, 0.82 and 0.72 of the back-face value at 4, 10 and 20 keV; `alexs-charge-diffusion` keeps that depth term. Fresh-context derivation matches (2026-12-23); [derivation](detectors/timepix-charge-diffusion.md).

## `timepix-charge-sharing`

- **Claim:** for a Gaussian cloud of rms $\sigma$ centred at $(x,y)$, pixel $(i,j)$ collects the product of one-dimensional error-function differences over its edges
- **Code:** `detectors/timepix_response.py::_split_fractions`
- **Source:** integral of a normalized isotropic two-dimensional Gaussian over a square pixel
- **Assumptions:** Gaussian cloud; ideal square collection cells without gaps; charge outside the block is lost
- **Limiting cases:** $\sigma\to0$ gives a single pixel; a corner hit gives four quarters for $\sigma$ much smaller than the pitch
- **Status:** anchored
- **Checks:** area quadrature for all nine pixels; corner symmetry; zero-width limit
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::test_charge_sharing_matches_area_quadrature_and_symmetry`
- **Notes:** Charge lost outside the block for a corner hit is 0.6 % at $\sigma=20$ µm and 17 % at 40 µm. Exactly $\sigma=0$ is undefined for a hit on a pixel edge. Covers the NumPy path; the optional Ferrite kernel is compared in `tests/detectors/test_ferrite_timepix.py`. Fresh-context derivation matches (2026-12-23); [derivation](detectors/timepix-charge-sharing.md).

## `timepix-event-redistribution`

- **Claim:** $R_{ji}=\varepsilon(E_i)\,P(\text{recorded in bin }j\mid\text{absorbed})$, where each absorbed photon makes $N\sim\mathcal N(E/W,FE/W)$ pairs, shares them over $3\times3$ pixels, fires each pixel with $Q+\mathcal N(0,\sigma_\mathrm{thr})>Q_\mathrm{thr}$, and records $W\sum_\mathrm{fired}[Q+\mathcal N(0,\sigma_\mathrm{ToT})]$
- **Code:** `detectors/timepix_response.py::{build_response,_build_response}`
- **Source:** law of total probability over position, pair number and front-end noise; pair statistics from $W=3.65$ eV and Fano factor 0.115
- **Assumptions:** normal incidence; one interaction per photon; uniform hit position; independent Gaussian noise per pixel and event; constants as configured, with $\sigma_\mathrm{thr}=\sqrt{61^2+35^2}=70.3$ e⁻ from noise charge and threshold dispersion; charge split without partition noise; back-face diffusion width for every photon
- **Limiting cases:** without sharing, $P_\mathrm{fire}=\Phi[(E/W-Q_\mathrm{thr})/\sqrt{\sigma_\mathrm{thr}^2+FE/W}]$ and, well above threshold, the peak has the one-pixel width of `si-counting-resolution`
- **Status:** anchored
- **Checks:** unshared threshold curve and peak against closed forms; column sum equals detection efficiency when the output edges cover the recorded energies; sharing lowers the mean recorded energy
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::test_timepix_events_without_sharing_match_the_analytic_threshold_and_peak`; `tests/detectors/test_detector_physics_limits.py::test_charge_sharing_only_removes_recorded_energy`
- **Notes:** Functional form only. Hardware accuracy stays with `detector-timepix`, which remains `unverified`. Fluorescence escape, Compton scatter, pile-up, depth-dependent drift and ToT nonlinearity are not modelled. Threshold dispersion is redrawn per event, so the model describes an average over many pixels. Pair number and recorded energy are clipped at zero. Recorded energy outside the output edges is dropped from $R$ but counted in `P_det`; `TimepixResponse` pads its edges to avoid this. Fresh-context derivation matches (2026-12-23); [derivation](detectors/timepix-event-redistribution.md).

## `si-counting-resolution`

- **Claim:** single-photon energy resolution $\mathrm{FWHM}=2\sqrt{2\ln2}\,W\sqrt{FE/W+n_\mathrm{pix}\sigma_e^2}$
- **Code:** `detectors/timepix_response.py::energy_fwhm_eV`; `detectors/eaglexo_response.py::energy_fwhm_eV`; `detectors/grating.py::energy_fwhm_eV`
- **Source:** Fano pair statistics plus independent per-pixel electronic noise, added in variance
- **Assumptions:** Gaussian noise; complete charge collection; independent pixels
- **Limiting cases:** $n_\mathrm{pix}=0$ gives the Fano width; $E\to0$ gives the electronic width
- **Status:** anchored
- **Checks:** quadrature and Fano-only limits in all three implementations
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::test_counting_resolution_quadrature_and_limits`
- **Notes:** The code rounds $2\sqrt{2\ln2}$ to 2.3548. Noise values are detector-specific: 124 e⁻ ToT, 2.3 e⁻ Eagle XO, 3.5 e⁻ ALEX-s at 50 kHz. All three use $W=3.65$ eV; the ALEX-s ADU conversion uses 3.66 eV. For Timepix this is the full-energy peak only: with sharing, the simulated width is about twice as large at 8 keV. Fresh-context derivation matches (2026-12-23); [derivation](detectors/si-counting-resolution.md).

## `eaglexo-quantum-efficiency`

- **Claim:** the Eagle XO QE interpolates the digitized table linearly in $\log_{10}E$, is zero below 12 eV, and continues above 29 keV as $\mathrm{QE}(E_\mathrm{max})(E/E_\mathrm{max})^s$ with $s$ fitted above 4 keV
- **Code:** `detectors/eaglexo_response.py::{load_qe_table,qe}`
- **Source:** `eaglexo_qe.csv`, digitized from the manufacturer's figure; optically thin silicon limit $\mathrm{QE}\propto1/L_\mathrm{abs}$
- **Assumptions:** the table describes the installed sensor; one power law holds above 29 keV
- **Limiting cases:** table nodes are reproduced; the tail is continuous at 29 keV
- **Status:** filtered
- **Checks:** node values for both coatings; log-midpoint; power-law ratio; zero below the table
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::test_eagle_qe_reproduces_the_table_and_continues_as_a_power_law`
- **Notes:** The digitized values have not been compared with the source datasheet, so this row stays at `filtered` (see `detector-eaglexo`). The two coatings share the same tail because their curves coincide above 1 keV.

## `eaglexo-energy-redistribution`

- **Claim:** in photon-counting mode each source node contributes its $S(E)\,\mathrm{QE}(E)$ density times its cell width, redistributed with the Gaussian FWHM of that incident energy
- **Code:** `detectors/eaglexo_response.py::EagleResponse.apply`
- **Source:** [linear detector response](../physics/detectors/detector-response.md), `eaglexo-quantum-efficiency`, `si-counting-resolution` and `detector-gaussian-blur`
- **Assumptions:** isolated single-photon clusters, Fano and read noise, midpoint cells on the incident grid
- **Limiting cases:** disabling resolution gives exactly $S\,\mathrm{QE}$. An isolated, well-resolved line far from the edges has its own FWHM regardless of grid extent.
- **Status:** anchored
- **Checks:** 1 and 15 keV lines at two upper grid limits, detected mass and both tails on a 500-node logarithmic grid
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::{test_eagle_energy_redistribution_uses_source_width,test_eagle_graded_grid_keeps_detected_mass_and_source_tails}`
- **Notes:** Only the opt-in `resolve_energy=True` mode redistributes photons. Coarse cells preserve mass but may undersample the line profile. See the [derivation](detectors/eaglexo-energy-redistribution.md).

## `eaglexo-collected-charge`

- **Claim:** an integrating CCD collects $\int S(E)\,\mathrm{QE}(E)\,E/W\,dE$ elementary charges
- **Code:** `detectors/eaglexo_response.py::{EagleResponse.charge_density,EagleResponse.integrated_charge}`
- **Source:** mean pair-creation energy $W=3.65$ eV
- **Assumptions:** complete collection; no saturation; Fano noise neglected
- **Limiting cases:** zero flux gives zero charge; one absorbed photon of energy $W$ gives one electron
- **Status:** filtered
- **Checks:** single-line charge against a hand evaluation
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::test_eagle_charge_is_energy_weighted_detected_photons`
- **Notes:** Trapezoidal integration over grid nodes. With `resolve_energy=True` the energy weight acts on the blurred spectrum. ALEX-s uses $W=3.66$ eV from its datasheet (`alexs-adu-conversion`).

## `detector-gaussian-blur`

- **Claim:** Gaussian redistribution with $\sigma=\mathrm{FWHM}/(2\sqrt{2\ln2})$ conserves source mass including both tails on graded grids by normalizing each sampled column to the analytic in-window probability
- **Code:** `detectors/response.py::{convolve_detector,_graded_response_kernel,_normalize_columns,_redistribute_gaussian,_gaussian_outside_mass}` and `detectors/spec.py::LegacyEDS`
- **Source:** normalized Gaussian convolution and midpoint cells of the [energy-grid semantics](../physics/radiation-physics/energy-grid-semantics.md)
- **Assumptions:** zero incident flux outside the grid, one width for EDS or per-source widths for Eagle XO. Shape estimates require a resolved line.
- **Limiting cases:** vanishing width returns the original density. An isolated line on a fine grid approaches the requested Gaussian.
- **Status:** anchored
- **Checks:** separate unit sources in cells up to $4.75\sigma$ wide, analytic edge losses, mean and width on resolved uniform and graded grids
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::{test_gaussian_blur_conserves_each_coarse_source_with_tails,test_gaussian_blur_keeps_mass_mean_and_width}`
- **Notes:** The fixed-width uniform path retains the four-sigma discrete filter. Its continuous outside probabilities give only approximate edge balance. See the [derivation](detectors/detector-gaussian-blur.md).

## `detector-poisson-counts`

- **Claim:** recorded counts in each cell are Poisson with mean $\max(0,\dot S_i\,\Delta E_i\,t)$
- **Code:** `detectors/_si_sensor.py::{poisson_core,_poisson_expected}`; `detectors/timepix_response.py::poisson_counts`; `detectors/eaglexo_response.py::poisson_counts`
- **Source:** Poisson counting statistics; midpoint-cell integration
- **Assumptions:** independent events; no dead time or pile-up
- **Limiting cases:** zero live time gives zero counts
- **Status:** filtered
- **Checks:** means on a nonuniform grid; draws within six standard deviations; zero-time limit
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::test_poisson_counts_use_cell_widths_and_live_time`
- **Notes:** The Eagle XO `add_read_dark` option adds a Gaussian and a mean dark term in photon equivalents. It is an order-of-magnitude aid outside this claim: the dark term covers one pixel, whereas the read term covers `n_pix_line`.

## `eds-window-efficiency`

- **Claim:** $\mathrm{QE}(E)=f_\mathrm{open}\exp[-\mu_\mathrm{poly}t_\mathrm{poly}-\mu_\mathrm{Al}t_\mathrm{Al}]$ for a polyimide window with an aluminium coat and support grid
- **Code:** `detectors/response.py::detector_efficiency`; `detectors/spec.py::LegacyEDS`
- **Source:** Beer–Lambert law with `narrow-beam-total-attenuation`; polyimide C₂₂H₁₀N₂O₅ at 1.42 g/cm³
- **Assumptions:** normal incidence; opaque grid bars; fully absorbing silicon
- **Limiting cases:** zero thicknesses give $f_\mathrm{open}$
- **Status:** filtered
- **Checks:** layer factorization; doubled thickness squares the transmission; zero-thickness limit
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::test_eds_window_layers_multiply_and_vanish`
- **Notes:** Default window parameters are generic, not those of a specific detector. Below the 1 eV table floor attenuation is set to zero, so the function returns $f_\mathrm{open}$ although the physical window is opaque there. Above about 20 keV it overestimates efficiency because silicon becomes transparent.

## `planar-face-solid-angle`

- **Claim:** a planar rectangle seen from a point source subtends the exact sum of two Van Oosterom–Strackee triangles, $4\arctan[ab/(d\sqrt{a^2+b^2+d^2})]$ for half-sides $a,b$ when centred on its normal; a pixel subtends $A\cos\theta/r^2$ at its centre; face corners are $\mathbf c\pm\tfrac w2\hat x\pm\tfrac h2\hat y$, counterclockwise about local $+z$; the centred height opening angle is $2\arctan[h/(2d)]$
- **Code:** `_planar_geometry.py::{solid_angle_sr,_triangle_solid_angle_sr,_rectangle_solid_angle_sr,planar_rays}`; `instrument/geometry.py::planar_detector_rays`; `instrument/scene.py::detector_corners_mm`; `detectors/eaglexo_response.py::{geometry,sweep_geometry}`
- **Source:** Van Oosterom and Strackee, *IEEE Trans. Biomed. Eng.* **30**, 125 (1983); $d\Omega=\cos\theta\,dA/r^2$
- **Assumptions:** point source; flat face; source on the negative-normal side
- **Limiting cases:** $\Omega\to A/d^2$ in the far field; a cube face gives $4\pi/6$; pixel sums converge to the face as pitch squared
- **Status:** anchored
- **Checks:** 80-point quadrature for an oblique, rolled, offset face; cube face; far field; second-order pixel convergence
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::test_planar_face_solid_angle_matches_projected_area_quadrature`; `tests/detectors/test_detector_physics_limits.py::test_planar_face_cube_and_far_field_limits`; `tests/detectors/test_detector_physics_limits.py::test_pixel_solid_angles_converge_second_order_to_the_face`; `tests/detectors/test_detector_physics_limits.py::test_detector_corners_span_the_face`
- **Notes:** Same centred result as `detector-sensor-acceptance`, extended to oblique and offset poses. The pixel form is a centre-point approximation. Fresh-context derivation matches (2026-12-23); [derivation](detectors/planar-face-solid-angle.md).

## `planar-scalar-projection`

- **Claim:** the scalar projection of a planar detector uses $\Omega\approx A\cos\theta_t/d^2$ and the spread of its four corner polar angles as polar span
- **Code:** `instrument/model.py::PlanarDetector.scalar_detector`
- **Source:** first-order expansion of `planar-face-solid-angle` about the face centre
- **Assumptions:** face small compared with its distance and away from the lab $z$ axis
- **Limiting cases:** agrees with the exact solid angle as size/distance goes to zero
- **Status:** filtered
- **Checks:** small-face solid angle and polar span; on-axis collapse
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::test_scalar_projection_is_the_small_face_limit`; `tests/detectors/test_detector_physics_limits.py::test_scalar_projection_polar_span_collapses_on_the_lab_axis`
- **Notes:** Legacy compatibility path. For a face centred on the lab $z$ axis all four corners share one polar angle, so the span is about zero rather than the true polar extent. Corner sampling also slightly underestimates the span elsewhere (11.41° against 11.42° for a 20 × 10 mm face at 100 mm and 90°).

## `tabulated-efficiency-interpolation`

- **Claim:** a tabulated efficiency is interpolated linearly in energy inside its band and is zero outside it
- **Code:** `detectors/_tabulated.py::TabulatedEfficiency`
- **Source:** piecewise-linear interpolation of supplied samples
- **Assumptions:** samples resolve the curve; no response is claimed outside the band
- **Limiting cases:** sample energies return sample values
- **Status:** filtered
- **Checks:** interior values; zero outside the band
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::test_tabulated_efficiency_is_linear_inside_and_zero_outside`
- **Notes:** Interpolation rule only; each curve carries its own provenance.

## `ideal-counter-native-mass`

- **Claim:** the ideal photon counter records event mass $s\,S_i\,\Delta E_i$ in the midpoint cell of each energy node, at unit efficiency and unchanged energy
- **Code:** `detectors/spec.py::IdealPhotonCounter`
- **Source:** midpoint-cell integration of the [energy-grid semantics](../physics/radiation-physics/energy-grid-semantics.md)
- **Assumptions:** density is constant inside each cell; every accepted photon is counted
- **Limiting cases:** zero density gives zero events; unit density gives the cell widths
- **Status:** filtered
- **Checks:** hand-evaluated masses on a nonuniform grid; linear scale; zero density
- **Anchor:** `tests/detectors/test_detector_physics_limits.py::test_ideal_counter_integrates_density_over_cells`
- **Notes:** Mathematical reference response, not a hardware model.
