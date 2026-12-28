# Characteristic radiation

PyRITE models electron-impact characteristic X rays as direct atomic vacancies relaxed through a deterministic radiative and nonradiative cascade. Vacancy-production cross sections come from EEDL; the relaxation topology and branching ratios come from EADL; line energies, natural level widths, and optional Elam fluorescence yields come from xraydb. The result is an incoherent, self-absorbed track-length estimate evaluated on the fine line-energy grid.

## Atomic data and vacancy yield

For element {math}`a` and initially ionized subshell {math}`p`, PyRITE reads the EEDL {cite:p}`perkins1991eedl` ENDF-6 File 23 sections `MT=534` through `MT=572`. Their TAB1 records give the electron-impact ionization cross section {math}`\sigma_{ap}(T)` in barns as a function of incident-electron energy. Declared lin-lin interpolation is used inside each table's range and the cross section is zero outside it. The packaged tape is checksum-pinned before it is parsed.

### Relaxation cascade

A vacancy relaxes through a chain of radiative and nonradiative (Auger and Coster--Kronig) transitions, each of which creates new, less tightly bound vacancies. PyRITE reads the EPICS2025 EADL {cite:p}`perkins1991eadl` ENDF-6 File 28, `MT=533`. For each subshell {math}`i` it gives the binding energy {math}`B_i`, the occupancy, and every transition: radiative {math}`i\to j` with photon energy and probability, and nonradiative {math}`i\to(j,k)` that fills {math}`i` from {math}`j` and ejects an electron from {math}`k`. The probabilities of one subshell sum to one.

Let {math}`D_{ij}` be the expected number of vacancies created in {math}`j` by one decay of a vacancy in {math}`i`: a radiative {math}`i\to j` adds its probability to {math}`D_{ij}`; a nonradiative {math}`i\to(j,k)` adds its probability to {math}`D_{ij}` and to {math}`D_{ik}`. The expected number of vacancies that ever occupy {math}`i` per primary vacancy in {math}`p` is

```{math}
:label: eq-characteristic-cascade

V = (\mathbb{1}-D)^{-1} = \sum_{m\ge0} D^m .
```

Subshells are ordered by decreasing binding energy, spin-orbit partners of equal EADL binding energy by increasing ENDF designator. Every EADL transition fills a hole from a less tightly bound subshell, so {math}`D` is strictly upper-triangular and nilpotent in that order: the series terminates after at most as many terms as there are subshells and is evaluated exactly by forward substitution, with no iteration cutoff and no convergence tolerance. The loader checks that ordering for every transition, along with the per-subshell sum {math}`\sum{\rm FTR}=1` (to the {math}`10^{-5}` precision of the tabulated six-figure values), positive photon energies, nonnegative electron energies, and occupancies within {math}`2j+1` that sum to {math}`Z`.

The relaxation cutoff {math}`B_{\rm cut}` bounds this propagation by binding energy: a subshell with {math}`B_i\leq B_{\rm cut}` does not decay, its row of {math}`D` is zero, and its vacancies are terminal. The default and minimum is 50 eV. Subshells bound at or below it are also not created as primaries.

With {math}`R_{i\ell}` the probability that one decay of a vacancy in {math}`i` emits line {math}`\ell`, the photons of line {math}`\ell` per primary vacancy in {math}`p` are

```{math}
:label: eq-characteristic-cascade-yield

Y_{ap\ell} = \sum_i V_{pi}\,R_{i\ell}.
```

The cascade is exact expectation propagation, not sampling. It is linear in the primary vacancy population and matches the track-length estimator, so it adds no variance and no per-segment cost: {math}`Y_{ap\ell}` is a precomputed matrix, and scoring multiplies the segment's shell cross sections by it.

### Line energies and widths

Each EADL radiative transition {math}`i\to j` above 50 eV becomes a line. When xraydb {cite:p}`elam2002` tabulates the same {math}`(i,j)` level pair — including grouped levels such as `M4,5`, which claim each component pair — the line takes xraydb's energy and label. Otherwise it takes the EADL transition energy and the IUPAC label `i-j`, and `CharacteristicCrossSectionTable.line_source` records which source each line's energy came from. Both kinds take their natural width from xraydb, below. xraydb lines with no EADL radiative counterpart, such as the dipole-forbidden K-L1, carry no EADL probability and are omitted.

### Fluorescence-yield option

EADL's radiative branching ratio {math}`\omega_i=\sum_\ell R_{i\ell}` differs from the Elam values xraydb carries (Krause's compilation for K and L). For K subshells bound above 200 eV the EADL/Elam ratio stays within 0.87--1.20. For L subshells from about Ti upward it spans 0.47 (W L1) to 2.0 (Ti L2); lighter elements reach 7.2 (S L1). `fluorescence_yields="elam"` rescales each subshell's radiative branch to xraydb's {math}`\omega_i` and its nonradiative branch to {math}`1-\omega_i`, keeping the EADL shape of each branch. The option also rescales M, N and O subshells wherever xraydb tabulates a coarser yield for them. The default is `"eadl"`, and the choice is part of the characteristic-model marker.

The [measured L spectra and transfer probabilities](../../validation/radiation-physics/characteristic-radiation.md#what-the-metal-measurements-distinguish) show why the option is a sensitivity check. For metallic Ni, Elam is closer to the measured L2 fluorescence yield and EADL is closer for L3. In metallic Cu a Coster–Kronig channel can open that is closed for a free atom. The measured L2 to L3 transfer probability is about 0.8. The condensed-matter estimate in xraydb is 0.47. Both PyRITE options give about 0.009 because rescaling preserves the EADL nonradiative channels.

### Ionization-model option

`ionization_model="bote-salvat"` (on `load_characteristic_cross_sections` and `mc_characteristic_spectrum`) is an opt-in reference backend for the primary-vacancy rate; EEDL stays the default. Runs select it with `Physics(shell_ionization_model="bote-salvat")`, the `shell_ionization_model` profile setting, or `pyrite profile physics set PROFILE --shell-ionization-model bote-salvat`. A case then carries `shell_ionization_model="bote-salvat"`, and an EEDL case omits the key. The K, L1--L3 and M1--M5 rows use the Bote--Salvat analytical fit {cite:p}`bote2009` to the distorted-wave and plane-wave Born calculations {cite:p}`bote2008`, with the public-domain NIST BoteSalvatICX.jl parameters pinned by commit and SHA-256 and installed with `pyrite tables fetch bote-salvat`. For overvoltage {math}`U=E/E_i` with the fit's own edge {math}`E_i`,

```{math}
\sigma_i=4\pi a_0^2\,\frac{U-1}{U^2}\Big[A_1+A_2U+\frac{A_3}{1+U}+\frac{A_4}{(1+U)^3}+\frac{A_5}{(1+U)^5}\Big]^2,\qquad 1<U\le16,
```

and above {math}`U=16` the relativistic Bethe branch
{math}`4\pi a_0^2(A_{nlj}/\beta^2)\,U/(U+B_e)\,[(\ln X^2-\beta^2)(1+g_1/X)+g_2+g_3(1-\beta^2)^{1/4}+g_4/X]`, {math}`X=\sqrt{E(E+2mc^2)}/mc^2`. The cross section is zero at and below the edge. Each replaced row is tabulated from the fit edge to the EEDL row's last projectile energy, geometric at 64 nodes per decade in {math}`U-1` from {math}`10^{-4}` to 1 and in {math}`E` above {math}`U=2`. That keeps lin-lin interpolation within {math}`6\times10^{-4}` of the analytical fit above {math}`U=1.001`. The branch switch is a node pair {math}`U=16,\,16(1+10^{-12})`, so interpolation preserves the fit's own discontinuity (at most 1.2 %) instead of blending it. N and higher shells, which the fit does not cover, keep EEDL; `CharacteristicCrossSectionTable.ionization_shell_model` records each row's source. The relaxation cascade, line set, line energies, cutoffs and the EEDL `shell_binding_energy_eV` are unchanged, so only the primary-vacancy rate differs. A Bote--Salvat row opens at the fit's own edge, not at the EEDL binding energy. The two differ by more than 10 eV for 311 of the 714 tabulated shells, by up to 643 eV in absolute terms (Cf K, 0.48 %) and by up to 15 % in relative terms (Mn M3, 60.7 against 53 eV), so near threshold the backend also changes where each shell opens. Coverage is Z = 1--99; the fit's accuracy claim is about 1 % against its own calculation, which NIST SRD 164 tabulates to 1 GeV. Above that, the PWBA branch is used as an extrapolation.

`ionization_model_disagreement(element, energies)` in `pyrite.montecarlo.spectrum.ionization_systematic` returns the per-line production cross sections {math}`\sum_p\sigma_{ap}Y_{p\ell}` under both models and their relative difference. Both sides share one cascade, so the difference is a primary-vacancy model systematic for a thin-target line yield. Bote--Salvat over EEDL L{math}`\alpha_1` production for W is 2.13 at 30 keV and 1.39 at 100 keV, the near-threshold L-shell gap reported in `eedl-shell-ionization-comparison`; Si K{math}`\alpha_1` differs by 4 % at 30 keV.

### Track-length estimate

A material segment of length {math}`L_j` therefore produces the expected integrated line yield

```{math}
Y_{jap\ell}
=\frac{n_a L_j\,\sigma_{ap}(T_j)\,Y_{ap\ell}}{4\pi N_e}
  \exp[-\tau_j(E_{a\ell})].
```

Here {math}`n_a` is the elemental number density, {math}`N_e` is the number of incident electrons, and {math}`\tau_j` is the Beer--Lambert optical depth from the segment to the surface along the observation direction. The {math}`1/(4\pi)` factor is the isotropic-emission approximation.

Index {math}`p` is the subshell the *electron* ionized; the photon may come from any subshell the cascade reaches. With {math}`B_{\rm cut}` above every binding energy, {math}`V=\mathbb{1}` and the estimator reduces to the direct-vacancy product {math}`\omega_{ap}I_{ap\ell}` with EADL branching.

## Natural Lorentzian line shape

Each emitted transition is represented by a normalized Lorentzian,

```{math}
L_\ell(E)=\frac{1}{\pi}
\frac{\Gamma_\ell/2}
     {(E-E_\ell)^2+(\Gamma_\ell/2)^2},
\qquad
\int_{-\infty}^{\infty}L_\ell(E)\,dE=1.
```

The transition full width at half maximum is the sum of the initial- and final-level natural widths, {math}`\Gamma_\ell=\Gamma_{\rm initial}+\Gamma_{\rm final}`, as tabulated by xraydb from atomic-level width compilations {cite:p}`krauseoliver1979,keskirahkonenkrause1974`. For a combined final label such as `M4,5`, PyRITE uses the mean of the available component widths. A missing final-state width contributes zero; a missing initial width is an error because it would leave the line's principal broadening undefined.

The code integrates the profile over each energy bin analytically rather than sampling it at bin centres. For bin edges {math}`E_b^-` and {math}`E_b^+`,

```{math}
q_{\ell b}=\frac{1}{\pi}
\left[
\tan^{-1}\!\left(\frac{2(E_b^+-E_\ell)}{\Gamma_\ell}\right)
-\tan^{-1}\!\left(\frac{2(E_b^--E_\ell)}{\Gamma_\ell}\right)
\right].
```

The bin masses retain the normalization of the physical Lorentzian on the whole energy axis. They are not renormalized over the requested window:

```{math}
0 < P_{\ell,W}=\sum_{b\in W}q_{\ell b}\leq 1.
```

Thus a finite window records the fraction {math}`P_{\ell,W}` of the integrated line yield and does not redistribute omitted tails into retained bins. A line centre outside the window still contributes its physical in-window tail. Changing either window boundary leaves every bin with unchanged edges unchanged. The spectral density contributed to bin {math}`b` is {math}`Y_{jai\ell}q_{\ell b}/\Delta E_b`, in photons {math}`\mathrm{eV}^{-1}\,\mathrm{sr}^{-1}` per incident electron. `pyrite.montecarlo.spectrum.characteristic.characteristic_line_window_mass` reports the captured and omitted probability per line. The spectrum function warns when a line centre lies inside the requested grid but less than `CHARACTERISTIC_SEVERE_TRUNCATION_FRACTION` (50%) of its mass is captured. Off-grid line centres contribute their tails without that warning.

### Bin-edge convention

{math}`E_b^-,E_b^+` come from `_energy_bin_edges_and_widths`, reusing the interior-midpoint, reflected-half-width convention shared with `pyrite._grid_semantics.node_bin_edges_and_widths`: interior edges sit at {math}`\tfrac12(E_i+E_{i+1})`, and each outer edge mirrors the adjacent spacing outward. The low edge is clamped to 0 eV if the reflected edge would be negative. This changes the first edge without adding a bin: there are still `grid.size + 1` edges. The upper edge is not clamped.

Measured transition-metal emission features can require several Lorentzians to describe unresolved satellites and asymmetric structure {cite:p}`holzer1997`. PyRITE deliberately uses one natural-width Lorentzian per transition because the available atomic tables do not provide a portable multi-component fit for every element and line. Detector response is still applied downstream and will dominate whenever its resolution is broader than the natural width. Satellite structure, chemical shifts, and multiple-vacancy broadening are therefore outside this model.

## Relaxation and transport scope

The relaxation model treats independent atoms and relaxes every primary vacancy through {eq}`eq-characteristic-cascade` down to the 50 eV binding-energy cutoff, so K-fed L vacancies, L-fed M and N vacancies, and L- and M-shell Coster--Kronig transfer all radiate from where they end up.

Energy is accounted within a declared approximation. Per primary vacancy, its binding energy equals the expected photon energy, plus the expected Auger-electron energy, plus the binding energy still held by terminal vacancies, plus a transition-energy defect: EADL's transition energies are computed separately from its single-vacancy binding energies, so {math}`B_i-B_j-B_k` and the tabulated electron energy do not agree exactly. The identity closes to the {math}`10^{-5}` branching-sum precision (`relaxation_energy_budget`). Over {math}`3\leq Z\leq98`, the defect stays under 1.5% of the primary binding energy for every K primary. For L primaries bound above 100 eV it reaches 6.3% (Si L2 at 104 eV) and 6.0% (K L1 at 381 eV), and still about 3% for Z ≥ 30 (Ga and Zn L1).

Validity limits:

- **Untransported Auger electrons.** Their energy is booked in the balance above but they are not produced as transport particles, so the vacancies they would create in neighbouring atoms and their own bremsstrahlung are absent. Coupling them back needs a stochastic cascade and is outside this model.
- **Multiple-vacancy effects.** EADL rates are for one hole. The cascade applies them independently to every vacancy it creates, with no shift of energies or rates from spectator holes, and no satellite structure.
- **Missing experimental M and N line data.** xraydb has no line list for many M and N transitions, such as Au M1, M2 and N1--N7, so those lines use EADL transition energies. These are relativistic calculations that can differ from measured M/N energies by tens of eV, with no multiplet splitting. Their natural widths still come from xraydb level widths. PyRITE does not claim M-shell spectroscopy.
- **L lines of 3d metals.** For two lines from the same subshell the vacancy population and fluorescence yield cancel. Both yield choices give Lℓ/Lα of 2.68 for Fe and 1.36 for Ni, against [measured ratios](../../validation/radiation-physics/characteristic-radiation.md#what-the-metal-measurements-distinguish) of 0.219 and 0.136. Here Lα sums Lα1 and Lα2. The Lη/Lβ1 ordering is also reversed. Quantitative 3d-metal L-line ratios are outside the model's validity.
- **Absolute Au L production.** At 51.07 keV the default predicts about 94 b for the Lα doublet against 187(24) b measured. Changing only the [ionization model](#ionization-model-option) to Bote–Salvat gives 173 b. A line ratio can conceal a large error in absolute production.
- **Secondary fluorescence.** {math}`\exp(-\tau_j)` is a pure sink: a characteristic photon absorbed on its way out does not re-emit. The error is small for a line below its own element's absorption edge and is not bounded for alloys or multilayers. The [optional photon transport design](../../research/physics/photon-transport.md) proposes sampled EADL relaxation and transport of the emitted photons; it is not implemented.
- **Sub-keV lines from above-floor parents.** The cascade emits M and N lines well below 1 keV from vacancies created by electrons above the transport floor. This partly compensates for direct sub-keV production the floor omits, but it does not validate sub-keV transport.

Characteristic emission uses the bremsstrahlung electron population and its default 1 keV transport cutoff. This retains more low-energy ionization path than the default 5 keV PXR/CBS population. The present stopping and scattering model is not validated below 1 keV, so characteristic scoring enforces {math}`E_{\rm cut}\geq1\,\mathrm{keV}`: an omitted cutoff resolves to 1 keV and an explicitly lower cutoff is rejected. Low-binding-energy vacancies that could physically be produced below 1 keV are therefore omitted. PyRITE does not claim precision characteristic yields for incident energies near this floor. The 50 eV relaxation cutoff bounds atomic relaxation and does not lower the electron transport-validity floor.

Flat slabs, finite footprints, blazed grooves, and layered samples reuse the same photon-escape geometry as the other radiation kernels. In a multilayer, each layer emits from its own elements and the photon is attenuated by every layer on its escape path; passive absorber layers do not become emitters for a different layer.

## Composition, storage, and analysis

Atomic relaxation is incoherent, so one component adds to either the incoherent or the optional coherent PXR/CBS spectrum. It is kept as its own array, `spec_characteristic`; `spec` and `spec_coherent` exclude it, and consumers add it once through `pyrite._spectral_components.cxr_spectrum` (`Result.combined_cxr()` for API results). Checkpoints store it in `characteristic.h5`, separate from the line `line.h5` and continuum `brem.h5` datasets. The analysis app shows characteristic radiation by default and provides a **show characteristic radiation** checkbox that drops the component from displayed records without changing stored results. A missing characteristic file is valid and contributes no characteristic component.

## Limits and validation

- Zero density, path length, cross section, fluorescence yield, or branching intensity gives zero characteristic yield.
- A relaxation cutoff above every binding energy gives {math}`V=\mathbb{1}` and the direct-vacancy yield.
- Forward substitution reproduces an independent dense inverse of {math}`\mathbb{1}-D` to {math}`10^{-12}`, and {math}`D` is nilpotent for every tested element.
- Each decay row of {math}`D` sums to the radiative probability plus twice the nonradiative probability, which is one plus the number of extra holes the decay creates.
- Raising the cutoff above a subshell's binding energy removes every line from that subshell but leaves lines from more tightly bound subshells unchanged.
- With zero attenuation, a finite window integrates to {math}`P_{\ell,W}nL\sigma Y/(4\pi N_e)`; the infinite-window limit recovers the complete line yield.
- Narrowing a window only removes Lorentzian probability. It does not rescale bins retained by both windows; off-grid centres retain nonzero tails.
- Splitting a constant-energy segment preserves the total when its attenuation weight is also held fixed (in particular, with zero attenuation), because the estimator is then linear in path length. Subdividing a real absorbing track changes the segment-midpoint escape quadrature and therefore the total: for a uniform path of optical depth 2, one midpoint gives 0.3679, two equal subsegments give 0.4148, and exact path integration gives 0.4323.
- Increasing optical depth suppresses the line monotonically.
- Natural Lorentzian broadening is source physics; detector broadening remains a separate downstream operation.

This window convention and the EADL cascade are encoded in the characteristic-model marker used by dataset identities and case-content keys. The marker includes the EEDL and EADL checksums, the endf-parserpy and xraydb versions, and the fluorescence-yield source, and ends `eadl-cascade-eadl-yields-lorentzian-segment-escape-v7/fp64-line-sum-v1/gpu-primary-band-sum-v1` by default. The `fp64-line-sum-v1` suffix (#1313) records that device line yields and the spectrum accumulate in FP64, so how segments are split between calls changes the result only at FP64 summation order; binary64 output is unchanged. The `gpu-primary-band-sum-v1` suffix (#1692) records the changed summation order for eligible Au/W GPU adaptive monitors. The opt-in Bote--Salvat backend appends `/bote-salvat-ionization-<parameter checksum>`, so its records can never share an identity with EEDL ones; the default marker is unchanged. Records written under earlier markers are not reused: `v6` records hold L-shell-only Coster--Kronig yields on a line-energy cutoff, which is not the same spectrum.

Implementation owner: `pyrite.montecarlo.spectrum.characteristic.mc_characteristic_spectrum`. The source-to-code mapping, dimensional analysis, assumptions, and regression anchors are recorded in [Characteristic-radiation validation](../../validation/radiation-physics/characteristic-radiation.md) under ledger row `characteristic-radiation`.

## Channeling zone weights

Planar and axial channeling zone rows weight vacancy creation separately for each
resolved shell, before the relaxation cascade. The normalized localization
kernel combines shell GOS transfer, a Slater form factor and thermal site
density; distant transverse ionization remains uniform. Shells unresolved by
the catalog and native continuation rows retain unit weight. Axial rows use
the 2D cell and the retained density of the fibre primaries.

The weights are density expectations, not per-trajectory squared amplitudes.
They reproduce the amorphous rate for uniform transverse density. They do
not have a measured orientation-dependent accuracy bound; channeling admission
ε covers `spec_channeling` only. See the
[validation claim](../../validation/ledger-channeling.md#cr-zone-incoherent-flux-weight)
for assumptions and checks.

Zone rows are straight mean segments; since characteristic emission is
isotropic, their omitted angular spread changes it only through the escape
path, by about 3e-6
([measured bound](../../validation/ledger-channeling.md#cr-zone-row-angular-spread)).
