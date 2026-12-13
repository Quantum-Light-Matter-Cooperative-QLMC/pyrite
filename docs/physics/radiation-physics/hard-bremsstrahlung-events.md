# Hard BremsLib photon events

Production runs and public `simulate_trajectories` calls couple BremsLib emission to electron transport when tables resolve through scene lowering. The explicit `simulate_trajectories(..., physics=Physics(radiative_model="bremslib-soft-hard", radiative_cutoff_eV=..., ...))` couples BremsLib electron-atom bremsstrahlung to transport. Photons below a positive cutoff $k_c$ contribute continuous radiative stopping; photons at or above it are sampled as individual hard events. Both sides use the same BremsLib single differential cross section (SDCS) and its direction-resolved double differential cross section (DDCS){cite:p}`poskus2025bremslib`. See [Bremsstrahlung](bremsstrahlung.md#default-bremslib-direction-resolved-backend) for the source tables and angular interpolation.

`Physics`, `Settings` and profile settings default to `radiative_model="bremslib-soft-hard"` with $k_c=1000$ eV when `radiative_cutoff_eV` is omitted (`pyrite profile physics set --radiative-model bremslib-soft-hard --radiative-cutoff-ev EV` sets another cutoff). It requires midpoint energy integration and BremsLib tables for every layer element. Grooved slabs use exact CPU lockstep or per-electron transport with `inelastic_model="continuous"` and an explicit `straggling` choice. A requested EEDL continuum requires explicit uncoupled transport. When BremsLib coverage is missing, scan preflight can use uncoupled EEDL with `--allow-physics-fallback` and records the substitution in run metadata. $k_c$ may not exceed the continuum electron cutoff (1 keV by default), so it usually lies below the continuum grid and every scored bin is hard. The runner, brem repair and energy-grid convergence paths score coupled cases with the expected-value estimator below. An explicit `uncoupled` choice scores radiation without radiative energy-loss feedback on the electron trajectory; it carries no general quantitative accuracy guarantee.

## Migrating automatic coupling

For frozen integration or an EEDL continuum, choose `Physics(radiative_model="uncoupled")` explicitly (with `bremsstrahlung_model="eedl"` where intended), or `pyrite profile physics set PROFILE --radiative-model uncoupled`. Uncoupled transport takes no cutoff; when replacing an existing coupled configuration also clear its inherited cutoff: `replace(physics, radiative_model="uncoupled", radiative_cutoff_eV=None)`. This is an explicit approximation without a general accuracy bound. The 30–100 MeV guard still refuses uncoupled transport unless it is selected explicitly.

Explicit `radiative_model="auto"` and `bremsstrahlung_model="auto"` couple where BremsLib resolves, including grooved slabs. Case building can resolve legacy `auto` to an uncoupled EEDL continuum with a warning. Scan preflight requires `--allow-physics-fallback` for that substitution. When a grooved run couples, its new dataset and case identities include the radiative model and cutoff. The singleton pixel-profile adapter keeps its historical uncoupled default. The private flat `_simulate_trajectories` engine and the low-level `transport.hard_radiative` entry keep their table-dependent `"auto"`.

## Energy partition

At electron energy $T$, the hard-event cross section is $\sigma_h=\int_{k_c}^{T}(d\sigma/dk)\,dk$. The soft radiative stopping cross section is $S_s=\int_0^{k_c}k(d\sigma/dk)\,dk$; the hard first moment is $S_h=\int_{k_c}^{T}k(d\sigma/dk)\,dk$. Thus $S_s+S_h$ is the full BremsLib radiative first moment, independent of the split cutoff. Each element's number density turns these cross sections into a hard-event rate and a continuous energy-loss rate per length; compounds sum element contributions. The hard rate vanishes at $k_c=T$, while the full first moment remains in the soft part. The zeroth moment is formed only above positive $k_c$ because the BremsLib SDCS has a low-energy $1/k$ behavior. Validation: `bremslib-radiative-partition`.

SBETHE `stp.dat` contains **collision** stopping, not radiative stopping. In the continuous inelastic mode the row's mean loss is SBETHE collision loss plus the BremsLib soft radiative loss. With [shell soft/hard inelastic transport](../beam-transport/inelastic-scattering-events.md), the collision contribution is instead its soft shell part, with hard shell transfers sampled separately. No unrestricted radiative stopping term is added on top of this partition.

## Experimental high-energy partition

The internal host helper `build_radiative_partition` accepts an optional
`seltzer_berger` table from `validation.brem_sources.load_seltzer_berger`.
BremsLib supplies the spectrum through 100 MeV inclusive. Above that
energy the supplied table gives the spectrum for the same element, up
to 10 GeV. The switch preserves the measured difference between sources.
For Si and W the unsuppressed first moment falls by 3.19% and 4.57%,
respectively, relative to the 100 MeV BremsLib value.

The table gives $\chi=(\beta^2/Z^2) k\,d\sigma/dk$ in mb, including
electron–electron emission. Interpolate log-log in kinetic energy $T$
and linearly in $k/T$. The partition inserts the cutoff into the photon
grid and integrates the per-atom cross section in cm²/eV,

$$
\frac{d\sigma}{dk}=10^{-27}\frac{Z^2\chi}{\beta^2 k}
\frac{k^2}{k^2+(\gamma\hbar\omega_p)^2}.
$$

The vacuum limit gives a log-uniform hard photon energy for constant
$\chi$. With plasma energy supplied, the same dielectric factor enters
both moments and the inverse CDF. By default the high-energy partition
provides energy sampling only. To draw a direction in the experimental
host sampler, pass `schiff_angles=True` to `sample_hard_radiative_photon`.
This transfers the 100 MeV BremsLib angular shape at fixed photon
fraction and leaves the sampled energy unchanged. See the
[angular checks and limits](../../validation/radiation-physics/high-energy-brem-angular.md)
before using it. Production transport retains its 100 MeV ceiling.
Validation: [seltzer-berger-partition](../../validation/ledger-transport-background.md#seltzer-berger-partition).

Supplying the layer's `radiation_length_ang` enables bulk LPM suppression
on the high-energy branch. Multiple scattering and dielectric polarization
both shorten the photon formation length. The host evaluates the Migdal
spin functions at the dielectric-shifted argument and refines the scaled
spectrum before splitting it at the cutoff. The dielectric factor in the
equation above still enters once. For 10 GeV electrons in homogeneous
tungsten at 19.3 g/cm³ with plasma energy 80.3 eV, this lowers the model
rate above 1 keV by 8.53% and the total radiative first moment by 0.11%
relative to dielectric suppression alone. These are bulk predictions,
with no finite-foil or interface terms.
Validation: [lpm-suppression](../../validation/radiation-physics/lpm-suppression.md).

## What a hard photon changes

The hard-photon hazard competes with elastic, and when enabled hard inelastic, hazards. At an event, the sampled photon energy $k\ge k_c$ ends the electron flight and is subtracted from its post-continuous-loss energy. The next flight starts at the same place and time with energy lower by $k$; the electron direction is unchanged. An event that brings the electron to its cutoff remains recorded on a terminal `CUTOFF` row. Other photon events carry `EVENT_HARD_RADIATIVE`. The row stores the photon energy `hard_radiative_k_eV`, emitting element `hard_radiative_Z`, sampled direction, and target recoil momentum. BremsLib supplies the photon angle relative to the incoming electron direction, with uniform azimuth. Since its DDCS gives no joint electron/photon angular distribution, the model assigns residual momentum to an infinitely heavy target and neglects its recoil energy. Validation: `bremslib-radiative-partition`, `bremslib-radiative-event-spectrum`.

A grooved flight spends hard-photon optical depth only in material. A material row of length $s$ spends $\mu_h(T_{\rm start})s$ with $\mu_h$ in inverse angstroms. When a facet truncates the row, the remaining optical depth carries through any vacuum leg and resumes at material re-entry. The vacuum leg advances the clock at fixed electron energy. In the flat-face limit the vacuum legs vanish and the exact CPU cores recover their corresponding planar transport. Validation: `bremslib-radiative-partition`.

The emitted photon is **scored, not transported**. `mc_soft_brem_spectrum` scores the track-length contribution below $k_c$, and `mc_hard_brem_event_spectrum` bins sampled photons above it. Their sum gives the coupled continuum on a common grid. When $k_c$ lies inside a bin, the soft node estimate is weighted by that bin's below-cutoff width and hard events fill the remainder; a cutoff below the grid makes every bin hard, and one above it every bin soft. The hard-event point-detector weight is the conditional angular density $(d^2\sigma/dk\,d\Omega)/(d\sigma/dk)$ times the escape transmission $\exp(-\sum_l \mu_l(k)L_l)$, where $L_l$ is the path from the event endpoint through layer $l$ toward the detector. The path uses the same geometry as the track-length scorers. For a single grooved slab observed along the working-facet normal, it starts at the event endpoint and ends at the working-facet crossing. The periodic photon escape model uses the working facet even when the electron transport has a finite side boundary. In the limit of vanishing groove depth at fixed tilt $\alpha$, the path tends to $z/\sin\alpha$ for an endpoint at depth $z$. This is the planar escape path when the entrance face is reached before any side wall. See [Blazed groove geometry](../../validation/geometry/blazed-groove-geometry.md). Event frequency has already been sampled, so the scorer adds no second number-density, path-length, or cross-section factor. It returns photons per incident electron per eV per steradian. The scorer includes hard photons on terminal cutoff rows. Calling the uncoupled `mc_brem_spectrum` on coupled rows is rejected to prevent double counting. Validation: `bremslib-radiative-event-spectrum`.

## Production continuum estimator

Production does not histogram the sampled photons. At catalog electron counts (150 continuum electrons per case) a 30–300 keV beam emits a handful of hard photons, so the event estimate above $k_c$ is almost empty. `mc_coupled_brem_spectrum` instead scores the full BremsLib DDCS by track length along the coupled electron tracks, exactly as the uncoupled `mc_brem_spectrum` scores its own tracks, over soft and hard photon energies alike.

This is the expectation of the analog soft-plus-event sum. Along a track parameterized by path length $s$, hard photons are a point process in $(s,k)$ with intensity $\lambda(s,k)=\sum_Z n_Z\,d\sigma_Z/dk\,(T(s^-))$ for $k\ge k_c$. The intensity depends only on the track before $s$, as does the event weight $g$ (angular density toward the detector and escape transmission from the emission point). The compensator identity for such a process gives $E[\sum_i g(s_i,k_i)] = E[\int ds\int_{k_c} dk\,\lambda(s,k)\,g(s,k)]$, where both expectations run over the same coupled track law. With $g$ the conditional angular density $(d^2\sigma/dk\,d\Omega)/(d\sigma/dk)$ times the escape transmission, $\lambda g$ is the DDCS times the transmission, so the right side is the track-length estimate on the same tracks. Below $k_c$ no photon is sampled and the track-length term is the definition of the soft part. The sampled events still shape the tracks through their energy debit; they are only not counted again as photons, so nothing is double counted. The variance is not lower by Rao–Blackwell: a coupled track records every photon's energy debit, so conditioning on it returns the analog sum. Writing the analog sum as $H=A+M$, with $A$ the expected-value estimate and $M$ the compensated martingale, $\operatorname{Var}H=\operatorname{Var}A+E\int\lambda g^2+2\operatorname{Cov}(A,M)$; $\operatorname{Var}A\le\tfrac14E\int\lambda g^2$ suffices for $\operatorname{Var}H\ge\operatorname{Var}A$. Per electron and per bin this reads $\operatorname{Var}\nu_e\le\tfrac14E[\nu_e]$, with $\nu_e$ the electron's expected hard-photon count in the bin; on a 100 keV silicon run $\operatorname{Var}\nu_e/E[\nu_e]$ is $2\times10^{-10}$–$4\times10^{-8}$ per keV bin.

The two scorers differ only in quadrature. Transport draws each row's hard-event distance at the row-start energy and the photon energy at the pre-event energy, so its realized intensity is $\mu_h(T_{\rm start})\,p(k\mid T(s^-))$ rather than $\lambda(s,k)$. The track-length scorer evaluates the cross section at each segment's midpoint energy and averages escape along the segment (`segment-escape-average`), while the event scorer uses the emission point. The difference is first order in the energy lost per row and vanishes as the steps shrink; on production numerics it is $-2.7\times10^{-4}$ (Si, 100 keV) and $-9\times10^{-4}$ (C, 30 keV), independent of photon energy. The midpoint track-length side is the more accurate of the two. `mc_soft_brem_spectrum` and `mc_hard_brem_event_spectrum` remain as the analog estimator for validation. Validation: `bremslib-coupled-expected-spectrum`.

## Photon interaction boundary

Emitted photons are scored, not transported. A hard photon's only effect on the electron is the energy debit above, so its later fate cannot change the electron track. Each photon reaches the detector through the narrow-beam escape factor {math}`\exp(-\mu(k)L_{\rm escape})` of [photon escape](photon-escape-and-dispersion.md), where {math}`\mu` includes photoabsorption and Rayleigh and Compton scattering. A photon that interacts is removed; nothing is returned to the ray. The mode therefore omits:

- scattered photons that still reach the detector (no build-up factor);
- fluorescence and photoelectrons from photoabsorption, including characteristic lines excited by bremsstrahlung rather than by the beam;
- pair production above {math}`2m_ec^2 = 1.022` MeV as a secondary process (it is a term in {math}`\mu`, which removes the photon from the ray), unless the opt-in [pair conversion](#pair-conversion-of-hard-photons) below is enabled;
- photon energy deposited in the target.

These omissions scale with the probability that a photon interacts before escaping. For normal escape through the full thickness, `materials.attenuation` gives at most {math}`4.3\times10^{-6}` for silicon and HOPG and {math}`2.5\times10^{-4}` for WSe₂ through 1000 Å between 100 keV and 10 MeV. Through 100 µm it is at most {math}`4.3\times10^{-3}` for silicon and HOPG, but 0.22 for WSe₂ at 100 keV. The scored-only treatment is therefore accurate for thin targets and becomes an explicit error term for thick, high-{math}`Z` ones.

The escape coefficient {math}`\mu` is the EPDL2025 narrow-beam total (photoelectric, coherent, incoherent, and pair production in the nuclear and electron fields), defined from 1 eV to 100 GeV (issue #274; Validation: `narrow-beam-total-attenuation`). MeV photons therefore get a defined escape factor that includes the pair term. Outside that band {math}`\mu` is NaN, and `mc_hard_brem_event_spectrum`, like the wide soft grid, raises rather than reading it as transparency. Before #274, {math}`\mu` ended at 800 keV and photons above it escaped with unit transmission.

## Pair conversion of hard photons

`simulate_trajectories(..., physics=Physics(pair_production_model="penelope-2024", secondary_threshold_eV=..., ...))` lets coupled hard photons above {math}`2m_ec^2` create electron–positron pairs inside the target (issue #275). It requires the [secondary cascade](../beam-transport/shell-soft-hard-transport.md#secondary-electron-transport), so it inherits the cascade's material coverage (catalog crystals with shell data), and coupled BremsLib transport without grooves. `None` (the default) leaves every photon radiated, as above.

**First interaction.** A photon of energy {math}`k>2m_ec^2` leaves its row endpoint {math}`\mathbf r_{\rm mid}+\tfrac12L\hat{\mathbf v}` at clock {math}`t_{\rm end}` along its sampled direction {math}`\hat{\mathbf n}`. Along that ray the layers have EPDL2025 narrow-beam coefficients {math}`\mu_l(k)=\sum_i n_{i,l}\,\sigma_{{\rm tot},i}(k)`, crossed over path intervals {math}`[s_l^-,s_l^+]` capped at the first planar or side face. One draw {math}`\tau=-\ln(1-\xi)` locates the first interaction where the cumulative optical depth {math}`\sum_l\mu_l\,|[s_l^-,s_l^+]\cap[0,s]|` reaches {math}`\tau`. If the ray leaves first, the photon escapes. At an interaction in layer {math}`l` the channel is pair with probability {math}`\mu_{{\rm pair},l}/\mu_l`, where {math}`\mu_{{\rm pair},l}=\sum_i n_{i,l}(\sigma_{{\rm pair,nuc},i}+\sigma_{{\rm pair,el},i})`. The atom is element {math}`i` with probability {math}`n_{i,l}\sigma_{{\rm pair},i}/\mu_{{\rm pair},l}`. The photon travels at {math}`c`, so the pair starts at clock {math}`t_{\rm end}+s` (Å, {math}`c=1`). The first interaction uses {math}`\mu_{\rm tot}` rather than {math}`\mu_{\rm pair}` alone, so pairs compete correctly with photoabsorption and Compton and Rayleigh scattering. A non-pair first interaction is not followed and the photon stays radiated: there is no general photon transport. Validation: `photon-pair-first-interaction`.

**Pair kinematics.** The electron takes {math}`E_-=\epsilon k-m_ec^2` and the positron {math}`E_+=k-E_--2m_ec^2`, so {math}`k=E_-+E_++2m_ec^2` exactly. The reduced energy {math}`\epsilon` on {math}`(\kappa^{-1},1-\kappa^{-1})`, {math}`\kappa=k/m_ec^2`, follows PENELOPE-2024's Bethe–Heitler DCS with exponential screening, Coulomb correction and an empirical low-energy term {cite:p}`salvat2024penelope`:

```{math}
p(\epsilon)\propto 2\left(\tfrac12-\epsilon\right)^2\phi_1(\epsilon)+\phi_2(\epsilon),\qquad
\phi_{1,2}=\max\!\left[g_{1,2}(b)+g_0(\kappa),\,0\right],\qquad
b=\frac{Rm_ec}{\hbar}\,\frac{1}{2\kappa\,\epsilon(1-\epsilon)},
```

with {math}`g_0=4\ln(Rm_ec/\hbar)-4f_C(Z)+F_0(\kappa,Z)` (Eqs. 2.85–2.88; screening radii from Table 2.2). It is sampled exactly by PENELOPE's composition and rejection method (Eqs. 2.91–2.96). Integrating the DCS with the triplet factor {math}`\eta=0` reproduces EPDL2025's nuclear-field pair cross section within 12 % at 1.5 MeV, 5 % at 2 MeV and 4 % from 3 to 10 MeV for C, Si, Mo and Pb. This matches the manual's own statement against Hubbell et al. Only the DCS shape is used. Each particle's polar angle about {math}`\hat{\mathbf n}` follows the leading high-energy term {math}`p(\cos\theta_\pm)\propto(1-\beta_\pm\cos\theta_\pm)^{-2}` (Eq. 2.99), with independent uniform azimuths. Validation: `pair-production-sampling`.

**Triplet production** enters only through the EPDL total: as in PENELOPE, it is simulated as a pair with the nuclear-field kinematics, and the recoil electron is not created. For catalog elements its share {math}`\sigma_{\rm pair,el}/(\sigma_{\rm pair,nuc}+\sigma_{\rm pair,el})` is zero below {math}`4m_ec^2`. At 3 / 5 MeV it is 2.6 / 9.0 % for Li, 1.3 / 4.7 % for C, 0.6 / 2.1 % for Si and at most 0.2 / 0.7 % from Mo upward. The model therefore omits a recoil electron in at most a few percent of low-{math}`Z` conversions. Energy stays conserved because the recoil's share is given to the pair. The Bethe–Heitler DCS is symmetric in {math}`\epsilon\leftrightarrow1-\epsilon`, so the low-energy electron/positron asymmetry from the nuclear field is neglected (PENELOPE §2.4).

**Daughters.** A pair electron with {math}`E_->T_s` is launched in the next cascade generation from the interaction point with the sampled direction, and is marked `launch_kind = 2` in `secondary_tracks` (shell secondaries are 1, primaries 0); its `parent_hard_ordinal` holds the photon ordinal on the parent track. Its lineage key derives from the parent track's lineage key and the photon ordinal under its own process namespace. A smaller {math}`E_-` is deposited locally. By default the positron is **recorded, not transported**; `positron_transport=True` transports it ([positron transport](../beam-transport/positron-transport.md), #276). The run warns, and `result["pair_production"]` carries `positrons_transported`, every event (row, photon energy, atom, point, clock, both energies and directions, launched track), and photon outcome counts. `secondary_energy_balance` removes each converted photon from `radiated` and adds `pair_rest_mass` ({math}`2m_ec^2`), `positron` ({math}`E_+`) and `pair_subthreshold` (part of `deposited`), so the balance still closes per history.

**RNG.** Each photon owns a Philox stream keyed on (parent track's lineage key, photon ordinal on that track) under the pair-conversion namespace ([lineage addressing](../beam-transport/shell-soft-hard-transport.md#secondary-electron-transport), #923). Its outcome is therefore independent of batch size, primary block, processing order, dense track ids and transport core. The step runs on the host after photon completion, which is already host-side in this mode. Identical transport rows therefore give identical pairs on CPU and CUDA cores.

**Magnitude.** Conversion needs both a hard photon above 1.022 MeV and a pair interaction before it leaves the target. `checks/pair_conversion_yield.py` evaluates the expected conversion probability of every such photon along its sampled direction (400 primaries per case, normal incidence, released BremsLib tables). The results:

| Target | Beam | Photons above $2m_ec^2$ per primary | Mean conversion probability | Pairs per primary |
| --- | --- | --- | --- | --- |
| Si, 1 mm | 3 MeV | 0.0075 | $7.6\times10^{-5}$ | $(6\pm5)\times10^{-7}$ |
| Si, 1 mm | 5 MeV | 0.018 | $1.5\times10^{-4}$ | $(2.6\pm1.7)\times10^{-6}$ |
| MoS₂, 0.1 mm | 5 MeV | 0.013 | $4.4\times10^{-5}$ | $(5\pm3)\times10^{-7}$ |
| MoS₂, 1 mm | 5 MeV | 0.053 | $8.7\times10^{-4}$ | $(4.5\pm1.5)\times10^{-5}$ |

At REGAE-scale beam energies (≤5 MeV) pairs are therefore a $10^{-5}$-per-primary effect even in millimetre targets, and negligible in thin ones. The mode exists for energy-accounting completeness and thick-target studies; analog statistics need on the order of $10^5$–$10^6$ primaries per pair. The production continuum scorer is a track-length estimator of the BremsLib DDCS, with escape transmission that already removes converted photons. Pair conversion therefore changes scored spectra only through the radiation of the launched daughter electrons.

## Straggling and supported scope

This coupled radiative mode requires `energy_model="midpoint"` and exact transport. The CPU cores support flat and grooved slabs. CUDA support covers ungrooved targets. With `straggling=True`, a row samples collision loss using the existing Urban law, or PENELOPE's soft collision law when shell soft/hard transport is enabled, then adds the BremsLib soft first moment as a deterministic loss. For row length $s$, the sampled continuous debit is $\Delta E_{\rm coll}+sS_{\rm rad,soft}$, with mean $s(S_{\rm coll}+S_{\rm rad,soft})$. Hard photons debit energy as separate stochastic events. The unresolved soft radiative variance is neglected; its second moment is bounded by $k_c S_{\rm rad,soft}s$ because every soft photon has $k<k_c$. At zero BremsLib cross section the collision-only straggled tracks are recovered. Validation: `bremslib-radiative-partition`. See [Inelastic scattering and energy-loss straggling](../beam-transport/inelastic-scattering-events.md).

The staged BremsLib tables include electron-electron bremsstrahlung through the Seltzer–Berger factor `1 + η/Z` ([Bremsstrahlung](bremsstrahlung.md)), so the partition and hard events carry it. The [validation ledger](../../validation/physics-validation-ledger.md) records the numerical comparisons and remaining scope limits. Neither this event model nor its Geant4 comparison establishes general multi-MeV full-track validity.
