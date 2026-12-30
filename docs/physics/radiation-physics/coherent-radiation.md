# Coherent PXR and CBS radiation

```{index} ! PXR, ! CBS, ! parametric X-ray radiation, ! coherent bremsstrahlung
```

The line-spectrum kernel is the core radiation model of PyRITE. It uses vector PXR/CBS amplitudes with relativistic velocity and CBS corrections, drawing on {cite:t}`feranchuk2000` and {cite:t}`zhai2025` for van der Waals crystals; {cite:t}`baryshevsky2005` gives a book-length treatment. It combines parametric X-ray radiation (PXR) and coherent bremsstrahlung (CBS) amplitudes for a set of reciprocal-lattice reflections, evaluates them once per transported trajectory segment, applies the finite-flight-time line profile, attenuates the photon on its way out of the sample, and sums the result over segments, electrons, reflections, and crystallite orientations.

The kernel is kinematic (Born): the crystal supplies static Fourier components of its susceptibility and its electrostatic potential, the electron supplies a straight constant-velocity flight, and the emitted field is first order in both.

There is no fixed beam-energy gate. Electron transport is benchmarked against Geant4 up to 100 MeV (see the [beam-energy validity map](../capabilities.md#beam-energy-validity)); the line kernel's own high-energy limits, including line couplings above ~1 MeV photon energy (#249), are separate. See the [relativistic PXR/CBS assessment](../../research/physics/relativistic-pxr-cbs.md) for the remaining model limits.

## Emission geometry

All vectors live in the **sample frame**: $+z$ is the slab normal (into the sample), the slab surface is the $z=0$ plane, and the transport geometry places the beam and the detector in that frame. Observation is a single fixed far-field direction $\hat{\mathbf n}$ (unit), either given directly or built from a polar observation angle as $(\sin\theta_{\rm obs},0,\cos\theta_{\rm obs})$. Because $\hat{\mathbf n}$ is fixed for the whole sample, the model is a far-field one: every segment radiates toward the same direction and no per-segment detector parallax is taken.

The far-field expansion keeps the linear retardation $-\omega\hat{\mathbf n} \cdot\mathbf r$ exactly and drops only the curvature term $\omega r_\perp^2/2R$, where $R$ is the source-to-detector distance and $r_\perp$ is the component of the emission point transverse to $\hat{\mathbf n}$. A displacement parallel to the observation direction has no curvature term. Slab depth contributes to $r_\perp$ when observation is oblique, so the condition must use the full emitting volume:

```{math}
:label: eq-coherent-radiation-far-field

r_\perp\ll\sqrt{\frac{\lambda R}{\pi}},
```

where the right-hand side is the transverse radius at which the neglected phase reaches one radian. This is a phase-error condition; check it for the actual source extent, photon wavelength, and detector distance. Incoherent calculations also incur a direction error of order $r_\perp/R$, which must be small enough for the desired spectral resolution.

Reciprocal vectors are oriented before the sum. `beam_uvw` names the direct-lattice axis placed along $+z$; `surface_hkl` instead names the reciprocal-lattice plane normal placed along $+z$, which is the exact cleavage-plane contract for nonorthogonal cells. Either choice is applied as the minimal proper rotation, followed by `azimuth_rad` about $+z$ for the in-plane setting relative to the detector azimuth. `recip_miscut_rad` adds a further tilt to the reciprocal vectors **only**, leaving the transported slab normal untouched — useful for an asymmetric reflection where $\mathbf g$ is not parallel to $\hat{\mathbf n}$'s exit face, and not yet wired into any campaign grid. Conventions are shared with [Tilt convention](../geometry/tilt-convention.md).

Reflections arrive as a pinned catalog family list expanded to **both** reciprocal directions, $\pm\mathbf g$. Distinct reflections are summed as intensities; the kernel does not evaluate cross-$\mathbf g$ interference. For unshaped electrons this is exact even where lines overlap, because distinct $\mathbf g$ leave the electron in orthogonal final states ([final-state orthogonality](../../validation/radiation-physics/cross-reflection-coherence.md#final-state-orthogonality-1480)); the classical spectral-separation bound is recorded under [Validation: `cross-reflection-coherence`](../../validation/radiation-physics/cross-reflection-coherence.md) for the catalog basal-plane families.

## Resonance condition

For a segment with velocity $\mathbf v$ (in units of $c$) and a reflection $\mathbf g$, the stationary-phase condition on a straight flight fixes the emitted frequency {cite:p}`feranchuk2000`,

```{math}
:label: eq-coherent-radiation-resonance

\omega_{\rm res}=\frac{\mathbf v\cdot\mathbf g}
{1-\hat{\mathbf n}\cdot\mathbf v},
\qquad E_{\rm res}=\hbar c\,\omega_{\rm res},
```

with $\omega$ carried in inverse Ångström ($c=1$, lengths and times both in Å). Only positive roots radiate, so of the $\pm\mathbf g$ pair exactly one member satisfies the condition for a given flight; expanding families to both directions is what makes the harmonic-selection sign self-resolving rather than a hidden convention. The numerator sign is a label, not physics. Which spatial harmonic produces a given line depends on the time convention, but the momentum transfer does not. What the label does fix is the coupling. Energy–momentum matching $\omega=\mathbf v\cdot(\mathbf k+\mathbf g)$ means the photon leaves with $\mathbf k=\mathbf k_0-\mathbf g$ from a virtual photon $\mathbf k_0$, $\omega=\mathbf k_0\cdot\mathbf v$: the momentum transfer is $-\mathbf g$. In the module's $\exp(+i\omega t)$ convention, where $f'+if''$ has $f''>0$ and $S(\mathbf q)=\sum f\,e^{+i\mathbf q\cdot\mathbf R}$ is the amplitude for transfer $\mathbf q$, the line resonant on $\mathbf g$ couples to $\chi_{-\mathbf g}$ and $U_{-\mathbf g}$. The kernels sum the conjugate field (phase $\exp\{i[\omega t-(\mathbf k+\mathbf g)\cdot\mathbf r]\}$), so they use

```{math}
:label: eq-coherent-radiation-friedel-pairing

\chi^{\rm line}_{\mathbf g}=\chi_{-\mathbf g}^{*},
\qquad
U^{\rm line}_{\mathbf g}=U_{-\mathbf g}^{*}=U_{\mathbf g}.
```

$U$ carries no $f''$, so only $\chi$ changes: $\chi_{-\mathbf g}^{*}$ is $\chi_{\mathbf g}$ with $f''$ negated. The two differ in modulus only for a noncentrosymmetric crystal with $f''\neq0$ (a Bijvoet pair). In the catalog that means 4H/6H-SiC, PtBi₂ and WTe₂, by tens of per cent near absorption edges. Centrosymmetric crystals keep the same $|A|^2$, and so do crystals without $f''$. Implementation: `materials.crystal.emission_coupling_tables`, behind `lines._kernels._reflection_tables`; `Validation: line-energy-dispersion`.

The vacuum relation $k=\omega$ is replaced throughout by the bulk Maxwell relation $k=n(\omega)\,\omega$, which makes the resonance implicit; see [Photon escape and in-medium dispersion](photon-escape-and-dispersion.md).

## Crystal couplings

PXR couples through the X-ray susceptibility Fourier component

```{math}
:label: eq-coherent-radiation-chi-g

\chi_{\mathbf g}=-\frac{r_e\lambda^2}{\pi V_{\rm cell}}S_{\mathbf g},
\qquad
S_{\mathbf g}=\sum_j f_j(\mathbf g,E)\,
e^{i\mathbf g\cdot\mathbf r_j}\,e^{-W_j},
```

the Debye–Waller-weighted unit-cell structure factor over the *electron* density, with the per-element $f_j$ taken from the {cite:t}`chantler1995` tabulation. CBS couples through the screened crystal-potential component

```{math}
:label: eq-coherent-radiation-u-g

U_{\mathbf g}=\frac{4\pi e^2}{V_{\rm cell}\,g^2}
\sum_j\bigl[Z_j-f_j(\mathbf g)\bigr]
e^{i\mathbf g\cdot\mathbf r_j}e^{-W_j},
```

the Mott–Bethe *net screened-nucleus* combination — {eq}`eq-coherent-radiation-u-g` is the Poisson solution for the screened lattice potential — returned in eV and used as the dimensionless $eU_{\mathbf g}/m_ec^2$. The two differ structurally: PXR carries $\sum_j f_j$ with a photon $1/k^2$ denominator, CBS carries $\sum_j(Z_j-f_j)$ with a momentum-transfer $1/g^2$ denominator. The repository's amplitude sign convention fixes their **relative** phase; only $|A_{\rm PXR}+A_{\rm CBS}|^2$ is observable, so the absolute sign of $U_{\mathbf g}$ is a convention.

$U_{\mathbf g}$ is the Fourier component of the *static* screened electrostatic potential. Poisson's equation for the lattice charge $e[Z_j-f_0(\mathbf g)]/V_{\rm cell}$ (Mott–Bethe) gives $-4\pi e^2[Z_j-f_0]/g^2$ per atom, and the CBS amplitude of {cite:t}`feranchuk2000` is the bremsstrahlung of an electron accelerated by that potential. Only the non-dispersive $f_0(\mathbf g)$ therefore enters, for **every** element and independent of `use_henke`; $U_{\mathbf g}$ is photon-energy independent. The anomalous terms $f'(E)$, $f''(E)$ describe the atom's response at the photon frequency and belong to the photon-scattering susceptibility $\chi_{\mathbf g}$ (PXR), which keeps $f_0+f'+if''$ under the edge-prone policy. A dynamically screened, frequency-dependent atomic response is the polarization-bremsstrahlung channel, a separate mechanism that this model does not include. Before #513 the edge-prone elements used $Z_j-(f_0+f')$, which gave $U_{\mathbf g}$ a spurious near-edge energy dependence (Si (220), $B=0.48$ Å$^2$: 4.160 eV at 10 keV against the electrostatic 4.316 eV, and 12.6 eV at the Si K edge). The per-atom factors $f_j$ are defined in [Atomic form factors](../atomic-physics/atomic-form-factors.md), the cell sum $S_{\mathbf g}$ in [Structure factor and Debye--Waller](../materials/structure-factor.md), and the data provenance in [Atomic data sources](../atomic-physics/atomic-data-sources.md).

Both couplings, the attenuation coefficient, and the refractive index are evaluated on a shared tabulation grid — an edge-resolved mesh (spacing $\max(1\,\mathrm{eV}, 10^{-3}E)$, 1 eV within 3 % of every edge) unioned with the native Chantler nodes of every basis and absorber element, so absorption edges are densely sampled — and interpolated at each segment's own resonance energy {cite:p}`chantler1995,chantler2000`. The couplings are frozen at $\omega_{\rm res}$ across the line rather than re-evaluated per grid bin: the residual is odd about line centre and cancels to first order on integration.

## Amplitudes

For each reflection a polarization pair is built from the observation direction and $\mathbf g$: $\hat{\mathbf e}_s\propto\hat{\mathbf k}\times\mathbf g$ and $\hat{\mathbf e}_p=\hat{\mathbf e}_s\times\hat{\mathbf k}$ (a degenerate $\hat{\mathbf k}\parallel\mathbf g$ falls back to an arbitrary transverse seed). The two polarizations are orthogonal modes and always add **incoherently**.

Per polarization $\hat{\mathbf e}$, with $\mathbf k=k\hat{\mathbf n}$ and $k=\operatorname{Re}n(\omega)\,\omega$ in the implementation, detuning $\Delta=|\mathbf k+\mathbf g|^2-k^2=g^2+2\,\mathbf k\cdot\mathbf g$, and the transverse-to-velocity product $\{\mathbf a;\mathbf b\}=\mathbf a\cdot\mathbf b-(\mathbf a\cdot\mathbf v)(\mathbf b\cdot\mathbf v)$, the two amplitudes are {cite:p}`feranchuk2000`

```{math}
:label: eq-coherent-radiation-a-pxr

A_{\rm PXR}=\frac{\chi_{\mathbf g}}{\Delta}
\Bigl[\bigl(\mathbf v\cdot(\mathbf k+\mathbf g)\bigr)
(\mathbf g\cdot\hat{\mathbf e})-k^2(\mathbf v\cdot\hat{\mathbf e})\Bigr],
```

```{math}
:label: eq-coherent-radiation-a-cbs

A_{\rm CBS}=-\frac{eU_{\mathbf g}/m_ec^2}{\gamma\,(\mathbf v\cdot\mathbf g)}
\left[\{\mathbf g;\hat{\mathbf e}\}
+(\mathbf v\cdot\hat{\mathbf e})
\frac{\{\mathbf k;\mathbf g\}}{\mathbf v\cdot\mathbf g}\right],
\qquad \gamma=(1-\beta^2)^{-1/2}.
```

{eq}`eq-coherent-radiation-a-pxr` corresponds to Eq. (13) of {cite:t}`feranchuk2000` and {eq}`eq-coherent-radiation-a-cbs` to its Eq. (14), also given as Eq. (6) of the {cite:t}`zhai2025` supplement.

```{warning}
The equation numbers above are recorded from the ledger's `Source` fields, not
from the papers themselves — neither source text is held in the repository. What
the `cbs-amplitude` row certifies is that
{eq}`eq-coherent-radiation-a-cbs` is the correct CBS amplitude at the correct
relative normalization against {eq}`eq-coherent-radiation-a-pxr`, **not** that it
faithfully transcribes those numbered equations. A reader with the papers should
confirm the correspondence.
```

They are summed as a **complex** amplitude, $A=A_{\rm PXR}+A_{\rm CBS}$, so PXR/CBS interference is retained inside one segment/reflection contribution. The $1/\gamma$ on the CBS term is the formation-length suppression that becomes numerically important above roughly 100 keV ($1/\gamma=0.84$ at 100 keV); at the tens-of-keV design point $\gamma\approx1.06$ and the factor is a few percent. Both amplitudes are dimensionless.

## Finite interaction time

The finite flight replaces the infinite-crystal delta function of the idealized treatment by the finite-time factor of Eq. (8) of {cite:t}`feranchuk2000`. A segment of length $L$ traversed at speed $\beta$ radiates for $t_L=L/\beta$ (in Å, $c=1$). Integrating a constant amplitude over that centered duration gives the unsquared factor $Q=t_L\,{\rm sinc}(Pt_L/\pi)$ with $P=D(\omega-\omega_{\rm res})/2$, with the frozen resonance denominator $D=1-\operatorname{Re}n(\omega_{\rm res})\,\mathbf v\cdot\hat{\mathbf n}$. In the vacuum limit $D=1-\mathbf v\cdot\hat{\mathbf n}$. Thus the incoherent intensity carries

```{math}
:label: eq-coherent-radiation-lineshape

|Q|^2=t_L^2\,{\rm sinc}^2\!\left(\frac{P t_L}{\pi}\right),
```

using the normalized-sinc convention. At zero detuning {eq}`eq-coherent-radiation-lineshape` is $t_L^2$; in the long-duration limit $|Q|^2/(\pi t_L)\to\delta(P)$ distributionally. The half-width to the first zero is $W=2\pi\hbar c/(D\,t_L)$, which sets the simulated linewidth before any detector broadening. The factor assumes constant velocity and constant amplitude across the segment.

`sinc_cutoff=C` truncates each lineshape at $|Pt_L|>C$ and processes segments in resonance-sorted blocks against the relevant energy coordinates, including on nonuniform grids. It loses about $1/(\pi C)$ of each line's integral (0.3% at $C=100$), and leaves peak heights unaffected. The default evaluates every segment over the full grid exactly.

## Spectral weight and units

Collecting the pieces, one segment and reflection contributes — Eqs. (10) and (12) of {cite:t}`feranchuk2000` —

```{math}
:label: eq-coherent-radiation-spectral-weight

\frac{d^2N}{dE\,d\Omega}
=\frac{\alpha\,\omega_{\rm res}}{4\pi^2\hbar c}\,
|A|^2\,t_L^2\,
{\rm sinc}^2\!\left(\frac{Pt_L}{\pi}\right)T_{\rm abs},
```

summed over the two polarizations, all segments, all electrons, all reflections, and all mosaic orientations, then divided by the electron count. $T_{\rm abs}$ is the Beer–Lambert escape transmission from the segment midpoint. With $|A|^2$ dimensionless, $\omega$ in Å⁻¹, $t_L$ in Å and $\hbar c$ in eV·Å, the prefactor is $1/{\rm eV}$; the result is **photons per eV per steradian per incident electron**. Conventions for consuming that quantity — solid-angle integration, the PXR/CBS component split, external backgrounds — are collected in [Spectral observables](spectral-observables.md).

Segments whose resonance falls outside the grid are dropped, with a 20% pad so that sinc tails reaching into the window still count, and with a hard 10 eV lower floor.

## Physical flights and numerical substeps

When transport splits one physical flight into numerical substeps ([Electron transport](../beam-transport/electron-transport.md)), the physical emitter is the flight, not the row. The default `incoherent` policy therefore sums the rows of one `(electron_id, flight_id)` as a complex field before squaring, so only whole flights add incoherently, and evaluates each row at the flight's representative energy `E_repr_keV` rather than its start energy — which turns the one-point path integral into a midpoint rule.

Without the grouping, splitting a flight into $N$ substeps would give $N$ rows carrying $(t_L/N)^2$ in place of one carrying $t_L^2$, and the line peak would fall roughly as $1/N$: tightening a numerical tolerance would dismantle the line. At frozen energy and clock the grouped finite-time factor recovers the unsplit row exactly by the Dirichlet-kernel identity in the vacuum/zero-dispersion limit. With the production in-medium escape phase, the phase varies along the flight but is not part of that sinc factor; the grouped result therefore converges first-order under refinement rather than remaining exactly invariant.

The grouped reduction runs on the per-`hkl` path, not the batched tables. It runs on the NumPy backend as a fused host kernel, and on float32 CuPy (CUDA or ROCm) as the coherent route's segmented intensity kernel keyed by flight. Each row's phase is referenced to its flight's first row in float64. A phase common to one flight cancels in the squared field, so the referencing is exact, and float32 then only has to resolve phases across one flight. Substepped rows on float64 CuPy, with `components=True`, or with dispersion across `layers` raise rather than silently degrading to a row-incoherent sum.

The subsequent intensity sum over distinct physical flights is an explicit random-phase/independent-emission approximation. An elastic collision changes the trajectory and phase but does not by itself destroy coherence; neglecting cross-flight terms requires those phases to average away through angular or energy spread, formation-length separation, or unresolved environmental recoil. The optional `coherent` policy instead retains phase across the complete single-electron trajectory.

## Mosaicity

`mosaic_fwhm_rad` with `mosaic_nodes > 1` replaces the perfect crystal by an incoherent average over crystallite orientations drawn from a Gaussian mosaic, evaluated as a 2-D Gauss–Hermite product quadrature ($K=$ `mosaic_nodes`$^2$ evaluations per reflection). Each orientation tilts $\mathbf g$ and rebuilds its own polarization pair, resonance energy, amplitudes, and optical depth, so the average broadens PXR and CBS alike and yields the correct, generally asymmetric lineshape and integrated yield. This is mutually exclusive with the analytic energy-shift-only mosaic term applied at detector convolution; applying both double counts. See [Crystal mosaicity](../materials/crystal-mosaicity.md).

## Emission policies

The default `incoherent` policy sums intensities over flights and electrons under that random-phase approximation. `coherent` instead phase-sums segment fields using the emission midpoint position and time plus per-electron bunch timing, and `both` stores the two results side by side from a single electron transport. The cross-electron coherent path is opt-in and its human sign-off is still pending; see [Coherent emission](coherent-emission.md) for the phase convention and the validation boundary.

## Assumptions and limits

- kinematic/Born treatment: no dynamical diffraction, no extinction, no photon multiple scattering, and no depletion of the incident wave;
- straight, constant-velocity, constant-amplitude motion within each transport segment; the finite-time factor and the midpoint pairing both rest on this;
- reflections and polarizations add incoherently; for unshaped electrons this rests on final-state orthogonality (#1480), while the measured classical bound on cross-$\mathbf g$ interference covers only the reflection families tested under `cross-reflection-coherence`;
- couplings frozen at $\omega_{\rm res}$ across each line;
- tabulated or CIF-derived crystal structure, form factors, Debye–Waller factors, and the selected orientation fully determine the coupling — a wrong $B$ factor or basis moves the yield directly;
- a single fixed far-field observation direction per evaluation; the finite detector face is handled by summing directions, not by parallax within one;
- Beer–Lambert attenuation handles escape, with no feedback on emission;
- the analytic finite-time profile has a known integral, but numerical spectra still have finite-window, grid, and segment-quadrature errors. Peak height also depends on the physical flight-length distribution;
- detector response is downstream and must not be folded into source physics;
- the CBS lines are the lattice-coherent (Debye–Waller) part of the screened-nucleus bremsstrahlung that an amorphous continuum table also contains. With a BremsLib continuum, each crystalline layer's continuum has the share of exactly the scored reflections removed, from electrons above the line cutoff `E_cut_lines_keV`, so lines plus continuum count it once ([lattice-coherent share](bremsstrahlung.md#lattice-coherent-share-in-crystals)). PXR and the PXR×CBS interference have no amorphous counterpart in the continuum and are never subtracted. The measured [reflection selection](../materials/reflection-selection.md#default-measured-selection) therefore converges each shell's lines less that share. The isotropic EEDL continuum is not corrected and still double counts the share.

## Validation

Ledger rows: `coherent-line-spectrum` (how $|A|^2$ is used, summed, and normalized), `pxr-amplitude` and `cbs-amplitude` (the couplings themselves), `finite-time-lineshape`, `line-energy-dispersion` (**open discrepancy** on the harmonic sign), `line-absorption-tabulation`, `self-absorption`, `mosaic-mc`, and — for the representative energy and flight grouping — `substep-radiation-invariance`. The evaluation-order rows `line-hkl-batch`, `coherent-line-hkl-batch`, `line-amplitude-fusion`, and `line-gemv-elementwise` cover the batched and fused arithmetic paths, which are algebraically identical to the reference loop up to float reassociation. `closed-form-flux` is `anchored`: the reference includes the exit-angle factor in its escape length. The corrected escape term still awaits an independent derivation check and human sign-off; this status does not settle all absolute comparisons with literature.

Follow those rows in the [validation ledger](../../validation/physics-validation-ledger.md) before scientific use; no row in this section is human `signed-off` yet. Implementation owners: `pyrite.materials.crystal.chi_g`, `pyrite.materials.crystal.U_g`, and `pyrite.montecarlo.spectrum.cxr.mc_cxr_spectrum`.


## Exact-recoil line kinematics

Every production PXR/CBS line sits on the exact recoil root of the electron
energy--momentum conservation in Eq. (6) of {cite:t}`shi2024recoil`. The
crystal takes momentum $+\hbar\mathbf g$; the source paper uses the opposite
reciprocal label. With $\mathbf Q=\hbar c\mathbf g$, electron total energy $E$
and velocity $\boldsymbol\beta=\beta\hat u$, the vacuum root is

$$
\hbar\omega=\frac{\beta\,\hat u\cdot\mathbf Q-Q^2/2E}{1-\beta\,\hat u\cdot\hat n+\mathbf Q\cdot\hat n/E}.
$$

On a first-order Snell escape piece, the denominator also carries the existing
decrement term $-\delta\,\boldsymbol\beta\cdot\nabla L_{\rm esc}$. Only mixed
$O(\delta\hbar)$ and $O(\delta^2)$ terms are dropped. The `sinc²` width and energy
Jacobian use the exact mismatch slope $(1-\boldsymbol\beta_f\cdot\hat n)/\hbar c
=\kappa D/\hbar c$, with $\kappa=E/(E-\hbar\omega)$. Phased (coherent and
formation) pieces add the matching recoil phase over the electron's age. The
escape phase stays geometric, so coherent spectra remain invariant under
segment splitting. A line needs a positive-mass final electron,
$0<\hbar\omega\le T$. Derivation and evidence:
[`line-recoil-in-medium-root`](../../validation/radiation-physics/line-recoil-in-medium-root.md).

Effects of the exact root:

- The shift is percent-level for 10–100 keV lines. The longitudinal term
  $Q/(2\beta E)$ is about 1 % for 30 keV HOPG (002).
- Harmonics are no longer integer multiples of each other. Through production
  straight segments, Huang et al.'s graphite/hBN defect $2E_2-E_4$ is 19.5 eV
  against $18.2\pm0.7$ eV measured; the classical root gives 0.4 eV.
- Reflections that share $g_z$, which the classical root merges, split by
  $\sim\hbar c|g_\perp|/E$ (transverse recoil). Each pinned catalogue family
  is therefore scored as its complete symmetry orbit.
- At MeV energies the shift falls to about $\hbar\omega/E$ for forward lines.

`cxr._recoil._RECOIL_HBARC_EV_ANG = 0` is the $\hbar\mathbf g\to0$ classical
limit, a test hook only. `pyrite.materials.recoil` exposes the vacuum
reference (`recoil_resonance_eV`, `recoil_mismatch_inv_ang`,
`recoil_mismatch_slope`, `recoil_shift_fraction`).
`materials.emission.photon_energies` returns the exact vacuum root by default;
pass `recoil=False` for the classical comparison.

Not modelled:

- transverse-recoil-resolved or shaped-electron spectra (#527);
- Bloch-branch shifts (see [`line-recoil-in-crystal`](../../validation/radiation-physics/line-recoil-in-crystal.md));
- quantum radiation amplitudes beyond the root's Jacobian.

## Runtime kinematic screen

With `PYRITE_LINE_DATA_COVERAGE=1` (off by default; the screen is diagnostic
and does not change any spectrum), the line scorer also screens the
transported population for optical-data coverage before output-axis masks. `LineOpticalDataWarning` reports positive
vacuum seeds outside the available optical domain and in-domain seeds whose
production root lookup encounters missing optical data. This remains visible
when an automatic axis ends below the missing lines. It does not extrapolate
Chantler or recover those lines.

`Result.provenance.line_data_coverage` and checkpoint line records retain one
`line-data-coverage.v3` record per successful spectrum call, direction and
emission policy. Electron-block execution and emitting layers can produce
multiple records. Counts are unweighted eligible escape-piece/reflection/mosaic
pairs: only the selected line-electron population with finite positive duration
is included. They depend on segmentation and quadrature; they are neither lost
photon yield nor a fraction of incident electrons. Separate counters describe
nonpositive/invalid vacuum seeds, missing data, critical-angle rejection,
nonconvergence and the line-energy floor. `finite_root_outside_grid` is a subset
of `finite_root`; `vacuum_seed_outside_tabulation` is an additional flag, so
neither should be added to the mutually exclusive outcome counts.

Version 3 records drop the former `recoil_shift_exceeds_limit` overlay. Production
lines now sit on the exact recoil root, so a forbidden exact vacuum root counts
as a nonpositive seed.

The vacuum seed screen is independent of the output grid. The subsequent root
screen reuses the production table and solver, including endpoint clamping
outside that table; such roots do not establish full-domain optical support.
The screen leaves spectra and case identity unchanged. Older cached records
without this field have unknown transported coverage.

Case lowering evaluates selected reflections for each crystalline layer at
its central incident-ray vacuum resonance. `KinematicValidityWarning` reports
photon mixing at $D=\omega^2\lvert\chi_g\rvert/\lvert\Delta\rvert\ge0.01$
and a reachable extinction scale $L_{\rm ext}/\min(t,L_{\rm abs})\le1$, with
$L_{\rm ext}=2/(\omega\lvert\chi_g\rvert)$ and $\omega=E/(\hbar c)$.
These thresholds are conservative audit policy. The extinction flag does not
assert Bragg matching; the screen does not certify scattered trajectories,
mosaic domain coherence, the detector acceptance or refracted directions.
For a single eligible reflection meeting both thresholds, scene and configured
sweep lowering select the experimental [joint Maxwell solver](diffracted-transition-radiation.md).
This applies to the default and history modes, with zero lattice origin.
The solver needs one perfect crystalline layer, laterally unbounded faces,
midpoint histories, equal line and continuum counts and an explicit node grid.
Unsupported combinations keep the warning and their requested calculation.
Explicit two-beam and bunch choices are preserved. Legacy transport-only
lowering with `check_kinematic_validity=False` skips the selection.

Separately, perfect single slabs automatically use two-beam diffraction for
bremsstrahlung and characteristic photons on either face. The signs of the
two normal wavevector components select [Laue or Bragg boundaries](../../validation/radiation-physics/photon-bragg-reciprocity.md).
Grazing rays, mosaic crystals and stacks are excluded from this correction.

`Result.provenance["kinematic_validity"]` and checkpoint `meta.json` carry
per-reflection values and decisions, including explicit optical-data misses
and reflections without a positive resonance. Infinite diagnostics use JSON
`null`; decision flags retain their meaning. Metadata is outside transport
identity. Validation: [kinematic-validity-envelope](../../validation/radiation-physics/kinematic-validity-envelope.md).
